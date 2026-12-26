"""Public-only causal histories, summaries and incremental inference state."""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence

from train.borel3.attention import Layer
from train.common.inputs import StreamBatch, sinusoidal
from train.public_history import TOKEN_DIM


@dataclass
class _Round:
    tokens: Tensor
    phases: Tensor
    layers: list[Tensor]  # BOS and events at input, then after each layer
    summary: Tensor | None = None


@dataclass
class PublicCache:
    """One match. Only the public stream and weight-dependent public tensors."""
    entries: dict[tuple[int, int], _Round] = field(default_factory=dict)
    signature: tuple = ()

    def check(self, encoder: nn.Module) -> None:
        if torch.is_grad_enabled():
            raise ValueError("a public cache is only valid for frozen inference")
        signature = tuple((p.data_ptr(), p._version, p.device, p.dtype)
                          for p in encoder.parameters())
        if signature != self.signature:
            self.entries.clear()
            self.signature = signature


class PublicHistory(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.base = nn.ModuleList(Layer(width, heads) for _ in range(4))
        self.event = nn.Linear(TOKEN_DIM, width)
        self.phase = nn.Embedding(4, width)
        self.bos = nn.Parameter(torch.randn(1, width) * 0.02)
        self.summary_queries = nn.Parameter(torch.randn(4, width) * 0.02)

    def encode_rounds(self, t: Tensor, p: Tensor, r: Tensor, length: Tensor, pos: Tensor,
                      summarize: bool, fast: bool) -> Tensor:
        """Tensor portion shared with the packed learner, after public validation."""
        if summarize:
            return self.summary_stack(t, p, r, length, pos)
        return self.public_stack(t, p, r, pos, fast)

    def _embed(self, t, p, r, pos):
        x = self.event(t.float()) + self.phase(p)
        marker = pos[r, None]
        x = torch.cat((self.bos.expand(len(t), 1, -1), x), 1) + marker + pos[:t.size(1) + 1]
        return x, marker, torch.arange(x.size(1), device=t.device)

    def public_stack(self, t: Tensor, p: Tensor, r: Tensor, pos: Tensor, fast: bool) -> Tensor:
        x, _, ix = self._embed(t, p, r, pos)
        allowed = None if fast else ix[None, :] <= ix[:, None]
        layers = [x]
        for layer in self.base:
            x = layer.public(x, x, allowed, causal=fast)
            layers.append(x)
        return torch.stack(layers, 2)

    def summary_stack(self, t: Tensor, p: Tensor, r: Tensor, length: Tensor, pos: Tensor) -> Tensor:
        x, marker, ix = self._embed(t, p, r, pos)
        n, size = x.shape[:2]
        allowed = ix[None, :] <= ix[:, None]
        z = self.summary_queries + marker
        read = (ix <= length[:, None])[:, None, None, :]
        mask = torch.cat((allowed.expand(n, 1, -1, -1), read.expand(-1, 1, z.size(1), -1)), 2)
        for layer in self.base[:-1]:
            combined = layer.public(torch.cat((x, z), 1), x, mask)
            x, z = combined[:, :size], combined[:, size:]
        return self.base[-1].public(z, x, read) + marker

    def _batch_history(self, streams, requests, starts, needed, markers):
        """Pack public rounds, then gather only the visible prefix for each decision."""
        device = streams.tokens.device

        def encode(keys, summarize):
            spans = [(m, s, j, starts[m, s][j], needed[m, s, j] - starts[m, s][j])
                     for m, s, j in keys]
            size = max(span[-1] for span in spans)
            m, s, j, start, length = torch.tensor(spans, device=device).unbind(1)
            step = torch.arange(size, device=device)
            valid = step < length[:, None]
            col = (start[:, None] + step).masked_fill(~valid, 0)
            t = streams.tokens[m[:, None], col].masked_fill(~valid[..., None], 0)
            if t[..., 150:158].any():
                raise ValueError("private tribute flags in public history")
            relative = (s[:, None] + torch.arange(4, device=device)) % 4
            seat = t[..., :4].gather(2, relative[:, None].expand(-1, size, -1))
            t = torch.cat((seat, t[..., 4:]), -1)
            p = streams.phases[m[:, None], col].masked_fill(~valid, 0)
            pos = sinusoidal(max(size + 1, len(markers)), self.bos.size(1), device, self.bos.dtype)
            return self.encode_rounds(t, p, j.contiguous(), length.contiguous(), pos, summarize, False)

        live = list(dict.fromkeys((m, s, r) for m, _, s, r in requests))
        past = list(dict.fromkeys((m, s, j) for m, _, s, r in requests for j in range(r)))
        layers = encode(live, False)
        bank = layers.flatten(0, 1)
        offset = {key: i * layers.size(1) for i, key in enumerate(live)}
        prior = {key: len(bank) + i * 4 for i, key in enumerate(past)}
        if past:
            summary = encode(past, True).flatten(0, 1)
            bank = torch.cat((bank, summary[:, None].expand(-1, layers.size(2), -1)))
        take = []
        for m, p, s, r in requests:
            row = [prior[m, s, j] + i for j in range(r) for i in range(4)]
            begin = offset[m, s, r]
            row.extend(range(begin, begin + 1 + p - starts[m, s][r]))
            take.append(row)
        size = max(map(len, take))
        index = torch.tensor([row + [0] * (size - len(row)) for row in take], device=device)
        lengths = torch.tensor(list(map(len, take)), device=device)
        visible = torch.arange(size, device=device) < lengths[:, None]
        packed = bank.index_select(0, index.flatten()).unflatten(0, index.shape)
        return list(packed.masked_fill(~visible[:, :, None, None], 0).unbind(2)), visible

    def _encode(self, tokens: Tensor, phases: Tensor, seat: int, marker: Tensor,
                old: _Round | None) -> _Round:
        # Content check protects rewinds and alternative continuations, even
        # when exactly the same number of events have been published.
        if old is not None:
            n = len(old.tokens)
            if (not old.layers or not torch.equal(old.tokens, tokens[:n])
                    or not torch.equal(old.phases, phases[:n])):
                old = None
            elif n == len(tokens):
                return old
        start = 0 if old is None else len(old.tokens) + 1
        fresh = tokens[max(0, start - 1):]
        if fresh[:, 4 + 146:4 + 154].any():
            raise ValueError("private tribute flags in public history")
        relative = torch.cat((fresh[:, :4].roll(-seat, 1), fresh[:, 4:]), dim=-1)
        x = self.event(relative.float()) + self.phase(phases[max(0, start - 1):])
        if old is None:
            x = torch.cat((self.bos, x), dim=0)
        size = len(tokens) + 1
        x = x + marker + sinusoidal(size, x.size(1), x.device, x.dtype)[start:]
        positions = torch.arange(size, device=x.device)
        allowed = positions[None, :] <= positions[start:, None]
        layers = []
        for i in range(len(self.base) + 1):
            full = x if old is None else torch.cat((old.layers[i], x))
            layers.append(full)
            if i < len(self.base):
                x = self.base[i].public(x[None], full[None], allowed)[0]
        return _Round(tokens.clone(), phases.clone(), layers)

    def _summarize(self, record: _Round, marker: Tensor) -> Tensor:
        # Four read-only queries, one per relative seat. They do not become
        # keys for the events, one another, or another round's public encoder.
        if record.summary is None:
            z = self.summary_queries + marker
            for layer, memory in zip(self.base, record.layers):
                z = layer.public(z[None], memory[None])[0]
            record.summary = z + marker
        return record.summary

    def forward(self, streams: StreamBatch, match_index: Tensor, prefix: Tensor,
                seat: Tensor, round_index: Tensor,
                caches: list[PublicCache] | None = None) -> tuple[list[Tensor], Tensor]:
        """One causal encoding per (stream, observer, round), sliced per decision."""
        if streams.context_prefix is not None or streams.decoder_kv is not None:
            raise ValueError("Borel 3 requires raw public events, not legacy cache pages")
        if caches is not None:
            if len(caches) != len(streams.lengths) or len(set(map(id, caches))) != len(caches):
                raise ValueError("use a separate public cache per match")
            for cache in caches:
                cache.check(self)
        requests = torch.stack((match_index, prefix, seat, round_index), 1).tolist()
        lengths = streams.lengths.tolist()
        wanted: dict[tuple[int, int], int] = {}
        for m, p, s, r in requests:
            if not (0 <= m < len(lengths) and 0 <= p <= lengths[m] and 0 <= s < 4 and r >= 0):
                raise ValueError("invalid public prefix, round or seat")
            wanted[m, s] = max(wanted.get((m, s), 0), p)

        markers = sinusoidal(max(r for _, _, _, r in requests) + 1, self.bos.size(1),
                             self.bos.device, self.bos.dtype)
        batched = caches is None and torch.is_grad_enabled() and hasattr(self, "_learner_precision")
        # Planning is on the host. Avoid one device synchronization per stream.
        round_ids = streams.rounds.cpu() if batched else streams.rounds
        starts = {}
        for m, s in wanted:
            rounds = round_ids[m, :wanted[m, s]]
            if (rounds.diff() < 0).any() or (rounds < 0).any():
                raise ValueError("public rounds must be nonnegative and ordered")
            starts[m, s] = torch.searchsorted(
                rounds.contiguous(), torch.arange(len(markers) + 1, device=rounds.device)).tolist()
        # Only requested prefix lengths enter this plan. A later request in
        # the same batch may extend an encoding, never an earlier row's view.
        needed = {}
        for m, p, s, r in requests:
            boundaries = starts[m, s]
            if not boundaries[r] <= p <= boundaries[r + 1]:
                raise ValueError("decision round disagrees with public prefix")
            for j in range(r + 1):
                end = p if j == r else boundaries[j + 1]
                needed[m, s, j] = max(needed.get((m, s, j), 0), end)
        if batched:
            return self._batch_history(streams, requests, starts, needed, markers)
        records = {}
        for (m, s, j), end in needed.items():
            start = starts[m, s][j]
            entry = caches[m].entries.get((s, j)) if caches is not None else None
            if (entry is None or entry.summary is None
                    or not torch.equal(entry.tokens, streams.tokens[m, start:end])
                    or not torch.equal(entry.phases, streams.phases[m, start:end])):
                entry = self._encode(streams.tokens[m, start:end], streams.phases[m, start:end],
                                     s, markers[j], entry)
            records[m, s, j] = entry
            if caches is not None:
                caches[m].entries[s, j] = entry

        groups = [[] for _ in range(len(self.base) + 1)]
        for m, p, s, r in requests:
            prior = [self._summarize(records[m, s, j], markers[j]) for j in range(r)]
            length = 1 + p - starts[m, s][r]
            current = records[m, s, r]
            if not current.layers:  # a rewind to a previously summarized round
                start = starts[m, s][r]
                current = self._encode(streams.tokens[m, start:p], streams.phases[m, start:p],
                                       s, markers[r], None)
            for group, layer in zip(groups, current.layers):
                group.append(torch.cat([*prior, layer[:length]], dim=0))
        if caches is not None:
            for entry in records.values():
                if entry.summary is not None:
                    entry.layers = []
        counts = torch.tensor([len(x) for x in groups[0]], device=self.bos.device)
        padded = [pad_sequence(group, batch_first=True) for group in groups]
        visible = torch.arange(padded[0].size(1), device=counts.device) < counts[:, None]
        return padded, visible
