"""Scratch T4 adapter for bench.borel3_speed. Run from a patched checkout."""

from dataclasses import replace
from unittest.mock import patch

from bench import borel3_speed as speed
from bench.state_fingerprint import fingerprint
from train import ckpt
from train.borel3 import rollout


parse = speed.options


def paired_options(argv=None):
    args, model, cases = parse(argv)
    if len(args.arms) != 1 or not cases[args.arms[0]].fast:
        raise SystemExit("select one fast control with --arms, e.g. --arms early")
    if args.branch_points < 1:
        raise SystemExit("the continuation comparison needs at least one pair")
    if not args.verify:
        raise SystemExit("pass --verify for the replay and gradient checks")
    arm = args.arms[0]
    variant = arm + "_batch_branches"
    cases[variant] = replace(cases[arm], batch_branches=True)
    args.arms.append(variant)
    return args, model, cases


class PairedProbe(speed.Probe):
    """Record real route use and fingerprints outside the measured GPU work."""

    def measure(self):
        scalar, batched = rollout.continuation, rollout._batched_continuations
        calls = {"batch_lines": 0, "scalar_lines": 0}

        def count_scalar(*args, **kwargs):
            calls["scalar_lines"] += 1
            return scalar(*args, **kwargs)

        def count_batched(engine, actor, past, requests, **kwargs):
            calls["batch_lines"] += len(requests)
            return batched(engine, actor, past, requests, **kwargs)

        with (
            patch.object(rollout, "continuation", count_scalar),
            patch.object(rollout, "_batched_continuations", count_batched),
        ):
            record = super().measure()
        primary = "batch_lines" if self.config.batch_branches else "scalar_lines"
        count = 2 * record["pairs"]
        if not count or calls[primary] != count or calls["scalar_lines"] > count:
            raise RuntimeError(f"unexpected branch usage {calls}, expected {count} {primary}")
        # Do not hash the raw C++ state serialization, which includes padding.
        tables = [(t.state.hash(), t.stream.match_id, t.stream.arrays()) for t in self.tables]
        record.update(
            calls,
            buffer_bits=fingerprint(self.rollout.buffer.compact())["sha256"],
            pair_bits=fingerprint(list(self.rollout.pairs.items()))["sha256"],
            next_tables=fingerprint(tables)["sha256"],
            rng_bits=fingerprint((ckpt.rng_state(self.rng), self.sampler.get_state()))["sha256"],
        )
        return record


if __name__ == "__main__":
    speed.options = paired_options
    speed.Probe = PairedProbe
    speed.main()
