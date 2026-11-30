"""Report per-deal differences. Pilot deals determine the size, never the decision."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np


def saved_windows(public: dict, chosen: int) -> list[tuple[int, ...]]:
    """Natural windows broken by the rule that the alternative actually preserves."""
    greedy = public['greedy']
    wild = public['level'] * 4 + 1
    rank = greedy // 4
    hand = Counter(c // 4 for c in public['hand'] if c != wild and c < 52)
    if greedy == wild or greedy >= 52 or hand[rank] != 1:
        return []
    windows = [(12, 0, 1, 2, 3), *(tuple(range(i, i + 5)) for i in range(9))]
    lost = [w for w in windows if rank in w[1:-1] and all(hand[r] for r in w)]
    if chosen < 52 and chosen != wild:
        hand[chosen // 4] -= 1
    return [w for w in lost if all(hand[r] for r in w)]


def role_summary(items: list[dict]) -> dict:
    if not items:
        raise ValueError('no completed evaluation deals')
    diffs = np.array([[np.mean(x['deltas'][key]) for key in ('small', 'large')] for x in items])
    rng = np.random.default_rng(20261129093)
    draws = diffs[rng.integers(len(items), size=(10000, len(items)))].mean(axis=1)
    bands = np.quantile(draws, [.0125, .9875], axis=0)
    groups = defaultdict(list)
    for row, (_, delta) in zip(items, diffs):
        groups[row['kind']].append((row['greedy'] != row['picked']['large'], delta))
    categories = {key: dict(n=len(values), changed=sum(int(c) for c, _ in values),
                           positive=sum(int(d > 0) for _, d in values),
                           negative=sum(int(d < 0) for _, d in values),
                           mean=float(np.mean([d for _, d in values])))
                  for key, values in groups.items()}
    middle = [r for r in items if r['kind'] == 'straight_middle']
    saved = [r for r in middle if r['saved_windows']]
    result = dict(n=len(items), categories=categories, connector=dict(
        cases=len(middle), preserved=len(saved),
        positive_preserved=sum(int(np.mean(r['deltas']['large']) > 0) for r in saved),
        patchable=sum(r['wild_can_replace'] for r in middle)))
    for col, key in enumerate(('small', 'large')):
        result[key] = dict(mean=float(diffs[:, col].mean()), ci=bands[:, col].tolist(),
                           changed=sum(row['greedy'] != row['picked'][key] for row in items))
    result['large_minus_small'] = dict(mean=float(np.diff(diffs.mean(0))[0]),
                                       ci=np.quantile(draws[:, 1] - draws[:, 0], [.0125, .9875]).tolist())
    sd = float(diffs[:, 1].std(ddof=1))
    result['root_sd'] = sd
    return result


def summarize(base: Path, split: str) -> dict:
    pilot = None if split == 'pilot' else summarize(base, 'pilot')
    out = {}
    for role in ('partner', 'opponent'):
        n = 4 if pilot is None else pilot[role]['suggested_n']
        rows = []
        for i in range(n):
            directory = base / split / f'{role}-{i:03d}'
            row = json.loads((directory / 'result.json').read_text())
            public = json.loads((directory / 'public.json').read_text())
            if row['name'] != directory.name or row['kind'] != public['kind']:
                raise ValueError('inconsistent source position')
            if len(row['deltas']['large']) != 32 or len(row['deltas']['small']) != 32:
                raise ValueError('incomplete real-deal scoring')
            row['saved_windows'] = saved_windows(public, row['picked']['large'])
            row['wild_can_replace'] = public['wild_can_replace']
            rows.append(row)
        report = role_summary(rows)
        if split == 'pilot':
            sd = max(report['root_sd'], 0.20)
            report['suggested_n'] = min(64, max(12, math.ceil((2.24 * sd / 0.15) ** 2)))
        else:
            score = report['large']
            if score['mean'] >= 0.05 and score['ci'][0] > 0:
                decision = 'train'
            elif score['ci'][1] < 0.05:
                decision = 'below_threshold'
            else:
                decision = 'inconclusive'
            report['decision'] = decision
        out[role] = report
    return out


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path)
    cli.add_argument('split', choices=['pilot', 'confirm'])
    args = cli.parse_args()
    summary = json.dumps(summarize(args.output, args.split), indent=2)
    (args.output / (args.split + '-summary.json')).write_text(summary + '\n')
    print(summary)
