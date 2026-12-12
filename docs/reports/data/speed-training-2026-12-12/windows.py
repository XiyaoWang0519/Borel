"""Recompute the rates in the shared-start and actual deployment comparisons.

The CSV contains a duration, work counts and peak counters for each full update.
Wall times include waits and any intermediate checkpoint. The ranks are summed
for completed matches and the learners share one optimizer-step count. A moving
block bootstrap describes variation inside each measured interval only.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
WORK = ('decisions', 'samples', 'steps', 'matches', 'rounds')
PHASES = ('collect_s', 'learn_s', 'policy_loss', 'entropy', 'kl', 'value_loss', 'prefix')


def read(file: Path) -> list[dict]:
    with file.open(newline='') as f:
        return [{k: float(v) if k != 'arm' else v for k, v in r.items()}
                for r in csv.DictReader(f)]


def interval(a):
    return [round(float(x), 5) for x in (a[0], *np.percentile(a[1:], [2.5, 97.5]))]


def block_totals(values, starts, block):
    n = len(values)
    bounds = np.concatenate((np.zeros((1, values.shape[1])),
                             np.cumsum(np.vstack([values, values[:block]]), axis=0)))
    widths = np.full(starts.shape[1], block)
    widths[-1] = n - block*(len(widths)-1)
    totals = (bounds[starts+widths]-bounds[starts]).sum(axis=1)
    return np.vstack([values.sum(axis=0), totals])


def arm(rows):
    def col(k):
        v = np.array([float(r[k]) for r in rows])
        assert np.all(np.isfinite(v))
        return v
    assert np.all(np.diff(col('update')) == 1)
    assert np.all(col('decisions') == 65536)
    assert np.all(col('seconds') > 0)
    assert np.all(col('steps') % 2 == 0)
    work = {k: int(col(k).sum()) for k in WORK}
    duration = float(col('seconds').sum())
    return dict(
        updates=[int(rows[0]['update']), int(rows[-1]['update'])],
        n=len(rows), wall_s=round(duration, 6),
        total=work,
        rate={k: round(v/duration, 5) for k, v in work.items()},
        seconds_per_update=round(duration/len(rows), 6),
        averages={k: round(float(col(k).mean()), 7) for k in PHASES},
        max_retries=int(col('retries').max()),
        max_reserved_mib_per_device=round(float(col('reserved').max()), 2),
        max_capacity_per_device=int(col('capacity').max()),
        rank0_swaps=int(col('rank0_swaps').sum()),
        mean_archive=round(float(col('archive').mean()), 3),
        decisions_per_day=int(round(work['decisions']*86400/duration)))


def rates(left, right, block=31, draws=10000):
    assert len(left) == len(right) >= block
    n = len(left)
    rng = np.random.default_rng(12122026)
    def sample(rows):
        values = np.array([[float(row[k]) for k in ('seconds',)+WORK] for row in rows])
        starts = rng.integers(n, size=(draws, (n+block-1)//block))
        totals = block_totals(values, starts, block)
        return totals[:, 1:]/totals[:, :1]
    old, new = sample(left), sample(right)
    ratio = new/old
    return dict(
        before=arm(left), after=arm(right), block=block, draws=draws,
        gain_pct={name: interval(100*(ratio[:, i]-1)) for i, name in enumerate(WORK)},
        saved_pct=interval(100*(1-1/ratio[:, 0])),
        saved_hours_per_100M=interval((1/old[:, 0]-1/new[:, 0])*1e8/3600),
        extra_decisions_per_day=interval((new[:, 0]-old[:, 0])*86400))


def sections(rows):
    a, b = [[q for q in rows if q['arm']==key] for key in ('before','after')]
    assert len(a)+len(b) == len(rows)
    if a[0]['update'] == b[0]['update']:
        # Common checkpoint: include imports, allocation and restarts in both clocks.
        assert len(a) <= len(b) and a[-1]['update'] == b[len(a)-1]['update']
        result = dict(matched=rates(a, b[:len(a)], block=min(31, len(a)//4)))
        if len(a)==len(b):
            return result
        result['same_clock']=arm(b)
        result['same_clock_gain_pct'] = {
            k: round(100*(v/result['matched']['before']['total'][k]-1), 4)
            for k,v in result['same_clock']['total'].items()}
        return result
    # Two adjacent windows in a live lineage omit 16 warm-up updates at the switch.
    assert len(a) == len(b) and a[-1]['update']+17 == b[0]['update']
    assert len(a)%124==0
    result = dict(matched=rates(a,b))
    result['sensitivity'] = {str(size): rates(a,b,size,4000)['gain_pct']['decisions']
                             for size in (8,62,124) if size<=len(a)}
    result['subwindows'] = [rates(a[i:i+124],b[i:i+124],block=16,draws=2000)['gain_pct']['decisions']
                            for i in range(0,len(a),124)]
    return result



def through_handoff(doc):
    # A lower bound, extending the clock through the read that saw the update.
    clock = doc["identity"]["handoff"]
    assert clock["cut_update"] == doc["measurement"]["matched"]["before"]["updates"][1]
    n = clock["last_visible"] - clock["cut_update"]
    elapsed = clock["elapsed_ceiling_s"]
    assert n > 16 and elapsed > clock["visibility_delay_s"] >= 0
    old = doc["measurement"]["matched"]["before"]
    rate = n * 65536 / elapsed
    return dict(updates=n, duration_s=elapsed, rate=round(rate, 4),
                gain_pct=round((rate * old["wall_s"] / old["total"]["decisions"] - 1)*100, 4),
                time_saved_s=round(n * old["wall_s"] / old["n"] - elapsed, 2))


def verify(path):
    data = sections(read(path))
    actual = json.loads(path.with_suffix('.json').read_text())
    if data != actual['measurement']:
        raise ValueError('rates or intervals changed for '+path.name)
    for side in ['before','after']:
        current=actual['identity'][side]
        assert current['init']=='tf32' and current['engine']==actual['identity']['before']['engine']
    assert actual['identity']['after']['pinned']
    if "handoff" in actual["identity"]:
        print(path.stem, "handoff included", through_handoff(actual))
    print(path.stem, data['matched']['gain_pct']['decisions'], 'verified')


if __name__ == '__main__':
    for csv_file in sorted(ROOT.glob('window-*.csv')):
        verify(csv_file)
