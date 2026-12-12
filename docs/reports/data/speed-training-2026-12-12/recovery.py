"""Verify valid training progress and the withdrawn branch from numeric logs.

Per-worker writes include the frozen opponents. Zero change across two collections
with a learner is sufficient evidence of a missed refresh, but positive change
alone cannot prove which slot was written. Also use the fixed-input regression.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
FIELDS = ('kl', 'clip', 'ratio_deviation', 'actor_grad', 'critic_grad',
          'entropy', 'value_loss', 'policy_loss', 'explained_variance')
CUTS = {'lemma': (21221, 21417), 'theorem': (26892, 28019)}
COLUMNS = ['writes' + str(i) for i in range(8)]


def rows(file):
    with (BASE / file).open(newline='') as f:
        yield from csv.DictReader(f)


def read(file):
    return json.loads((BASE / file).read_text())


def summary(records, joint):
    def col(key):
        data = np.array([float(x[key]) for x in records])
        assert np.isfinite(data).all()
        return data

    updates = col('update')
    assert np.all(np.diff(updates) == 1)
    assert col('min_samples').min() > 0
    assert (col('samples') >= 8 * col('min_samples')).all()
    assert (col('duration_s') > 0).all()
    assert (col('retries') >= 0).all()
    result = dict(start=int(updates[0]), end=int(updates[-1]), updates=len(records),
                  samples=int(col('samples').sum()), min_worker_samples=int(col('min_samples').min()),
                  trainer_s=round(float(col('duration_s').sum()), 5),
                  max_retries=int(col('retries').max()),
                  peak_reserved_mib=round(float(col('reserved_mib').max()), 2),
                  means={key: round(float(col(key).mean()), 7) for key in FIELDS})
    assert (col('allocated_mib') <= col('reserved_mib')).all()
    assert (col('max_slots') <= col('slot_capacity')).all()
    result.update(peak_allocated_mib=round(float(col('allocated_mib').max()), 2),
                  peak_capacity=int(col('slot_capacity').max()), peak_slots=int(col('max_slots').max()))
    if records[0]['tf32_workers'] != '':
        assert (col('tf32_workers') == 8).all() and (col('merged_workers') == 8).all()
        assert (col('seat_misses') == 0).all()
        assert (col('trim_workers') == (8 if records[0]['model'] == 'lemma' else 0)).all()
        result.update(tf32_and_merged_worker_updates=len(records)*8, seat_misses=0,
                      cache_trim=bool(col('trim_workers')[0]))
    if joint:
        counts = np.array([col(k) for k in COLUMNS])
        increments = np.diff(counts, axis=1)
        assert counts[:, 0].min() >= 1 and increments.min() >= 0
        result.update(
            no_write_per_worker=(increments == 0).sum(axis=1).tolist(),
            no_write_total=int((increments == 0).sum()),
            transitions=8 * (len(records) - 1),
            updates_with_any_stall=int((increments == 0).any(axis=0).sum()),
            initial_writes=counts[:, 0].astype(int).tolist(),
            final_writes=counts[:, -1].astype(int).tolist())
    return result


def diagnostic_change(before, after):
    """Within-window variation, drawing blocks separately for each branch."""
    assert len(before) == len(after)
    n = len(before)
    rng = np.random.default_rng(12122026)
    result = {}
    block = 31
    for k in ('kl', 'clip'):
        means = []
        for a in (before, after):
            vals = np.array([float(v[k]) for v in a])
            bounds = np.r_[0., np.cumsum(np.r_[vals, vals[:block]])]
            starts = rng.integers(n, size=(10000, (n+block-1)//block))
            width = np.full(starts.shape[1], block)
            width[-1] = n-block*(len(width)-1)
            means.append(np.r_[vals.mean(), (bounds[starts+width]-bounds[starts]).sum(axis=1)/n])
        delta = means[1]-means[0]
        result[k] = [round(float(x), 7) for x in (delta[0], *np.percentile(delta[1:], [2.5, 97.5]))]
    return result


def compare_clock(valid, h, original, repaired, last_read):
    # Stop the clock at observation, not the last recorded trainer step.
    pre = h['measurement']['matched']['before']
    old_rate = pre['total']['decisions'] / pre['wall_s']
    wall = int(last_read) - int(original) + 1
    assert int(original) < int(repaired) < int(last_read)
    assert int(last_read) - int(repaired) + 1 == h['identity']['handoff']['elapsed_ceiling_s']
    assert h['identity']['handoff']['last_visible'] == valid['end']
    work = valid['updates'] * 65536
    rate = work / wall
    assert wall >= valid['trainer_s']
    return dict(valid_decisions=work, elapsed_ceiling_s=wall,
                pre_repair_seconds=int(repaired)-int(original),
                measured_decisions_per_second_floor=round(rate, 3),
                modeled_gain_pct=round(100*(rate/old_rate-1), 4),
                modeled_time_saved_s=round(work/old_rate-wall, 2),
                modeled_extra_decisions=round(work-wall*old_rate),
                overhead_and_visibility_s=round(wall-valid['trainer_s'], 2))


def follow_up(before, later, clock):
    """Hold the observed work and elapsed clock fixed when varying the old rate."""
    from windows import block_totals, interval

    rng = np.random.default_rng(12122026)

    def rates(items):
        n = len(items)
        assert n >= 124
        values = np.array([[float(v['duration_s']), int(v['samples'])] for v in items])
        starts = rng.integers(n, size=(10000, (n+30)//31))
        t = block_totals(values, starts, 31)
        return np.array([65536*n/t[:, 0], t[:, 1]/t[:, 0]])

    old = rates(before)
    saved = clock['valid_decisions']/old[0]-clock['elapsed_ceiling_s']
    assert abs(saved[0]-clock['modeled_time_saved_s']) < .01
    result = dict(modeled_time_saved_hours=interval(saved/3600))
    if len(later) >= 124:
        diff = 100*(rates(later)/old-1)
        result['later_gain_pct'] = dict(decisions=interval(diff[0]), samples=interval(diff[1]))
    return result


def calculate():
    by_source = {}
    for r in rows('recovery.csv'):
        by_source.setdefault((r['model'], r['part']), []).append(r)
    clocks = {v['model']: v for v in rows('recovery-clocks.csv')}
    assert len(clocks) == 2 and len(by_source) == 6
    verified = {}
    for m, (cut, last) in CUTS.items():
        a, bad, b = [by_source[m, part] for part in ('before', 'withdrawn', 'restored')]
        size = last-cut
        h = read('window-'+m+'.json')
        now = h['identity']['after']
        assert now['source'].startswith('3b83aea95caf') and now['engine'].startswith('83392eeff526')
        assert all(now['config'][k] for k in ('rollout_joint_learner', 'fused_adam', 'balance_candidates'))
        assert now['changes'] == [cut]
        assert len(bad) == size <= len(a) <= len(b)-16 and int(bad[0]['update']) == cut+1
        assert int(a[-1]['update']) == cut and int(b[0]['update']) == cut+1
        assert len(a) == h['measurement']['matched']['before']['n']
        # Shared counters and time deltas agree with the production benchmark.
        matched = list(rows('window-'+m+'.csv'))
        assert len(matched) == 2*len(a)
        for short, long in zip(matched, a + b[16:16+len(a)], strict=True):
            assert int(short['samples']) == int(long['samples'])
            assert int(short['update']) == int(long['update'])
            assert float(short['seconds']) == float(long['duration_s'])
            assert float(short['reserved']) == float(long['reserved_mib'])
            assert int(short['retries']) == int(long['retries'])
        valid = summary(b, True)
        failed = summary(bad, True)
        assert valid['no_write_total'] == valid['max_retries'] == 0
        assert valid['tf32_and_merged_worker_updates'] == len(b)*8
        assert min(failed['no_write_per_worker']) > 0
        t = clocks[m]
        clock = compare_clock(valid, h, t['first_request'], t['repair_request'], t['confirmed_read'])
        assert int(t['withdrawn_last_log']) > int(t['first_request'])
        # Summarize the two contaminated startup windows separately.
        context = int(t['withdrawn_last_log'])-int(t['first_request'])
        verified[m] = {
            'previous': summary(a[-size:], False), 'withdrawn': failed,
            'same_length_restored': summary(b[:size], True), 'all_restored': valid,
            'withdrawn_minus_previous': diagnostic_change(a[-size:], bad),
            'restored_minus_previous': diagnostic_change(a[-size:], b[:size]),
            'confirmed_before_rollback_s': context,
            'clock': clock,
            'follow_up': follow_up(a, b[16+len(a):], clock),
            'restored_after_warmup': summary(b[16:], True),
            'restored_after_main_window': summary(b[16+len(a):], True)
                if len(b) > len(a)+17 else None}
    return verified


def main():
    metrics = calculate()
    assert metrics == read('recovery.json')
    test = read('verification.json')['refreshed']
    assert test['joint_regression_before_cpu_failures'] == 2
    assert test['joint_and_resume_after_rtx']['passed'] == 11
    trials = read('refresh-controls.json')
    for name, trial in trials.items():
        assert trial['n'] > 1
        assert len(trial['no_write_per_worker']) == 8
        assert (sum(trial['no_write_per_worker']) > 0) == (name in {'ct10', 'ct11'})
        assert trial['withdrawn'] == (name in {'ct10', 'ct11'})
    for m, v in metrics.items():
        print(m, 'omitted', v['withdrawn']['updates'], 'restored', v['all_restored']['updates'],
              'zero missed counter increments, net seconds at old rate', v['clock']['modeled_time_saved_s'])


if __name__ == '__main__':
    main()
