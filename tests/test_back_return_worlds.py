"""Public-only exchange sampling and natural-straight classification."""
from collections import Counter
from dataclasses import replace

import gd
import numpy as np

from eval.back_return_worlds import hand_kind, hidden_worlds, make_deal, roots, verify_prefix
from eval.back_return_trial import sampled_rows
from eval.back_return_summary import saved_windows


def test_worlds_replay_both_tribute_steps_and_do_not_depend_on_hidden_source_cards():
    engine = gd.Engine()
    cases = roots(12, 20261129091)
    kinds = set()
    for _, _, info, real in cases:
        n_pay = sum(p == int(gd.Phase.Tribute) for p, _, _ in info.prefix)
        where = (n_pay, len(info.prefix) - n_pay)
        if where in kinds:
            continue
        kinds.add(where)
        assert verify_prefix(engine, info, real)
        sample, _ = hidden_worlds(info, 5, 812)
        for deal in sample:
            assert Counter(c for h in deal.hands for c in h) == Counter({i: 2 for i in range(54)})
            assert deal.hands[info.seat] == list(info.original_hand)
            assert verify_prefix(engine, info, deal)
        assert len({tuple(tuple(h) for h in d.hands) for d in sample}) == len(sample)
    assert kinds == {(1, 0), (2, 0), (2, 1)}


def test_unique_connection_can_be_saved_or_lost_by_a_different_return():
    info = roots(1, 20261129091)[0][2]
    ranks = [3, 4, 5, 6, 7]  # face 5 through 9
    hand = tuple(4*r + i%4 for i, r in enumerate(ranks)) + (0,)
    info = replace(info, level=12, greedy=hand[2], hand=hand)
    assert hand_kind(info) == {'kind': 'straight_middle', 'wild_can_replace': False}
    public = {'hand': info.hand, 'level': info.level, 'greedy': info.greedy}
    assert saved_windows(public, 0) == [tuple(ranks)]
    assert not saved_windows(public, hand[1])
    assert hand_kind(replace(info, hand=(*hand, hand[2])))['kind'] == 'pair'
    assert hand_kind(replace(info, hand=(*hand, 4*12+1)))['wild_can_replace']


def test_paired_uniform_samples_the_model_probabilities():
    logits = np.log([.1, .2, .7, .8, .2])
    off = np.array([0, 3, 5])
    result = [sampled_rows(logits, off, np.array([u, u])) for u in (np.arange(100)+.5)/100]
    first, second = np.array(result).T
    assert np.bincount(first).tolist() == [10, 20, 70]
    assert np.bincount(second).tolist() == [80, 20]


def test_engine_rejects_anti_tribute_and_a_card_above_the_declared_payment():
    engine = gd.Engine()
    examples = roots(12, 20261129091)

    def add_red_from_nonpayer(hands, payers, target):
        source = next(s for s, hand in enumerate(hands) if s not in payers and 53 in hand)
        donor_index = hands[source].index(53)
        receiver_index = next(i for i, card in enumerate(hands[target]) if card != 53)
        hands[source][donor_index], hands[target][receiver_index] = hands[target][receiver_index], 53

    for double in (False, True):
        info, deal = next((i, d) for _, _, i, d in examples
                          if (len([p for p in i.prefix if p[0] == int(gd.Phase.Tribute)]) == 2) == double
                          and all(c != 53 for phase, _, c in i.prefix if phase == int(gd.Phase.Tribute)))
        payers = [s for phase, s, _ in info.prefix if phase == int(gd.Phase.Tribute)]
        hands = deal.hands
        add_red_from_nonpayer(hands, payers, payers[0])
        changed = make_deal(info.level, info.order, hands)
        state = gd.MatchState()
        engine.set_deal(state, changed)
        assert state.phase == gd.Phase.Tribute
        assert not verify_prefix(engine, info, changed)
        add_red_from_nonpayer(hands, payers, payers[-1])
        anti = make_deal(info.level, info.order, hands)
        engine.set_deal(state, anti)
        assert state.phase == gd.Phase.Play
        assert not verify_prefix(engine, info, anti)


def test_payer_can_keep_red_level_wild_above_a_natural_ace_payment():
    _, _, info, _ = next(root for root in roots(1, 20261129092) if root[0] == 'partner-000')
    ((phase, payer, card),) = info.prefix
    assert phase == int(gd.Phase.Tribute) and info.level == 2 and card == 48
    deals, _ = hidden_worlds(info, 20, 123456)
    wild = 4 * info.level + 1
    assert any(wild in d.hands[payer] for d in deals)
    assert all(all(c < 52 and (c // 4 != info.level or c == wild)
                   for c in d.hands[payer]) for d in deals)


def test_tied_finalists_use_engine_order_after_screen_ranks_them_in_reverse(tmp_path, monkeypatch):
    from argparse import Namespace
    import json
    from eval import back_return_trial as trial

    name, index, info, deal = roots(1, 20261129091)[0]
    first, second, rule = info.cards[:3]
    info = replace(info, cards=(first, second, rule), greedy=rule)

    def scores(directory, stage, policy, info, deals, cards, seed, batch, threads):
        by_card = {first: 1, second: 2 if stage == 'screen' else 1, rule: 0}
        return np.tile([by_card[c] for c in cards], (len(deals), 1))

    monkeypatch.setattr(trial, 'hidden_worlds', lambda info, n, seed: ([deal] * n, n))
    monkeypatch.setattr(trial, 'evaluate', scores)
    args = Namespace(output=tmp_path, split='pilot', batch=1, engine_threads=1)
    trial.experiment(args, None, (name, index, info, deal))
    chosen = json.loads((tmp_path / 'pilot' / name / 'selection.json').read_text())
    assert chosen['finalists']['large'] == [second, first, rule]
    assert chosen['picked'] == {'small': first, 'large': first}
