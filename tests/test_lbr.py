import sys

import numpy as np
import pyspiel
import pytest

import truco.games.hand  # noqa: F401  (registers the game)
import truco.games.truco  # noqa: F401  (registers the game)
from truco.agents.hand_rivales import HAND_RIVALES
from truco.algorithms import mccfr, mccfr_hand
from truco.algorithms.hand_abstraction import CLOSED_MATAS
from truco.evaluation import lbr, policy_lbr
from truco.games.hand import hands
from truco.games.truco import sample_deal
from truco.tracking import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "experiments"))
from lbr_validate import EFGPolicyBuilder  # noqa: E402
from truco_cfr import rules_hash  # noqa: E402

from truco.games.efg import EFGMapping, load_efg  # noqa: E402


def test_candidate_hands_are_every_hand_without_mine():
    mine = np.array([3, 17, 29])
    candidates = lbr.candidate_hands(40, mine)
    assert len(candidates) == 7770
    assert len({tuple(h) for h in candidates}) == 7770
    assert not np.isin(candidates, mine).any()


@pytest.fixture(scope="module")
def hand_tables():
    tables = mccfr_hand.create_tables(22)
    mccfr_hand.train(tables, 0, 30_000, 0, threads=4, key_mode=CLOSED_MATAS)
    return tables


def play_with_policy(game, policy, seed):
    """A hand of truco_con_envido with `policy` in both seats: the state after the deal and the
    actions played."""
    rng = np.random.default_rng(seed)
    state = game.new_initial_state()
    for action in sample_deal(game, rng):
        state.apply_action(action)
    start = state.clone()
    history = []
    while not state.is_terminal():
        probs = policy.action_probabilities([state])[0]
        action = int(rng.choice(len(probs), p=probs / probs.sum()))
        history.append(action)
        state.apply_action(action)
    return start, history, state


def reference_belief(game, policy, start, history, lbr_seat):
    """Posterior over the opponent's hands by brute force on the OpenSpiel game: the probability
    the policy gives to every action of the opponent, and zero if the information state of LBR at
    the end (with the tantos declared) is not the real one."""
    index = {h: i for i, h in enumerate(hands())}
    real = start.clone()
    for action in history:
        real.apply_action(action)
    target = real.information_state_string(lbr_seat)
    mine = start.cards[lbr_seat]
    weights = {}
    for hand in hands():
        if set(hand) & set(mine):
            continue
        state = game.new_initial_state()
        state.apply_action(start.mano)
        for h in (mine, hand) if lbr_seat == 0 else (hand, mine):
            state.apply_action(index[h])
        weight = 1.0
        for action in history:
            if state.current_player() != lbr_seat:
                weight *= policy.action_probabilities([state])[0][action]
                if weight == 0:
                    break
            state.apply_action(action)
        if weight > 0 and state.information_state_string(lbr_seat) == target:
            weights[hand] = weight
    total = sum(weights.values())
    return {h: w / total for h, w in weights.items()}


def test_belief_matches_brute_force_posterior(hand_tables):
    game = pyspiel.load_game("truco_con_envido")
    policy = mccfr_hand.HandMCCFRPolicy(hand_tables, CLOSED_MATAS)
    deck = lbr.deck(lbr.HAND)
    # Hands with an accepted envido (the declared tantos tell about the hand) and one without.
    games, with_envido, seed = [], 0, 0
    while with_envido < 2 or len(games) < 3:
        start, history, end = play_with_policy(game, policy, seed)
        seed += 1
        accepted = end.declared[start.mano] is not None
        if (accepted and with_envido < 2) or (not accepted and len(games) - with_envido < 1):
            games.append((start, history))
            with_envido += accepted

    for start, history in games:
        deal = np.array([*start.cards[0], *start.cards[1]])
        for seat in range(2):
            candidates, weights = lbr.belief(
                lbr.HAND,
                deck,
                deal,
                start.mano,
                seat,
                np.array(history),
                hand_tables.keys,
                hand_tables.strategy_sum,
                CLOSED_MATAS,
            )
            got = {tuple(h): w for h, w in zip(candidates, weights, strict=True) if w > 0}
            expected = reference_belief(game, policy, start, history, seat)
            assert got.keys() == expected.keys()
            for hand, w in expected.items():
                assert got[hand] == pytest.approx(w, rel=1e-6)
            assert tuple(start.cards[1 - seat]) in got  # the real hand is never discarded


def test_python_belief_matches_numba_belief(hand_tables):
    game = pyspiel.load_game("truco_con_envido")
    policy = mccfr_hand.HandMCCFRPolicy(hand_tables, CLOSED_MATAS)
    for seed in range(2):
        start, history, _ = play_with_policy(game, policy, seed)
        deal = np.array([*start.cards[0], *start.cards[1]])
        for seat in range(2):
            belief = policy_lbr.Belief(game, start.mano, start.cards[seat], seat)
            real = start.clone()
            for action in history:
                player = real.current_player()
                real.apply_action(action)
                belief.update(policy, action, player, real)
            candidates, weights = lbr.belief(
                lbr.HAND,
                lbr.deck(lbr.HAND),
                deal,
                start.mano,
                seat,
                np.array(history),
                hand_tables.keys,
                hand_tables.strategy_sum,
                CLOSED_MATAS,
            )
            expected = {tuple(h): w for h, w in zip(candidates, weights, strict=True)}
            got = dict(zip(belief.hands, belief.weights, strict=True))
            assert got.keys() == expected.keys()
            for hand, w in expected.items():
                assert got[hand] == pytest.approx(w, rel=1e-6, abs=1e-12)


def test_python_lbr_exploits_the_random_opponent():
    game = pyspiel.load_game("truco_con_envido")
    values = np.array(
        [policy_lbr.play_deal(game, HAND_RIVALES["aleatorio"], s, 10).mean() for s in range(30)]
    )
    assert values.mean() > 3 * values.std(ddof=1) / np.sqrt(len(values))


def test_values_do_not_depend_on_threads():
    tables = mccfr.Tables.create(16)
    deck = lbr.deck(lbr.TRUCO, 5)
    seeds = lbr.deal_seeds(0, 40)
    one = lbr.play_deals(lbr.TRUCO, tables, mccfr.ABSTRACT, deck, seeds, 50, threads=1)
    four = lbr.play_deals(lbr.TRUCO, tables, mccfr.ABSTRACT, deck, seeds, 50, threads=4)
    np.testing.assert_array_equal(one, four)


def test_lbr_exploits_the_uniform_policy():
    tables = mccfr.Tables.create(16)  # empty: every information set plays uniformly
    values = lbr.play_deals(
        lbr.TRUCO, tables, mccfr.ABSTRACT, lbr.deck(lbr.TRUCO, 5), lbr.deal_seeds(0, 1000), 100
    ).mean(axis=1)
    assert values.mean() > 10 * values.std() / np.sqrt(len(values))


EFG_PATH = REPO_ROOT / "results" / "efg" / f"truco_niveles5_{rules_hash()}.efg"


@pytest.mark.skipif(
    not EFG_PATH.exists(),
    reason="needs the EFG of niveles 5: run experiments/lbr_validate.py once to export it",
)
def test_lbr_is_below_the_exact_exploitability():
    efg = load_efg(EFG_PATH)
    builder = EFGPolicyBuilder(EFGMapping.load(EFG_PATH.with_suffix(".json")))
    deck = lbr.deck(lbr.TRUCO, 5)
    tables = mccfr.Tables.create(21)
    mccfr.train(tables, deck, 0, 10_000, 0, mccfr.ABSTRACT)

    exploitability = pyspiel.exploitability(efg, builder.policy(tables, mccfr.ABSTRACT))
    values = lbr.play_deals(
        lbr.TRUCO, tables, mccfr.ABSTRACT, deck, lbr.deal_seeds(0, 5000), 200, threads=4
    ).mean(axis=1)
    stderr = values.std(ddof=1) / np.sqrt(len(values))
    assert values.mean() - 3 * stderr <= exploitability
    assert values.mean() > 10 * stderr  # a 10k-iteration policy is clearly exploitable
