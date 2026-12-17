"""Local Best Response against any policy of truco_con_envido, in Python.

The same algorithm as truco/evaluation/lbr.py (read its docstring), for policies that only exist
in Python, such as the heuristics of truco.agents.hand_rivales. It is thousands of times slower:
the policy is asked about every candidate hand of the opponent and at every step of every rollout.
So it is meant for a few thousand deals, enough when the policy is very exploitable.

Differences with lbr.py:
- States are OpenSpiel HandStates. A candidate is discarded when LBR's information state string
  differs from the real one (it holds the history and the declared tantos), or when the policy
  gives the opponent's action probability zero.
- Cards of the same level are evaluated separately: a policy may look at suits.
- The random numbers come from a numpy Generator seeded per deal.
"""

import numpy as np
import pyspiel

from truco.agents.policy import Policy
from truco.games.hand import HandState, hands

_HAND_INDEX = {hand: i for i, hand in enumerate(hands())}


def dealt_state(game: pyspiel.Game, mano: int, hand0, hand1) -> HandState:
    """State right after the deal (hands as sorted tuples of cards)."""
    state = game.new_initial_state()
    state.apply_action(mano)
    state.apply_action(_HAND_INDEX[tuple(hand0)])
    state.apply_action(_HAND_INDEX[tuple(hand1)])
    return state


class Belief:
    """LBR's belief over the opponent's hands, with one state per candidate."""

    def __init__(self, game: pyspiel.Game, mano: int, my_hand, lbr: int):
        self.lbr = lbr
        self.hands = [h for h in hands() if not set(h) & set(my_hand)]
        self.states = [
            dealt_state(game, mano, *((my_hand, h) if lbr == 0 else (h, my_hand)))
            for h in self.hands
        ]
        self.weights = np.full(len(self.hands), 1 / len(self.hands))

    def update(self, policy: Policy, action: int, player: int, real: HandState) -> None:
        """After `player` plays `action`; `real` is the real state after it."""
        alive = np.flatnonzero(self.weights)
        if player != self.lbr:
            probs = policy.action_probabilities([self.states[i] for i in alive])[:, action]
            self.weights[alive] *= probs
            alive = alive[probs > 0]
        target = real.information_state_string(self.lbr)
        for i in alive:
            state = self.states[i]
            state.apply_action(action)
            if state.information_state_string(self.lbr) != target:
                self.weights[i] = 0.0
        total = self.weights.sum()
        if total <= 0:
            raise ValueError("the belief lost every hand")
        self.weights /= total


def _sample(probs: np.ndarray, rng: np.random.Generator) -> int:
    return int(rng.choice(len(probs), p=probs / probs.sum()))


def _rollout(state: HandState, policy: Policy, lbr: int, rng: np.random.Generator) -> float:
    while not state.is_terminal():
        state.apply_action(_sample(policy.action_probabilities([state])[0], rng))
    return state.returns()[lbr]


def best_action(
    real: HandState,
    belief: Belief,
    policy: Policy,
    rollouts: int,
    rng: np.random.Generator,
) -> int:
    legal = real.legal_actions()
    if len(legal) == 1:
        return legal[0]
    picks = rng.choice(len(belief.weights), size=rollouts, p=belief.weights)
    seeds = rng.integers(0, 2**62, size=rollouts)  # the same random numbers for every action
    values = []
    for action in legal:
        total = 0.0
        for pick, seed in zip(picks, seeds, strict=True):
            child = belief.states[pick].clone()
            child.apply_action(action)
            total += _rollout(child, policy, belief.lbr, np.random.default_rng(seed))
        values.append(total / rollouts)
    return legal[int(np.argmax(values))]


def play_game(
    game: pyspiel.Game,
    policy: Policy,
    mano: int,
    dealt: tuple,
    lbr: int,
    rollouts: int,
    rng: np.random.Generator,
) -> float:
    """LBR's points in one game in seat `lbr` against `policy`; `dealt` = (hand0, hand1)."""
    real = dealt_state(game, mano, *dealt)
    belief = Belief(game, mano, dealt[lbr], lbr)
    while not real.is_terminal():
        player = real.current_player()
        if player == lbr:
            action = best_action(real, belief, policy, rollouts, rng)
        else:
            action = _sample(policy.action_probabilities([real])[0], rng)
        real.apply_action(action)
        belief.update(policy, action, player, real)
    return real.returns()[lbr]


def play_deal(game: pyspiel.Game, policy: Policy, seed: int, rollouts: int) -> np.ndarray:
    """A random deal (from `seed`) played with LBR in each seat: LBR's points in both."""
    rng = np.random.default_rng(seed)
    state = game.new_initial_state()
    while state.is_chance_node():
        outcomes, probs = zip(*state.chance_outcomes(), strict=True)
        state.apply_action(int(rng.choice(outcomes, p=probs)))
    dealt = (state.cards[0], state.cards[1])
    return np.array(
        [play_game(game, policy, state.mano, dealt, lbr, rollouts, rng) for lbr in range(2)]
    )
