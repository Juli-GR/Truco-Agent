"""Local Best Response (LBR; Lisý and Bowling, 2017) against an MCCFR policy.

LBR is a lower bound on the exploitability of a fixed policy: it plays one hand against the policy
and, at each of its decisions, picks the action that looks best right now, without solving the
rest of the game. Since it is a real strategy, its expected gain against the policy can never be
higher than the best response's (the exploitability), however noisy its choices are.

Here LBR knows the policy (the MCCFR tables) and its own cards, never the opponent's:

- Belief: a weight on every hand the opponent may hold (every 3 cards of the deck that are not
  LBR's: 7,770 on the full deck). It starts uniform. Each candidate keeps its own simulator state:
  the real one with the opponent's cards replaced. When the opponent acts, the weight of each
  candidate is multiplied by the probability the policy gives that action at the candidate's key
  (zero if the candidate cannot play it: a card it does not hold, or, in the hand with envido, a
  card that is not the one the policy plays for its level, `hand_numba.card_of_level`). After any
  action, candidates whose public results differ from the real ones (the tantos declared in an
  accepted envido) get weight zero.
- Values: at each LBR decision, `rollouts` hands are sampled from the belief, and for every legal
  action (real cards, not levels) the rest of the hand is simulated from each sampled hand with the
  policy playing both seats. All actions use the same sampled hands and random numbers, so their
  values differ only by the action. Two cards of the same level get the same value: neither the
  keys nor the returns depend on suits after the deal (the tantos come from the dealt cards).
- LBR plays the action of highest value.

Each deal is played twice, with LBR in each seat and the same cards, as the duplicate deals of
truco/evaluation/arena.py; the value of a deal is the mean of LBR's points in both games.

Two games: HAND, the hand with envido (truco/games/hand_numba.py, tables of mccfr_hand, keys of
hand_abstraction), and TRUCO, the truco without envido on a reduced deck (truco_numba.py, tables of
mccfr), to compare with OpenSpiel's exact exploitability (experiments/lbr_validate.py).
"""

import numba
import numpy as np
from numba import njit, prange

from truco.algorithms import mccfr
from truco.games import hand_numba as hn
from truco.games import truco_numba as tn
from truco.games.cards import HAND_SIZE, NUM_CARDS, NUM_TRUCO_LEVELS

TRUCO, HAND = 0, 1
GAMES = {"truco": TRUCO, "hand": HAND}
MAX_ACTIONS = max(hn.MAX_ACTIONS, tn.MAX_ACTIONS)
TERMINAL = tn.TERMINAL
assert hn.TERMINAL == tn.TERMINAL


def deck(game: int, niveles: int = NUM_TRUCO_LEVELS) -> np.ndarray:
    """The deck as the simulator sees it: card ids (HAND) or one level per card (TRUCO)."""
    if game == HAND:
        return np.arange(NUM_CARDS, dtype=np.int64)
    return tn.make_deck(niveles)


# --- The two games behind one interface (`game` picks the simulator) ---


@njit(cache=True)
def _new_state(game, mano, cards0, cards1):
    if game == HAND:
        return hn.new_state(mano, cards0, cards1)
    return tn.new_state(mano, cards0, cards1)


@njit(cache=True)
def _current_player(game, s):
    if game == HAND:
        return hn.current_player(s)
    return tn.current_player(s)


@njit(cache=True)
def _legal_actions(game, s, out):
    """Real legal actions: cards (not levels) in HAND."""
    if game == HAND:
        return hn.legal_actions(s, out)
    return tn.legal_actions(s, out)


@njit(cache=True)
def _apply(game, s, action):
    if game == HAND:
        hn.apply_action(s, action)
    else:
        tn.apply_action(s, action)


@njit(cache=True)
def _returns(game, s, player):
    if game == HAND:
        return hn.returns(s, player)
    return tn.returns(s, player)


@njit(cache=True)
def _value_class(game, action):
    """Actions with the same class have the same value: in HAND, the cards of a level."""
    if game == HAND and action < NUM_CARDS:
        return -1 - hn.CARD_LEVEL[action]
    return action


@njit(cache=True)
def _consistent(game, candidate, s):
    """Whether a candidate state shows the same public results as the real one."""
    if game == HAND:
        return (
            candidate[hn.DECLARED] == s[hn.DECLARED]
            and candidate[hn.DECLARED + 1] == s[hn.DECLARED + 1]
            and candidate[hn.ENVIDO_WINNER] == s[hn.ENVIDO_WINNER]
        )
    return True


@njit(cache=True)
def _policy(game, s, player, keys, strategy_sum, key_mode, actions, probs):
    """Average strategy of the tables at `player`'s key, on real actions (HAND: each level goes to
    the card the policy plays for it, as HandMCCFRPolicy). Returns how many actions."""
    if game == HAND:
        n = hn.abstract_legal_actions(s, actions)
        key = hn.info_key(s, player, key_mode)
        mccfr.average_strategy(keys, strategy_sum, key, n, probs)
        if actions[0] < NUM_TRUCO_LEVELS:
            for a in range(n):
                actions[a] = hn.card_of_level(s, player, actions[a])
        return n
    n = tn.legal_actions(s, actions)
    mccfr.average_strategy(keys, strategy_sum, mccfr.key_of(s, player, key_mode), n, probs)
    return n


# --- Random numbers for the rollouts ---


@njit(cache=True)
def _uniform(rng):
    """Uniform in [0, 1) from a splitmix64 counter (rng: uint64 array of 1). Seeding numba's
    generator for every rollout would cost more than the rollout."""
    rng[0] += np.uint64(0x9E3779B97F4A7C15)
    z = rng[0]
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return float(z >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit(cache=True)
def _sample(probs, n, u):
    cumulative = 0.0
    for a in range(n - 1):
        cumulative += probs[a]
        if u < cumulative:
            return a
    return n - 1


@njit(cache=True)
def _sample_weighted(cumulative, u):
    """First index whose cumulative weight is above u * total (never one with weight zero)."""
    x = u * cumulative[-1]
    lo, hi = 0, len(cumulative) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if cumulative[mid] > x:
            hi = mid
        else:
            lo = mid + 1
    return lo


# --- Belief ---


@njit(cache=True)
def candidate_hands(deck_size, mine):
    """Every 3 deck positions not in `mine` (LBR's positions), sorted: the opponent's hands."""
    free = np.empty(deck_size - HAND_SIZE, dtype=np.int64)
    m = 0
    for i in range(deck_size):
        if i != mine[0] and i != mine[1] and i != mine[2]:
            free[m] = i
            m += 1
    count = m * (m - 1) * (m - 2) // 6
    out = np.empty((count, HAND_SIZE), dtype=np.int64)
    c = 0
    for i in range(m):
        for j in range(i + 1, m):
            for k in range(j + 1, m):
                out[c, 0] = free[i]
                out[c, 1] = free[j]
                out[c, 2] = free[k]
                c += 1
    return out


@njit(cache=True)
def _init_candidates(game, deck, mano, lbr, my_cards, hands):
    """Simulator state of each candidate hand of the opponent, with LBR's real cards."""
    first = _new_state(game, mano, my_cards, my_cards)
    states = np.empty((len(hands), len(first)), dtype=np.int64)
    for c in range(len(hands)):
        opp = deck[hands[c]]
        if lbr == 0:
            states[c] = _new_state(game, mano, my_cards, opp)
        else:
            states[c] = _new_state(game, mano, opp, my_cards)
    return states


@njit(cache=True)
def _update_belief(game, s, action, player, lbr, states, weights, keys, strategy_sum, key_mode):
    """Updates the belief for `action` of `player`; `s` is the real state after the action."""
    actions = np.empty(MAX_ACTIONS, dtype=np.int64)
    probs = np.empty(MAX_ACTIONS, dtype=np.float64)
    total = 0.0
    for c in range(len(states)):
        if weights[c] == 0.0:
            continue
        if player != lbr:
            n = _policy(game, states[c], player, keys, strategy_sum, key_mode, actions, probs)
            likelihood = 0.0
            for a in range(n):
                if actions[a] == action:
                    likelihood = probs[a]
            weights[c] *= likelihood
            if weights[c] == 0.0:
                continue
        _apply(game, states[c], action)
        if not _consistent(game, states[c], s):
            weights[c] = 0.0
        total += weights[c]
    if total <= 0.0:
        raise ValueError("the belief lost every hand (the opponent played as the tables never do)")
    for c in range(len(states)):
        weights[c] /= total


@njit(cache=True)
def belief(game, deck, deal, mano, lbr, history, keys, strategy_sum, key_mode):
    """Belief of LBR in seat `lbr` after `history` (actions from the deal on). `deal` holds the
    deck positions of both hands (player 0's, then player 1's). Returns the candidate hands (deck
    positions) and their weights. For tests: play_deal updates the belief as it goes."""
    hand0 = deck[deal[:HAND_SIZE]]
    hand1 = deck[deal[HAND_SIZE:]]
    mine = deal[HAND_SIZE * lbr : HAND_SIZE * (lbr + 1)]
    hands = candidate_hands(len(deck), mine)
    states = _init_candidates(game, deck, mano, lbr, deck[mine], hands)
    weights = np.full(len(hands), 1.0 / len(hands))
    s = _new_state(game, mano, hand0, hand1)
    for action in history:
        player = _current_player(game, s)
        _apply(game, s, action)
        _update_belief(game, s, action, player, lbr, states, weights, keys, strategy_sum, key_mode)
    return hands, weights


# --- Playing ---


@njit(cache=True)
def _rollout(game, s, lbr, keys, strategy_sum, key_mode, rng):
    """LBR's points when the policy plays both seats from `s` to the end (modifies `s`)."""
    actions = np.empty(MAX_ACTIONS, dtype=np.int64)
    probs = np.empty(MAX_ACTIONS, dtype=np.float64)
    while True:
        player = _current_player(game, s)
        if player == TERMINAL:
            return float(_returns(game, s, lbr))
        n = _policy(game, s, player, keys, strategy_sum, key_mode, actions, probs)
        _apply(game, s, actions[_sample(probs, n, _uniform(rng))])


@njit(cache=True)
def _best_action(game, s, lbr, states, weights, keys, strategy_sum, key_mode, rollouts):
    actions = np.empty(MAX_ACTIONS, dtype=np.int64)
    n = _legal_actions(game, s, actions)
    if n == 1:
        return actions[0]
    cumulative = np.cumsum(weights)
    picks = np.empty(rollouts, dtype=np.int64)
    for k in range(rollouts):
        picks[k] = _sample_weighted(cumulative, np.random.random())
    base = np.random.randint(0, 1 << 62)
    rng = np.empty(1, dtype=np.uint64)
    values = np.empty(n, dtype=np.float64)
    for a in range(n):
        same = -1
        for b in range(a):
            if _value_class(game, actions[b]) == _value_class(game, actions[a]):
                same = b
                break
        if same >= 0:
            values[a] = values[same]
            continue
        total = 0.0
        for k in range(rollouts):
            rng[0] = np.uint64(base + k)  # the same random numbers for every action
            child = states[picks[k]].copy()
            _apply(game, child, actions[a])
            total += _rollout(game, child, lbr, keys, strategy_sum, key_mode, rng)
        values[a] = total / rollouts
    return actions[np.argmax(values)]


@njit(cache=True)
def _play_game(game, deck, deal, mano, lbr, keys, strategy_sum, key_mode, rollouts):
    """LBR's points in one game, in seat `lbr`, against the policy (sampled with np.random)."""
    mine = deal[HAND_SIZE * lbr : HAND_SIZE * (lbr + 1)]
    hands = candidate_hands(len(deck), mine)
    states = _init_candidates(game, deck, mano, lbr, deck[mine], hands)
    weights = np.full(len(hands), 1.0 / len(hands))
    s = _new_state(game, mano, deck[deal[:HAND_SIZE]], deck[deal[HAND_SIZE:]])
    actions = np.empty(MAX_ACTIONS, dtype=np.int64)
    probs = np.empty(MAX_ACTIONS, dtype=np.float64)
    while True:
        player = _current_player(game, s)
        if player == TERMINAL:
            return float(_returns(game, s, lbr))
        if player == lbr:
            action = _best_action(
                game, s, lbr, states, weights, keys, strategy_sum, key_mode, rollouts
            )
        else:
            n = _policy(game, s, player, keys, strategy_sum, key_mode, actions, probs)
            action = actions[_sample(probs, n, np.random.random())]
        _apply(game, s, action)
        _update_belief(game, s, action, player, lbr, states, weights, keys, strategy_sum, key_mode)


@njit(cache=True)
def _play_deal(game, deck, keys, strategy_sum, key_mode, rollouts):
    """Random deal (np.random), played with LBR in each seat; returns LBR's points in both."""
    positions = np.arange(len(deck))
    for i in range(2 * HAND_SIZE):  # partial Fisher-Yates shuffle
        j = np.random.randint(i, len(deck))
        positions[i], positions[j] = positions[j], positions[i]
    deal = positions[: 2 * HAND_SIZE].copy()
    mano = np.random.randint(0, 2)
    out = np.empty(2, dtype=np.float64)
    for lbr in range(2):
        out[lbr] = _play_game(game, deck, deal, mano, lbr, keys, strategy_sum, key_mode, rollouts)
    return out


@njit(cache=True, parallel=True)
def _play_deals(game, deck, seeds, keys, strategy_sum, key_mode, rollouts):
    out = np.empty((len(seeds), 2), dtype=np.float64)
    for i in prange(len(seeds)):
        np.random.seed(seeds[i])  # one seed per deal: the result does not depend on the threads
        out[i] = _play_deal(game, deck, keys, strategy_sum, key_mode, rollouts)
    return out


def deal_seeds(seed: int, num_deals: int) -> np.ndarray:
    """Seed of each deal; a run cut into blocks takes consecutive slices."""
    return np.random.SeedSequence(seed).generate_state(num_deals).astype(np.int64)


def play_deals(
    game: int,
    tables: mccfr.Tables,
    key_mode: int,
    deck: np.ndarray,
    seeds: np.ndarray,
    rollouts: int,
    threads: int = 1,
) -> np.ndarray:
    """LBR's points against the tables' policy, one row per seed (deal), one column per seat.

    The value of each deal (the duplicate result) is the mean of its row; the mean of all of them
    is the lower bound on the exploitability, comparable to OpenSpiel's (the mean over seats of
    the best response's gain)."""
    numba.set_num_threads(threads)
    return _play_deals(game, deck, seeds, tables.keys, tables.strategy_sum, key_mode, rollouts)
