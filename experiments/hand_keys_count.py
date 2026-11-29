"""Counts the distinct abstract keys of the hand with envido, for the current abstraction and for
two coarser variants, to size tabular MCCFR before training.

Keys counted (all from one player's point of view):
- current: truco.games.hand_numba.info_key (truco.algorithms.hand_abstraction).
- closed: as current, but each closed trick keeps only its result for the player (won, lost,
  parda) and the bucket of the opponent's card (CARD_BUCKET); the player's own card is dropped.
- closed+matas: as closed, but the 4 matas stay exact (MATAS_BUCKET); only the rest is bucketed.
- closed+respond: as closed, and when the opponent's card is alone on the table, its level is
  replaced by which results the player can still get (win, tie, lose). The player's card plays
  in that spot are restricted to the cheapest card for each result (the lowest card that wins,
  the tying card, the lowest card that loses), so fewer states are reached.

How it counts: for each mano and each hand of the player by levels, a numba walk visits every
history the player can tell apart. The opponent may play any level still possible given the
player's hand and the opponent's earlier cards (as experiments/truco_infosets.py). Nothing
depends on the player's index, only on who is mano, so player 0 is walked and the counts are
doubled. The player's tantos only enters the key while the envido is open: the walk is done once
per hand and, at those nodes, one key is emitted per tantos range the hand can have. An accepted
envido branches on what the key keeps of it (the opponent declared 30 or more, or not), and each
branch only allows the opponent cards of some hand consistent with it.

The current keys of different hands never collide (they hold the player's whole hand), so they
are counted per hand. The variants can merge hands, so their keys go to one global set.

Usage, from the repo root:
    python experiments/hand_keys_count.py --sample 20      # time a random sample of hands
    python experiments/hand_keys_count.py --check 200      # random games must hit counted keys
    python experiments/hand_keys_count.py                  # full count
"""

import argparse
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import mlflow
import numpy as np
from numba import njit

from truco.algorithms import hand_abstraction as ha
from truco.games import hand_numba as hn
from truco.games import truco_numba as tn
from truco.games.cards import HAND_SIZE, NUM_CARDS, NUM_TRUCO_LEVELS, TRUCO_LEVEL_CARDS
from truco.games.truco import hands as level_hands
from truco.tracking import setup_experiment

EMPTY = -1
# Opponent card buckets for closed tricks, by truco level (0 = ancho de espada):
# matas (1e, 1b, 7e, 7o), 3 and 2, 1f to 10, 7f to 4.
CARD_BUCKET = np.array([0, 0, 0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3], dtype=np.int64)
# The same with each mata exact: 1e, 1b, 7e, 7o, then the three buckets above.
MATAS_BUCKET = np.array([0, 1, 2, 3, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6], dtype=np.int64)
LEVEL_COPIES = np.array([len(cards) for cards in TRUCO_LEVEL_CARDS], dtype=np.int64)
CARD_LEVEL = hn.CARD_LEVEL
FIELD_SIZES = ha.FIELD_SIZES
FIELD_OFFSET = ha.FIELD_OFFSET
NUM_FIELDS = len(FIELD_SIZES)
REMAINING_FIELD = 2  # then 3 slots
TRICKS_FIELD = 5  # [trick][mine, opponent's]
NO_CARD = 14  # sub-multiset code for an empty slot
DECLARED_30 = 30
# Declared tantos stored for the "less than 30" branch. Not -1: when the opponent is mano that
# would erase the sign that the envido was accepted (_accepted_envido).
DECLARED_LOW = 0
MAX_STACK = 4096
WIN, LOSE, PARDA = 0, 1, 2


# --- hash set of non-negative int64 keys (open addressing, linear probing) ---


@njit(cache=True)
def _slot(key, mask):
    x = key
    x ^= x >> 31
    x *= -7046029254386353131
    x ^= x >> 29
    return x & mask


@njit(cache=True)
def set_add(table, count, key):
    """Adds `key`; returns the new count (count + 1 if it was new)."""
    mask = len(table) - 1
    slot = _slot(key, mask)
    while True:
        if table[slot] == key:
            return count
        if table[slot] == EMPTY:
            table[slot] = key
            return count + 1
        slot = (slot + 1) & mask


@njit(cache=True)
def set_contains(table, key):
    mask = len(table) - 1
    slot = _slot(key, mask)
    while True:
        if table[slot] == key:
            return True
        if table[slot] == EMPTY:
            return False
        slot = (slot + 1) & mask


@njit(cache=True)
def set_grow(table):
    """The same keys in a table twice as large."""
    bigger = np.full(2 * len(table), EMPTY, dtype=np.int64)
    for key in table:
        if key != EMPTY:
            set_add(bigger, 0, key)
    return bigger


@njit(cache=True)
def set_add_all(table, count, keys):
    """Adds `keys`, growing the table when it is half full; returns (table, count)."""
    for key in keys:
        if 2 * count >= len(table):
            table = set_grow(table)
        count = set_add(table, count, key)
    return table, count


# --- consistency of the opponent's cards with an accepted envido ---


@njit(cache=True)
def _sub_code(a, b, c):
    """Code of a sorted multiset of up to 3 levels, NO_CARD for the empty slots (at the end)."""
    return (a * 15 + b) * 15 + c


@njit(cache=True)
def _mark_subsets(table, levels):
    l0, l1, l2 = levels[0], levels[1], levels[2]  # sorted
    table[_sub_code(NO_CARD, NO_CARD, NO_CARD)] = True
    table[_sub_code(l0, NO_CARD, NO_CARD)] = True
    table[_sub_code(l1, NO_CARD, NO_CARD)] = True
    table[_sub_code(l2, NO_CARD, NO_CARD)] = True
    table[_sub_code(l0, l1, NO_CARD)] = True
    table[_sub_code(l0, l2, NO_CARD)] = True
    table[_sub_code(l1, l2, NO_CARD)] = True
    table[_sub_code(l0, l1, l2)] = True


@njit(cache=True)
def envido_feasibility(own_hands, opponent_is_mano):
    """Which multisets of opponent levels (played so far) fit some deal where the player holds one
    of `own_hands` (concrete cards) and an accepted envido ended with the opponent declaring 30 or
    more (`high`), or not (`low`)."""
    high = np.zeros(15**3, dtype=np.bool_)
    low = np.zeros(15**3, dtype=np.bool_)
    other = np.empty(HAND_SIZE, dtype=np.int64)
    levels = np.empty(HAND_SIZE, dtype=np.int64)
    for h in range(len(own_hands)):
        own = own_hands[h]
        own_tantos = hn.tantos(own)
        for i in range(NUM_CARDS):
            if i == own[0] or i == own[1] or i == own[2]:
                continue
            for j in range(i + 1, NUM_CARDS):
                if j == own[0] or j == own[1] or j == own[2]:
                    continue
                for k in range(j + 1, NUM_CARDS):
                    if k == own[0] or k == own[1] or k == own[2]:
                        continue
                    other[0], other[1], other[2] = i, j, k
                    t = hn.tantos(other)
                    declares = opponent_is_mano or t > own_tantos  # the pie declares if it wins
                    for m in range(HAND_SIZE):
                        levels[m] = CARD_LEVEL[other[m]]
                    levels.sort()
                    if declares and t >= DECLARED_30:
                        _mark_subsets(high, levels)
                    else:
                        _mark_subsets(low, levels)
    return high, low


# --- keys of the variants, from the fields of the current key ---


@njit(cache=True)
def _unpack(key, fields):
    for k in range(NUM_FIELDS - 1, -1, -1):
        size = FIELD_SIZES[k]
        fields[k] = key % size - FIELD_OFFSET[k]
        key //= size


@njit(cache=True)
def _pack(fields):
    key = 0
    for k in range(NUM_FIELDS):
        key = key * FIELD_SIZES[k] + fields[k] + FIELD_OFFSET[k]
    return key


@njit(cache=True)
def variant_key(current, respond, bucket, fields):
    """`closed` key (or `closed+respond` if `respond`) from the current key, with the opponent's
    closed-trick cards mapped by `bucket` (by truco level)."""
    _unpack(current, fields)
    for t in range(HAND_SIZE):
        mine = fields[TRICKS_FIELD + 2 * t]
        theirs = fields[TRICKS_FIELD + 2 * t + 1]
        if mine >= 0 and theirs >= 0:  # closed: result for me (lower level wins), their bucket
            if mine < theirs:
                fields[TRICKS_FIELD + 2 * t] = WIN
            elif mine > theirs:
                fields[TRICKS_FIELD + 2 * t] = LOSE
            else:
                fields[TRICKS_FIELD + 2 * t] = PARDA
            fields[TRICKS_FIELD + 2 * t + 1] = bucket[theirs]
        elif respond and mine < 0 and theirs >= 0:  # their card alone on the table
            options = 0
            for k in range(HAND_SIZE):
                level = fields[REMAINING_FIELD + k]
                if level < 0:
                    continue
                if level < theirs:
                    options |= 1
                elif level == theirs:
                    options |= 2
                else:
                    options |= 4
            fields[TRICKS_FIELD + 2 * t + 1] = options  # 1-7, fits the card field
    return _pack(fields)


# --- the walk ---


@njit(cache=True)
def _accepted_envido(s):
    """Whether the envido was accepted (the mano always declares then)."""
    return s[hn.ENVIDO_WINNER] >= 0 and s[hn.DECLARED + s[tn.MANO]] >= 0


@njit(cache=True)
def _opponent_code(s, opponent, extra):
    """Sub-multiset code of the opponent's played levels, plus `extra` if >= 0."""
    a = s[tn.TRICK_CARDS + opponent]
    b = s[tn.TRICK_CARDS + 2 + opponent]
    c = s[tn.TRICK_CARDS + 4 + opponent]
    if a < 0:
        a = NO_CARD
    if b < 0:
        b = NO_CARD
    if c < 0:
        c = NO_CARD
    if extra >= 0:  # at most 2 played before a new one: fill the first empty slot
        if a == NO_CARD:
            a = extra
        elif b == NO_CARD:
            b = extra
        else:
            c = extra
    if a > b:  # sort the three
        a, b = b, a
    if b > c:
        b, c = c, b
    if a > b:
        a, b = b, a
    return _sub_code(a, b, c)


@njit(cache=True)
def _envido_ok(s, opponent, extra, high, low):
    """Whether the opponent's cards (plus `extra`) fit what an accepted envido revealed."""
    if not _accepted_envido(s):
        return True
    table = high if s[hn.DECLARED + opponent] >= DECLARED_30 else low
    return table[_opponent_code(s, opponent, extra)]


@njit(cache=True)
def _state_hash(s, player):
    """64-bit hash of everything in the state that shapes its subtree: the history hashes and the
    player's tantos (set per range when emitting keys) are left out, so states reached by
    different orders of the same events count once."""
    h = tn._HASH_START
    for i in range(len(s)):
        if i == tn.HISTORY_HASH or i == hn.HAND_HASH or i == hn.TANTOS + player:
            continue
        h = tn._mix(h, s[i])
    return h & tn._KEY_MASK


@njit(cache=True)
def _push(stack, top, s):
    stack[top] = s
    return top + 1


@njit(cache=True)
def _keep_child(stack, top, opponent, high, low, was_pending):
    """Keeps the child written at stack[top]; returns the new top. If the child just accepted the
    envido (`was_pending` in its parent), it becomes one row per branch the key tells apart."""
    if not (was_pending and _accepted_envido(stack[top])):
        return top + 1
    stack[top + 1] = stack[top]
    n = top
    for declared in (DECLARED_LOW, DECLARED_30):
        stack[n] = stack[top + 1]
        stack[n, hn.DECLARED + opponent] = declared
        if _envido_ok(stack[n], opponent, -1, high, low):
            n += 1
    return n


@njit(cache=True)
def _respond_actions(s, player, out):
    """Restricted card plays when the opponent's card is alone on the table: the lowest card
    that wins, the tying card, the lowest card that loses (levels, lower level is stronger)."""
    theirs = s[tn.TABLE_LEVEL]
    win = tie = lose = -1
    for k in range(HAND_SIZE):
        level = s[tn.REMAINING + HAND_SIZE * player + k]
        if level < 0:
            continue
        if level < theirs:
            win = max(win, level)
        elif level == theirs:
            tie = level
        else:
            lose = max(lose, level)
    n = 0
    for level in (win, tie, lose):
        if level >= 0:
            out[n] = level
            n += 1
    return n


@njit(cache=True)
def walk(root, player, own_levels, range_tantos, restricted, high, low, cap_log2):
    """Visits every history of `root` that `player` tells apart. Returns (current keys table,
    count, variant keys table, count, closed+matas keys table, count, nodes visited): the variant
    is `closed+respond` if `restricted`, else `closed`. The current and closed+matas keys are only
    collected if not `restricted`."""
    opponent = 1 - player
    current = np.full(1 << cap_log2, EMPTY, dtype=np.int64)
    variant = np.full(1 << cap_log2, EMPTY, dtype=np.int64)
    matas = np.full(1 << cap_log2, EMPTY, dtype=np.int64)
    n_current = 0
    n_variant = 0
    n_matas = 0
    visited = np.full(1 << cap_log2, EMPTY, dtype=np.int64)
    nodes = 0
    fields = np.empty(NUM_FIELDS, dtype=np.int64)
    actions = np.empty(hn.MAX_ACTIONS, dtype=np.int64)
    stack = np.empty((MAX_STACK, len(root)), dtype=np.int64)
    top = _push(stack, 0, root)
    s = np.empty(len(root), dtype=np.int64)  # the node being expanded (children reuse its row)

    while top > 0:
        top -= 1
        s[:] = stack[top]
        if s[tn.GAME_OVER]:
            continue
        if 2 * nodes >= len(visited):
            visited = set_grow(visited)
        seen = nodes
        nodes = set_add(visited, nodes, _state_hash(s, player))
        if nodes == seen:  # same subtree already walked
            continue
        actor = hn.current_player(s)
        card_phase = (not hn.envido_pending(s)) and s[tn.PENDING] < 0 and s[tn.WINDOW_LEN] == 0

        if actor == opponent and card_phase:
            for level in range(NUM_TRUCO_LEVELS):
                used = 0
                for k in range(HAND_SIZE):
                    if own_levels[k] == level:
                        used += 1
                for t in range(HAND_SIZE):
                    if s[tn.TRICK_CARDS + 2 * t + opponent] == level:
                        used += 1
                if used >= LEVEL_COPIES[level] or not _envido_ok(s, opponent, level, high, low):
                    continue
                child = stack[top]
                child[:] = s
                base = hn.CARDS_LEFT + HAND_SIZE * opponent
                for k in range(HAND_SIZE - 1, -1, -1):  # one placeholder card fewer
                    if child[base + k] >= 0:
                        child[base + k] = -1
                        break
                tn.apply_action(child, level)
                top += 1
            continue

        pending = hn.envido_pending(s)
        if actor == opponent:
            n = hn.legal_actions(s, actions)
            for i in range(n):
                stack[top] = s
                hn.apply_action(stack[top], actions[i])
                top = _keep_child(stack, top, opponent, high, low, pending)
            continue

        # the player decides: emit its keys (one per tantos range while the envido is open)
        open_ = pending or hn.can_call_envido(s, player)
        n_ranges = len(range_tantos) if open_ else 1
        for r in range(n_ranges):
            s[hn.TANTOS + player] = range_tantos[r]
            key = hn.info_key(s, player)
            if not restricted:
                if 2 * n_current >= len(current):
                    current = set_grow(current)
                n_current = set_add(current, n_current, key)
                if 2 * n_matas >= len(matas):
                    matas = set_grow(matas)
                n_matas = set_add(matas, n_matas, variant_key(key, False, MATAS_BUCKET, fields))
            if 2 * n_variant >= len(variant):
                variant = set_grow(variant)
            n_variant = set_add(
                variant, n_variant, variant_key(key, restricted, CARD_BUCKET, fields)
            )

        responding = card_phase and s[tn.TABLE_LEN] == 1 and s[tn.TABLE_PLAYER] == opponent
        if restricted and responding:
            n = _respond_actions(s, player, actions)
        else:
            n = hn.abstract_legal_actions(s, actions)
        for i in range(n):
            stack[top] = s
            hn.apply_abstract_action(stack[top], actions[i])
            top = _keep_child(stack, top, opponent, high, low, pending)

    return current, n_current, variant, n_variant, matas, n_matas, nodes


# --- groups: (mano, the player's hand by levels) ---


def concrete_hands_by_levels() -> dict[tuple[int, ...], list[tuple[int, ...]]]:
    by_levels: dict[tuple[int, ...], list[tuple[int, ...]]] = {}
    for cards in combinations(range(NUM_CARDS), HAND_SIZE):
        levels = tuple(sorted(int(CARD_LEVEL[c]) for c in cards))
        by_levels.setdefault(levels, []).append(cards)
    return by_levels


def make_root(mano: int, player: int, own_cards) -> np.ndarray:
    """Root state with the player's cards and 3 placeholder cards for the opponent."""
    others = [c for c in range(NUM_CARDS) if c not in own_cards][:HAND_SIZE]
    hands = [None, None]
    hands[player] = np.array(own_cards, dtype=np.int64)
    hands[1 - player] = np.array(others, dtype=np.int64)
    return hn.new_state(mano, hands[0], hands[1])


def group_inputs(mano: int, player: int, levels, concrete):
    """Everything `walk` needs for one group."""
    ranges = sorted({int(ha.TANTOS_RANGES[hn.tantos(np.array(c))]) for c in concrete})
    first_tantos = {}
    for t in range(len(ha.TANTOS_RANGES)):
        first_tantos.setdefault(int(ha.TANTOS_RANGES[t]), t)
    range_tantos = np.array([first_tantos[r] for r in ranges], dtype=np.int64)
    own_hands = np.array(concrete, dtype=np.int64)
    high, low = envido_feasibility(own_hands, mano != player)
    root = make_root(mano, player, concrete[0])
    return root, np.array(levels, dtype=np.int64), range_tantos, high, low


def count_group(task):
    """Worker: counts of one group, and the distinct variant keys it produced."""
    mano, player, levels, concrete, cap_log2 = task
    root, own_levels, range_tantos, high, low = group_inputs(mano, player, levels, concrete)
    _, n_current, closed, _, matas, _, nodes = walk(
        root, player, own_levels, range_tantos, False, high, low, cap_log2
    )
    _, _, respond, _, _, _, nodes_respond = walk(
        root, player, own_levels, range_tantos, True, high, low, cap_log2
    )
    return {
        "current": n_current,
        "closed_keys": closed[closed != EMPTY],
        "matas_keys": matas[matas != EMPTY],
        "respond_keys": respond[respond != EMPTY],
        "nodes": nodes + nodes_respond,
    }


def check(num_games: int, seed: int) -> None:
    """Plays random games and checks that every key of player 0 is in its group's count."""
    by_levels = concrete_hands_by_levels()
    tn.seed(seed)
    rng = np.random.default_rng(seed)
    actions = np.empty(hn.MAX_ACTIONS, dtype=np.int64)
    pending: dict[tuple, set[int]] = {}
    for _ in range(num_games):
        s = hn.deal()
        levels = tuple(sorted(int(CARD_LEVEL[c]) for c in s[hn.CARDS : hn.CARDS + HAND_SIZE]))
        group = pending.setdefault((int(s[tn.MANO]), levels), set())
        while not s[tn.GAME_OVER]:
            if hn.current_player(s) == 0:
                group.add(int(hn.info_key(s, 0)))
            n = hn.legal_actions(s, actions)
            hn.apply_action(s, actions[rng.integers(n)])
    missing = 0
    for (mano, levels), keys in pending.items():
        root, own_levels, range_tantos, high, low = group_inputs(
            mano, 0, levels, by_levels[levels]
        )
        table, *_ = walk(root, 0, own_levels, range_tantos, False, high, low, 16)
        missing += sum(not set_contains(table, k) for k in keys)
    total = sum(len(keys) for keys in pending.values())
    print(f"check: {total:,} keys from {num_games} random games, {missing} not counted")
    if missing:
        raise SystemExit("the walk misses keys that the game reaches")


def check_symmetry(num_groups: int, seed: int) -> None:
    """The counts of player 1 must equal those of player 0 (who is mano matters, not the index)."""
    by_levels = concrete_hands_by_levels()
    rng = np.random.default_rng(seed)
    all_levels = level_hands(NUM_TRUCO_LEVELS)
    for idx in rng.choice(len(all_levels), num_groups, replace=False):
        levels = all_levels[idx]
        for is_mano in (0, 1):
            counts = []
            for player in (0, 1):
                mano = player if is_mano else 1 - player
                task = (mano, player, levels, by_levels[levels], 16)
                r = count_group(task)
                counts.append(
                    (
                        r["current"],
                        len(r["closed_keys"]),
                        len(r["matas_keys"]),
                        len(r["respond_keys"]),
                    )
                )
            if counts[0] != counts[1]:
                raise SystemExit(f"asymmetric counts for {levels}, mano={is_mano}: {counts}")
    print(f"symmetry: ok on {num_groups} hands")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sample", type=int, default=0, help="only this many random groups")
    parser.add_argument("--check", type=int, default=0, help="random games to validate with")
    parser.add_argument("--symmetry", type=int, default=0, help="hands to check symmetry on")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--cap-log2", type=int, default=16, help="initial size of the sets")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.check:
        check(args.check, args.seed)
    if args.symmetry:
        check_symmetry(args.symmetry, args.seed)
    if args.check or args.symmetry:
        return

    by_levels = concrete_hands_by_levels()
    tasks = [
        (mano, 0, levels, by_levels[levels], args.cap_log2)
        for mano in (0, 1)
        for levels in level_hands(NUM_TRUCO_LEVELS)
    ]
    total_groups = len(tasks)
    if args.sample:
        rng = np.random.default_rng(args.seed)
        tasks = [tasks[i] for i in rng.choice(len(tasks), args.sample, replace=False)]
    print(f"{len(tasks)} of {total_groups} groups (mano x hand by levels), player 0", flush=True)

    setup_experiment("truco-infosets")
    with mlflow.start_run(run_name="hand-keys" + (f"-sample{args.sample}" if args.sample else "")):
        mlflow.log_params({"sample": args.sample, "workers": args.workers, "seed": args.seed})
        start = time.perf_counter()
        current = nodes = 0
        closed = np.full(1 << 20, EMPTY, dtype=np.int64)
        matas = np.full(1 << 20, EMPTY, dtype=np.int64)
        respond = np.full(1 << 20, EMPTY, dtype=np.int64)
        n_closed = n_matas = n_respond = 0
        context = mp.get_context("spawn")
        with ProcessPoolExecutor(args.workers, mp_context=context) as pool:
            for done, r in enumerate(pool.map(count_group, tasks, chunksize=1), start=1):
                current += r["current"]
                nodes += r["nodes"]
                closed, n_closed = set_add_all(closed, n_closed, r["closed_keys"])
                matas, n_matas = set_add_all(matas, n_matas, r["matas_keys"])
                respond, n_respond = set_add_all(respond, n_respond, r["respond_keys"])
                if done % 50 == 0 or done == len(tasks):
                    elapsed = time.perf_counter() - start
                    eta = elapsed / done * (len(tasks) - done)
                    print(
                        f"{done:>5}/{len(tasks)}  current {2 * current:>15,}  "
                        f"closed {2 * n_closed:>13,}  closed+matas {2 * n_matas:>13,}  "
                        f"closed+respond {2 * n_respond:>13,}  "
                        f"nodes {nodes:,}  {elapsed:.0f} s, eta {eta:.0f} s",
                        flush=True,
                    )
        seconds = time.perf_counter() - start
        # x2: player 1 has the same keys as player 0 with the player field changed
        result = {
            "keys_current": 2 * current,
            "keys_closed": 2 * n_closed,
            "keys_closed_matas": 2 * n_matas,
            "keys_closed_respond": 2 * n_respond,
            "nodes": nodes,
            "seconds": seconds,
        }
        mlflow.log_metrics(result)
        for name, value in result.items():
            print(f"{name}: {value:,.0f}")
        if args.sample:
            print(f"full run estimate: {seconds * total_groups / len(tasks):.0f} s")


if __name__ == "__main__":
    main()
