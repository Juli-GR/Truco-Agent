"""Validates LBR (truco/evaluation/lbr.py) against OpenSpiel's exact exploitability.

On the truco without envido with a reduced deck (`--niveles`, 5 by default), trains tabular MCCFR
(truco.algorithms.mccfr) and, after each number of iterations in `--checkpoints`, measures:
- exploitability: exact, pyspiel.exploitability on the EFG export of the game (the one of
  experiments/truco_cfr.py, exported once to results/efg/ if missing), with the MCCFR policy
  written as a tabular policy of the EFG;
- lbr and lbr_stderr: LBR's mean gain over `--deals` duplicate deals, with its standard error;
- lbr_fraction: lbr / exploitability, how much of the exploitability LBR finds.
LBR is a lower bound, so lbr must stay below the exploitability up to the noise (a few stderr).

Logs to MLflow (experiment "truco-lbr-validation"), one step per checkpoint. Runs in minutes, so it
is not resumable.

Usage, from the repo root:
    python experiments/lbr_validate.py
    python experiments/lbr_validate.py --checkpoints 1000 10000 100000 1000000 --threads 8
"""

import argparse
import time
from pathlib import Path

import mlflow
import numpy as np
import pyspiel
from numba import njit
from truco_cfr import load_or_export

from truco.algorithms import mccfr
from truco.evaluation import lbr
from truco.games import truco_numba as tn
from truco.games.cards import HAND_SIZE, TRUCO_LEVEL_NAMES
from truco.games.efg import EFGMapping
from truco.games.truco import _ACTION_TOKENS
from truco.tracking import REPO_ROOT, setup_experiment

TOKENS = {
    **{name: level for level, name in enumerate(TRUCO_LEVEL_NAMES)},
    **{token: int(action) for action, token in _ACTION_TOKENS.items()},
}


def parse_infosets(strings: list[str]) -> tuple[np.ndarray, ...]:
    """Information state strings of the truco ("p0 mano:1 cartas:1e,3,3 historia:- T") as arrays:
    player, mano, hand (3 levels) and history (actions, -1 after the end)."""
    players = np.empty(len(strings), dtype=np.int64)
    manos = np.empty(len(strings), dtype=np.int64)
    hands = np.empty((len(strings), HAND_SIZE), dtype=np.int64)
    histories = []
    for i, info in enumerate(strings):
        pieces, history = info.split(" historia:")
        player, mano, cards = pieces.split(" ")
        players[i] = int(player.removeprefix("p"))
        manos[i] = int(mano.removeprefix("mano:"))
        hands[i] = [TOKENS[name] for name in cards.removeprefix("cartas:").split(",")]
        histories.append([TOKENS[token] for token in history.split()])
    padded = np.full((len(strings), max(map(len, histories))), -1, dtype=np.int64)
    for i, history in enumerate(histories):
        padded[i, : len(history)] = history
    return players, manos, hands, padded


@njit(cache=True)
def _infoset_policies(players, manos, hands, histories, keys, strategy_sum, key_mode):
    """Legal actions and average strategy at each information set. The opponent's hand is not in
    the string: a copy of the player's stands in for it, since neither the keys nor the player's
    legal actions depend on it (only its levels played, which are in the history)."""
    n = len(players)
    actions = np.full((n, tn.MAX_ACTIONS), -1, dtype=np.int64)
    probs = np.zeros((n, tn.MAX_ACTIONS), dtype=np.float64)
    out = np.empty(tn.MAX_ACTIONS, dtype=np.float64)
    for i in range(n):
        s = tn.new_state(manos[i], hands[i], hands[i])
        for action in histories[i]:
            if action < 0:
                break
            tn.apply_action(s, action)
        m = tn.legal_actions(s, actions[i])
        key = mccfr.key_of(s, players[i], key_mode)
        mccfr.average_strategy(keys, strategy_sum, key, m, out)
        probs[i, :m] = out[:m]
    return actions, probs


class EFGPolicyBuilder:
    """Writes the policy of MCCFR tables as a tabular policy of the EFG game."""

    def __init__(self, mapping: EFGMapping):
        self.parsed = [parse_infosets(strings) for strings in mapping.infosets]
        self.efg_action = {action: i for i, action in enumerate(mapping.actions)}

    def policy(self, tables: mccfr.Tables, key_mode: int) -> pyspiel.TabularPolicy:
        table = {}
        for player, parsed in enumerate(self.parsed):
            actions, probs = _infoset_policies(*parsed, tables.keys, tables.strategy_sum, key_mode)
            for i in range(len(actions)):
                # efg_game's information state string: player-observer-number-name (no name).
                table[f"{player}-{player}-{i + 1}-"] = [
                    (self.efg_action[int(a)], float(p))
                    for a, p in zip(actions[i], probs[i], strict=True)
                    if a >= 0
                ]
        return pyspiel.TabularPolicy(table)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--niveles", type=int, default=5)
    parser.add_argument("--key", choices=mccfr.KEY_MODES, default="abstract")
    parser.add_argument(
        "--checkpoints",
        type=int,
        nargs="+",
        default=[1_000, 10_000, 100_000, 1_000_000, 10_000_000],
        help="iterations at which to measure",
    )
    parser.add_argument("--capacity-log2", type=int, default=21)
    parser.add_argument("--deals", type=int, default=20_000, help="LBR duplicate deals")
    parser.add_argument("--rollouts", type=int, default=500, help="LBR rollouts per action")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--efg-dir", type=Path, default=REPO_ROOT / "results" / "efg")
    args = parser.parse_args()
    key_mode = mccfr.KEY_MODES[args.key]

    setup_experiment("truco-lbr-validation")
    with mlflow.start_run():
        mlflow.log_params(vars(args))
        efg, mapping = load_or_export(args.niveles, args.efg_dir)
        builder = EFGPolicyBuilder(mapping)
        deck = lbr.deck(lbr.TRUCO, args.niveles)
        seeds = lbr.deal_seeds(args.seed, args.deals)
        tables = mccfr.Tables.create(args.capacity_log2)
        iteration = 0
        for checkpoint in sorted(args.checkpoints):
            iteration += mccfr.train(
                tables, deck, iteration, checkpoint - iteration, args.seed + checkpoint, key_mode
            )
            if tables.is_full:
                raise SystemExit("The table is full: raise --capacity-log2.")

            start = time.perf_counter()
            expl = pyspiel.exploitability(efg, builder.policy(tables, key_mode))
            expl_seconds = time.perf_counter() - start
            start = time.perf_counter()
            values = lbr.play_deals(
                lbr.TRUCO, tables, key_mode, deck, seeds, args.rollouts, args.threads
            ).mean(axis=1)
            lbr_seconds = time.perf_counter() - start
            mean = float(values.mean())
            stderr = float(values.std(ddof=1) / np.sqrt(len(values)))
            mlflow.log_metrics(
                {
                    "exploitability": expl,
                    "lbr": mean,
                    "lbr_stderr": stderr,
                    "lbr_fraction": mean / expl,
                    "exploitability_seconds": expl_seconds,
                    "lbr_seconds": lbr_seconds,
                },
                step=iteration,
            )
            print(
                f"iter {iteration:>11,}  exploitability {expl:.4f}  "
                f"LBR {mean:+.4f} ± {stderr:.4f} ({mean / expl:.0%})  "
                f"[{expl_seconds:.0f} s + {lbr_seconds:.0f} s]",
                flush=True,
            )


if __name__ == "__main__":
    main()
