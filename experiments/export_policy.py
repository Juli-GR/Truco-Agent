"""Exports the average strategy of an MCCFR run as a compact table for playing
(truco/algorithms/policy_table.py), e.g. to upload it to the web app.

Takes the last checkpoint of the run dir (memory-mapped, so it may be larger than RAM), writes
keys.npy, probs.npy and info.json (the run's config plus where it came from) to the output dir,
and checks a sample of information sets against the original average strategy.

Usage, from the repo root:
    python experiments/export_policy.py results/mccfr/<run dir> results/exports/<name>
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from truco_mccfr import CONFIG_FILE, DEFAULT_KEY, STATE_FILE, last_checkpoint

from truco.algorithms import mccfr, policy_table

GB = 1e9
CHECK_SAMPLE = 100_000


def max_error(tables: mccfr.Tables, table: policy_table.PolicyTable, seed: int) -> float:
    """Largest difference of a probability between the export and the original average strategy,
    over a sample of the exported keys."""
    rng = np.random.default_rng(seed)
    sample = rng.choice(len(table.keys), size=min(CHECK_SAMPLE, len(table.keys)), replace=False)
    num_actions = tables.strategy_sum.shape[1]
    out = np.empty(num_actions)
    worst = 0.0
    for i in sample:
        key = int(table.keys[i])
        mccfr.average_strategy(tables.keys, tables.strategy_sum, key, num_actions, out)
        worst = max(worst, float(np.abs(table.strategy(key, num_actions) - out).max()))
    return worst


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--seed", type=int, default=0, help="seed of the checked sample")
    args = parser.parse_args()

    config = json.loads((args.run_dir / CONFIG_FILE).read_text())
    checkpoint = last_checkpoint(args.run_dir)
    if checkpoint is None:
        raise SystemExit(f"No checkpoint in {args.run_dir}")
    iteration = json.loads((checkpoint / STATE_FILE).read_text())["iteration"]
    tables = mccfr.Tables.load(checkpoint, read_only=True)
    print(
        f"{checkpoint} (iteration {iteration:,}): {tables.num_entries:,} keys, "
        f"{tables.nbytes() / GB:.2f} GB",
        flush=True,
    )

    start = time.perf_counter()
    table = policy_table.export(tables)
    game = config.get("game", "truco")
    info = {
        "game": game,
        "key": config.get("key", DEFAULT_KEY[game]),
        "niveles": config.get("niveles"),
        "num_actions": int(table.probs.shape[1]),
        "iteration": iteration,
        "source": str(checkpoint),
    }
    table.save(args.out_dir, info)
    print(
        f"Exported {len(table.keys):,} keys, {table.nbytes() / GB:.2f} GB to {args.out_dir} "
        f"[{time.perf_counter() - start:.0f} s]",
        flush=True,
    )

    error = max_error(tables, table, args.seed)
    print(
        f"Largest probability error over {min(CHECK_SAMPLE, len(table.keys)):,} keys: {error:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
