"""Lower bound on the exploitability of an MCCFR run with Local Best Response (LBR).

Loads the last checkpoint of an MCCFR run (experiments/truco_mccfr.py; meant for `--game hand`, but
a truco run works too) and plays `--deals` duplicate deals of LBR (truco/evaluation/lbr.py) against
its average strategy. The mean gain of LBR per hand is a lower bound on the policy's
exploitability (in expectation): report it with its confidence interval.

Deals run in blocks of `--block`, in parallel over `--threads`. After each block the LBR values so
far are saved to results/lbr/<run dir>/<checkpoint>/ (ignored by git), and the script prints a
progress line and logs to MLflow (experiment "truco-envido-lbr" or "truco-lbr"), with step = deals
played:
- lbr, lbr_stderr, lbr_ci95_low, lbr_ci95_high: mean gain so far and its uncertainty;
- lbr_seat0, lbr_seat1: mean gain in each seat;
- block_seconds and deals_per_second (time per block, as a chart);
- rss_gb and peak_rss_gb: the RAM the process really uses, now and at its peak.
At the end, lbr and lbr_stderr are also logged to the MCCFR run, at the step of the checkpoint's
iteration (next to the vs_<opponent> metrics of experiments/truco_mccfr_eval.py).

Resuming: running the command again on the same run dir and checkpoint continues where it
stopped, with the configuration saved in the output dir. `--deals` and `--block` may change on
resume (e.g. a timing test with `--deals 200`, then `--deals 100000` keeps those 200 deals);
`--rollouts` and `--seed` may not, since the values would mix two configurations. Each deal has its
own seed (derived from `--seed` and its index, the same whatever the total), so a resumed run gives
exactly the same values as an uninterrupted one, whatever the threads.

Only the keys and the average strategy are loaded (not the regrets). `--mmap` maps them instead of
reading them into RAM, to run next to a training; LBR reads the table at random, so it is slower.

Usage, from the repo root:
    python experiments/lbr_eval.py results/mccfr/<run dir> --threads 32
    python experiments/lbr_eval.py results/mccfr/<run dir> --deals 200 --block 50   # timing test
"""

import argparse
import json
import os
import time
from pathlib import Path

import mlflow
import numpy as np
from truco_mccfr import (
    CONFIG_FILE,
    DEFAULT_KEY,
    KEY_MODES,
    STATE_FILE,
    last_checkpoint,
    peak_rss_gb,
    rss_gb,
)

from truco.algorithms import mccfr
from truco.evaluation import lbr
from truco.games.cards import NUM_TRUCO_LEVELS
from truco.tracking import REPO_ROOT, setup_experiment

EXPERIMENTS = {"truco": "truco-lbr", "hand": "truco-envido-lbr"}
VALUES_FILE = "values.npy"  # LBR's points per deal (rows) and seat (columns), deals done so far
Z_95 = 1.96
DEFAULTS = {"deals": 100_000, "block": 1000, "rollouts": 500, "seed": 0}
CHANGEABLE = ("deals", "block")  # options that may change when resuming


def load_policy_tables(checkpoint: Path, mmap: bool) -> mccfr.Tables:
    """The keys and average strategy of a checkpoint; the regrets are not needed to play."""
    mode = "r" if mmap else None
    strategy_sum = np.load(checkpoint / "strategy_sum.npy", mmap_mode=mode)
    return mccfr.Tables(
        keys=np.load(checkpoint / "keys.npy", mmap_mode=mode),
        regrets=np.empty((0, strategy_sum.shape[1]), dtype=np.float32),
        strategy_sum=strategy_sum,
        stats=np.load(checkpoint / "stats.npy"),
    )


def save_values(values: np.ndarray, out_dir: Path) -> None:
    """Writes the values atomically: a crash while writing keeps the previous file."""
    tmp = out_dir / "values.tmp.npy"
    np.save(tmp, values)
    os.replace(tmp, out_dir / VALUES_FILE)


def summary(values: np.ndarray) -> dict[str, float]:
    per_deal = values.mean(axis=1)
    mean = float(per_deal.mean())
    stderr = float(per_deal.std(ddof=1) / np.sqrt(len(per_deal))) if len(per_deal) > 1 else 0.0
    return {
        "lbr": mean,
        "lbr_stderr": stderr,
        "lbr_ci95_low": mean - Z_95 * stderr,
        "lbr_ci95_high": mean + Z_95 * stderr,
        "lbr_seat0": float(values[:, 0].mean()),
        "lbr_seat1": float(values[:, 1].mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path, help="MCCFR run dir (results/mccfr/...)")
    parser.add_argument(
        "--deals", type=int, help=f"duplicate deals in total (default {DEFAULTS['deals']:,})"
    )
    parser.add_argument("--block", type=int, help=f"deals per block (default {DEFAULTS['block']})")
    parser.add_argument(
        "--rollouts", type=int, help=f"rollouts per LBR action (default {DEFAULTS['rollouts']})"
    )
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, help=f"default {DEFAULTS['seed']}")
    parser.add_argument("--mmap", action="store_true", help="map the tables instead of loading")
    args = parser.parse_args()

    run_config = json.loads((args.run_dir / CONFIG_FILE).read_text())
    checkpoint = last_checkpoint(args.run_dir)
    if checkpoint is None:
        raise SystemExit(f"No checkpoint in {args.run_dir}")
    iteration = json.loads((checkpoint / STATE_FILE).read_text())["iteration"]
    game_name = run_config.get("game", "truco")
    key = run_config.get("key", DEFAULT_KEY[game_name])
    key_mode = KEY_MODES[game_name][key]
    game = lbr.GAMES[game_name]
    deck = lbr.deck(game, run_config.get("niveles", NUM_TRUCO_LEVELS))

    out_dir = REPO_ROOT / "results" / "lbr" / args.run_dir.name / checkpoint.name
    config_path = out_dir / CONFIG_FILE
    given = {name: getattr(args, name) for name in DEFAULTS if getattr(args, name) is not None}
    if config_path.exists():
        config = json.loads(config_path.read_text())
        values = np.load(out_dir / VALUES_FILE) if (out_dir / VALUES_FILE).exists() else None
        for name, value in given.items():
            if value == config[name]:
                continue
            if name not in CHANGEABLE:
                raise SystemExit(
                    f"{out_dir} was run with --{name} {config[name]}; to use {value}, "
                    "delete that folder and start again."
                )
            print(f"--{name}: {config[name]:,} -> {value:,}")
            config[name] = value
        config_path.write_text(json.dumps(config, indent=2))
        print(f"Resuming {out_dir} ({0 if values is None else len(values):,} deals done)")
    else:
        out_dir.mkdir(parents=True)
        config = {
            "mccfr_run_dir": str(args.run_dir),
            "checkpoint": checkpoint.name,
            "iteration": iteration,
            "game": game_name,
            "key": key,
            **DEFAULTS,
            **given,
        }
        values = None
    if values is None:
        values = np.empty((0, 2), dtype=np.float64)

    start = time.perf_counter()
    tables = load_policy_tables(checkpoint, args.mmap)
    load_seconds = time.perf_counter() - start
    seeds = lbr.deal_seeds(config["seed"], config["deals"])

    setup_experiment(EXPERIMENTS[game_name])
    run_id = config.get("mlflow_run_id")
    with mlflow.start_run(run_id=run_id, run_name=f"{args.run_dir.name}/{checkpoint.name}"):
        if run_id is None:
            config["mlflow_run_id"] = mlflow.active_run().info.run_id
            config_path.write_text(json.dumps(config, indent=2))
            mlflow.log_params(config)
            mlflow.set_tag("out_dir", str(out_dir))
        mlflow.log_metric("load_seconds", load_seconds, step=len(values))
        print(
            f"{args.run_dir.name}/{checkpoint.name} (iteration {iteration:,}, key {key}): "
            f"loaded in {load_seconds:.0f} s, {config['rollouts']} rollouts per action",
            flush=True,
        )

        if len(values) >= config["deals"]:
            print(
                f"Already done: {len(values):,} deals. Pass a larger --deals to play more.",
                flush=True,
            )
        while len(values) < config["deals"]:
            done = len(values)
            block_seeds = seeds[done : done + config["block"]]
            start = time.perf_counter()
            block_values = lbr.play_deals(
                game, tables, key_mode, deck, block_seeds, config["rollouts"], args.threads
            )
            seconds = time.perf_counter() - start
            values = np.concatenate([values, block_values])
            save_values(values, out_dir)

            metrics = {
                **summary(values),
                "block_seconds": seconds,
                "deals_per_second": len(block_seeds) / seconds,
                "threads": args.threads,
                "rss_gb": rss_gb(),
                "peak_rss_gb": peak_rss_gb(),
            }
            mlflow.log_metrics(metrics, step=len(values))
            eta = (config["deals"] - len(values)) / metrics["deals_per_second"] / 3600
            print(
                f"deals {len(values):>8,}  LBR {metrics['lbr']:+.4f} ± {metrics['lbr_stderr']:.4f}"
                f"  block {seconds:6.1f} s  {metrics['deals_per_second']:6.1f} deals/s  "
                f"RAM {metrics['rss_gb']:.1f} GB (peak {metrics['peak_rss_gb']:.1f})  "
                f"ETA {eta:.1f} h",
                flush=True,
            )

        final = summary(values)
        print(
            f"LBR lower bound: {final['lbr']:+.4f} ± {final['lbr_stderr']:.4f} points per hand "
            f"(95% CI {final['lbr_ci95_low']:+.4f} to {final['lbr_ci95_high']:+.4f}), "
            f"{len(values):,} deals",
            flush=True,
        )

    mccfr_run_id = run_config.get("mlflow_run_id")
    if mccfr_run_id is not None:
        client = mlflow.MlflowClient()
        client.log_metric(mccfr_run_id, "lbr", final["lbr"], step=iteration)
        client.log_metric(mccfr_run_id, "lbr_stderr", final["lbr_stderr"], step=iteration)


if __name__ == "__main__":
    main()
