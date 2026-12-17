"""Lower bound on the exploitability of the fixed opponents (heuristics) with LBR.

Plays `--deals` duplicate deals of LBR (truco/evaluation/policy_lbr.py, in Python) against each
opponent of truco.agents.hand_rivales on the full hand with envido. LBR asks the opponent's policy
about every candidate hand, so this is slow: a few thousand deals, spread over `--processes`.

Each opponent gets its own folder, results/lbr/heuristics/<opponent>/ (ignored by git), and its own
MLflow run (experiment "truco-envido-lbr"), logged as experiments/lbr_eval.py does after each
block, with step = deals played: lbr, lbr_stderr, the 95% interval, the mean per seat,
block_seconds and deals_per_second, and rss_gb (this process and its workers) with peak_rss_gb (the
highest rss_gb seen after a block).

Resuming: running the command again continues each opponent where it stopped; `--deals` and
`--block` may change, `--rollouts` and `--seed` may not (as in lbr_eval.py). Each deal has its own
seed, so the values do not depend on the processes or on where the run stopped.

Usage, from the repo root:
    python experiments/lbr_heuristics.py --processes 16
    python experiments/lbr_heuristics.py --opponents equilibrado --deals 200 --processes 16
"""

import argparse
import json
import multiprocessing
import time

import mlflow
import numpy as np
import psutil
import pyspiel
from lbr_eval import CHANGEABLE, CONFIG_FILE, VALUES_FILE, save_values, summary
from truco_mccfr import GB

import truco.games.hand  # noqa: F401  (registers the game)
from truco.agents.hand_rivales import HAND_RIVALES
from truco.evaluation import lbr, policy_lbr
from truco.tracking import REPO_ROOT, setup_experiment

EXPERIMENT = "truco-envido-lbr"
DEFAULTS = {"deals": 1000, "block": 64, "rollouts": 100, "seed": 0}

_game = None


def _play(task: tuple[str, int, int]) -> np.ndarray:
    """Worker: one deal against the opponent `name`."""
    global _game
    if _game is None:
        _game = pyspiel.load_game("truco_con_envido")
    name, seed, rollouts = task
    return policy_lbr.play_deal(_game, HAND_RIVALES[name], seed, rollouts)


def rss_with_workers_gb() -> float:
    me = psutil.Process()
    total = me.memory_info().rss
    for child in me.children(recursive=True):
        try:
            total += child.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return total / GB


def load_config(out_dir, name: str, given: dict) -> tuple[dict, np.ndarray]:
    config_path = out_dir / CONFIG_FILE
    values = np.empty((0, 2), dtype=np.float64)
    if not config_path.exists():
        out_dir.mkdir(parents=True)
        return {"opponent": name, **DEFAULTS, **given}, values
    config = json.loads(config_path.read_text())
    if (out_dir / VALUES_FILE).exists():
        values = np.load(out_dir / VALUES_FILE)
    for key, value in given.items():
        if value == config[key]:
            continue
        if key not in CHANGEABLE:
            raise SystemExit(
                f"{out_dir} was run with --{key} {config[key]}; to use {value}, "
                "delete that folder and start again."
            )
        print(f"{name}: --{key} {config[key]:,} -> {value:,}")
        config[key] = value
    return config, values


def run_opponent(name: str, given: dict, pool) -> None:
    out_dir = REPO_ROOT / "results" / "lbr" / "heuristics" / name
    config, values = load_config(out_dir, name, given)
    seeds = lbr.deal_seeds(config["seed"], config["deals"])
    run_id = config.get("mlflow_run_id")
    with mlflow.start_run(run_id=run_id, run_name=f"heuristic_{name}"):
        if run_id is None:
            config["mlflow_run_id"] = mlflow.active_run().info.run_id
            mlflow.log_params({k: v for k, v in config.items() if k != "mlflow_run_id"})
            mlflow.set_tag("out_dir", str(out_dir))
        (out_dir / CONFIG_FILE).write_text(json.dumps(config, indent=2))
        print(f"{name}: {len(values):,} of {config['deals']:,} deals done", flush=True)

        peak = 0.0
        while len(values) < config["deals"]:
            block_seeds = seeds[len(values) : len(values) + config["block"]]
            tasks = [(name, int(seed), config["rollouts"]) for seed in block_seeds]
            start = time.perf_counter()
            block_values = np.array(pool.map(_play, tasks, chunksize=1))
            seconds = time.perf_counter() - start
            values = np.concatenate([values, block_values])
            save_values(values, out_dir)

            rss = rss_with_workers_gb()
            peak = max(peak, rss)
            metrics = {
                **summary(values),
                "block_seconds": seconds,
                "deals_per_second": len(tasks) / seconds,
                "rss_gb": rss,
                "peak_rss_gb": peak,
            }
            mlflow.log_metrics(metrics, step=len(values))
            eta = (config["deals"] - len(values)) / metrics["deals_per_second"] / 60
            print(
                f"{name:12s} deals {len(values):>6,}  "
                f"LBR {metrics['lbr']:+.3f} ± {metrics['lbr_stderr']:.3f}  "
                f"block {seconds:6.0f} s  RAM {rss:.1f} GB (peak {peak:.1f})  ETA {eta:.0f} min",
                flush=True,
            )

        final = summary(values)
        print(
            f"{name}: LBR lower bound {final['lbr']:+.3f} ± {final['lbr_stderr']:.3f} points per "
            f"hand (95% CI {final['lbr_ci95_low']:+.3f} to {final['lbr_ci95_high']:+.3f}), "
            f"{len(values):,} deals",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--opponents", nargs="+", choices=HAND_RIVALES, default=list(HAND_RIVALES))
    parser.add_argument("--deals", type=int, help=f"default {DEFAULTS['deals']:,}")
    parser.add_argument("--block", type=int, help=f"deals per block (default {DEFAULTS['block']})")
    parser.add_argument(
        "--rollouts", type=int, help=f"rollouts per LBR action (default {DEFAULTS['rollouts']})"
    )
    parser.add_argument("--seed", type=int, help=f"default {DEFAULTS['seed']}")
    parser.add_argument("--processes", type=int, default=8)
    args = parser.parse_args()
    given = {k: getattr(args, k) for k in DEFAULTS if getattr(args, k) is not None}

    setup_experiment(EXPERIMENT)
    with multiprocessing.Pool(args.processes) as pool:
        for name in args.opponents:
            run_opponent(name, given, pool)


if __name__ == "__main__":
    main()
