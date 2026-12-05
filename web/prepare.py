"""Prepares the TrucoBot page at build time, so that starting it downloads and compiles nothing.

Downloads the table of POLICY_REPO to web/policy/ (inside the project: on a host like Render it is
the only folder kept from the build to the running service) and compiles the numba functions the
page uses; they are cached (cache=True) in the __pycache__ folders of truco/games/.

Usage, from the repo root:
    POLICY_REPO=<user>/<model repo> python web/prepare.py

Environment: POLICY_REPO, and HF_TOKEN if that repo is private. numba's cache is only reused on
the same kind of CPU; if the build machine differs from the one that runs the page, set
NUMBA_CPU_NAME=generic in both.
"""

import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))  # the truco package, when it is not installed

import app  # noqa: E402
import numpy as np  # noqa: E402
import pyspiel  # noqa: E402


def main() -> None:
    start = time.perf_counter()
    directory = app.policy_dir(None)
    print(f"Table in {directory} ({time.perf_counter() - start:.0f} s)", flush=True)

    start = time.perf_counter()
    game = pyspiel.load_game("truco_con_envido")
    bot = app.Bot(directory)
    rng = np.random.default_rng()
    state = app.deal(game, app.BOT, rng)
    bot.action(state, rng)  # the bot's decision
    app.truco_win_share(state.mano, state.cards)  # the chart of points by advantage
    print(f"numba compiled ({time.perf_counter() - start:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
