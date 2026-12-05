"""Uploads the TrucoBot page to a Hugging Face Space: the web/ folder at the Space's root and the
truco package next to it (app.py imports it). Creates the Space if it does not exist.

Needs a Hugging Face login with write access (`hf auth login`). The Space's variables and secret
(see web/README.md) are set once on its settings page.

Usage, from the repo root:
    python web/deploy.py <user>/<space>
"""

import argparse
from pathlib import Path

from huggingface_hub import HfApi

REPO_ROOT = Path(__file__).resolve().parent.parent
IGNORE = ["**/__pycache__/**", "**/*.pyc", "logs/**", "policy/**", "deploy.py", "prepare.py"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("space", help="<user>/<space>")
    parser.add_argument("--private", action="store_true", help="create the Space private")
    args = parser.parse_args()

    api = HfApi()
    api.create_repo(
        args.space, repo_type="space", space_sdk="gradio", private=args.private, exist_ok=True
    )
    api.upload_folder(
        repo_id=args.space,
        repo_type="space",
        folder_path=REPO_ROOT / "web",
        ignore_patterns=IGNORE,
        commit_message="Upload the page",
    )
    api.upload_folder(
        repo_id=args.space,
        repo_type="space",
        folder_path=REPO_ROOT / "truco",
        path_in_repo="truco",
        ignore_patterns=IGNORE,
        commit_message="Upload the truco package",
    )
    print(f"https://huggingface.co/spaces/{args.space}")


if __name__ == "__main__":
    main()
