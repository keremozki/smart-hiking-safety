"""Copy the engine, model and demo snapshot into functions/ before `firebase deploy`.

Runs automatically as a predeploy hook (see firebase.json). The copies are gitignored.
"""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FN = ROOT / "functions"
DEMO_SNAPSHOTS = ["pallas-fells-demo-4618ce"]


def copy_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))


def main() -> None:
    copy_tree(ROOT / "src" / "hikesafe", FN / "hikesafe")
    copy_tree(ROOT / "data" / "models", FN / "models")
    replay = FN / "replay"
    if replay.exists():
        shutil.rmtree(replay)
    for snap in DEMO_SNAPSHOTS:
        shutil.copytree(ROOT / "data" / "replay" / snap, replay / snap)
    print("functions/ ready: engine, model, demo snapshots copied")


if __name__ == "__main__":
    main()
