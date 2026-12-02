"""Look after the runs folder.

    python -m minigrid.mazes.runs list        # table of every run
    python -m minigrid.mazes.runs index       # rebuild runs/index.csv
    python -m minigrid.mazes.runs organize    # bring older runs up to date

``organize`` converts runs from the first 3D benchmark to the current format
(keeping the original as ``run.v1.json``), names every episode folder with its
maze kind, and moves loose run files into folders. Running it twice changes
nothing the second time.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

from minigrid.mazes import legacy
from minigrid.mazes.catalog import (
    INDEX_FILE,
    RUN_FILE,
    find_runs,
    model_folder,
    new_episode_dir,
    write_index,
)
from minigrid.mazes.recording import MazeRun, ReplayError, episode_name

LEGACY_COPY = "run.v1.json"


def _load_any(path: Path) -> tuple[MazeRun, bool]:
    """The run in ``path`` and whether it had to be converted."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if legacy.is_legacy(data):
        return legacy.convert(data), True
    return MazeRun.from_dict(data), False


def organize(root: Path) -> list[str]:
    """Bring every run under ``root`` up to date. Returns what changed."""
    root = Path(root)
    changes = []
    for path in sorted(root.glob("*.json")):
        try:
            record, _ = _load_any(path)
        except (ReplayError, KeyError, TypeError, json.JSONDecodeError):
            continue
        folder = new_episode_dir(
            root, record.client, record.model, episode_name(record)
        )
        record.save(folder / RUN_FILE)
        shutil.move(str(path), str(folder / LEGACY_COPY))
        changes.append(f"{path} -> {folder / RUN_FILE}")

    for run_file in find_runs(root):
        try:
            record, converted = _load_any(run_file)
        except (ReplayError, KeyError, TypeError, json.JSONDecodeError) as error:
            changes.append(f"skipped {run_file}: {error}")
            continue
        folder = run_file.parent
        if converted:
            shutil.copy2(run_file, folder / LEGACY_COPY)
            record.save(run_file)
            changes.append(f"converted {run_file} (original kept as {LEGACY_COPY})")
        wanted = episode_name(record)
        if not re.fullmatch(re.escape(wanted) + r"(-\d+)?", folder.name):
            target = root / model_folder(record.client, record.model) / wanted
            counter = 2
            while target.exists():
                target = target.with_name(f"{wanted}-{counter}")
                counter += 1
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(folder), str(target))
            changes.append(f"renamed {folder} -> {target}")
    write_index(root)
    return changes


def list_runs(root: Path) -> list[str]:
    lines = [
        f"{'folder':<56} {'outcome':<12} {'attempts':>8} {'optimal':>7} "
        f"{'hits':>5} {'eff.':>5}"
    ]
    for run_file in find_runs(root):
        folder = run_file.parent.relative_to(root).as_posix()
        try:
            record, _ = _load_any(run_file)
        except (ReplayError, KeyError, TypeError, json.JSONDecodeError) as error:
            lines.append(f"{folder:<56} {error}")
            continue
        metrics = record.metrics
        efficiency = metrics.get("efficiency")
        lines.append(
            f"{folder:<56} {record.outcome:<12} "
            f"{metrics.get('attempts', len(record.moves)):>8} "
            f"{record.shortest_path:>7} {metrics.get('wall_hits', '-'):>5} "
            f"{'-' if efficiency is None else f'{efficiency:.2f}':>5}"
        )
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m minigrid.mazes.runs", description=__doc__.splitlines()[0]
    )
    parser.add_argument("command", choices=["list", "index", "organize"])
    parser.add_argument(
        "root", nargs="?", type=Path, default=Path("runs"), help="default runs/"
    )
    args = parser.parse_args(argv)
    if not args.root.is_dir():
        print(f"No runs folder at {args.root}", file=sys.stderr)
        return 1
    if args.command == "organize":
        for change in organize(args.root) or ["Everything is already up to date"]:
            print(change)
        print(f"Rebuilt {args.root / INDEX_FILE}")
    elif args.command == "index":
        print(f"Rebuilt {write_index(args.root)} ({len(find_runs(args.root))} runs)")
    else:
        print("\n".join(list_runs(args.root)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
