"""Look after the runs folder.

    python -m minigrid.maze3d.runs list              # table of every run
    python -m minigrid.maze3d.runs index             # rebuild runs/index.csv
    python -m minigrid.maze3d.runs organize          # move old flat run files into folders
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from minigrid.maze3d.recording import (
    INDEX_FILE,
    RUN_FILE,
    ReplayError,
    RunRecord,
    find_runs,
    new_episode_dir,
    write_index,
)


def organize(root: Path) -> list[tuple[Path, Path]]:
    """Move run files saved directly in ``root`` (the old layout) into folders."""
    moved = []
    for path in sorted(Path(root).glob("*.json")):
        try:
            record = RunRecord.load(path)
        except ReplayError:
            continue
        folder = new_episode_dir(root, record)
        target = folder / RUN_FILE
        shutil.move(str(path), str(target))
        moved.append((path, target))
    write_index(root)
    return moved


def list_runs(root: Path) -> list[str]:
    lines = [
        f"{'folder':<52} {'outcome':<12} {'attempts':>8} {'optimal':>7} "
        f"{'hits':>5} {'eff.':>5}"
    ]
    for run_file in find_runs(root):
        try:
            record = RunRecord.load(run_file)
        except ReplayError as error:
            lines.append(f"{run_file.parent.relative_to(root).as_posix():<52} {error}")
            continue
        metrics = record.metrics
        efficiency = metrics.get("efficiency")
        lines.append(
            f"{run_file.parent.relative_to(root).as_posix():<52} "
            f"{record.outcome:<12} {metrics.get('attempts', len(record.moves)):>8} "
            f"{record.shortest_path:>7} {metrics.get('wall_hits', '-'):>5} "
            f"{'-' if efficiency is None else f'{efficiency:.2f}':>5}"
        )
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m minigrid.maze3d.runs", description=__doc__.splitlines()[0]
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
        for source, target in organize(args.root):
            print(f"{source} -> {target}")
        print(f"Rebuilt {args.root / INDEX_FILE}")
    elif args.command == "index":
        print(f"Rebuilt {write_index(args.root)} ({len(find_runs(args.root))} runs)")
    else:
        print("\n".join(list_runs(args.root)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
