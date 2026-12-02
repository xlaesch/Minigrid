"""Shortcut for the 3D maze: ``python -m minigrid.maze3d`` runs
``python -m minigrid.mazes --maze 3d`` with the same options."""

from __future__ import annotations

import sys

from minigrid.mazes.__main__ import main as mazes_main


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    return mazes_main(["--maze", "3d", *args])


if __name__ == "__main__":
    sys.exit(main())
