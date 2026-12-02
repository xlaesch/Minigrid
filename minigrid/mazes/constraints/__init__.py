"""Constraints that can be layered on the base 2D maze.

Add a constraint by writing a ``Constraint`` subclass in this package and
listing it in ``REGISTRY``. The maze, solver, runner, recording, and replay
renderer pick it up without other changes.
"""

from __future__ import annotations

from minigrid.mazes.constraints.base import Constraint, Entry
from minigrid.mazes.constraints.box import Box
from minigrid.mazes.constraints.dilemma import Dilemma
from minigrid.mazes.constraints.doors_keys import DoorsKeys
from minigrid.mazes.constraints.ice import Ice
from minigrid.mazes.constraints.traps import Traps
from minigrid.mazes.maze import check_combination

REGISTRY: dict[str, type[Constraint]] = {
    Box.name: Box,
    Dilemma.name: Dilemma,
    DoorsKeys.name: DoorsKeys,
    Ice.name: Ice,
    Traps.name: Traps,
}


def parse(specs: list[str] | str | None) -> list[Constraint]:
    """Build constraints from command-line text like ``doors_keys=2,ice``."""
    if not specs:
        return []
    if isinstance(specs, str):
        specs = [specs]
    built = []
    for chunk in specs:
        for text in chunk.split(","):
            text = text.strip()
            if not text or text == "none":
                continue
            name, _, option = text.partition("=")
            if name not in REGISTRY:
                known = ", ".join(sorted(REGISTRY))
                raise ValueError(f"Unknown constraint {name!r}. Known: {known}")
            built.append(REGISTRY[name](option or None))
    check_combination(built)
    return built


__all__ = ["Constraint", "Entry", "REGISTRY", "parse"]
