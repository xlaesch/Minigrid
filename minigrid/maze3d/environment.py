"""Alex's 3D cube maze, now the ``--maze 3d`` kind of the shared ``Maze``.

The cube is carved exactly as before: every seed gives the same layout, the
same observations, and the same prompt. ``Maze3D`` stays as a shortcut so
existing code and tests keep working.
"""

from __future__ import annotations

from typing import Iterable, TypedDict

from minigrid.mazes.maze import (
    DIRECTIONS_3D,
    OFFSETS,
    Direction,
    Edge,
    Maze,
    MazeOutcome,
    Position,
)

DIRECTIONS: tuple[Direction, ...] = DIRECTIONS_3D
FORWARD: tuple[Direction, ...] = ("east", "south", "up")


class Observation(TypedDict):
    position: Position
    goal: Position
    wall_distances: dict[Direction, int]


class Maze3D(Maze):
    """A cubic DFS maze backed by MiniGrid floors.

    Pass ``edges`` to rebuild a recorded layout instead of carving from ``seed``.
    """

    def __init__(self, size: int, seed: int, edges: Iterable[Edge] | None = None):
        super().__init__(size, seed, dims=3, edges=edges)


__all__ = [
    "DIRECTIONS",
    "FORWARD",
    "OFFSETS",
    "Direction",
    "Edge",
    "Maze3D",
    "MazeOutcome",
    "Observation",
    "Position",
]
