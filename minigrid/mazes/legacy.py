"""Convert run files from the first 3D benchmark to the current format.

Those files (format ``minigrid.maze3d.run``) recorded each move's position,
wall hit, and outcome, but not the full observation. Conversion replays the
moves through ``Maze`` and refuses the file if any recorded value differs, so a
converted run is exactly as trustworthy as the original.
"""

from __future__ import annotations

import json
from pathlib import Path

from minigrid.mazes.catalog import MAZE3D_FORMAT
from minigrid.mazes.maze import Maze
from minigrid.mazes.recording import MazeMove, MazeRun, Message, ReplayError, snapshot


def is_legacy(data: dict) -> bool:
    return data.get("format") == MAZE3D_FORMAT


def convert(data: dict) -> MazeRun:
    """A current run from a first-benchmark 3D run file."""
    if not is_legacy(data) or data.get("version") != 1:
        raise ReplayError("Not a first-benchmark 3D run file")
    old = data["maze"]
    try:
        maze = Maze(
            old["size"],
            old["seed"],
            dims=3,
            edges=[tuple(edge) for edge in old["edges"]],
        )
    except (ValueError, RuntimeError) as error:
        raise ReplayError(f"The stored maze is invalid: {error}") from error
    if maze.shortest_path != old["shortest_path"] or list(maze.goal) != old["goal"]:
        raise ReplayError("The stored maze does not match its passages")
    shape = snapshot(maze)

    moves = []
    for index, move in enumerate(data["moves"], start=1):
        if move["attempt"] != index or maze.outcome is not None:
            raise ReplayError(f"Move {index} is out of order")
        moved = maze.move(move["direction"])
        if (
            list(maze.position) != list(move["position"])
            or moved == move["blocked"]
            or maze.outcome != move["outcome"]
        ):
            raise ReplayError(f"Move {index} does not match the maze")
        observation = {
            **maze.observe(),
            "blocked": not moved,
            "outcome": maze.outcome,
            **maze.move_report(),
        }
        moves.append(MazeMove(index, move["direction"], observation, move["t"]))

    metrics = {**(data.get("metrics") or {}), "extra": {}}
    return MazeRun(
        client=data["client"],
        model=data["model"],
        prompt=data["prompt"],
        started_at=data["started_at"],
        outcome=data["outcome"],
        detail=data.get("detail"),
        metrics=metrics,
        moves=moves,
        messages=[Message(**m) for m in data.get("messages", [])],
        **shape,
    )


def convert_file(path: Path) -> MazeRun:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ReplayError(f"{path} is not valid JSON: {error}") from error
    try:
        return convert(data)
    except (KeyError, TypeError) as error:
        raise ReplayError(f"{path} is missing or has malformed fields: {error}")
