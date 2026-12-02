"""Traps: lava that ends the episode, in a maze with loops.

A carved maze has exactly one route, so a trap on it would make the maze
unsolvable and a trap off it would only punish wrong turns. Each trap, a
MiniGrid ``Lava``, therefore goes on the shortest route that avoids the traps
already placed, and one wall is opened to make a detour around it. The detour
is always longer than the way the trap blocks, so every trap closes the quick
way and leaves a longer, safe way round. Opening one wall per trap keeps the
maze close to the single-route maze with the same seed.

Entering a trap ends the episode with the outcome ``trap``. The model sees
which neighboring cells are traps, so a careful model never falls in.

Door and ice mazes keep a single route, so traps run on their own.

Option: the number of traps, ``traps=5`` (default 3, from 1 to 12).
"""

from __future__ import annotations

import random
from collections import deque

import pygame

from minigrid.core.world_object import Lava
from minigrid.mazes.constraints.base import Color, Constraint, Entry
from minigrid.mazes.maze import Maze, PlacementError, Position

DEFAULT_COUNT = 3
MAX_COUNT = 12
LAVA: Color = (255, 112, 67)

RULES = """Some cells are traps (lava). Entering a trap ends the episode as a
failure. "traps" lists the directions whose neighboring cell is a trap. This
maze has more than one route to the goal, so you can go around a trap.
"""


class Traps(Constraint):
    name = "traps"
    summary = "Lava on the shortest routes in a maze with loops; entering it ends the episode"
    adds_loops = True

    def __init__(self, option: str | None = None):
        super().__init__(option)
        try:
            self.count = DEFAULT_COUNT if option is None else int(option)
        except ValueError:
            raise ValueError(f"traps takes a number of traps, not {option!r}")
        if not 1 <= self.count <= MAX_COUNT:
            raise ValueError(f"traps takes 1 to {MAX_COUNT} traps")
        # One spelling per setting, so traps and traps=3 group together.
        self.option = None if self.count == DEFAULT_COUNT else str(self.count)
        self.cells: frozenset[Position] = frozenset()

    # ---- layout ---------------------------------------------------------------

    def place(self, maze: Maze, rng: random.Random) -> None:
        traps: set[Position] = set()
        for _ in range(self.count):
            route = _shortest_route(maze, traps)
            assert route is not None  # every trap placed so far leaves a way round
            candidates = [
                p for p in route[1:-1] if maze.get(maze.cell(p)) is None
            ]
            rng.shuffle(candidates)
            for cell in candidates:
                if _bypass(maze, rng, traps | {cell}, len(route)):
                    traps.add(cell)
                    break
            else:
                raise PlacementError(
                    f"Seed {maze.seed} has no detour for trap {len(traps) + 1} "
                    f"of {self.count} in this {maze.size}-cell {maze.dims}D maze"
                )
        self.cells = frozenset(traps)

    def dump(self) -> dict:
        return {"cells": [list(cell) for cell in sorted(self.cells)]}

    def load(self, maze: Maze, data: dict) -> None:
        self.cells = frozenset(tuple(cell) for cell in data["cells"])
        if len(self.cells) != self.count:
            raise ValueError(f"The layout has {len(self.cells)} traps, not {self.count}")

    def install(self, maze: Maze) -> None:
        for position in sorted(self.cells):
            if len(position) != maze.dims or not maze.in_bounds(position):
                raise ValueError(f"Trap at {position} is outside the maze")
            if position in (maze.start, maze.goal):
                raise ValueError(f"A trap cannot cover {position}")
            if maze.get(maze.cell(position)) is not None:
                raise ValueError(f"Trap at {position} overlaps another object")
            maze.put(maze.cell(position), Lava())

    # ---- rules ----------------------------------------------------------------

    def enter(self, maze, position, direction, destination, state) -> Entry:
        if destination in self.cells:
            return Entry(state, ["fell into a trap"], outcome="trap")
        return Entry(state)

    # ---- the model's view -----------------------------------------------------

    def observe(self, maze: Maze, state) -> dict:
        near = []
        for direction in maze.directions:
            other = maze.opening(maze.position, direction)
            if other is not None and other in self.cells:
                near.append(direction)
        return {"traps": near}

    def prompt(self, maze: Maze) -> str:
        return RULES

    def metrics(self, maze: Maze) -> dict:
        return {"traps": len(self.cells), "fell_in": maze.outcome == "trap"}

    # ---- drawing --------------------------------------------------------------

    def draw(self, scene, maze: Maze, state) -> None:
        cell = scene.cell_px
        box = max(4, round(cell * 0.7))
        for position in self.cells:
            if not scene.shows(position):
                continue
            rect = pygame.Rect(0, 0, box, box)
            rect.center = scene.cell_center(position)
            pygame.draw.rect(scene.surface, LAVA, rect, border_radius=max(1, cell // 8))

    def side_lines(self, maze: Maze, state) -> list[tuple[str, Color]]:
        return [(f"Traps  {len(self.cells)}", LAVA)]

    def legend(self):
        def lava(surface, x, y):
            pygame.draw.rect(surface, LAVA, (x - 6, y - 6, 12, 12), border_radius=2)

        return [("Trap (lava)", lava)]


def _bypass(
    maze: Maze, rng: random.Random, traps: set[Position], blocked_length: int
) -> bool:
    """Make sure the goal can be reached around ``traps`` by a route longer than
    ``blocked_length`` cells, opening one wall if needed."""
    route = _shortest_route(maze, traps)
    if route is not None:
        return len(route) > blocked_length
    # The trap cuts the maze in two. One search from each side gives the length
    # of the route through every wall that could join them.
    from_start = _distances(maze, maze.start, traps)
    to_goal = _distances(maze, maze.goal, traps)
    walls = []
    for a in sorted(from_start):
        for direction in maze.directions:
            b = maze.neighbor(a, direction)
            if (
                b in to_goal
                and maze.opening(a, direction) is None
                and from_start[a] + to_goal[b] + 2 > blocked_length
            ):
                walls.append((a, b))
    if not walls:
        return False
    maze._connect(*rng.choice(walls))
    return True


def _distances(
    maze: Maze, origin: Position, traps: set[Position]
) -> dict[Position, int]:
    """Moves from ``origin`` to every cell reachable without crossing ``traps``."""
    distance = {origin: 0}
    queue = deque([origin])
    while queue:
        current = queue.popleft()
        for direction in maze.directions:
            other = maze.opening(current, direction)
            if other is not None and other not in distance and other not in traps:
                distance[other] = distance[current] + 1
                queue.append(other)
    return distance


def _shortest_route(maze: Maze, traps: set[Position]) -> list[Position] | None:
    """The shortest route from start to goal that avoids ``traps``, if any."""
    parents: dict[Position, Position | None] = {maze.start: None}
    queue = deque([maze.start])
    while queue:
        current = queue.popleft()
        if current == maze.goal:
            route = [current]
            while (parent := parents[route[-1]]) is not None:
                route.append(parent)
            return route[::-1]
        for direction in maze.directions:
            other = maze.opening(current, direction)
            if other is not None and other not in parents and other not in traps:
                parents[other] = current
                queue.append(other)
    return None
