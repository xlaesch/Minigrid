"""Ice: slippery cells that keep the model sliding.

Each icy cell holds a blue MiniGrid ``Floor``. A move that enters ice carries on
in the same direction, cell after cell, until it enters a cell without ice or
the next cell is a wall (or anything another constraint blocks, such as a
locked door). The whole slide is one move. Where the slide stops is where the
model ends up, so ice on a junction can carry the model past the turn it wanted.

Ice is laid in patches that follow the passages, and one patch always starts on
the route to the goal. A layout is kept only if, with sliding, the goal can
still be reached from every cell the model can reach, so ice never traps the
model for good. Seeds where no such layout is found are skipped.

The model sees whether it stands on ice and which neighboring cells are icy.

Option: the share of cells that are ice, in percent, ``ice=30`` (default 15,
from 1 to 50).
"""

from __future__ import annotations

import random
from collections import deque
from itertools import product

import pygame

from minigrid.core.world_object import Floor
from minigrid.mazes.constraints.base import Color, Constraint, Entry
from minigrid.mazes.maze import Direction, Maze, PlacementError, Position

DEFAULT_PERCENT = 15
PATCH = (2, 6)
"""Smallest and largest number of cells in one patch."""
ATTEMPTS = 200
"""Patches that may be thrown away for trapping the model, beyond those needed."""
ICE: Color = (150, 222, 255)

RULES = """Some cells are covered in ice. A move that enters an icy cell keeps
sliding in the same direction until it enters a cell without ice or the next
cell is blocked, and you stop there. The whole slide counts as one move, so you
cannot stop or turn on an icy cell in the middle of a slide. "on_ice" says
whether you stand on ice, and "ice" lists the directions whose neighboring
cell is icy. A move that slid reports it in "events".
"""


class Ice(Constraint):
    name = "ice"
    summary = "Icy cells; a move onto ice slides until it leaves the ice or hits a wall"

    def __init__(self, option: str | None = None):
        super().__init__(option)
        try:
            self.percent = DEFAULT_PERCENT if option is None else int(option)
        except ValueError:
            raise ValueError(f"ice takes a percentage of cells, not {option!r}")
        if not 1 <= self.percent <= 50:
            raise ValueError("ice takes 1 to 50 percent of cells")
        # One spelling per setting, so ice and ice=15 group together.
        self.option = None if self.percent == DEFAULT_PERCENT else str(self.percent)
        self.cells: frozenset[Position] = frozenset()

    # ---- layout ---------------------------------------------------------------

    def place(self, maze: Maze, rng: random.Random) -> None:
        free = {
            position
            for position in _all_cells(maze)
            if position not in (maze.start, maze.goal)
            and maze.get(maze.cell(position)) is None
        }
        route = [p for p in maze.tree_route() if p in free]
        target = max(1, round(len(_all_cells(maze)) * self.percent / 100))
        target = min(target, len(free))
        if not route or not target:
            raise PlacementError(f"Seed {maze.seed} has no room for ice")
        # Grow one patch at a time and keep it only if the maze stays fair, so
        # large mazes do not need one lucky layout all at once.
        cells: set[Position] = set()
        on_route = False
        for _ in range(ATTEMPTS + 4 * target):
            if len(cells) >= target:
                break
            pool = route if not on_route else sorted(free)
            patch = _grow_patch(maze, rng, free - cells, pool, target - len(cells))
            if patch and _fair(maze, cells | patch):
                cells |= patch
                on_route = True
        if on_route and len(cells) >= target:
            self.cells = frozenset(cells)
            return
        raise PlacementError(
            f"Seed {maze.seed} has no fair layout for {self.percent}% ice "
            f"in this {maze.size}-cell {maze.dims}D maze"
        )

    def dump(self) -> dict:
        return {"cells": [list(cell) for cell in sorted(self.cells)]}

    def load(self, maze: Maze, data: dict) -> None:
        self.cells = frozenset(tuple(cell) for cell in data["cells"])

    def install(self, maze: Maze) -> None:
        for position in sorted(self.cells):
            if len(position) != maze.dims or not maze.in_bounds(position):
                raise ValueError(f"Ice at {position} is outside the maze")
            if position in (maze.start, maze.goal):
                raise ValueError(f"Ice cannot cover {position}")
            if maze.get(maze.cell(position)) is not None:
                raise ValueError(f"Ice at {position} overlaps another object")
            maze.put(maze.cell(position), Floor("blue"))

    # ---- rules ----------------------------------------------------------------

    def enter(self, maze, position, direction, destination, state) -> Entry:
        return Entry(state)

    def slides(self, maze, position, direction, state) -> bool:
        return position in self.cells

    # ---- the model's view -----------------------------------------------------

    def observe(self, maze: Maze, state) -> dict:
        icy = []
        for direction in maze.directions:
            other = maze.opening(maze.position, direction)
            if other is not None and other in self.cells:
                icy.append(direction)
        return {"on_ice": maze.position in self.cells, "ice": icy}

    def prompt(self, maze: Maze) -> str:
        return RULES

    def metrics(self, maze: Maze) -> dict:
        return {
            "ice_cells": len(self.cells),
            "slides": maze.slides,
            "cells_slid": maze.cells_slid,
        }

    # ---- drawing --------------------------------------------------------------

    def draw(self, scene, maze: Maze, state) -> None:
        cell = scene.cell_px
        box = max(4, round(cell * 0.86))
        for position in self.cells:
            if not scene.shows(position):
                continue
            rect = pygame.Rect(0, 0, box, box)
            rect.center = scene.cell_center(position)
            pygame.draw.rect(
                scene.surface,
                ICE,
                rect,
                width=max(1, cell // 9),
                border_radius=max(1, cell // 8),
            )

    def side_lines(self, maze: Maze, state) -> list[tuple[str, Color]]:
        return [
            (f"Ice cells  {len(self.cells)}", ICE),
            (f"Slides  {maze.slides}  ({maze.cells_slid} cells)", (238, 243, 249)),
        ]

    def legend(self):
        def ice(surface, x, y):
            pygame.draw.rect(surface, ICE, (x - 7, y - 7, 14, 14), width=2, border_radius=2)

        return [("Ice", ice)]


def _all_cells(maze: Maze) -> list[Position]:
    return [coords[::-1] for coords in product(range(maze.size), repeat=maze.dims)]


def _grow_patch(
    maze: Maze,
    rng: random.Random,
    free: set[Position],
    pool: list[Position],
    room: int,
) -> set[Position]:
    """One patch grown along open passages from a cell chosen from ``pool``."""
    starts = [p for p in pool if p in free]
    if not starts:
        return set()
    patch = [rng.choice(starts)]
    size = min(room, rng.randint(*PATCH))
    while len(patch) < size:
        frontier = sorted(
            {
                other
                for current in patch
                for direction in maze.directions
                if (other := maze.opening(current, direction)) is not None
                and other in free
                and other not in patch
            }
        )
        if not frontier:
            break
        patch.append(rng.choice(frontier))
    return set(patch)


def _slide(maze: Maze, ice: set[Position], position: Position, direction: Direction):
    """Where a move ends under walls and ice alone, or None if it is blocked."""
    other = maze.opening(position, direction)
    if other is None:
        return None
    while other in ice:
        ahead = maze.opening(other, direction)
        if ahead is None:
            break
        other = ahead
    return other


def _fair(maze: Maze, ice: set[Position]) -> bool:
    """Whether the goal stays reachable from every cell the model can reach."""
    moves: dict[Position, set[Position]] = {}
    reached = {maze.start}
    queue = deque([maze.start])
    while queue:
        current = queue.popleft()
        moves[current] = set()
        for direction in maze.directions:
            other = _slide(maze, ice, current, direction)
            if other is not None:
                moves[current].add(other)
                if other not in reached:
                    reached.add(other)
                    queue.append(other)
    if maze.goal not in reached:
        return False
    back: dict[Position, set[Position]] = {}
    for current, targets in moves.items():
        for other in targets:
            back.setdefault(other, set()).add(current)
    can_finish = {maze.goal}
    queue = deque([maze.goal])
    while queue:
        current = queue.popleft()
        for previous in back.get(current, ()):
            if previous not in can_finish:
                can_finish.add(previous)
                queue.append(previous)
    return reached <= can_finish
