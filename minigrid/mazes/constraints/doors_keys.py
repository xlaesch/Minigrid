"""Locked doors and the keys that open them.

Each door is a MiniGrid ``Door`` on the only route to the goal, so it cannot be
avoided. Its key, a MiniGrid ``Key``, starts in a side branch somewhere before
the door, so fetching it always costs a detour. Later keys may sit behind
earlier doors.

The model is told where every key is but discovers doors when it is next to
them. Walking onto a key picks it up. The model holds one key at a time, so
picking up another leaves the held one in its place. Walking into a locked door
while holding its key unlocks it for good and uses up the key.

Option: the number of doors, ``doors_keys=2`` (default 1, at most 6).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace

import pygame

from minigrid.core.world_object import Door, Key
from minigrid.mazes.constraints.base import Color, Constraint, Entry
from minigrid.mazes.maze import (
    Direction,
    Edge,
    Maze,
    PlacementError,
    Position,
)

COLORS = ("red", "blue", "yellow", "purple", "green", "grey")
"""MiniGrid color names, in the order doors use them."""

DISPLAY: dict[str, Color] = {
    "red": (255, 99, 99),
    "blue": (96, 156, 255),
    "yellow": (255, 214, 92),
    "purple": (196, 128, 255),
    "green": (126, 230, 126),
    "grey": (176, 176, 176),
}
"""Lighter versions of MiniGrid's colors that read on the dark board."""

RULES = """Some passages have locked doors. "doors" lists the doors next to you,
with their color and whether they are locked. "keys" gives the position of
every key on the floor, and "carrying" is the key you hold. Walk onto a key's
cell to pick it up. You can hold one key at a time: picking up a key while
holding one leaves the held key in that cell. Moving into a locked door while
holding the key of its color unlocks it for good, uses up the key, and moves
you through. Without that key the move is blocked. Each move result lists what
happened in "events".
"""


@dataclass(frozen=True)
class Pair:
    color: str
    door: Edge
    key: Position


@dataclass(frozen=True)
class Inventory:
    carrying: str | None = None
    floor_keys: tuple[tuple[str, Position], ...] = ()
    """(color, position) of each key on the floor, sorted by color."""
    opened: frozenset[str] = frozenset()

    def key_at(self, position: Position) -> str | None:
        return next((c for c, p in self.floor_keys if p == position), None)


def _diamond(
    surface: pygame.Surface, x: int, y: int, radius: int, color: Color
) -> None:
    points = ((x, y - radius), (x + radius, y), (x, y + radius), (x - radius, y))
    pygame.draw.polygon(surface, color, points)
    pygame.draw.polygon(surface, (15, 21, 30), points, width=max(1, radius // 4))


class DoorsKeys(Constraint):
    name = "doors_keys"
    summary = "Locked doors on the route; fetch the matching key first"

    def __init__(self, option: str | None = None):
        super().__init__(option)
        try:
            self.count = 1 if option is None else int(option)
        except ValueError:
            raise ValueError(f"doors_keys takes a number of doors, not {option!r}")
        if not 1 <= self.count <= len(COLORS):
            raise ValueError(f"doors_keys takes 1 to {len(COLORS)} doors")
        # One spelling per setting, so doors_keys and doors_keys=1 group together.
        self.option = None if self.count == 1 else str(self.count)
        self.pairs: tuple[Pair, ...] = ()
        self._door_at: dict[Edge, str] = {}

    # ---- layout ---------------------------------------------------------------

    def place(self, maze: Maze, rng: random.Random) -> None:
        route = maze.tree_route()
        on_route = set(route)
        # Doors sit on one floor, so a step between floors cannot hold one.
        candidates = [
            index
            for index in range(1, len(route) - 1)
            if maze.level(route[index]) == maze.level(route[index + 1])
        ]
        for _ in range(200):
            if len(candidates) < self.count:
                break
            chosen = sorted(rng.sample(candidates, self.count))
            used = {maze.start, maze.goal}
            pairs = []
            for color, index in zip(COLORS, chosen):
                a, b = route[index], route[index + 1]
                direction = next(d for d in maze.directions if maze.neighbor(a, d) == b)
                door = maze.edge(a, direction)
                # Off the route, so every key costs a detour.
                spots = sorted(
                    spot
                    for spot in maze.region_before(door) - used - on_route
                    if maze.get(maze.cell(spot)) is None  # not on another constraint's tile
                )
                if not spots:
                    break
                key = rng.choice(spots)
                used.add(key)
                pairs.append(Pair(color, door, key))
            else:
                self.pairs = tuple(pairs)
                return
        raise PlacementError(
            f"Seed {maze.seed} has too few side branches for {self.count} doors "
            f"in this {maze.size}-cell {maze.dims}D maze"
        )

    def dump(self) -> dict:
        return {
            "pairs": [
                {"color": p.color, "door": list(p.door), "key": list(p.key)}
                for p in self.pairs
            ]
        }

    def load(self, maze: Maze, data: dict) -> None:
        self.pairs = tuple(
            Pair(p["color"], tuple(p["door"]), tuple(p["key"])) for p in data["pairs"]
        )
        if len(self.pairs) != self.count:
            raise ValueError(
                f"The layout has {len(self.pairs)} doors, not {self.count}"
            )

    def install(self, maze: Maze) -> None:
        colors = [p.color for p in self.pairs]
        keys = [p.key for p in self.pairs]
        if len(set(colors)) != len(colors) or len(set(keys)) != len(keys):
            raise ValueError("Each door needs its own color and key cell")
        self._door_at = {}
        for pair in self.pairs:
            *position, direction = pair.door
            if not maze.is_flat(pair.door) or (
                maze.opening(tuple(position), direction) is None
            ):
                raise ValueError(f"No passage for the {pair.color} door at {pair.door}")
            if not maze.in_bounds(pair.key) or pair.key in (maze.start, maze.goal):
                raise ValueError(f"The {pair.color} key cannot start at {pair.key}")
            self._door_at[pair.door] = pair.color
            maze.put(maze.passage_cell(pair.door), Door(pair.color, is_locked=True))
            maze.put(maze.cell(pair.key), Key(pair.color))

    # ---- rules ----------------------------------------------------------------

    def initial_state(self, maze: Maze) -> Inventory:
        return Inventory(floor_keys=tuple(sorted((p.color, p.key) for p in self.pairs)))

    def door_color(
        self, maze: Maze, position: Position, direction: Direction
    ) -> str | None:
        return self._door_at.get(maze.edge(position, direction))

    def enter(self, maze, position, direction, destination, state: Inventory) -> Entry:
        events = []
        color = self.door_color(maze, position, direction)
        if color is not None and color not in state.opened:
            if state.carrying != color:
                return Entry(state, blocked_by="locked door")
            state = replace(state, carrying=None, opened=state.opened | {color})
            events.append(f"unlocked {color} door")
        found = state.key_at(destination)
        if found is not None:
            keys = [key for key in state.floor_keys if key[1] != destination]
            if state.carrying is not None:
                keys.append((state.carrying, destination))
                events.append(f"dropped {state.carrying} key")
            events.append(f"picked up {found} key")
            state = replace(state, carrying=found, floor_keys=tuple(sorted(keys)))
        return Entry(state, events)

    def sync(self, maze: Maze, before: Inventory, after: Inventory) -> None:
        # MiniGrid's Door.toggle unlocks only for a carried Key of the same color.
        holder = _Holder(Key(before.carrying) if before.carrying else None)
        for color in sorted(after.opened - before.opened):
            edge = next(e for e, c in self._door_at.items() if c == color)
            where = maze.passage_cell(edge)
            door = maze.get(where)
            if not (isinstance(door, Door) and door.toggle(holder, where[1:])):
                raise RuntimeError(f"The {color} door did not open for its key")
        for _, position in before.floor_keys:
            maze.put(maze.cell(position), None)
        for color, position in after.floor_keys:
            maze.put(maze.cell(position), Key(color))

    # ---- the model's view -----------------------------------------------------

    def observe(self, maze: Maze, state: Inventory) -> dict:
        doors = {}
        for direction in maze.directions:
            if maze.opening(maze.position, direction) is None:
                continue
            color = self.door_color(maze, maze.position, direction)
            if color is not None:
                doors[direction] = {"color": color, "locked": color not in state.opened}
        return {
            "carrying": state.carrying,
            "keys": {color: list(position) for color, position in state.floor_keys},
            "doors": doors,
        }

    def prompt(self, maze: Maze) -> str:
        return RULES

    def metrics(self, maze: Maze) -> dict:
        state: Inventory = maze.state_of(self.name)
        return {
            "door_bumps": maze.blocked["locked door"],
            "doors_opened": len(state.opened),
            "doors": len(self.pairs),
        }

    # ---- drawing --------------------------------------------------------------

    def draw(self, scene, maze: Maze, state: Inventory) -> None:
        cell = scene.cell_px
        for pair in self.pairs:
            if not scene.shows(tuple(pair.door[:-1])):
                continue
            direction = pair.door[-1]
            cx, cy = scene.edge_center(pair.door)
            color = DISPLAY.get(pair.color, (200, 200, 200))
            long, short = max(4, round(cell * 0.62)), max(3, round(cell * 0.2))
            w, h = (short, long) if direction == "east" else (long, short)
            rect = pygame.Rect(0, 0, w, h)
            rect.center = (cx, cy)
            if pair.color in state.opened:
                pygame.draw.rect(scene.surface, color, rect, width=max(1, cell // 14))
            else:
                pygame.draw.rect(scene.surface, color, rect, border_radius=2)
        for color, position in state.floor_keys:
            if not scene.shows(position):
                continue
            cx, cy = scene.cell_center(position)
            _diamond(
                scene.surface,
                cx,
                cy,
                max(3, cell // 4),
                DISPLAY.get(color, (200, 200, 200)),
            )

    def side_lines(self, maze: Maze, state: Inventory) -> list[tuple[str, Color]]:
        carrying = (
            (
                f"Carrying {state.carrying} key",
                DISPLAY.get(state.carrying, (238, 243, 249)),
            )
            if state.carrying
            else ("Carrying nothing", (170, 189, 209))
        )
        return [
            carrying,
            (f"Doors opened  {len(state.opened)} / {len(self.pairs)}", (238, 243, 249)),
            (f"Locked-door bumps  {maze.blocked['locked door']}", (238, 243, 249)),
        ]

    def legend(self):
        def locked(surface, x, y):
            pygame.draw.rect(
                surface, DISPLAY["red"], (x - 3, y - 7, 6, 14), border_radius=2
            )

        def opened(surface, x, y):
            pygame.draw.rect(surface, DISPLAY["red"], (x - 3, y - 7, 6, 14), width=1)

        def key(surface, x, y):
            _diamond(surface, x, y, 6, DISPLAY["red"])

        return [("Locked door", locked), ("Opened door", opened), ("Key", key)]


class _Holder:
    """Stands in for a MiniGrid env: Door.toggle only reads ``carrying``."""

    def __init__(self, carrying: Key | None):
        self.carrying = carrying
