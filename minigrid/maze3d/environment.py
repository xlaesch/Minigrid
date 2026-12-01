from __future__ import annotations

import random
from collections import Counter, deque
from typing import Iterable, Literal, TypedDict, get_args

from minigrid.core.grid import Grid
from minigrid.core.world_object import Goal, Wall

Position = tuple[int, int, int]
Direction = Literal["north", "south", "east", "west", "up", "down"]
MazeOutcome = Literal["goal", "visit_limit", "move_limit"]

DIRECTIONS: tuple[Direction, ...] = get_args(Direction)
OFFSETS: dict[Direction, Position] = {
    "north": (0, -1, 0),
    "south": (0, 1, 0),
    "east": (1, 0, 0),
    "west": (-1, 0, 0),
    "up": (0, 0, 1),
    "down": (0, 0, -1),
}


class Observation(TypedDict):
    position: Position
    goal: Position
    wall_distances: dict[Direction, int]


Edge = tuple[int, int, int, Direction]
"""An open passage from (x, y, z) going east, south, or up."""

FORWARD: tuple[Direction, ...] = ("east", "south", "up")


class Maze3D:
    """One episode in a cubic DFS maze backed by MiniGrid floors.

    Pass ``edges`` to rebuild a recorded layout instead of carving from ``seed``.
    """

    def __init__(self, size: int, seed: int, edges: Iterable[Edge] | None = None):
        if size < 2:
            raise ValueError("A cube must have at least two cells per side")
        self.size = size
        self.seed = seed
        self.position: Position = (0, 0, 0)
        self.goal: Position = (size - 1, size - 1, size - 1)
        self.max_moves = 3 * size**3
        self.attempts = 0
        self.wall_hits = 0
        self.reversals = 0
        self.outcome: MazeOutcome | None = None
        self.last_direction: Direction | None = None
        self.last_blocked = False
        self._previous_position: Position | None = None
        self._visits: Counter[Position] = Counter({self.position: 1})
        self._vertical: set[Position] = set()
        self._floors = [self._closed_floor() for _ in range(size)]
        if edges is None:
            self._carve(random.Random(seed))
        else:
            self._open(edges)
        gx, gy, gz = self.goal
        self._floors[gz].set(2 * gx + 1, 2 * gy + 1, Goal())
        self.shortest_path = self._distance_to_goal()

    def _closed_floor(self) -> Grid:
        width = 2 * self.size + 1
        floor = Grid(width, width)
        for y in range(width):
            if y % 2 == 0:
                floor.horz_wall(0, y)
            else:
                for x in range(0, width, 2):
                    floor.set(x, y, Wall())
        return floor

    @staticmethod
    def _neighbor(position: Position, direction: Direction) -> Position:
        x, y, z = position
        dx, dy, dz = OFFSETS[direction]
        return x + dx, y + dy, z + dz

    def _carve(self, rng: random.Random) -> None:
        stack = [self.position]
        visited = {self.position}
        while stack:
            x, y, z = stack[-1]
            neighbors = []
            for direction in DIRECTIONS:
                candidate = self._neighbor((x, y, z), direction)
                if candidate not in visited and all(
                    0 <= c < self.size for c in candidate
                ):
                    neighbors.append(candidate)
            if not neighbors:
                stack.pop()
                continue

            nx, ny, nz = rng.choice(neighbors)
            if z == nz:
                self._floors[z].set(x + nx + 1, y + ny + 1, None)
            else:
                self._vertical.add((x, y, min(z, nz)))
            visited.add((nx, ny, nz))
            stack.append((nx, ny, nz))

    def _open(self, edges: Iterable[Edge]) -> None:
        for x, y, z, direction in edges:
            if direction not in FORWARD:
                raise ValueError(f"Edges must go {', '.join(FORWARD)}: {direction!r}")
            nx, ny, nz = self._neighbor((x, y, z), direction)
            if not all(0 <= c < self.size for c in (x, y, z, nx, ny, nz)):
                raise ValueError(f"Edge {(x, y, z, direction)} leaves the cube")
            if direction == "up":
                self._vertical.add((x, y, z))
            else:
                self._floors[z].set(x + nx + 1, y + ny + 1, None)

    def open_edges(self) -> list[Edge]:
        """Every open passage once, in a stable order."""
        return [
            (x, y, z, direction)
            for z in range(self.size)
            for y in range(self.size)
            for x in range(self.size)
            for direction in FORWARD
            if self.passage((x, y, z), direction) is not None
        ]

    def passage(self, position: Position, direction: Direction) -> Position | None:
        """Return the destination of an open edge, including floor changes."""
        x, y, z = position
        nx, ny, nz = self._neighbor(position, direction)
        if z != nz:
            is_open = (x, y, min(z, nz)) in self._vertical
        else:
            is_open = self._floors[z].get(x + nx + 1, y + ny + 1) is None
        return (nx, ny, nz) if is_open else None

    def _distance_to_goal(self) -> int:
        queue = deque([(self.position, 0)])
        seen = {self.position}
        while queue:
            position, distance = queue.popleft()
            if position == self.goal:
                return distance
            for direction in DIRECTIONS:
                neighbor = self.passage(position, direction)
                if neighbor is not None and neighbor not in seen:
                    seen.add(neighbor)
                    queue.append((neighbor, distance + 1))
        raise RuntimeError("Generated maze is disconnected")

    def observe(self) -> Observation:
        distances = {}
        for direction in DIRECTIONS:
            position = self.position
            distance = 0
            while (neighbor := self.passage(position, direction)) is not None:
                distance += 1
                position = neighbor
            distances[direction] = distance
        return {
            "position": self.position,
            "goal": self.goal,
            "wall_distances": distances,
        }

    def move(self, direction: Direction) -> bool:
        """Attempt one edge and return whether the agent moved."""
        if self.outcome is not None:
            raise RuntimeError("The maze episode has ended")
        destination = self.passage(self.position, direction)
        self.last_direction = direction
        self.last_blocked = destination is None
        self.attempts += 1
        if destination is None:
            self.wall_hits += 1
        else:
            if destination == self._previous_position:
                self.reversals += 1
            self._previous_position = self.position
            self.position = destination
            self._visits[destination] += 1

        if self.position == self.goal:
            self.outcome = "goal"
        elif self._visits[self.position] >= 10:
            self.outcome = "visit_limit"
        elif self.attempts >= self.max_moves:
            self.outcome = "move_limit"
        return destination is not None
