"""The base maze: a random 2D grid that constraints are layered on.

The maze is one MiniGrid ``Grid`` at double resolution. Cells sit on odd
coordinates and the grid cell between two neighboring cells is either a
``Wall`` or open. Constraints add their own MiniGrid objects (doors, keys,
floor tiles) and their own movement rules.

Every move goes through ``Maze.step``, and the solver searches with the same
function, so the optimal path always follows the rules the model plays by.
"""

from __future__ import annotations

import heapq
import json
import random
from collections import Counter, deque
from dataclasses import dataclass, field
from itertools import count
from typing import TYPE_CHECKING, Iterable, Literal, Sequence, get_args

from minigrid.core.grid import Grid
from minigrid.core.world_object import Goal, Wall

if TYPE_CHECKING:
    from minigrid.mazes.constraints.base import Constraint

Position = tuple[int, int]
Direction = Literal["north", "south", "east", "west"]
MazeOutcome = Literal["goal", "visit_limit", "move_limit"]
Edge = tuple[int, int, Direction]
"""A passage from (x, y) going east or south."""

DIRECTIONS: tuple[Direction, ...] = get_args(Direction)
FORWARD: tuple[Direction, ...] = ("east", "south")
OFFSETS: dict[Direction, Position] = {
    "north": (0, -1),
    "south": (0, 1),
    "east": (1, 0),
    "west": (-1, 0),
}
OPPOSITE: dict[Direction, Direction] = {
    "north": "south",
    "south": "north",
    "east": "west",
    "west": "east",
}
VISIT_LIMIT = 10

BASE_PROMPT = """Navigate the maze to the goal using the move tool. Call it one direction
at a time and use each result before choosing the next move. Keep moving until
the maze reports that the episode has ended. Coordinates are [x, y].
East and west are +x and -x. South and north are +y and -y.
wall_distances gives the number of consecutive traversable cells in each
direction. A distance of zero means a wall. A move attempts one step even if
the distance is greater than one. A blocked move leaves you in place. After a
terminal result, stop calling tools.
"""


class PlacementError(ValueError):
    """A constraint cannot be laid out in this maze. Try another seed."""


@dataclass
class Step:
    """The result of one move under every active constraint."""

    destination: Position | None
    states: tuple
    events: list[str] = field(default_factory=list)
    blocked_by: str | None = None
    cost: int = 1


class Maze:
    """A square 2D maze with optional constraints.

    ``edges`` and ``layouts`` rebuild a recorded maze instead of generating one.
    """

    directions: tuple[Direction, ...] = DIRECTIONS

    def __init__(
        self,
        size: int,
        seed: int,
        constraints: Sequence[Constraint] = (),
        *,
        edges: Iterable[Edge] | None = None,
        layouts: dict[str, dict] | None = None,
    ):
        if size < 2:
            raise ValueError("A maze must have at least two cells per side")
        names = [constraint.name for constraint in constraints]
        if len(set(names)) != len(names):
            raise ValueError("Each constraint can be used once")
        self.size = size
        self.seed = seed
        self.start: Position = (0, 0)
        self.goal: Position = (size - 1, size - 1)
        self.max_moves = 3 * size**2
        self.grid = self._closed_grid()
        if edges is None:
            self._carve(random.Random(seed))
        else:
            self._open(edges)
        self.grid.set(*self.cell(self.goal), Goal())

        self.constraints: tuple[Constraint, ...] = tuple(constraints)
        for constraint in self.constraints:
            if layouts is not None and constraint.name in layouts:
                constraint.load(self, layouts[constraint.name])
            else:
                rng = random.Random(f"minigrid-mazes:{seed}:{constraint.spec}")
                constraint.place(self, rng)
            constraint.install(self)
        self.states: tuple = tuple(c.initial_state(self) for c in self.constraints)
        self._initial_states = self.states

        self.position = self.start
        self.attempts = 0
        self.reversals = 0
        self.blocked: Counter[str] = Counter()
        self.outcome: MazeOutcome | None = None
        self.last_direction: Direction | None = None
        self.last_blocked = False
        self.last_blocked_by: str | None = None
        self.last_events: list[str] = []
        self._previous_position: Position | None = None
        self._visits: Counter[Position] = Counter({self.start: 1})

        self.optimal_moves = self._solve()
        self.shortest_path = sum(cost for _, cost in self.optimal_moves)

    # ---- structure ------------------------------------------------------------

    @property
    def wall_hits(self) -> int:
        return self.blocked["wall"]

    @property
    def label(self) -> str:
        """A short name for the maze kind, such as ``2d`` or ``2d-doors_keys2``."""
        parts = ["2d", *(c.spec.replace("=", "") for c in self.constraints)]
        return "-".join(parts)

    def _closed_grid(self) -> Grid:
        width = 2 * self.size + 1
        grid = Grid(width, width)
        for y in range(width):
            if y % 2 == 0:
                grid.horz_wall(0, y)
            else:
                for x in range(0, width, 2):
                    grid.set(x, y, Wall())
        return grid

    @staticmethod
    def cell(position: Position) -> tuple[int, int]:
        """Where a maze cell sits in the MiniGrid grid."""
        return 2 * position[0] + 1, 2 * position[1] + 1

    @staticmethod
    def neighbor(position: Position, direction: Direction) -> Position:
        dx, dy = OFFSETS[direction]
        return position[0] + dx, position[1] + dy

    @staticmethod
    def edge(position: Position, direction: Direction) -> Edge:
        """The passage between a cell and its neighbor, named from its lower end."""
        if direction in FORWARD:
            return (*position, direction)
        dx, dy = OFFSETS[direction]
        return position[0] + dx, position[1] + dy, OPPOSITE[direction]

    def passage_cell(self, edge: Edge) -> tuple[int, int]:
        """Where the passage between two cells sits in the MiniGrid grid."""
        x, y, direction = edge
        nx, ny = self.neighbor((x, y), direction)
        return x + nx + 1, y + ny + 1

    def in_bounds(self, position: Position) -> bool:
        return all(0 <= c < self.size for c in position)

    def _carve(self, rng: random.Random) -> None:
        stack = [self.start]
        visited = {self.start}
        while stack:
            current = stack[-1]
            options = [
                self.neighbor(current, d)
                for d in DIRECTIONS
                if self.in_bounds(self.neighbor(current, d))
                and self.neighbor(current, d) not in visited
            ]
            if not options:
                stack.pop()
                continue
            chosen = rng.choice(options)
            self.grid.set(current[0] + chosen[0] + 1, current[1] + chosen[1] + 1, None)
            visited.add(chosen)
            stack.append(chosen)

    def _open(self, edges: Iterable[Edge]) -> None:
        for x, y, direction in edges:
            if direction not in FORWARD:
                raise ValueError(f"Edges must go {', '.join(FORWARD)}: {direction!r}")
            other = self.neighbor((x, y), direction)
            if not (self.in_bounds((x, y)) and self.in_bounds(other)):
                raise ValueError(f"Edge {(x, y, direction)} leaves the maze")
            self.grid.set(*self.passage_cell((x, y, direction)), None)

    def opening(self, position: Position, direction: Direction) -> Position | None:
        """The neighbor through a passage, ignoring anything a constraint put there."""
        other = self.neighbor(position, direction)
        if not self.in_bounds(other):
            return None
        cell = self.grid.get(*self.passage_cell(self.edge(position, direction)))
        return other if not isinstance(cell, Wall) else None

    def open_edges(self) -> list[Edge]:
        """Every passage once, in a stable order."""
        return [
            (x, y, direction)
            for y in range(self.size)
            for x in range(self.size)
            for direction in FORWARD
            if self.opening((x, y), direction) is not None
        ]

    def tree_route(self) -> list[Position]:
        """The only route from the start to the goal, ignoring constraints."""
        parents: dict[Position, Position | None] = {self.start: None}
        queue = deque([self.start])
        while queue:
            current = queue.popleft()
            for direction in DIRECTIONS:
                other = self.opening(current, direction)
                if other is not None and other not in parents:
                    parents[other] = current
                    queue.append(other)
        if self.goal not in parents:
            raise RuntimeError("Generated maze is disconnected")
        route = [self.goal]
        while (parent := parents[route[-1]]) is not None:
            route.append(parent)
        return route[::-1]

    def region_before(self, blocked: Edge) -> set[Position]:
        """Cells reachable from the start without crossing ``blocked``."""
        seen = {self.start}
        queue = deque([self.start])
        while queue:
            current = queue.popleft()
            for direction in DIRECTIONS:
                other = self.opening(current, direction)
                if (
                    other is not None
                    and other not in seen
                    and self.edge(current, direction) != blocked
                ):
                    seen.add(other)
                    queue.append(other)
        return seen

    # ---- rules ----------------------------------------------------------------

    def step(self, position: Position, states: tuple, direction: Direction) -> Step:
        """Apply one move under walls and then every constraint, in order."""
        other = self.opening(position, direction)
        if other is None:
            return Step(None, states, blocked_by="wall")
        updated = list(states)
        events: list[str] = []
        cost = 1
        for index, constraint in enumerate(self.constraints):
            entry = constraint.enter(self, position, direction, other, updated[index])
            if entry.blocked_by is not None:
                return Step(None, states, blocked_by=entry.blocked_by)
            updated[index] = entry.state
            events += entry.events
            cost += entry.extra_cost
        return Step(other, tuple(updated), events, None, cost)

    def _solve(self) -> list[tuple[Direction, int]]:
        """The cheapest moves to the goal, as (direction, cost) pairs."""
        start = (self.start, self.states)
        best = {start: 0}
        parents: dict = {start: None}
        tie = count()
        queue = [(0, next(tie), start)]
        while queue:
            cost, _, state = heapq.heappop(queue)
            if cost > best[state]:
                continue
            position, states = state
            if position == self.goal:
                moves = []
                while parents[state] is not None:
                    state, direction, step_cost = parents[state]
                    moves.append((direction, step_cost))
                return moves[::-1]
            for direction in DIRECTIONS:
                result = self.step(position, states, direction)
                if result.destination is None:
                    continue
                after = (result.destination, result.states)
                total = cost + result.cost
                if total < best.get(after, total + 1):
                    best[after] = total
                    parents[after] = (state, direction, result.cost)
                    heapq.heappush(queue, (total, next(tie), after))
        raise PlacementError("The goal cannot be reached under these constraints")

    def optimal_route(self) -> list[Position]:
        """Cells visited by the cheapest solution, from the start to the goal."""
        position, states = self.start, self._initial_states
        route = [position]
        for direction, _ in self.optimal_moves:
            result = self.step(position, states, direction)
            assert result.destination is not None
            position, states = result.destination, result.states
            route.append(position)
        return route

    # ---- playing --------------------------------------------------------------

    def state_of(self, name: str):
        """The current state of one constraint."""
        index = next(i for i, c in enumerate(self.constraints) if c.name == name)
        return self.states[index]

    def observe(self) -> dict:
        distances = {}
        for direction in DIRECTIONS:
            current, distance = self.position, 0
            while True:
                result = self.step(current, self.states, direction)
                if result.destination is None:
                    break
                distance += 1
                current = result.destination
            distances[direction] = distance
        observation = {
            "position": list(self.position),
            "goal": list(self.goal),
            "wall_distances": distances,
        }
        for constraint, state in zip(self.constraints, self.states):
            observation.update(constraint.observe(self, state))
        return observation

    def move_report(self) -> dict:
        """Extra fields for a move result when constraints are active."""
        if not self.constraints:
            return {}
        return {"events": self.last_events, "blocked_by": self.last_blocked_by}

    def prompt(self) -> str:
        sections = [BASE_PROMPT]
        sections += [c.prompt(self) for c in self.constraints]
        observation = json.dumps(self.observe())
        return "".join(sections) + "Initial observation:\n" + observation

    def move(self, direction: Direction) -> bool:
        """Attempt one move and return whether the agent moved."""
        if self.outcome is not None:
            raise RuntimeError("The maze episode has ended")
        result = self.step(self.position, self.states, direction)
        self.last_direction = direction
        self.last_blocked = result.destination is None
        self.last_blocked_by = result.blocked_by
        self.last_events = result.events
        self.attempts += 1
        if result.destination is None:
            self.blocked[result.blocked_by or "wall"] += 1
        else:
            for constraint, before, after in zip(
                self.constraints, self.states, result.states
            ):
                if before != after:
                    constraint.sync(self, before, after)
            self.states = result.states
            if result.destination == self._previous_position:
                self.reversals += 1
            self._previous_position = self.position
            self.position = result.destination
            self._visits[result.destination] += 1

        if self.position == self.goal:
            self.outcome = "goal"
        elif self._visits[self.position] >= VISIT_LIMIT:
            self.outcome = "visit_limit"
        elif self.attempts >= self.max_moves:
            self.outcome = "move_limit"
        return result.destination is not None

    def extra_metrics(self) -> dict:
        """Counts specific to the constraints, such as locked-door bumps."""
        metrics: dict = {}
        for constraint in self.constraints:
            metrics.update(constraint.metrics(self))
        return metrics
