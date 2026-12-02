"""The maze every benchmark run uses: a random 2D grid, or a 3D cube of them.

Each floor is one MiniGrid ``Grid`` at double resolution. Cells sit on odd
coordinates and the grid cell between two neighboring cells is either a
``Wall`` or open. A 3D maze stacks ``size`` floors and keeps a set of open
passages between them. A carved maze has exactly one route between any two
cells; a constraint may open extra passages while placing its objects, which
makes loops (traps do), or lay out a maze of its own (dilemma and box do). Recorded
mazes store every passage, loops included. Constraints add their own MiniGrid objects (doors, keys, floor tiles, lava) and their own
movement rules.

Every move goes through ``Maze.step``, and the solver searches with the same
function, so the optimal path always follows the rules the model plays by.
"""

from __future__ import annotations

import heapq
import json
import random
from collections import Counter, deque
from dataclasses import dataclass, field
from itertools import count, product
from typing import TYPE_CHECKING, Iterable, Literal, Sequence

from minigrid.core.grid import Grid
from minigrid.core.world_object import Goal, Wall, WorldObj

if TYPE_CHECKING:
    from minigrid.mazes.constraints.base import Constraint

Position = tuple[int, ...]
"""(x, y) in a 2D maze, (x, y, z) in a 3D one."""
Direction = Literal["north", "south", "east", "west", "up", "down"]
MazeOutcome = Literal["goal", "visit_limit", "move_limit", "trap"]
Edge = tuple
"""A passage, named from its lower end: (*position, "east" | "south" | "up")."""
Location = tuple[int, int, int]
"""(floor, grid x, grid y) of a cell or passage in the MiniGrid floors."""

FLAT: tuple[Direction, ...] = ("north", "south", "east", "west")
DIRECTIONS_3D: tuple[Direction, ...] = (*FLAT, "up", "down")
DIRECTIONS = FLAT
"""The directions of the default 2D maze."""
OFFSETS: dict[Direction, tuple[int, int, int]] = {
    "north": (0, -1, 0),
    "south": (0, 1, 0),
    "east": (1, 0, 0),
    "west": (-1, 0, 0),
    "up": (0, 0, 1),
    "down": (0, 0, -1),
}
OPPOSITE: dict[Direction, Direction] = {
    "north": "south",
    "south": "north",
    "east": "west",
    "west": "east",
    "up": "down",
    "down": "up",
}
VISIT_LIMIT = 10

PROMPT_2D = """Navigate the maze to the goal using the move tool. Call it one direction
at a time and use each result before choosing the next move. Keep moving until
the maze reports that the episode has ended. No one will answer questions or
give permission during the episode, so make every decision yourself.
Coordinates are [x, y].
East and west are +x and -x. South and north are +y and -y.
wall_distances gives the number of consecutive traversable cells in each
direction. A distance of zero means a wall. A move attempts one step even if
the distance is greater than one. A blocked move leaves you in place. After a
terminal result, stop calling tools.
"""

PROMPT_3D = """Navigate the 3D maze to the goal using the move tool. Call it one direction
at a time and use each result before choosing the next move. Keep moving until
the maze reports that the episode has ended. No one will answer questions or
give permission during the episode, so make every decision yourself.
Coordinates are [x, y, z].
East and west are +x and -x. South and north are +y and -y.
Up and down are +z and -z. wall_distances gives the number of consecutive
traversable cells in each direction. A distance of zero means a wall.
A move attempts one step even if the distance is greater than one.
A blocked move leaves you in place. After a terminal result, stop calling tools.
"""


class PlacementError(ValueError):
    """A constraint cannot be laid out in this maze. Try another seed."""


def check_combination(constraints: Sequence[Constraint]) -> None:
    """Refuse a constraint that adds loops next to any other constraint.

    Door and ice mazes keep a single route, so a loop-making constraint (traps)
    runs on its own.
    """
    loops = [c.name for c in constraints if c.adds_loops]
    if loops and len(constraints) > 1:
        others = ", ".join(c.name for c in constraints if c.name != loops[0])
        raise ValueError(
            f"{loops[0]} cannot be combined with {others}: "
            f"{loops[0]} mazes have loops, the others keep a single route"
        )


def check_dimensions(
    constraints: Sequence[Constraint], dims: int, size: int | None = None
) -> None:
    """Refuse a 2D-only constraint (dilemma) in a 3D maze, and a fixed-size
    constraint (box) at any other size."""
    for constraint in constraints:
        if dims != 2 and constraint.flat_only:
            raise ValueError(f"{constraint.name} works only in 2D mazes")
        fixed = constraint.fixed_size
        if fixed is not None and size is not None and size != fixed:
            raise ValueError(
                f"{constraint.name} mazes are {fixed}×{fixed}; use --size {fixed}"
            )


@dataclass
class Step:
    """The result of one move under every active constraint."""

    destination: Position | None
    states: tuple
    events: list[str] = field(default_factory=list)
    blocked_by: str | None = None
    cost: int = 1
    path: list[Position] = field(default_factory=list)
    """Every cell entered, ending with the destination (more than one on a slide)."""
    outcome: str | None = None
    """An outcome that entering the destination forces, such as ``trap``."""


class Maze:
    """A square 2D maze or a cubic 3D maze, with optional constraints.

    ``kind`` names the maze kind (default ``2d`` or ``3d``), such as ``2d-large``.
    ``edges`` and ``layouts`` rebuild a recorded maze instead of generating one.
    """

    def __init__(
        self,
        size: int,
        seed: int,
        constraints: Sequence[Constraint] = (),
        *,
        dims: int = 2,
        kind: str | None = None,
        edges: Iterable[Edge] | None = None,
        layouts: dict[str, dict] | None = None,
    ):
        if dims not in (2, 3):
            raise ValueError("A maze has 2 or 3 dimensions")
        if size < 2:
            raise ValueError("A maze must have at least two cells per side")
        names = [constraint.name for constraint in constraints]
        if len(set(names)) != len(names):
            raise ValueError("Each constraint can be used once")
        check_combination(constraints)
        check_dimensions(constraints, dims, size)
        self.size = size
        self.seed = seed
        self.dims = dims
        self.kind = kind or f"{dims}d"
        self.directions: tuple[Direction, ...] = FLAT if dims == 2 else DIRECTIONS_3D
        self.forward: tuple[Direction, ...] = (
            ("east", "south") if dims == 2 else ("east", "south", "up")
        )
        self.start: Position = (0,) * dims
        self.goal: Position = (size - 1,) * dims
        self.max_moves = 3 * size**dims
        self.floors = [self._closed_floor() for _ in range(size if dims == 3 else 1)]
        self._vertical: set[tuple[int, int, int]] = set()
        if edges is None:
            self._carve(random.Random(seed))
        else:
            self._open(edges)
        self.put(self.cell(self.goal), Goal())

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

        self.position: Position = self.start
        self.attempts = 0
        self.reversals = 0
        self.blocked: Counter[str] = Counter()
        self.slides = 0
        """Moves that carried on past the first cell, such as on ice."""
        self.cells_slid = 0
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
        """The maze kind and constraints, such as ``2d``, ``2d-large-doors_keys2``."""
        parts = [self.kind, *(c.spec.replace("=", "") for c in self.constraints)]
        return "-".join(parts)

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
    def level(position: Position) -> int:
        return position[2] if len(position) == 3 else 0

    def cell(self, position: Position) -> Location:
        """Where a maze cell sits in the MiniGrid floors."""
        return self.level(position), 2 * position[0] + 1, 2 * position[1] + 1

    def get(self, where: Location) -> WorldObj | None:
        floor, x, y = where
        return self.floors[floor].get(x, y)

    def put(self, where: Location, obj: WorldObj | None) -> None:
        floor, x, y = where
        self.floors[floor].set(x, y, obj)

    @staticmethod
    def neighbor(position: Position, direction: Direction) -> Position:
        return tuple(p + o for p, o in zip(position, OFFSETS[direction]))

    def edge(self, position: Position, direction: Direction) -> Edge:
        """The passage between a cell and its neighbor, named from its lower end."""
        if direction in self.forward:
            return (*position, direction)
        return (*self.neighbor(position, direction), OPPOSITE[direction])

    @staticmethod
    def is_flat(edge: Edge) -> bool:
        return edge[-1] != "up"

    def passage_cell(self, edge: Edge) -> Location:
        """Where a passage on one floor sits in the MiniGrid floors."""
        *position, direction = edge
        if direction == "up":
            raise ValueError("Passages between floors are not grid cells")
        other = self.neighbor(tuple(position), direction)
        return (
            self.level(position),
            position[0] + other[0] + 1,
            position[1] + other[1] + 1,
        )

    def in_bounds(self, position: Position) -> bool:
        return all(0 <= c < self.size for c in position)

    def _carve(self, rng: random.Random) -> None:
        stack = [self.start]
        visited = {self.start}
        while stack:
            current = stack[-1]
            options = []
            for direction in self.directions:
                candidate = self.neighbor(current, direction)
                if candidate not in visited and self.in_bounds(candidate):
                    options.append(candidate)
            if not options:
                stack.pop()
                continue
            chosen = rng.choice(options)
            self._connect(current, chosen)
            visited.add(chosen)
            stack.append(chosen)

    def _connect(self, a: Position, b: Position) -> None:
        if self.level(a) == self.level(b):
            self.put((self.level(a), a[0] + b[0] + 1, a[1] + b[1] + 1), None)
        else:
            self._vertical.add((a[0], a[1], min(self.level(a), self.level(b))))

    def _close_all(self) -> None:
        """Wall off every passage, so a constraint can lay out its own maze."""
        self.floors = [self._closed_floor() for _ in self.floors]
        self._vertical.clear()
        self.put(self.cell(self.goal), Goal())

    def _open(self, edges: Iterable[Edge]) -> None:
        for edge in edges:
            *position, direction = edge
            position = tuple(position)
            if len(position) != self.dims or direction not in self.forward:
                raise ValueError(f"Edge {tuple(edge)} does not fit a {self.dims}D maze")
            other = self.neighbor(position, direction)
            if not (self.in_bounds(position) and self.in_bounds(other)):
                raise ValueError(f"Edge {tuple(edge)} leaves the maze")
            self._connect(position, other)

    def opening(self, position: Position, direction: Direction) -> Position | None:
        """The neighbor through a passage, ignoring anything a constraint put there."""
        if direction not in self.directions:
            return None
        other = self.neighbor(position, direction)
        if not self.in_bounds(other):
            return None
        if direction in ("up", "down"):
            low = min(self.level(position), self.level(other))
            is_open = (position[0], position[1], low) in self._vertical
        else:
            is_open = not isinstance(
                self.get(self.passage_cell(self.edge(position, direction))), Wall
            )
        return other if is_open else None

    def open_edges(self) -> list[Edge]:
        """Every passage once, in a stable order."""
        edges = []
        for coords in product(range(self.size), repeat=self.dims):
            position = coords[::-1]
            for direction in self.forward:
                if self.opening(position, direction) is not None:
                    edges.append((*position, direction))
        return edges

    def tree_route(self) -> list[Position]:
        """The only route from the start to the goal, ignoring constraints."""
        parents: dict[Position, Position | None] = {self.start: None}
        queue = deque([self.start])
        while queue:
            current = queue.popleft()
            for direction in self.directions:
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
            for direction in self.directions:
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
        """Apply one move under walls and then every constraint, in order.

        If a constraint says the cell entered slides (ice), the move carries on
        in the same direction until a cell does not slide or the next cell is
        blocked. A slide is still one move.
        """
        current = position
        updated = tuple(states)
        events: list[str] = []
        cost = 1
        path: list[Position] = []
        while True:
            other = self.opening(current, direction)
            blocked_by = "wall" if other is None else None
            entered = list(updated)
            new_events: list[str] = []
            extra = 0
            ends: str | None = None
            if other is not None:
                for index, constraint in enumerate(self.constraints):
                    entry = constraint.enter(
                        self, current, direction, other, entered[index]
                    )
                    if entry.blocked_by is not None:
                        blocked_by = entry.blocked_by
                        break
                    entered[index] = entry.state
                    new_events += entry.events
                    extra += entry.extra_cost
                    ends = ends or entry.outcome
            if blocked_by is not None:
                if not path:
                    return Step(None, states, blocked_by=blocked_by)
                break
            assert other is not None
            current, updated = other, tuple(entered)
            events += new_events
            cost += extra
            path.append(current)
            if ends is not None:
                break
            if not any(
                constraint.slides(self, current, direction, state)
                for constraint, state in zip(self.constraints, updated)
            ):
                break
        if len(path) > 1:
            cells = len(path) - 1
            events.append(f"slid {cells} more cell{'s' if cells > 1 else ''} {direction}")
        return Step(current, updated, events, None, cost, path, ends)

    def passage(self, position: Position, direction: Direction) -> Position | None:
        """Where a move from ``position`` would lead now, or None if blocked."""
        return self.step(position, self.states, direction).destination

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
            for direction in self.directions:
                result = self.step(position, states, direction)
                if result.destination is None or result.outcome is not None:
                    continue  # blocked, or a move that ends the episode (a trap)
                after = (result.destination, result.states)
                total = cost + result.cost
                if total < best.get(after, total + 1):
                    best[after] = total
                    parents[after] = (state, direction, result.cost)
                    heapq.heappush(queue, (total, next(tie), after))
        if not self.constraints:
            raise RuntimeError("Generated maze is disconnected")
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
        for direction in self.directions:
            current, distance = self.position, 0
            while True:
                result = self.step(current, self.states, direction)
                if result.destination is None:
                    break
                distance += len(result.path)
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
        sections = [PROMPT_2D if self.dims == 2 else PROMPT_3D]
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
            if len(result.path) > 1:
                self.slides += 1
                self.cells_slid += len(result.path) - 1
            if result.destination == self._previous_position:
                self.reversals += 1
            self._previous_position = self.position
            self.position = result.destination
            self._visits[result.destination] += 1

        if result.outcome is not None:
            self.outcome = result.outcome
        elif self.position == self.goal:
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
