from __future__ import annotations

from collections import deque
from itertools import product

import pytest

from minigrid.maze3d.environment import DIRECTIONS, OFFSETS, Maze3D

OPPOSITE = dict(zip(DIRECTIONS, ("south", "north", "west", "east", "down", "up")))


def route(maze):
    queue = deque([(maze.position, [])])
    seen = {maze.position}
    while queue:
        position, path = queue.popleft()
        if position == maze.goal:
            return path
        for direction in DIRECTIONS:
            neighbor = maze.passage(position, direction)
            if neighbor is not None and neighbor not in seen:
                queue.append((neighbor, [*path, direction]))
                seen.add(neighbor)
    raise AssertionError("Unreachable goal")


@pytest.mark.parametrize(("size", "seed"), [(5, 0), (5, 4), (15, 0), (15, 4)])
def test_maze_is_a_seeded_spanning_tree(size, seed):
    maze = Maze3D(size, seed)
    replica = Maze3D(size, seed)
    queue = deque([maze.position])
    seen = {maze.position}
    edges = 0
    while queue:
        position = queue.popleft()
        for direction in DIRECTIONS:
            neighbor = maze.passage(position, direction)
            assert neighbor == replica.passage(position, direction)
            if neighbor is not None:
                assert maze.passage(neighbor, OPPOSITE[direction]) == position
                assert all(0 <= coordinate < size for coordinate in neighbor)
                edges += 1
                if neighbor not in seen:
                    seen.add(neighbor)
                    queue.append(neighbor)
    assert len(seen) == size**3
    assert edges == 2 * (size**3 - 1)

    solution = route(maze)
    assert len(solution) == maze.shortest_path
    assert {"east", "south", "up"} <= set(solution)


def test_observations_and_single_edge_moves():
    maze = Maze3D(5, 0)
    assert maze.observe()["wall_distances"]["east"] == 2
    assert maze.move("east")
    assert maze.position == (1, 0, 0)

    for position in product(range(maze.size), repeat=3):
        maze.position = position
        observation = maze.observe()
        for direction, distance in observation["wall_distances"].items():
            dx, dy, dz = OFFSETS[direction]
            x, y, z = position
            for _ in range(distance):
                assert maze.passage((x, y, z), direction) == (x + dx, y + dy, z + dz)
                x, y, z = x + dx, y + dy, z + dz
            assert maze.passage((x, y, z), direction) is None


def test_limits_count_hits_and_reentries_separately():
    maze = Maze3D(5, 0)
    while maze.outcome is None:
        assert not maze.move("north")
    assert maze.position == (0, 0, 0)
    assert maze.outcome == "move_limit"
    assert maze.attempts == maze.wall_hits == 375
    assert maze.reversals == 0

    maze = Maze3D(5, 0)
    for _ in range(9):
        assert maze.move("east")
        assert maze.move("west")
    assert maze.outcome == "visit_limit"
    assert maze.attempts == 18
    assert maze.reversals == 17
    with pytest.raises(RuntimeError, match="ended"):
        maze.move("east")


def test_goal_wins_on_final_attempt():
    maze = Maze3D(5, 0)
    solution = route(maze)
    for _ in range(maze.max_moves - len(solution)):
        maze.move("north")
    for direction in solution:
        assert maze.move(direction)
    assert maze.attempts == maze.max_moves
    assert maze.outcome == "goal"
