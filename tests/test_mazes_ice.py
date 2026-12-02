from __future__ import annotations

import csv
import json

import pytest

from minigrid.core.world_object import Floor
from minigrid.mazes import constraints as registry
from minigrid.mazes.constraints.ice import Ice, _fair
from minigrid.mazes.maze import Maze
from minigrid.mazes.recording import MazeRun, verify
from tests.test_mazes import blocked_first, play_events, recorder_for


def ice(spec="ice"):
    return registry.parse(spec)


def straight_run(maze: Maze, length: int):
    """A start cell and direction with ``length`` open cells straight ahead."""
    for position in maze.tree_route():
        for direction in maze.directions:
            cells, current = [], position
            while (current := maze.opening(current, direction)) is not None:
                cells.append(current)
                if len(cells) == length:
                    if maze.goal not in cells and maze.start not in cells:
                        return position, direction, cells
                    break
    raise AssertionError("No straight run in this maze")


def with_ice(size, seed, cells):
    return Maze(
        size,
        seed,
        ice(),
        layouts={"ice": {"cells": [list(c) for c in cells]}},
    )


def test_ice_option_parses_and_rejects_mistakes():
    assert [c.spec for c in ice("ice")] == ["ice"]
    assert [c.spec for c in ice("ice=15")] == ["ice"]
    assert [c.spec for c in ice("ice=30")] == ["ice=30"]
    for bad in ("ice=0", "ice=51", "ice=lots"):
        with pytest.raises(ValueError):
            ice(bad)
    assert Maze(8, 0, ice("ice=30")).label == "2d-ice30"


def test_moving_onto_ice_slides_until_ice_ends():
    plain = Maze(12, 0)
    start, direction, (a, b, c) = straight_run(plain, 3)
    maze = with_ice(12, 0, [a, b])
    step = maze.step(start, maze.states, direction)
    assert step.destination == c and step.path == [a, b, c]
    assert step.cost == 1
    assert step.events == [f"slid 2 more cells {direction}"]


def test_ice_against_a_wall_stops_on_the_ice():
    plain = Maze(12, 0)
    start, direction, run = straight_run(plain, 1)
    # Find a run that ends at a wall: extend until the next cell is closed.
    end = run[-1]
    while (ahead := plain.opening(end, direction)) is not None:
        end = ahead
    if end == plain.goal:
        pytest.skip("Run ends on the goal")
    cells = []
    current = start
    while (current := plain.opening(current, direction)) is not None:
        cells.append(current)
    maze = with_ice(12, 0, cells)
    step = maze.step(start, maze.states, direction)
    assert step.destination == end and end in cells


def test_ice_does_not_change_wall_distances():
    plain = Maze(16, 0)
    iced = Maze(16, 0, ice("ice=30"))
    for position in plain.tree_route():
        plain.position = iced.position = position
        assert plain.observe()["wall_distances"] == iced.observe()["wall_distances"]


@pytest.mark.parametrize(("size", "seed"), [(8, 0), (16, 3), (32, 1)])
def test_ice_layout_is_seeded_fair_and_sized(size, seed):
    maze = Maze(size, seed, ice())
    rule: Ice = maze.constraints[0]
    assert len(rule.cells) == round(size * size * 0.15)
    assert maze.start not in rule.cells and maze.goal not in rule.cells
    assert set(maze.tree_route()) & rule.cells
    assert _fair(maze, set(rule.cells))
    assert all(isinstance(maze.get(maze.cell(c)), Floor) for c in rule.cells)
    assert Maze(size, seed, ice()).constraints[0].cells == rule.cells


def test_solver_plays_by_the_ice_rules():
    maze = Maze(16, 0, ice("ice=30"))
    for direction, _ in maze.optimal_moves:
        maze.move(direction)
    assert maze.outcome == "goal" and maze.attempts == maze.shortest_path
    assert maze.slides > 0
    assert maze.extra_metrics() == {
        "ice_cells": len(maze.constraints[0].cells),
        "slides": maze.slides,
        "cells_slid": maze.cells_slid,
    }


def test_ice_observation_and_prompt():
    maze = Maze(16, 0, ice("ice=30"))
    observation = maze.observe()
    assert observation["on_ice"] is False
    assert set(observation["ice"]) <= set(maze.directions)
    assert "ice" in maze.prompt() and "slid" in maze.prompt()


def test_ice_combines_with_doors_without_sharing_cells():
    for spec in ("ice,doors_keys", "doors_keys=2,ice"):
        maze = Maze(16, 0, registry.parse(spec))
        rules = {c.name: c for c in maze.constraints}
        keys = {pair.key for pair in rules["doors_keys"].pairs}
        assert not keys & rules["ice"].cells
        for direction, _ in maze.optimal_moves:
            maze.move(direction)
        assert maze.outcome == "goal"


def test_recorded_ice_run_replays_and_is_indexed(tmp_path):
    path = play_events(
        Maze(12, 0, ice()), blocked_first(Maze(12, 0, ice())), recorder_for(tmp_path)
    )
    assert "-2d-ice-size12-seed0" in path.parent.name
    record = MazeRun.load(path)
    check = verify(record)
    assert check.maze_outcome == "goal" and check.generator_matches
    with (tmp_path / "index.csv").open(encoding="utf-8") as stream:
        (row,) = list(csv.DictReader(stream))
    assert row["maze"] == "2d-ice" and row["constraints"] == "ice"
    assert json.loads(row["constraint_metrics"])["ice_cells"] > 0


def test_render_ice_run(tmp_path):
    from minigrid.mazes import render

    path = play_events(
        Maze(12, 0, ice()),
        [d for d, _ in Maze(12, 0, ice()).optimal_moves],
        recorder_for(tmp_path),
    )
    assert render.main([str(path.parent), "--format", "png"]) == 0
    assert render.main([str(path.parent), "--check"]) == 0


def test_ice_works_in_3d():
    maze = Maze(4, 0, ice(), dims=3)
    for direction, _ in maze.optimal_moves:
        maze.move(direction)
    assert maze.outcome == "goal" and maze.label == "3d-ice"
