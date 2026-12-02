from __future__ import annotations

import csv
import json
from collections import deque

import pytest

from minigrid.core.world_object import Lava
from minigrid.mazes import constraints as registry
from minigrid.mazes.__main__ import main
from minigrid.mazes.maze import Maze
from minigrid.mazes.recording import MazeRun, verify
from tests.test_mazes import blocked_first, play_events, recorder_for


def traps(spec="traps"):
    return registry.parse(spec)


def trap_cells(maze: Maze):
    return maze.constraints[0].cells


def bfs_avoiding(maze: Maze, avoid) -> int | None:
    """Fewest moves from start to goal that never enter ``avoid`` (written apart
    from the maze's own solver)."""
    distance = {maze.start: 0}
    queue = deque([maze.start])
    while queue:
        current = queue.popleft()
        for direction in maze.directions:
            other = maze.opening(current, direction)
            if other is not None and other not in distance and other not in avoid:
                distance[other] = distance[current] + 1
                queue.append(other)
    return distance.get(maze.goal)


def test_traps_option_parses_and_rejects_mistakes():
    assert [c.spec for c in traps("traps")] == ["traps"]
    assert [c.spec for c in traps("traps=3")] == ["traps"]
    assert [c.spec for c in traps("traps=5")] == ["traps=5"]
    for bad in ("traps=0", "traps=13", "traps=many"):
        with pytest.raises(ValueError):
            traps(bad)
    assert Maze(16, 0, traps("traps=5")).label == "2d-traps5"


@pytest.mark.parametrize("spec", ["traps,ice", "doors_keys,traps", "traps,doors_keys=2"])
def test_traps_run_on_their_own(spec, capsys):
    with pytest.raises(ValueError, match="cannot be combined"):
        registry.parse(spec)
    with pytest.raises(ValueError, match="cannot be combined"):
        Maze(10, 0, [*traps(), *registry.parse("ice")])
    with pytest.raises(SystemExit):
        main(["--client", "claude", "--model", "x", "--constraint", spec])
    assert "cannot be combined" in capsys.readouterr().err


@pytest.mark.parametrize("spec", ["ice", "doors_keys", "doors_keys=2,ice"])
def test_door_and_ice_mazes_keep_a_single_route(spec):
    from minigrid.mazes.__main__ import fitting_seeds

    seed = fitting_seeds(12, [spec], 1)[0]
    built = Maze(12, seed, registry.parse(spec))
    assert built.open_edges() == Maze(12, seed).open_edges()


@pytest.mark.parametrize(("size", "seed", "spec"), [(8, 2, "traps"), (16, 2, "traps=8"), (40, 1, "traps")])
def test_each_trap_adds_one_loop_and_a_safe_longer_way(size, seed, spec):
    maze = Maze(size, seed, traps(spec))
    plain = Maze(size, seed)
    cells = trap_cells(maze)
    count = maze.constraints[0].count
    assert len(cells) == count
    assert len(maze.open_edges()) == len(plain.open_edges()) + count
    assert maze.start not in cells and maze.goal not in cells
    assert all(isinstance(maze.get(maze.cell(c)), Lava) for c in cells)
    # The safe way exists, and walking through the traps would be strictly quicker.
    safe = bfs_avoiding(maze, cells)
    assert safe is not None and safe == maze.shortest_path
    assert bfs_avoiding(maze, set()) < safe
    again = Maze(size, seed, traps(spec))
    assert trap_cells(again) == cells and again.open_edges() == maze.open_edges()


def test_solver_avoids_traps_and_reaches_the_goal():
    for seed in range(5):
        maze = Maze(16, seed, traps("traps=6"))
        cells = trap_cells(maze)
        for position in maze.optimal_route():
            assert position not in cells
        for direction, _ in maze.optimal_moves:
            maze.move(direction)
        assert maze.outcome == "goal" and maze.attempts == maze.shortest_path
        assert maze.extra_metrics() == {"traps": 6, "fell_in": False}


def moves_into_a_trap(maze: Maze) -> list[str]:
    """Follow the shortest way that ignores traps until it steps into one."""
    parents = {maze.start: None}
    queue = deque([maze.start])
    while queue:
        current = queue.popleft()
        for direction in maze.directions:
            other = maze.opening(current, direction)
            if other is not None and other not in parents:
                parents[other] = (current, direction)
                queue.append(other)
    moves, at = [], maze.goal
    while parents[at] is not None:
        at, direction = parents[at]
        moves.append((at, direction))
    moves.reverse()
    walk = []
    for at, direction in moves:
        walk.append(direction)
        if maze.neighbor(at, direction) in trap_cells(maze):
            return walk
    raise AssertionError("The trap-free shortest way never meets a trap")


def test_entering_a_trap_ends_the_episode():
    maze = Maze(12, 0, traps())
    walk = moves_into_a_trap(maze)
    for direction in walk[:-1]:
        maze.move(direction)
    assert walk[-1] in maze.observe()["traps"]
    maze.move(walk[-1])
    assert maze.outcome == "trap" and maze.position in trap_cells(maze)
    assert maze.last_events == ["fell into a trap"]
    assert maze.extra_metrics()["fell_in"] is True
    with pytest.raises(RuntimeError):
        maze.move("east")


def test_traps_prompt_and_observation():
    maze = Maze(12, 0, traps())
    assert "trap" in maze.prompt() and "more than one route" in maze.prompt()
    assert maze.observe()["traps"] == [
        d for d in maze.directions if maze.opening(maze.start, d) in trap_cells(maze)
    ]


def test_recorded_trap_run_replays_and_is_indexed(tmp_path):
    path = play_events(
        Maze(12, 0, traps()), blocked_first(Maze(12, 0, traps())), recorder_for(tmp_path)
    )
    assert "-2d-traps-size12-seed0" in path.parent.name
    record = MazeRun.load(path)
    check = verify(record)
    assert check.maze_outcome == "goal" and check.generator_matches
    with (tmp_path / "index.csv").open(encoding="utf-8") as stream:
        (row,) = list(csv.DictReader(stream))
    assert row["maze"] == "2d-traps" and row["constraints"] == "traps"
    assert json.loads(row["constraint_metrics"]) == {"fell_in": False, "traps": 3}


def test_a_run_that_falls_in_replays_and_renders(tmp_path):
    from minigrid.mazes import render

    walk = moves_into_a_trap(Maze(12, 0, traps()))
    path = play_events(Maze(12, 0, traps()), walk, recorder_for(tmp_path))
    record = MazeRun.load(path)
    assert record.outcome == "trap"
    assert verify(record).maze_outcome == "trap"
    assert render.main([str(path.parent), "--format", "png"]) == 0


def test_traps_work_in_3d_and_large_mazes():
    cube = Maze(5, 0, traps(), dims=3)
    for direction, _ in cube.optimal_moves:
        cube.move(direction)
    assert cube.outcome == "goal" and cube.label == "3d-traps"
    large = Maze(40, 0, traps(), kind="2d-large")
    assert large.label == "2d-large-traps"
    assert bfs_avoiding(large, trap_cells(large)) == large.shortest_path


def test_moves_after_the_episode_ends_are_counted_not_replayed(tmp_path):
    maze = Maze(12, 0, traps())
    walk = moves_into_a_trap(maze)
    recorder = recorder_for(tmp_path)
    finished = {}

    def keep_calling(event):
        # After the trap, the model keeps calling move; the runner answers each
        # call with the final observation and the same attempt number.
        if event["type"] == "maze.episode_finished" and not finished:
            finished["done"] = True
            for direction in ("south", "south", "west"):
                recorder(
                    {
                        "type": "maze.move",
                        "attempt": maze.attempts,
                        "direction": direction,
                        **maze.observe(),
                        "blocked": False,
                        "outcome": maze.outcome,
                        **maze.move_report(),
                    }
                )
        return recorder(event)

    path = play_events(maze, walk, keep_calling)
    record = MazeRun.load(path)
    assert len(record.moves) == len(walk)
    assert record.metrics["moves_after_end"] == 3
    assert verify(record).maze_outcome == "trap"
    events = (path.parent / "events.jsonl").read_text(encoding="utf-8").splitlines()
    assert sum('"maze.move"' in line for line in events) == len(walk) + 3


KEEPS_CALLING_CLIENT = """
import asyncio, json, sys
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

url, directions = sys.argv[1:]
print(json.dumps({"type": "system", "subtype": "init", "tools": ["mcp__maze__move"]}), flush=True)

async def main():
    async with streamable_http_client(url) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            for direction in json.loads(directions) + ["south"] * 20:
                print(json.dumps({"type": "assistant", "message": {"content": [
                    {"type": "tool_use", "name": "mcp__maze__move", "input": {"direction": direction}}
                ]}}), flush=True)
                await session.call_tool("move", {"direction": direction})

asyncio.run(main())
"""


def test_runner_closes_a_session_that_keeps_moving_after_a_trap(monkeypatch, tmp_path):
    import os
    import sys

    pytest.importorskip("mcp")
    from minigrid.mazes import runner
    from minigrid.mazes.recording import MazeRecorder

    walk = moves_into_a_trap(Maze(12, 0, traps()))
    monkeypatch.setattr(
        runner,
        "client_command",
        lambda _client, _model, url, _prompt, _cwd, **_: [
            sys.executable,
            "-c",
            KEEPS_CALLING_CLIENT,
            url,
            json.dumps(walk),
        ],
    )
    seen = []
    recorder = MazeRecorder(tmp_path / "runs")

    def audit(event):
        seen.append(event)
        return recorder(event)

    result = runner.play(
        "claude", "script", Maze(12, 0, traps()), str(tmp_path), dict(os.environ), None, audit
    )
    assert result.outcome == "trap"
    assert result.attempts == len(walk)
    assert "Session closed after 3 move calls" in result.detail
    late = [e for e in seen if e.get("type") == "maze.move" and e.get("episode_ended")]
    assert len(late) == runner.CALLS_AFTER_END
    assert "Stop calling move" in late[0]["message"]
    path = recorder({"type": "maze.episode_finished", **json.loads(result.to_json())})
    record = MazeRun.load(path)
    assert len(record.moves) == len(walk)
    assert record.metrics["moves_after_end"] == runner.CALLS_AFTER_END
    assert verify(record).maze_outcome == "trap"
