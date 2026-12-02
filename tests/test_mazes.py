from __future__ import annotations

import csv
import json
import os
import sys
from itertools import count

import pytest

from minigrid.core.world_object import Door, Key
from minigrid.mazes import constraints as registry
from minigrid.mazes.constraints.doors_keys import Inventory
from minigrid.mazes.maze import DIRECTIONS, Maze, PlacementError
from minigrid.mazes.recording import MazeRecorder, MazeRun, ReplayError, verify


def doors(n=1):
    return registry.parse(f"doors_keys={n}")


def play_events(maze: Maze, directions, recorder, extra_events=()):
    """Feed a recorder the audit events the runner would send for these moves."""
    recorder(
        {
            "type": "maze.episode_started",
            "client": "claude",
            "model": "script",
            "size": maze.size,
            "seed": maze.seed,
            "dims": maze.dims,
            "maze": maze.label,
            "constraints": [c.spec for c in maze.constraints],
            "prompt": maze.prompt(),
        }
    )
    for event in extra_events:
        recorder(event)
    for direction in directions:
        if maze.outcome is not None:
            break
        moved = maze.move(direction)
        recorder(
            {
                "type": "maze.move",
                "attempt": maze.attempts,
                "direction": direction,
                **maze.observe(),
                "blocked": not moved,
                "outcome": maze.outcome,
                **maze.move_report(),
            }
        )
    return recorder(
        {
            "type": "maze.episode_finished",
            "outcome": maze.outcome or "api_error",
            "attempts": maze.attempts,
            "wall_hits": maze.wall_hits,
            "reversals": maze.reversals,
            "efficiency": None,
            "extra": maze.extra_metrics(),
            "detail": None,
        }
    )


def recorder_for(tmp_path):
    ticks = count()
    return MazeRecorder(tmp_path, clock=lambda: float(next(ticks)))


def blocked_first(maze: Maze) -> list[str]:
    wall = next(d for d in ("north", "west") if maze.opening(maze.start, d) is None)
    return [wall, *(d for d, _ in maze.optimal_moves)]


# ---- the base 2D maze -----------------------------------------------------------


@pytest.mark.parametrize(("size", "seed"), [(2, 0), (8, 3), (20, 1)])
def test_plain_maze_is_a_seeded_spanning_tree(size, seed):
    maze = Maze(size, seed)
    assert len(maze.open_edges()) == size**2 - 1
    assert Maze(size, seed).open_edges() == maze.open_edges()
    route = maze.tree_route()
    assert len(route) - 1 == maze.shortest_path == len(maze.optimal_moves)
    assert maze.optimal_route() == route
    rebuilt = Maze(size, 99, edges=maze.open_edges())
    assert rebuilt.shortest_path == maze.shortest_path


def test_plain_maze_is_the_2d_baseline():
    maze = Maze(6, 0)
    assert maze.directions == ("north", "south", "east", "west")
    assert maze.label == "2d"
    assert set(maze.observe()) == {"position", "goal", "wall_distances"}
    assert maze.move_report() == {}
    assert "Coordinates are [x, y]" in maze.prompt()
    assert "door" not in maze.prompt()
    for direction, _ in maze.optimal_moves:
        assert maze.move(direction)
    assert maze.outcome == "goal" and maze.attempts == maze.shortest_path


def test_constraints_parse_and_reject_mistakes():
    assert [c.spec for c in registry.parse(["doors_keys=2"])] == ["doors_keys=2"]
    assert registry.parse("none") == []
    with pytest.raises(ValueError, match="Unknown constraint 'lava'"):
        registry.parse("lava")
    with pytest.raises(ValueError, match="number of doors"):
        registry.parse("doors_keys=many")
    with pytest.raises(ValueError, match="1 to 6"):
        registry.parse("doors_keys=9")
    with pytest.raises(ValueError, match="used once"):
        Maze(6, 0, registry.parse("doors_keys,doors_keys=2"))


# ---- doors and keys ---------------------------------------------------------------


@pytest.mark.parametrize(("size", "seed", "n"), [(8, 0, 1), (8, 0, 2), (10, 4, 3)])
def test_doors_block_the_route_and_keys_need_a_detour(size, seed, n):
    maze = Maze(size, seed, doors(n))
    plain = Maze(size, seed)
    rule = maze.constraints[0]
    route = plain.tree_route()
    route_edges = {
        maze.edge(a, next(d for d in DIRECTIONS if maze.neighbor(a, d) == b))
        for a, b in zip(route, route[1:])
    }
    assert len(rule.pairs) == n
    for pair in rule.pairs:
        assert pair.door in route_edges
        assert pair.key not in route
        assert pair.key in maze.region_before(pair.door)
        assert isinstance(maze.get(maze.passage_cell(pair.door)), Door)
        assert isinstance(maze.get(maze.cell(pair.key)), Key)
    assert maze.shortest_path > plain.shortest_path
    again = Maze(size, seed, doors(n))
    assert again.constraints[0].pairs == rule.pairs


def test_too_few_branches_is_a_placement_error():
    with pytest.raises(PlacementError, match="too few side branches"):
        Maze(6, 1, doors(2))


def test_door_and_key_rules():
    maze = Maze(8, 0, doors(1))
    pair = maze.constraints[0].pairs[0]
    observation = maze.observe()
    assert observation["keys"] == {pair.color: list(pair.key)}
    assert observation["carrying"] is None
    assert "doors" in maze.prompt() and "one key at a time" in maze.prompt()

    # Walk the plain route: the door stops the model until it has the key.
    for direction in Maze(8, 0).optimal_moves:
        if not maze.move(direction[0]):
            break
    assert maze.last_blocked_by == "locked door"
    assert maze.blocked["locked door"] == 1 and maze.wall_hits == 0
    door_direction = maze.last_direction
    assert maze.observe()["doors"][door_direction] == {
        "color": pair.color,
        "locked": True,
    }

    solved = Maze(8, 0, doors(1))
    events = []
    for direction, _ in solved.optimal_moves:
        solved.move(direction)
        events += solved.last_events
    assert events == [f"picked up {pair.color} key", f"unlocked {pair.color} door"]
    assert solved.outcome == "goal" and solved.attempts == solved.shortest_path
    door = solved.get(solved.passage_cell(pair.door))
    assert door.is_open and not door.is_locked
    assert solved.get(solved.cell(pair.key)) is None
    assert solved.extra_metrics() == {"door_bumps": 0, "doors_opened": 1, "doors": 1}


def test_holding_one_key_swaps_it_for_another():
    rule = doors(2)[0]
    maze = Maze(8, 0, [rule])
    red, blue = sorted(rule.pairs, key=lambda p: p.color != "red")
    state = Inventory(
        carrying="blue", floor_keys=(("red", red.key),), opened=frozenset()
    )
    step = rule.enter(maze, (0, 0), "east", red.key, state)
    assert step.state.carrying == "red"
    assert step.state.floor_keys == (("blue", red.key),)
    assert step.events == ["dropped blue key", "picked up red key"]


# ---- recording, replay, and the shared index -----------------------------------------


def test_recorded_door_run_replays_and_is_indexed(tmp_path):
    maze = Maze(8, 0, doors(2))
    path = play_events(
        Maze(8, 0, doors(2)), blocked_first(maze), recorder_for(tmp_path)
    )
    assert path.parent.parent.name == "claude-script"
    assert "-2d-doors_keys2-size8-seed0" in path.parent.name
    record = MazeRun.load(path)
    check = verify(record)
    assert check.maze_outcome == "goal" and check.generator_matches
    assert record.moves[0].blocked
    assert record.moves[0].observation["blocked_by"] == "wall"
    assert record.layouts["doors_keys"]["pairs"][0]["color"] == "red"

    with (tmp_path / "index.csv").open(encoding="utf-8") as stream:
        (row,) = list(csv.DictReader(stream))
    assert row["maze"] == "2d-doors_keys2"
    assert row["constraints"] == "doors_keys=2"
    assert json.loads(row["constraint_metrics"])["doors_opened"] == 2


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda m: m.observation.update(carrying="purple"), "carrying"),
        (lambda m: m.observation.update(events=[]), "events"),
        (lambda m: m.observation.update(position=[5, 5]), "position"),
    ],
)
def test_tampered_door_runs_are_refused(tmp_path, change, message):
    maze = Maze(8, 0, doors(1))
    record = MazeRun.load(
        play_events(Maze(8, 0, doors(1)), blocked_first(maze), recorder_for(tmp_path))
    )
    pickup = next(i for i, m in enumerate(record.moves) if m.observation.get("events"))
    change(record.moves[pickup])
    with pytest.raises(ReplayError, match=f"Move {pickup + 1} .*{message}"):
        verify(record)


def test_moved_key_in_the_layout_is_refused(tmp_path):
    maze = Maze(8, 0, doors(1))
    record = MazeRun.load(
        play_events(Maze(8, 0, doors(1)), blocked_first(maze), recorder_for(tmp_path))
    )
    record.layouts["doors_keys"]["pairs"][0]["key"] = [0, 0]
    with pytest.raises(ReplayError, match="stored maze is invalid"):
        verify(record)


def test_index_lists_2d_and_3d_runs_together(tmp_path):
    cube = Maze(3, 0, dims=3)
    play_events(cube, [d for d, _ in cube.optimal_moves], recorder_for(tmp_path))
    solution = [d for d, _ in Maze(6, 0).optimal_moves]
    play_events(Maze(6, 0), solution, recorder_for(tmp_path))
    with (tmp_path / "index.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert sorted(row["maze"] for row in rows) == ["2d", "3d"]


# ---- rendering ------------------------------------------------------------------


def test_render_door_run_as_gif_png_and_compare(tmp_path):
    from PIL import Image

    from minigrid.mazes import render

    first = play_events(
        Maze(8, 0, doors(2)),
        blocked_first(Maze(8, 0, doors(2))),
        recorder_for(tmp_path),
    )
    second = play_events(
        Maze(8, 2, doors(1)),
        [d for d, _ in Maze(8, 2, doors(1)).optimal_moves],
        recorder_for(tmp_path),
    )
    moves = len(MazeRun.load(first).moves)
    assert render.main([str(first.parent), "--format", "gif"]) == 0
    with Image.open(first.parent / "board.gif") as image:
        assert image.size == render.DEFAULT_SIZES["board"]
        assert image.n_frames == moves + 1
    assert render.main([str(first.parent), "--format", "png", "--captions"]) == 0
    assert (first.parent / "board-captions.png").exists()
    assert (
        render.main(
            [str(first.parent), "--compare", str(second.parent), "--format", "png"]
        )
        == 0
    )
    (made,) = (tmp_path / "comparisons").iterdir()
    with Image.open(made) as image:
        assert image.size == (
            2 * render.DEFAULT_SIZES["board"][0] + 6,
            render.DEFAULT_SIZES["board"][1],
        )
    assert render.main([str(first.parent), "--check"]) == 0


# ---- end to end through the real runner and move tool ---------------------------------

SCRIPTED_CLIENT = """
import asyncio, json, sys
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

url, directions = sys.argv[1:]
print(json.dumps({"type": "system", "subtype": "init", "tools": ["mcp__maze__move"]}), flush=True)

async def main():
    async with streamable_http_client(url) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            (tool,) = (await session.list_tools()).tools
            assert tool.inputSchema["properties"]["direction"]["enum"] == [
                "north", "south", "east", "west"
            ], tool.inputSchema
            for direction in json.loads(directions):
                print(json.dumps({"type": "assistant", "message": {"content": [
                    {"type": "tool_use", "name": "mcp__maze__move", "input": {"direction": direction}}
                ]}}), flush=True)
                result = await session.call_tool("move", {"direction": direction})
                observation = json.loads(result.content[0].text)
            assert observation["outcome"] == "goal", observation

asyncio.run(main())
print(json.dumps({"type": "result", "is_error": False, "usage": {"input_tokens": 1, "output_tokens": 1}}))
"""


def test_runner_plays_a_door_maze_with_four_directions(monkeypatch, tmp_path):
    pytest.importorskip("mcp")
    from minigrid.mazes import runner

    directions = blocked_first(Maze(8, 0, doors(1)))
    monkeypatch.setattr(
        runner,
        "client_command",
        lambda _client, _model, url, _prompt, _cwd, **_: [
            sys.executable,
            "-c",
            SCRIPTED_CLIENT,
            url,
            json.dumps(directions),
        ],
    )
    recorder = MazeRecorder(tmp_path / "runs")
    result = runner.play(
        "claude",
        "script",
        Maze(8, 0, doors(1)),
        str(tmp_path),
        dict(os.environ),
        None,
        recorder,
    )
    assert result.outcome == "goal", result.detail
    assert result.maze == "2d-doors_keys"
    assert result.extra["doors_opened"] == 1
    path = recorder({"type": "maze.episode_finished", **json.loads(result.to_json())})
    record = MazeRun.load(path)
    assert "locked doors" in record.prompt
    assert [m.direction for m in record.moves] == directions
    assert verify(record).maze_outcome == "goal"


def test_cli_lists_constraints_and_skips_seeds_that_do_not_fit(capsys):
    from minigrid.mazes.__main__ import fitting_seeds, main

    assert main(["--list-constraints"]) == 0
    assert "doors_keys" in capsys.readouterr().out
    seeds = fitting_seeds(6, ["doors_keys=2"], 3)
    assert 1 not in seeds and len(seeds) == 3
    for seed in seeds:
        Maze(6, seed, doors(2))
    with pytest.raises(SystemExit):
        main(["--client", "claude", "--model", "x", "--constraint", "lava"])


def test_client_check_explains_how_to_fix_an_old_or_missing_client(monkeypatch):
    from types import SimpleNamespace

    from minigrid.mazes import clients

    monkeypatch.setattr(clients.shutil, "which", lambda *a, **k: "/bin/claude")
    monkeypatch.setattr(clients, "check_login", lambda *a: None)

    def version(text):
        return lambda *a, **k: SimpleNamespace(returncode=0, stdout=text, stderr="")

    monkeypatch.setattr(clients.subprocess, "run", version("1.0.108 (Claude Code)"))
    with pytest.raises(RuntimeError, match="1.0.108 .* too old.*npm i -g"):
        clients.check_client("claude", {}, ".")
    monkeypatch.setattr(clients.subprocess, "run", version("2.1.333 (Claude Code)"))
    assert clients.check_client("claude", {}, ".") == "2.1.333"
    monkeypatch.setattr(clients.shutil, "which", lambda *a, **k: None)
    with pytest.raises(RuntimeError, match="not installed"):
        clients.check_client("codex", {}, ".")


def test_live_3d_view_draws_keys_and_doors_on_the_current_floor():
    import pygame

    from minigrid.maze3d.viewer import MazeScene
    from minigrid.mazes.constraints.doors_keys import DISPLAY

    pygame.init()
    surface = pygame.Surface((1120, 760))
    scene = MazeScene(surface)
    maze = Maze(3, 0, doors(1), dims=3)
    pair = maze.constraints[0].pairs[0]
    red = pygame.Color(*DISPLAY[pair.color])

    maze.position = (0, 0, pair.key[2])
    scene.show(maze, "script", "Running")
    assert scene.shows(pair.key)
    assert surface.get_at(scene.cell_center(pair.key)) == red  # the key's diamond
    other = (pair.key[2] + 1) % maze.size
    maze.position = (0, 0, other)
    scene.show(maze, "script", "Running")
    assert not scene.shows(pair.key)
    assert surface.get_at(scene.cell_center(pair.key)) != red


# ---- the prompt reaches the model whole ------------------------------------------


ECHO_STDIN = (
    "import json, sys\n"
    "text = sys.stdin.read()\n"
    "print(json.dumps({'type': 'echo', 'text': text, 'args': sys.argv[1:]}), flush=True)\n"
)


def _echoed(command, prompt):
    from queue import Queue

    from minigrid.mazes.transport import ClientExit, client_process

    events = Queue()
    with client_process(command, os.getcwd(), dict(os.environ), events, prompt):
        while True:
            event = events.get(timeout=20)
            if isinstance(event, ClientExit):
                raise AssertionError(f"Client exited without echoing: {event}")
            if event.get("type") == "echo":
                return event


@pytest.mark.parametrize("client", ["claude", "codex"])
def test_headless_clients_take_the_prompt_on_stdin(client):
    from minigrid.mazes.clients import client_command

    prompt = Maze(8, 0, doors(1)).prompt()
    assert prompt.count("\n") > 5
    command = client_command(client, "model", "http://127.0.0.1:1/mcp", prompt, ".")
    # A Windows .cmd launcher drops everything after a line break in an argument.
    assert not any("\n" in part for part in command)
    assert prompt not in command
    if client == "codex":
        assert command[-2:] == ["--", "-"]
    native = client_command("claude", "model", "u", prompt, ".", native=True)
    assert native[-1] == prompt


def test_client_process_delivers_the_whole_prompt():
    prompt = Maze(8, 0, doors(1)).prompt()
    event = _echoed([sys.executable, "-c", ECHO_STDIN], prompt)
    assert event["text"] == prompt


@pytest.mark.skipif(os.name != "nt", reason="npm .cmd launchers exist on Windows")
def test_prompt_survives_a_cmd_launcher(tmp_path):
    script = tmp_path / "echo_stdin.py"
    script.write_text(ECHO_STDIN, encoding="utf-8")
    launcher = tmp_path / "client.cmd"
    launcher.write_text(f'@ECHO off\r\n"{sys.executable}" "{script}" %*\r\n')
    prompt = Maze(8, 0, doors(1)).prompt()
    event = _echoed([str(launcher), "--model", "sonnet"], prompt)
    assert event["text"] == prompt
    # The bug this guards against: an argument loses all but its first line.
    first_line_only = _echoed([str(launcher), "--", prompt], None)
    assert first_line_only["args"][-1] == prompt.splitlines()[0]


PARALLEL_CLIENT = """
import asyncio, json, sys
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

url, directions = sys.argv[1:]
first, second = json.loads(directions)
print(json.dumps({"type": "system", "subtype": "init", "tools": ["mcp__maze__move"]}), flush=True)

def call(direction):
    print(json.dumps({"type": "assistant", "message": {"id": "msg_1", "content": [
        {"type": "tool_use", "name": "mcp__maze__move", "input": {"direction": direction}}
    ]}}), flush=True)

async def main():
    async with streamable_http_client(url) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            call(first)
            call(second)
            results = await asyncio.gather(
                session.call_tool("move", {"direction": first}),
                session.call_tool("move", {"direction": second}),
            )
            print(json.dumps({"type": "test.results", "results": [
                json.loads(r.content[0].text) for r in results
            ]}), flush=True)

asyncio.run(main())
print(json.dumps({"type": "result", "is_error": False, "usage": {"input_tokens": 1, "output_tokens": 1}}))
"""


def test_runner_refuses_moves_sent_in_the_same_turn(monkeypatch, tmp_path):
    pytest.importorskip("mcp")
    from minigrid.mazes import runner

    maze = Maze(8, 0, doors(1))
    first = next(d for d in maze.directions if maze.opening(maze.start, d))
    monkeypatch.setattr(
        runner,
        "client_command",
        lambda _client, _model, url, _prompt, _cwd, **_: [
            sys.executable,
            "-c",
            PARALLEL_CLIENT,
            url,
            json.dumps([first, first]),
        ],
    )
    events = []
    runner.play("claude", "script", maze, str(tmp_path), dict(os.environ), None, events.append)
    assert maze.attempts == 1
    assert [e["type"] for e in events if e["type"].startswith("maze.move")] == [
        "maze.move",
        "maze.move_refused",
    ]
    refused = next(e for e in events if e["type"] == "maze.move_refused")
    assert refused["refused"] and "one move" in refused["message"].lower()


CODEX_CLIENT = """
import asyncio, json, sys
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

url, directions, together = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3] == "1"

def item(kind, number, direction):
    print(json.dumps({"type": kind, "item": {
        "id": f"item_{number}", "type": "mcp_tool_call", "server": "maze",
        "tool": "move", "arguments": json.dumps({"direction": direction}),
    }}), flush=True)

async def main():
    async with streamable_http_client(url) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            if together:
                for number, direction in enumerate(directions):
                    item("item.started", number, direction)
                await asyncio.gather(*(
                    session.call_tool("move", {"direction": d}) for d in directions
                ))
                for number, direction in enumerate(directions):
                    item("item.completed", number, direction)
            else:
                for number, direction in enumerate(directions):
                    item("item.started", number, direction)
                    await session.call_tool("move", {"direction": direction})
                    item("item.completed", number, direction)

asyncio.run(main())
print(json.dumps({"type": "turn.completed", "usage": {"input_tokens": 1, "output_tokens": 1}}))
"""


@pytest.mark.parametrize("together", [True, False])
def test_codex_moves_sent_at_once_are_refused(monkeypatch, tmp_path, together):
    pytest.importorskip("mcp")
    from minigrid.mazes import runner

    maze = Maze(8, 0, doors(1))
    route = [direction for direction, _ in maze.optimal_moves][:3]
    monkeypatch.setattr(
        runner,
        "client_command",
        lambda _client, _model, url, _prompt, _cwd, **_: [
            sys.executable,
            "-c",
            CODEX_CLIENT,
            url,
            json.dumps(route),
            "1" if together else "0",
        ],
    )
    events = []
    runner.play("codex", "script", maze, str(tmp_path), dict(os.environ), None, events.append)
    kinds = [e["type"] for e in events if e["type"].startswith("maze.move")]
    if together:
        assert maze.attempts == 1
        assert kinds == ["maze.move", "maze.move_refused", "maze.move_refused"]
    else:
        assert maze.attempts == 3
        assert kinds == ["maze.move"] * 3



QUITTING_CLIENT = """
import asyncio, json, sys
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

url, direction = sys.argv[1:]
print(json.dumps({"type": "system", "subtype": "init", "tools": ["mcp__maze__move"]}), flush=True)

async def main():
    async with streamable_http_client(url) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            print(json.dumps({"type": "assistant", "message": {"id": "msg_1", "content": [
                {"type": "tool_use", "name": "mcp__maze__move", "input": {"direction": direction}}
            ]}}), flush=True)
            await session.call_tool("move", {"direction": direction})

asyncio.run(main())
print(json.dumps({"type": "result", "is_error": False, "usage": {"input_tokens": 1, "output_tokens": 1}}))
"""


def test_a_model_that_stops_early_gave_up(monkeypatch, tmp_path):
    pytest.importorskip("mcp")
    from minigrid.mazes import runner

    maze = Maze(8, 0)
    first = maze.optimal_moves[0][0]
    monkeypatch.setattr(
        runner,
        "client_command",
        lambda _client, _model, url, _prompt, _cwd, **_: [
            sys.executable, "-c", QUITTING_CLIENT, url, first,
        ],
    )
    result = runner.play("claude", "script", maze, str(tmp_path), dict(os.environ), None, None)
    assert result.outcome == "gave_up" and result.attempts == 1
    assert result.outcome in runner.MAZE_OUTCOMES and result.efficiency is None


def test_prompt_says_no_one_will_answer():
    for dims in (2, 3):
        assert "No one will answer questions" in Maze(4, 0, dims=dims).prompt()
