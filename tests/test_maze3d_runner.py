from __future__ import annotations

import json
import os
import sys
from dataclasses import replace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pygame
import pytest

from minigrid.maze3d.environment import Maze3D
from minigrid.maze3d.viewer import MazeViewer
from minigrid.mazes import clients
from minigrid.mazes.audit import print_audit
from minigrid.mazes.clients import TOOL_NAME
from tests.test_maze3d import route

pytest.importorskip("mcp")

from minigrid.mazes import runner  # noqa: E402

SCRIPTED_CLIENT = """
import asyncio
import json
import sys
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

url, directions = sys.argv[1:]
print(json.dumps({"type": "system", "subtype": "init", "tools": ["mcp__maze__move"]}), flush=True)

async def main():
    await asyncio.sleep(0.12)
    async with streamable_http_client(url) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools
            assert [tool.name for tool in tools] == ["move"]
            assert set(tools[0].inputSchema["properties"]["direction"]["enum"]) == {
                "north", "south", "east", "west", "up", "down"
            }
            for index, direction in enumerate(json.loads(directions)):
                print(json.dumps({"type": "assistant", "message": {"content": [
                    {"type": "tool_use", "name": "mcp__maze__move", "input": {"direction": direction}}
                ]}}), flush=True)
                result = await session.call_tool("move", {"direction": direction})
                assert not result.isError
                observation = json.loads(result.content[0].text)
                assert set(observation) == {"position", "goal", "wall_distances", "blocked", "outcome"}
                assert observation["blocked"] == (index == 0)
            assert observation["position"] == observation["goal"]
            assert observation["outcome"] == "goal"

asyncio.run(main())
print(json.dumps({"type": "result", "is_error": False, "usage": {"input_tokens": 10,
    "cache_creation_input_tokens": 20, "cache_read_input_tokens": 30, "output_tokens": 5}}))
"""


def test_live_viewer_follows_mcp_moves(monkeypatch, tmp_path):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    directions = ["north", *route(Maze3D(2, 0))]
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
    rendered = []
    ticks = []
    events = []
    with MazeViewer() as viewer:
        show = viewer.show
        tick = viewer.tick

        def record_frame(maze, model, status):
            rendered.append((maze.attempts, maze.position[2], maze.last_blocked))
            show(maze, model, status)

        def record_tick():
            ticks.append(len(rendered))
            return tick()

        monkeypatch.setattr(viewer, "show", record_frame)
        monkeypatch.setattr(viewer, "tick", record_tick)
        result = runner.play(
            "claude",
            "script",
            Maze3D(2, 0),
            str(tmp_path),
            dict(os.environ),
            viewer,
            events.append,
        )
    assert result.outcome == "goal", result.detail
    assert result.attempts == len(directions)
    assert result.wall_hits == 1
    assert result.input_tokens == 60
    assert result.cached_input_tokens == 30
    assert result.output_tokens == 5
    assert ticks.count(1) >= 3
    assert rendered[0] == (0, 0, False)
    assert rendered[1] == (1, 0, True)
    assert rendered[-1] == (len(directions), 1, False)
    calls = [
        event["message"]["content"][0]["input"]["direction"]
        for event in events
        if event["type"] == "assistant"
    ]
    moves = [event for event in events if event["type"] == "maze.move"]
    assert calls == [event["direction"] for event in moves] == directions
    assert moves[0]["blocked"]
    assert moves[-1]["outcome"] == "goal"


def test_audit_uses_stderr_and_preserves_raw_events(capsys):
    event = {
        "type": "item.started",
        "item": {
            "type": "mcp_tool_call",
            "server": "maze",
            "tool": "move",
            "arguments": {"direction": "up"},
        },
    }
    print_audit("codex", event)
    print_audit("codex", event, raw=True)
    output = capsys.readouterr()
    assert not output.out
    summary, raw = output.err.splitlines()
    assert summary == '[Codex CLI] call maze.move {"direction": "up"}'
    assert json.loads(raw) == event


def test_audit_displays_codex_session_and_reasoning_summary(capsys):
    print_audit("codex", {"type": "thread.started", "thread_id": "test-thread"})
    print_audit(
        "codex",
        {
            "type": "item.completed",
            "item": {"type": "reasoning", "text": "Look for an open passage."},
        },
    )
    output = capsys.readouterr()
    assert "[Codex CLI] Session test-thread" in output.err
    assert "Reasoning summary\nLook for an open passage." in output.err


def test_codex_reasoning_summary_is_opt_in(monkeypatch, tmp_path):
    from types import SimpleNamespace

    catalog = {"models": [{"slug": "test-model", "default_reasoning_summary": "none"}]}
    monkeypatch.setattr(
        clients.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(stdout=json.dumps(catalog)),
    )
    output = tmp_path / clients.CATALOG
    clients.configure_codex_model("test-model", str(tmp_path), {})
    assert (
        json.loads(output.read_text())["models"][0]["default_reasoning_summary"]
        == "none"
    )
    clients.configure_codex_model("test-model", str(tmp_path), {}, show_reasoning=True)
    entry = json.loads(output.read_text())["models"][0]
    assert entry["default_reasoning_summary"] == "detailed"
    assert entry["shell_type"] == "disabled"
    assert entry["tool_mode"] == "direct"


def test_window_close_interrupts_wait(monkeypatch, tmp_path):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setattr(
        runner,
        "client_command",
        lambda *_, **__: [sys.executable, "-c", "import time; time.sleep(20)"],
    )
    with MazeViewer() as viewer:
        pygame.event.post(pygame.event.Event(pygame.QUIT))
        result = runner.play(
            "claude", "script", Maze3D(2, 0), str(tmp_path), dict(os.environ), viewer
        )
    assert result.outcome == "cancelled"
    assert result.attempts == 0


def test_protocol_errors_are_separate_from_maze_failures():
    report = runner.ClientReport()
    report.accept_event(
        "claude", {"type": "system", "subtype": "init", "tools": [TOOL_NAME, "Bash"]}
    )
    assert report.outcome == "tool_protocol_error"

    report = runner.ClientReport()
    report.accept_event(
        "codex",
        {"type": "turn.failed", "error": {"message": "context_length_exceeded"}},
    )
    assert report.outcome == "context_limit"


def test_codex_preflight_checks_tools_in_additional_input(monkeypatch, tmp_path):
    tools = [
        {
            "type": "namespace",
            "name": "mcp__maze",
            "tools": [{"type": "function", "name": "move"}],
        }
    ]

    def emit_tool_request(command, **kwargs):
        base = next(
            arg
            for arg in command
            if arg.startswith("model_providers.maze_probe.base_url")
        )
        url = json.loads(base.split("=", 1)[1]) + "/responses"
        payload = json.dumps({"input": [{"type": "additional_tools", "tools": tools}]})
        with pytest.raises(HTTPError, match="400"):
            urlopen(Request(url, data=payload.encode()), timeout=5)

    monkeypatch.setattr(clients.subprocess, "run", emit_tool_request)
    clients.verify_codex_tools("test", "http://127.0.0.1/unused", str(tmp_path), {})
    tools.append({"type": "custom", "name": "exec"})
    with pytest.raises(RuntimeError, match="It exposes exec"):
        clients.verify_codex_tools("test", "http://127.0.0.1/unused", str(tmp_path), {})


def test_full_evaluation_stops_only_at_first_completed_zero_size():
    episode = runner.Episode(
        "codex", "script", 5, 0, "goal", 10, 0, 0, 7, None, None, None, None
    )
    records = []
    summaries = []

    def run(size, seed):
        outcome = "goal" if size == 5 and seed == 0 else "visit_limit"
        return replace(episode, size=size, seed=seed, outcome=outcome)

    full_3d = (range(5, 16), lambda _size: range(5))
    status = runner.evaluate(
        run, records.append, lambda *args: summaries.append(args), *full_3d
    )
    assert status == 0
    assert len(records) == 10
    assert summaries == [(5, 1, 5, 0.7), (6, 0, 5, None)]

    records.clear()
    summaries.clear()
    status = runner.evaluate(
        lambda size, seed: (
            run(size, seed) if seed == 0 else replace(episode, outcome="api_error")
        ),
        records.append,
        lambda *args: summaries.append(args),
        *full_3d,
    )
    assert status == 1
    assert len(records) == 2
    assert summaries == [(5, 1, 1, 0.7)]


def test_dragging_the_mouse_turns_the_cube(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    with MazeViewer() as viewer:
        viewer.show(Maze3D(3, 0), "script", "Running")
        yaw, pitch = viewer.yaw, viewer.pitch
        for event in (
            pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(800, 400)),
            pygame.event.Event(
                pygame.MOUSEMOTION, rel=(-50, 20), pos=(750, 420), buttons=(1, 0, 0)
            ),
            pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=(750, 420)),
            pygame.event.Event(
                pygame.MOUSEMOTION, rel=(-50, 20), pos=(700, 440), buttons=(0, 0, 0)
            ),
        ):
            pygame.event.post(event)
        assert viewer.tick()
        # Only the motion while the button was held turns the cube.
        assert viewer.yaw == pytest.approx((yaw + 20) % 360)
        assert viewer.pitch == pytest.approx(pitch + 6)
