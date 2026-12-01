from __future__ import annotations

import json
import os
import sys
from dataclasses import replace
from itertools import count

import pytest

from minigrid.maze3d.environment import Maze3D
from minigrid.maze3d.recording import (
    Message,
    ReplayError,
    RunRecord,
    RunRecorder,
    generator_matches,
    replay,
    shortest_route,
    verify,
)
from tests.test_maze3d import route


def blocked_direction(maze: Maze3D) -> str:
    return next(
        d for d in ("north", "west", "down") if maze.passage(maze.position, d) is None
    )


def record_episode(tmp_path, size=3, seed=0, directions=None, events=None):
    """Feed the recorder the audit events a real episode would produce."""
    maze = Maze3D(size, seed)
    if directions is None:
        directions = [blocked_direction(maze), *route(Maze3D(size, seed))]
    ticks = count()
    recorder = RunRecorder(tmp_path, clock=lambda: float(next(ticks)))
    recorder(
        {
            "type": "maze.episode_started",
            "client": "claude",
            "model": "script/model",
            "size": size,
            "seed": seed,
            "prompt": "Navigate",
        }
    )
    for event in events or []:
        recorder(event)
    for direction in directions:
        if maze.outcome is not None:
            break
        blocked = not maze.move(direction)
        recorder(
            {
                "type": "maze.move",
                "attempt": maze.attempts,
                "direction": direction,
                **maze.observe(),
                "blocked": blocked,
                "outcome": maze.outcome,
            }
        )
        if maze.attempts == 1:
            recorder(
                {
                    "type": "assistant",
                    "message": {
                        "content": [
                            {"type": "text", "text": "That was a wall. Trying east."},
                            {"type": "tool_use", "name": "mcp__maze__move"},
                        ]
                    },
                }
            )
    path = recorder(
        {
            "type": "maze.episode_finished",
            "outcome": maze.outcome or "api_error",
            "attempts": maze.attempts,
            "wall_hits": maze.wall_hits,
            "reversals": maze.reversals,
            "efficiency": None,
            "detail": None,
        }
    )
    assert path is not None
    return path


def test_edges_rebuild_the_same_maze():
    for size, seed in [(2, 0), (5, 3), (9, 1)]:
        maze = Maze3D(size, seed)
        edges = maze.open_edges()
        assert len(edges) == size**3 - 1
        copy = Maze3D(size, 99, edges=edges)
        assert copy.open_edges() == edges
        assert copy.shortest_path == maze.shortest_path


def test_bad_edges_are_rejected():
    with pytest.raises(ValueError, match="must go"):
        Maze3D(2, 0, edges=[(0, 0, 0, "west")])
    with pytest.raises(ValueError, match="leaves the cube"):
        Maze3D(2, 0, edges=[(1, 0, 0, "east")])
    with pytest.raises(RuntimeError, match="disconnected"):
        Maze3D(2, 0, edges=[(0, 0, 0, "east")])


def test_recorder_writes_a_run_that_verifies(tmp_path):
    path = record_episode(tmp_path)
    assert path.name == "run.json"
    assert path.parent.parent == tmp_path / "claude-script-model"
    assert path.parent.name.endswith("-size3-seed0")
    events = (path.parent / "events.jsonl").read_text(encoding="utf-8").splitlines()
    kinds = [json.loads(line)["type"] for line in events]
    assert kinds[0] == "maze.episode_started"
    assert kinds[-1] == "maze.episode_finished"
    assert "assistant" in kinds and "maze.move" in kinds
    record = RunRecord.load(path)
    check = verify(record)
    assert check.moves == len(record.moves) == record.metrics["attempts"]
    assert check.maze_outcome == record.outcome == "goal"
    assert check.generator_matches
    assert record.moves[0].blocked and not record.moves[1].blocked
    assert [m.t for m in record.moves] == sorted(m.t for m in record.moves)
    assert record.messages == [
        Message(
            t=record.messages[0].t,
            after_attempt=1,
            kind="text",
            text="That was a wall. Trying east.",
        )
    ]
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["maze"]["edges"][0] == list(Maze3D(3, 0).open_edges()[0])
    again = record_episode(tmp_path)
    assert again != path and again.parent.name.startswith(path.parent.name)


def test_index_lists_every_run(tmp_path):
    import csv

    first = record_episode(tmp_path, seed=0)
    second = record_episode(tmp_path, seed=2)
    with (tmp_path / "index.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["folder"] for row in rows] == [
        p.parent.relative_to(tmp_path).as_posix() for p in (first, second)
    ]
    assert rows[0]["outcome"] == "goal"
    assert rows[1]["seed"] == "2"
    assert int(rows[0]["attempts"]) == len(RunRecord.load(first).moves)


def test_organize_moves_flat_run_files(tmp_path, capsys):
    from minigrid.maze3d import runs

    record = RunRecord.load(record_episode(tmp_path / "source"))
    record.save(tmp_path / "old-style-run.json")
    (tmp_path / "notes.json").write_text("{}", encoding="utf-8")
    assert runs.main(["organize", str(tmp_path)]) == 0
    assert not (tmp_path / "old-style-run.json").exists()
    assert (tmp_path / "notes.json").exists()
    moved = list((tmp_path / "claude-script-model").glob("*/run.json"))
    assert len(moved) == 1 and verify(RunRecord.load(moved[0])).moves
    assert runs.main(["list", str(tmp_path)]) == 0
    assert "goal" in capsys.readouterr().out


def test_codex_messages_and_reasoning_are_captured(tmp_path):
    events = [
        {
            "type": "item.completed",
            "item": {"type": "reasoning", "text": "Plan: go up."},
        },
        {
            "type": "item.completed",
            "item": {"type": "agent_message", "text": "Moving."},
        },
        {"type": "item.completed", "item": {"type": "mcp_tool_call", "text": "x"}},
        {"type": "maze.tool_inventory", "tools": ["move"]},
    ]
    record = RunRecord.load(record_episode(tmp_path, events=events))
    kinds = [(m.kind, m.text, m.after_attempt) for m in record.messages]
    assert kinds[:2] == [("reasoning", "Plan: go up.", 0), ("text", "Moving.", 0)]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            lambda r: r.moves.__setitem__(1, replace(r.moves[1], position=(2, 2, 2))),
            "Move 2 .* recorded \\[2, 2, 2\\]",
        ),
        (
            lambda r: r.moves.__setitem__(0, replace(r.moves[0], blocked=False)),
            "Move 1 .* blocked",
        ),
        (
            lambda r: r.moves.__setitem__(2, replace(r.moves[2], attempt=7)),
            "Move 3 is numbered 7",
        ),
        (lambda r: setattr(r, "outcome", "visit_limit"), "Recorded outcome"),
        (lambda r: r.metrics.update(wall_hits=5), "wall_hits"),
        (lambda r: r.edges.pop(), "stored maze is invalid"),
        (lambda r: setattr(r, "shortest_path", 1), "shortest path"),
        (
            lambda r: r.moves.append(replace(r.moves[-1], attempt=len(r.moves) + 1)),
            "after the maze ended",
        ),
    ],
)
def test_tampered_runs_are_refused(tmp_path, change, message):
    record = RunRecord.load(record_episode(tmp_path))
    change(record)
    with pytest.raises(ReplayError, match=message):
        verify(record)


def test_stored_walls_survive_a_generator_change(tmp_path):
    record = RunRecord.load(record_episode(tmp_path, seed=0))
    other = Maze3D(3, 1)
    moved = replace(
        record,
        edges=other.open_edges(),
        shortest_path=other.shortest_path,
        moves=[],
        outcome="api_error",
        metrics={},
    )
    assert not generator_matches(moved)
    assert verify(moved).moves == 0


def test_replay_and_route_follow_the_maze(tmp_path):
    record = RunRecord.load(record_episode(tmp_path))
    positions = [maze.position for maze in replay(record)]
    assert positions[0] == (0, 0, 0)
    assert positions[-1] == record.goal
    path = shortest_route(Maze3D(3, 0))
    assert path[0] == (0, 0, 0) and path[-1] == record.goal
    assert len(path) == record.shortest_path + 1


def test_load_rejects_other_files(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text('{"format": "something-else"}', encoding="utf-8")
    with pytest.raises(ReplayError, match="Not a maze run"):
        RunRecord.load(bad)
    bad.write_text("{", encoding="utf-8")
    with pytest.raises(ReplayError, match="not valid JSON"):
        RunRecord.load(bad)


# ---- rendering ---------------------------------------------------------------

render = pytest.importorskip("minigrid.maze3d.render")


def test_fixed_timeline_holds_captions(tmp_path):
    record = RunRecord.load(record_episode(tmp_path))
    n = len(record.moves)
    plain = render.build_timeline(record, "fixed", step_seconds=0.5)
    assert [beat.k for beat in plain.beats] == list(range(n + 1))
    assert plain.total == pytest.approx(render.INTRO + 0.5 * n + render.OUTRO)
    captioned = render.build_timeline(record, "fixed", step_seconds=0.5, captions=True)
    hold = render.reading_time(record.messages[0].text)
    assert captioned.total == pytest.approx(plain.total + hold)
    assert captioned.at(captioned.total).caption == 0
    assert captioned.at(0.1).caption is None


def test_real_timeline_caps_pauses(tmp_path):
    record = RunRecord.load(record_episode(tmp_path))
    record.moves[1] = replace(record.moves[1], t=record.moves[0].t + 60)
    for index in range(2, len(record.moves)):
        record.moves[index] = replace(record.moves[index], t=record.moves[index].t + 60)
    timeline = render.build_timeline(record, "real", max_pause=2.0, speed=2.0)
    starts = [beat.start for beat in timeline.beats[1:]]  # after the intro hold
    assert max(b - a for a, b in zip(starts, starts[1:])) == pytest.approx(1.0)
    assert timeline.beats[-1].k == len(record.moves)


@pytest.mark.parametrize("style", ["live", "floors"])
def test_render_writes_gif_png_and_mp4(tmp_path, style):
    from PIL import Image

    run = record_episode(tmp_path)
    moves = len(RunRecord.load(run).moves)
    gif = tmp_path / f"{style}.gif"
    assert (
        render.main([str(run), "--out", str(gif), "--style", style, "--captions"]) == 0
    )
    with Image.open(gif) as image:
        assert image.n_frames == moves + 2  # start, each move, the caption
        assert image.size == (
            render.DEFAULT_SIZES[style][0],
            render.DEFAULT_SIZES[style][1] + render.CAPTION_HEIGHT,
        )

    png = tmp_path / f"{style}.png"
    assert render.main([str(run), "--out", str(png), "--style", style]) == 0
    with Image.open(png) as image:
        assert image.size == render.DEFAULT_SIZES[style]

    pytest.importorskip("imageio_ffmpeg")
    mp4 = tmp_path / f"{style}.mp4"
    assert (
        render.main(
            [
                str(run),
                "--out",
                str(mp4),
                "--style",
                style,
                "--fps",
                "10",
                "--timing",
                "real",
                "--speed",
                "4",
            ]
        )
        == 0
    )
    assert mp4.stat().st_size > 0


def test_render_side_by_side(tmp_path):
    from PIL import Image

    first = record_episode(tmp_path, seed=0)
    second = record_episode(tmp_path, seed=2)
    out = tmp_path / "compare.gif"
    assert (
        render.main(
            [
                str(first),
                "--compare",
                str(second),
                "--out",
                str(out),
                "--style",
                "floors",
                "--size",
                "640x400",
            ]
        )
        == 0
    )
    with Image.open(out) as image:
        assert image.size == (2 * 640 + 6, 400)
        frames = image.n_frames
    longest = max(len(RunRecord.load(p).moves) for p in (first, second))
    assert frames == longest + 1


def test_render_defaults_to_the_episode_folder(tmp_path):
    first = record_episode(tmp_path, seed=0)
    second = record_episode(tmp_path, seed=2)
    args = ["--style", "floors", "--format", "png", "--captions"]
    assert render.main([str(first.parent), *args]) == 0
    assert (first.parent / "floors-captions.png").exists()
    assert render.main([str(first.parent), "--compare", str(second), *args]) == 0
    (made,) = (tmp_path / "comparisons").iterdir()
    assert made.name.startswith(f"claude-script-model-{first.parent.name}__vs__")
    assert made.name.endswith("-floors-captions.png")


def test_render_refuses_a_mismatched_run(tmp_path, capsys):
    run = record_episode(tmp_path)
    data = json.loads(run.read_text(encoding="utf-8"))
    data["moves"][1]["position"] = [0, 2, 0]
    run.write_text(json.dumps(data), encoding="utf-8")
    out = tmp_path / "clip.gif"
    assert render.main([str(run), "--out", str(out)]) == 1
    assert not out.exists()
    assert "Refusing to render" in capsys.readouterr().err
    assert render.main([str(run), "--check"]) == 1


# ---- end to end through the real runner -----------------------------------------


def test_runner_episode_is_recorded_and_replays(monkeypatch, tmp_path):
    pytest.importorskip("mcp")
    from minigrid.maze3d import runner
    from tests.test_maze3d_runner import SCRIPTED_CLIENT

    directions = ["north", *route(Maze3D(2, 0))]
    monkeypatch.setattr(
        runner,
        "client_command",
        lambda _client, _model, url, _prompt, _cwd: [
            sys.executable,
            "-c",
            SCRIPTED_CLIENT,
            url,
            json.dumps(directions),
        ],
    )
    recorder = RunRecorder(tmp_path / "runs")
    result = runner.play(
        "claude", "script", 2, 0, str(tmp_path), dict(os.environ), None, recorder
    )
    assert result.outcome == "goal", result.detail
    path = recorder({"type": "maze.episode_finished", **json.loads(result.to_json())})
    record = RunRecord.load(path)
    assert [move.direction for move in record.moves] == directions
    assert verify(record).maze_outcome == "goal"
    assert record.metrics["attempts"] == result.attempts
