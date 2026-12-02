"""3D runs through the shared recording, replay check, renderer, and runs tool."""

from __future__ import annotations

import json
import os
import shutil
import sys
from dataclasses import replace

import pytest

from minigrid.maze3d.environment import Maze3D
from minigrid.mazes import constraints as registry
from minigrid.mazes import legacy
from minigrid.mazes.maze import Maze
from minigrid.mazes.recording import MazeRun, ReplayError, verify
from tests.test_maze3d import route
from tests.test_mazes import blocked_first, play_events, recorder_for

render = pytest.importorskip("minigrid.mazes.render")


def record_cube(tmp_path, size=3, seed=0, constraints=()):
    maze = Maze(size, seed, registry.parse(list(constraints)), dims=3)
    directions = blocked_first(
        Maze(size, seed, registry.parse(list(constraints)), dims=3)
    )
    return play_events(maze, directions, recorder_for(tmp_path))


def legacy_run(size=3, seed=0) -> dict:
    """A run file in the first 3D benchmark's format."""
    maze = Maze3D(size, seed)
    moves = []
    for t, direction in enumerate(["north", *route(Maze3D(size, seed))], start=1):
        moved = maze.move(direction)
        moves.append(
            {
                "attempt": maze.attempts,
                "direction": direction,
                "position": list(maze.position),
                "blocked": not moved,
                "outcome": maze.outcome,
                "t": float(t),
            }
        )
    return {
        "format": "minigrid.maze3d.run",
        "version": 1,
        "client": "claude",
        "model": "sonnet",
        "started_at": "2026-12-01T19:36:22+00:00",
        "outcome": "goal",
        "detail": None,
        "metrics": {"attempts": maze.attempts, "wall_hits": 1, "reversals": 0},
        "maze": {
            "kind": "maze3d",
            "size": size,
            "seed": seed,
            "start": [0, 0, 0],
            "goal": [size - 1] * 3,
            "shortest_path": maze.shortest_path,
            "max_moves": maze.max_moves,
            "edges": [list(edge) for edge in maze.open_edges()],
        },
        "prompt": Maze3D(size, seed).prompt(),
        "moves": moves,
        "messages": [
            {"t": 1.5, "after_attempt": 1, "kind": "text", "text": "That was a wall."}
        ],
    }


# ---- recording and replay -------------------------------------------------------


def test_cube_run_is_recorded_in_the_shared_format(tmp_path):
    path = record_cube(tmp_path)
    assert path.parent.parent.name == "claude-script"
    assert path.parent.name.endswith("-3d-size3-seed0")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["format"] == "minigrid.mazes.run" and data["version"] == 2
    assert data["maze"]["dims"] == 3 and data["maze"]["label"] == "3d"
    record = MazeRun.load(path)
    check = verify(record)
    assert check.maze_outcome == "goal" and check.generator_matches
    assert record.moves[0].observation["blocked"]
    assert set(record.moves[0].observation["wall_distances"]) == {
        "north",
        "south",
        "east",
        "west",
        "up",
        "down",
    }


def test_tampered_cube_runs_are_refused(tmp_path):
    record = MazeRun.load(record_cube(tmp_path))
    record.moves[1].observation["position"] = [2, 2, 2]
    with pytest.raises(ReplayError, match="Move 2 .*position"):
        verify(record)
    record = MazeRun.load(record_cube(tmp_path))
    record.edges.pop()
    with pytest.raises(ReplayError, match="stored maze is invalid"):
        verify(record)


def test_doors_work_in_3d_on_one_floor(tmp_path):
    maze = Maze(5, 1, registry.parse("doors_keys"), dims=3)
    (pair,) = maze.constraints[0].pairs
    assert maze.is_flat(pair.door) and maze.label == "3d-doors_keys"
    assert maze.shortest_path > Maze(5, 1, dims=3).shortest_path
    assert "locked doors" in maze.prompt() and "[x, y, z]" in maze.prompt()
    path = record_cube(tmp_path, size=5, seed=1, constraints=["doors_keys"])
    assert verify(MazeRun.load(path)).maze_outcome == "goal"


# ---- timing ---------------------------------------------------------------------


def test_fixed_timeline_holds_captions(tmp_path):
    record = MazeRun.load(record_cube(tmp_path))
    record.messages = legacy.convert(legacy_run()).messages
    n = len(record.moves)
    plain = render.build_timeline(record, "fixed", step_seconds=0.5)
    assert [beat.k for beat in plain.beats] == list(range(n + 1))
    assert plain.total == pytest.approx(render.INTRO + 0.5 * n + render.OUTRO)
    captioned = render.build_timeline(record, "fixed", step_seconds=0.5, captions=True)
    hold = render.reading_time(record.messages[0].text)
    assert captioned.total == pytest.approx(plain.total + hold)
    assert captioned.at(captioned.total).caption == 0


def test_real_timeline_caps_pauses(tmp_path):
    record = MazeRun.load(record_cube(tmp_path))
    for index in range(1, len(record.moves)):
        record.moves[index] = replace(record.moves[index], t=record.moves[index].t + 60)
    timeline = render.build_timeline(record, "real", max_pause=2.0, speed=2.0)
    starts = [beat.start for beat in timeline.beats[1:]]
    assert max(b - a for a, b in zip(starts, starts[1:])) == pytest.approx(1.0)
    assert timeline.beats[-1].k == len(record.moves)


# ---- rendering ------------------------------------------------------------------


@pytest.mark.parametrize("style", ["live", "floors", "cube"])
def test_render_cube_as_gif_png_and_mp4(tmp_path, style):
    from PIL import Image

    run = record_cube(tmp_path)
    moves = len(MazeRun.load(run).moves)
    assert render.main([str(run.parent), "--style", style, "--format", "gif"]) == 0
    with Image.open(run.parent / f"{style}.gif") as image:
        if style == "floors":
            assert image.n_frames == moves + 1
        else:
            # The live and cube views orbit, so frames change between moves too.
            assert image.n_frames > moves + 1
        assert image.size == render.DEFAULT_SIZES[style]
    assert render.main([str(run), "--style", style, "--format", "png"]) == 0
    assert (run.parent / f"{style}.png").exists()

    pytest.importorskip("imageio_ffmpeg")
    mp4 = tmp_path / f"{style}.mp4"
    args = [str(run), "--out", str(mp4), "--style", style, "--fps", "10"]
    assert render.main([*args, "--timing", "real", "--speed", "4"]) == 0
    assert mp4.stat().st_size > 0


def test_render_3d_doors_and_compare(tmp_path):
    from PIL import Image

    doors = record_cube(tmp_path, size=5, seed=1, constraints=["doors_keys"])
    plain = record_cube(tmp_path, size=5, seed=1)
    assert render.main([str(doors.parent), "--style", "floors", "--format", "png"]) == 0
    args = [str(doors.parent), "--compare", str(plain.parent), "--style", "floors"]
    assert render.main([*args, "--format", "png", "--size", "640x400"]) == 0
    (made,) = (tmp_path / "comparisons").iterdir()
    with Image.open(made) as image:
        assert image.size == (2 * 640 + 6, 400)


def test_render_refuses_a_mismatched_run(tmp_path, capsys):
    run = record_cube(tmp_path)
    data = json.loads(run.read_text(encoding="utf-8"))
    data["moves"][1]["observation"]["position"] = [0, 2, 0]
    run.write_text(json.dumps(data), encoding="utf-8")
    out = tmp_path / "clip.gif"
    assert render.main([str(run), "--out", str(out)]) == 1
    assert not out.exists()
    assert "Refusing to render" in capsys.readouterr().err
    assert render.main([str(run), "--check"]) == 1


# ---- older 3D runs ---------------------------------------------------------------


def test_first_benchmark_runs_convert_after_a_full_check():
    data = legacy_run()
    record = legacy.convert(data)
    assert record.dims == 3 and record.label == "3d"
    assert record.prompt == data["prompt"]
    assert verify(record).maze_outcome == "goal"
    assert record.messages[0].text == "That was a wall."

    data["moves"][1]["position"] = [2, 2, 2]
    with pytest.raises(ReplayError, match="Move 2"):
        legacy.convert(data)


def test_render_reads_first_benchmark_runs(tmp_path, capsys):
    folder = tmp_path / "claude-sonnet" / "20261201-193622-size3-seed0"
    folder.mkdir(parents=True)
    (folder / "run.json").write_text(json.dumps(legacy_run()), encoding="utf-8")
    assert render.main([str(folder), "--check"]) == 0
    assert "older 3D format" in capsys.readouterr().err


def test_organize_converts_renames_and_is_idempotent(tmp_path, capsys):
    from minigrid.mazes import runs

    folder = tmp_path / "claude-sonnet" / "20261201-193622-size3-seed0"
    folder.mkdir(parents=True)
    (folder / "run.json").write_text(json.dumps(legacy_run()), encoding="utf-8")
    (folder / "live.mp4").write_bytes(b"video")
    (tmp_path / "loose.json").write_text(
        json.dumps(legacy_run(seed=1)), encoding="utf-8"
    )
    shutil.copy(folder / "run.json", tmp_path / "unchanged-notes.txt")

    assert runs.main(["organize", str(tmp_path)]) == 0
    renamed = tmp_path / "claude-sonnet" / "20261201-193622-3d-size3-seed0"
    assert not folder.exists() and (renamed / "live.mp4").exists()
    assert json.loads((renamed / "run.v1.json").read_text())["format"] == (
        "minigrid.maze3d.run"
    )
    assert verify(MazeRun.load(renamed / "run.json")).maze_outcome == "goal"
    assert not (tmp_path / "loose.json").exists()
    assert (tmp_path / "claude-sonnet" / "20261201-193622-3d-size3-seed1").is_dir()
    index = (tmp_path / "index.csv").read_text(encoding="utf-8")
    assert index.count("claude-sonnet/20261201-193622-3d-size3-seed") == 2

    capsys.readouterr()
    assert runs.main(["organize", str(tmp_path)]) == 0
    assert "already up to date" in capsys.readouterr().out
    assert runs.main(["list", str(tmp_path)]) == 0
    assert "3d-size3-seed0" in capsys.readouterr().out


# ---- end to end through the real runner ------------------------------------------


def test_runner_cube_episode_is_recorded_and_replays(monkeypatch, tmp_path):
    pytest.importorskip("mcp")
    from minigrid.mazes import runner
    from minigrid.mazes.recording import MazeRecorder
    from tests.test_maze3d_runner import SCRIPTED_CLIENT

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
    recorder = MazeRecorder(tmp_path / "runs")
    result = runner.play(
        "claude",
        "script",
        Maze3D(2, 0),
        str(tmp_path),
        dict(os.environ),
        None,
        recorder,
    )
    assert result.outcome == "goal", result.detail
    assert result.maze == "3d"
    path = recorder({"type": "maze.episode_finished", **json.loads(result.to_json())})
    record = MazeRun.load(path)
    assert record.dims == 3
    assert [move.direction for move in record.moves] == directions
    assert verify(record).maze_outcome == "goal"
