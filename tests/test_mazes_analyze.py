from __future__ import annotations

import csv
from datetime import datetime, timezone

from minigrid.mazes import analyze
from minigrid.mazes.constraints import parse
from minigrid.mazes.maze import Maze
from tests.test_mazes import blocked_first, play_events, recorder_for


def record(tmp_path, maze, directions, extra_events=()):
    return play_events(maze, directions, recorder_for(tmp_path), extra_events)


def test_optimal_run_has_no_waste(tmp_path):
    maze = Maze(8, 0)
    record(tmp_path, maze, [d for d, _ in Maze(8, 0).optimal_moves])
    rows, skipped = analyze.collect(tmp_path)
    assert not skipped and len(rows) == 1
    row = rows[0]
    assert row["outcome"] == "goal" and row["solved"]
    assert row["wasted_moves"] == 0 and row["revisits"] == 0 and row["max_visits"] == 1
    assert row["unique_cells"] == row["shortest_path"] + 1
    assert row["maze"] == "2d 8×8"


def test_wall_hit_and_backtrack_are_counted(tmp_path):
    maze = Maze(8, 0)
    route = [d for d, _ in Maze(8, 0).optimal_moves]
    opposite = {"north": "south", "south": "north", "east": "west", "west": "east"}
    # Blocked first move, then one step forward and back before the real route.
    record(tmp_path, maze, [*blocked_first(Maze(8, 0))[:1], route[0], opposite[route[0]], *route])
    row = analyze.collect(tmp_path)[0][0]
    # Back to the start, then the first cell again: two revisits.
    assert row["wasted_moves"] == 3 and row["revisits"] == 2 and row["max_visits"] == 2


def test_3d_floor_changes_match_the_optimal_route(tmp_path):
    maze = Maze(4, 0, dims=3)
    record(tmp_path, maze, [d for d, _ in Maze(4, 0, dims=3).optimal_moves])
    row = analyze.collect(tmp_path)[0][0]
    assert row["floor_changes"] == row["optimal_floor_changes"] > 0
    assert row["maze"] == "3d 4×4×4"


def test_door_run_reports_key_timing(tmp_path):
    maze = Maze(8, 0, parse(["doors_keys"]))
    record(tmp_path, maze, [d for d, _ in Maze(8, 0, parse(["doors_keys"])).optimal_moves])
    row = analyze.collect(tmp_path)[0][0]
    assert row["first_key"] is not None and row["door_bumps"] == 0
    assert row["key_before_door"] is (
        row["first_door_seen"] is None or row["first_key"] < row["first_door_seen"]
    )


def test_summary_pivot_filters_and_csv(tmp_path):
    record(tmp_path, Maze(8, 0), [d for d, _ in Maze(8, 0).optimal_moves])
    record(tmp_path, Maze(8, 1), blocked_first(Maze(8, 1))[:1])  # ends as api_error
    rows, _ = analyze.collect(tmp_path)
    summary = analyze.summarize(rows)[0]
    assert summary["runs"] == 1 and summary["errors"] == 1 and summary["solve_rate"] == 1.0
    models, mazes, cells = analyze.pivot(rows)
    assert cells[("2d 8×8", "script")] == "1/1 1.00"
    text = analyze.report(rows, [])
    assert "Left out of the summaries" in text and "api_error" in text

    later = datetime(2999, 1, 1, tzinfo=timezone.utc)
    assert analyze.collect(tmp_path, since=later)[0] == []
    assert analyze.collect(tmp_path, models=["other"])[0] == []
    assert len(analyze.collect(tmp_path, models=["script"])[0]) == 2

    path = tmp_path / "out" / "analysis.csv"
    analyze.write_csv(rows, path)
    assert len(list(csv.DictReader(path.open(encoding="utf-8")))) == 2
