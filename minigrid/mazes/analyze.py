"""Analyze saved runs: per-run metrics, per-model summaries, and a model × maze table.

    python -m minigrid.mazes.analyze                                  # every run in runs/
    python -m minigrid.mazes.analyze --since 2026-12-02T20:50         # runs started after this (UTC)
    python -m minigrid.mazes.analyze --model claude-haiku-5-5 --csv haiku.csv

Every run is rebuilt from its ``run.json``, so the metrics below come from the
maze itself and the moves the model made:

- ``wasted_moves``: attempts minus the optimal number of moves (also for unsolved runs).
- ``unique_cells`` and ``coverage``: distinct cells visited, and their share of the maze.
- ``revisits``: moves that ended in a cell visited before; ``max_visits`` to one cell.
- ``dead_ends``: distinct dead ends (cells with one passage, not the start or goal) entered.
- ``refused``: moves refused because the model sent several in one turn.
- ``floor_changes`` and ``optimal_floor_changes`` (3D): moves up or down.
- ``trap_avoidances``: moves made next to a trap that did not step into it.
- ``first_door_seen`` and ``first_key`` (doors): the attempts at which the model first
  stood next to a door and first held a key; ``key_before_door`` says it planned ahead.
- tokens and seconds per attempt.

Runs whose outcome is not decided in the maze (client errors, cancelled runs)
are listed in the CSV but left out of the summaries.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from minigrid.mazes.catalog import find_runs
from minigrid.mazes.recording import MazeRun, ReplayError
from minigrid.mazes.runner import MAZE_OUTCOMES

COLUMNS = (
    "started_at", "client", "model", "maze", "size", "seed", "outcome", "solved",
    "attempts", "shortest_path", "efficiency", "wasted_moves", "wall_hits",
    "reversals", "refused", "unique_cells", "coverage", "revisits", "max_visits",
    "dead_ends", "dead_ends_total", "floor_changes", "optimal_floor_changes",
    "trap_avoidances", "fell_in", "door_bumps", "first_door_seen", "first_key",
    "key_before_door", "slides", "duration_s", "seconds_per_attempt",
    "input_tokens", "cached_input_tokens", "output_tokens",
    "input_tokens_per_attempt", "output_tokens_per_attempt", "folder",
)  # fmt: skip


@dataclass
class Skipped:
    folder: str
    reason: str


def _time(text: str) -> datetime:
    value = datetime.fromisoformat(text)
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def maze_name(record: MazeRun) -> str:
    """The maze label with its dimensions, such as ``2d-traps6 10×10``."""
    return f"{record.label} {'×'.join([str(record.size)] * record.dims)}"


def _per(value, attempts: int, digits: int):
    return round(value / attempts, digits) if value is not None and attempts else None


def analyze_run(record: MazeRun, folder: Path) -> dict:
    """Every metric for one run."""
    maze = record.build()
    route = maze.optimal_route()
    cells = [tuple(maze.start)] + [m.position for m in record.moves]
    total = record.size**record.dims
    special = {tuple(maze.start), tuple(maze.goal)}
    dead = {
        cell
        for cell in _all_cells(record.size, record.dims)
        if cell not in special
        and sum(maze.opening(cell, d) is not None for d in maze.directions) == 1
    }
    moved = [
        (before, after)
        for before, after in zip(cells, cells[1:])
        if before != after
    ]
    # A blocked move stays put, so only moves that entered a cell are visits.
    visits = Counter([cells[0], *(after for _, after in moved)])
    seen: set = {cells[0]}
    revisits = 0
    for _, after in moved:
        if after in seen:
            revisits += 1
        seen.add(after)

    observations = [m.observation for m in record.moves]
    # What the model saw before each move: the prompt's start, then each result.
    before = [_initial(record)] + observations[:-1]
    trap_avoidances = sum(
        1
        for seen_obs, move in zip(before, record.moves)
        if seen_obs.get("traps") and move.direction not in seen_obs["traps"]
    )
    first_door = next(
        (m.attempt for m in record.moves if m.observation.get("doors")), None
    )
    first_key = next(
        (m.attempt for m in record.moves if m.observation.get("carrying")), None
    )
    extra = record.metrics.get("extra") or {}
    attempts = record.metrics.get("attempts", len(record.moves))
    duration = round(record.duration, 1)
    floor = (
        (lambda path: sum(a[2] != b[2] for a, b in zip(path, path[1:])))
        if record.dims == 3
        else None
    )
    solved = record.outcome == "goal"
    efficiency = record.shortest_path / attempts if solved and attempts else None
    return {
        "started_at": record.started_at,
        "client": record.client,
        "model": record.model,
        "maze": maze_name(record),
        "size": record.size,
        "seed": record.seed,
        "outcome": record.outcome,
        "solved": solved,
        "attempts": attempts,
        "shortest_path": record.shortest_path,
        "efficiency": round(efficiency, 4) if efficiency is not None else None,
        "wasted_moves": attempts - record.shortest_path,
        "wall_hits": record.metrics.get("wall_hits"),
        "reversals": record.metrics.get("reversals"),
        "refused": _refused(folder),
        "unique_cells": len(visits),
        "coverage": round(len(visits) / total, 3),
        "revisits": revisits,
        "max_visits": max(visits.values()),
        "dead_ends": len(dead & set(visits)),
        "dead_ends_total": len(dead),
        "floor_changes": floor(cells) if floor else None,
        "optimal_floor_changes": floor([tuple(c) for c in route]) if floor else None,
        "trap_avoidances": trap_avoidances if "traps" in extra else None,
        "fell_in": extra.get("fell_in"),
        "door_bumps": extra.get("door_bumps"),
        "first_door_seen": first_door,
        "first_key": first_key,
        "key_before_door": (
            None
            if first_key is None and first_door is None
            else first_key is not None and (first_door is None or first_key < first_door)
        ),
        "slides": extra.get("slides"),
        "duration_s": duration,
        "seconds_per_attempt": _per(duration, attempts, 2),
        "input_tokens": record.metrics.get("input_tokens"),
        "cached_input_tokens": record.metrics.get("cached_input_tokens"),
        "output_tokens": record.metrics.get("output_tokens"),
        "input_tokens_per_attempt": _per(record.metrics.get("input_tokens"), attempts, 0),
        "output_tokens_per_attempt": _per(record.metrics.get("output_tokens"), attempts, 1),
        "folder": folder.as_posix(),
    }


def _all_cells(size: int, dims: int):
    if dims == 2:
        return ((x, y) for x in range(size) for y in range(size))
    return ((x, y, z) for x in range(size) for y in range(size) for z in range(size))


def _initial(record: MazeRun) -> dict:
    """The starting observation, which the prompt ends with."""
    _, _, text = record.prompt.rpartition("Initial observation:\n")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {}


def _refused(folder: Path) -> int | None:
    events = folder / "events.jsonl"
    if not events.exists():
        return None
    with events.open(encoding="utf-8") as stream:
        return sum('"maze.move_refused"' in line for line in stream)


def collect(
    root: Path, since: datetime | None = None, models: list[str] | None = None
) -> tuple[list[dict], list[Skipped]]:
    rows, skipped = [], []
    for run_file in find_runs(root):
        folder = run_file.parent
        name = folder.relative_to(root).as_posix()
        try:
            record = MazeRun.load(run_file)
        except (ReplayError, KeyError, TypeError, ValueError) as error:
            skipped.append(Skipped(name, f"cannot load: {error}"))
            continue
        if since is not None and _time(record.started_at) < since:
            continue
        if models and record.model not in models and folder.parent.name not in models:
            continue
        try:
            row = analyze_run(record, folder)
        except (ReplayError, ValueError, RuntimeError) as error:
            skipped.append(Skipped(name, f"cannot rebuild: {error}"))
            continue
        row["folder"] = name
        rows.append(row)
    rows.sort(key=lambda row: row["started_at"] or "")
    return rows, skipped


def _mean(values, digits: int = 2):
    values = [v for v in values if v is not None]
    return round(mean(values), digits) if values else None


def summarize(rows: list[dict]) -> list[dict]:
    """One line per model, over runs decided in the maze."""
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["client"], row["model"])].append(row)
    summary = []
    for (client, model), runs in sorted(groups.items()):
        played = [r for r in runs if r["outcome"] in MAZE_OUTCOMES]
        solved = [r for r in played if r["solved"]]
        outcomes = Counter(r["outcome"] for r in played)
        tokens = sum(r["input_tokens"] or 0 for r in played)
        summary.append(
            {
                "client": client,
                "model": model,
                "runs": len(played),
                "errors": len(runs) - len(played),
                "solved": len(solved),
                "solve_rate": round(len(solved) / len(played), 3) if played else None,
                "efficiency": _mean([r["efficiency"] for r in solved], 3),
                "gave_up": outcomes["gave_up"],
                "trap": outcomes["trap"],
                "limits": outcomes["visit_limit"] + outcomes["move_limit"],
                "wasted_moves": _mean([r["wasted_moves"] for r in played], 1),
                "coverage": _mean([r["coverage"] for r in played], 3),
                "revisits": _mean([r["revisits"] for r in played], 1),
                "refused": sum(r["refused"] or 0 for r in played),
                "minutes": round(sum(r["duration_s"] or 0 for r in played) / 60, 1),
                "input_tokens": tokens,
                "input_tokens_per_solve": round(tokens / len(solved)) if solved else None,
                "output_tokens": sum(r["output_tokens"] or 0 for r in played),
            }
        )
    return summary


def pivot(rows: list[dict]) -> tuple[list[str], list[str], dict]:
    """Model × maze cells: solved/played and mean efficiency of the solves."""
    models = sorted({row["model"] for row in rows})
    mazes = sorted({row["maze"] for row in rows}, key=lambda m: (m[:2], m))
    cells: dict[tuple[str, str], str] = {}
    for maze in mazes:
        for model in models:
            runs = [
                r
                for r in rows
                if r["maze"] == maze and r["model"] == model and r["outcome"] in MAZE_OUTCOMES
            ]
            if not runs:
                continue
            solved = [r for r in runs if r["solved"]]
            eff = _mean([r["efficiency"] for r in solved])
            cells[maze, model] = f"{len(solved)}/{len(runs)}" + (
                f" {eff:.2f}" if eff is not None else ""
            )
    return models, mazes, cells


def _table(headers: list[str], lines: list[list]) -> str:
    text = [[("-" if v is None else str(v)) for v in line] for line in lines]
    widths = [max(len(h), *(len(t[i]) for t in text)) if text else len(h) for i, h in enumerate(headers)]
    out = ["  ".join(h.ljust(w) for h, w in zip(headers, widths))]
    out.append("  ".join("-" * w for w in widths))
    out += ["  ".join(v.ljust(w) for v, w in zip(t, widths)) for t in text]
    return "\n".join(out)


def report(rows: list[dict], skipped: list[Skipped]) -> str:
    parts = []
    summary = summarize(rows)
    keys = [
        "model", "runs", "solved", "solve_rate", "efficiency", "gave_up", "trap",
        "limits", "wasted_moves", "coverage", "revisits", "refused", "minutes",
        "input_tokens_per_solve", "errors",
    ]  # fmt: skip
    parts.append("Per model (runs decided in the maze; efficiency over solved runs)\n")
    parts.append(_table(keys, [[s[k] for k in keys] for s in summary]))
    models, mazes, cells = pivot(rows)
    parts.append("\n\nModel × maze (solved/played, mean efficiency of solves)\n")
    parts.append(_table(["maze", *models], [[m, *(cells.get((m, x)) for x in models)] for m in mazes]))
    errors = [r for r in rows if r["outcome"] not in MAZE_OUTCOMES]
    if errors:
        parts.append("\n\nLeft out of the summaries (not decided in the maze):\n")
        parts += [f"  {r['folder']}: {r['outcome']}\n" for r in errors]
    if skipped:
        parts.append("\n\nCould not analyze:\n")
        parts += [f"  {s.folder}: {s.reason}\n" for s in skipped]
    return "".join(parts)


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(
        prog="python -m minigrid.mazes.analyze",
        description="Per-run metrics, per-model summaries, and a model × maze table.",
    )
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="Default runs/")
    parser.add_argument(
        "--since",
        type=_time,
        metavar="TIME",
        help="Only runs started at or after this time, such as 2026-12-02T20:50 (UTC "
        "unless an offset is given)",
    )
    parser.add_argument(
        "--model",
        action="append",
        metavar="NAME",
        help="Only this model, by name (claude-haiku-5-5) or folder "
        "(claude-claude-haiku-5-5). Repeat for more",
    )
    parser.add_argument(
        "--csv", type=Path, help="Per-run CSV to write (default <runs>/analysis.csv)"
    )
    args = parser.parse_args(argv)
    rows, skipped = collect(args.runs, args.since, args.model)
    if not rows:
        print("No runs match.", file=sys.stderr)
        return 1
    path = args.csv or args.runs / "analysis.csv"
    write_csv(rows, path)
    print(report(rows, skipped))
    print(f"\n{len(rows)} run(s); per-run metrics written to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
