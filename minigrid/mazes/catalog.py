"""The runs folder, shared by every maze kind.

    runs/
      index.csv                                one row per run, any maze kind
      <client>-<model>/
        <YYYYMMDD-HHMMSS>-<maze>-size<N>-seed<S>/
          run.json                             the replayable record
          events.jsonl                         every audit event of the episode
          *.mp4, *.gif, *.png                  renders
      comparisons/                             side-by-side renders

The index is built from the raw run files, so 3D runs and constraint runs
appear in one table.
"""

from __future__ import annotations

import csv
import json
import re
from datetime import datetime
from pathlib import Path

RUN_FILE = "run.json"
EVENTS_FILE = "events.jsonl"
INDEX_FILE = "index.csv"
COMPARISONS = "comparisons"
MAZE3D_FORMAT = "minigrid.maze3d.run"
MAZES_FORMAT = "minigrid.mazes.run"
INDEX_COLUMNS = (
    "started_at",
    "client",
    "model",
    "maze",
    "constraints",
    "size",
    "seed",
    "outcome",
    "attempts",
    "shortest_path",
    "wall_hits",
    "reversals",
    "efficiency",
    "constraint_metrics",
    "duration_s",
    "input_tokens",
    "cached_input_tokens",
    "output_tokens",
    "folder",
)


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._]+", "-", text).strip("-") or "model"


def model_folder(client: str, model: str) -> str:
    return f"{slug(client)}-{slug(model)}"


def new_episode_dir(root: Path, client: str, model: str, name: str) -> Path:
    """A fresh folder for an episode, numbered if one already exists."""
    parent = Path(root) / model_folder(client, model)
    path, counter = parent / name, 2
    while path.exists():
        path, counter = parent / f"{name}-{counter}", counter + 1
    path.mkdir(parents=True)
    return path


def stamp(started_at: str) -> str:
    return datetime.fromisoformat(started_at).strftime("%Y%m%d-%H%M%S")


def find_runs(root: Path) -> list[Path]:
    """Every run.json under ``root`` in the standard layout, oldest first."""
    return sorted(Path(root).glob(f"*/*/{RUN_FILE}"), key=lambda p: p.parent.name)


def runs_root(run_file: Path) -> Path | None:
    """The runs folder a run.json belongs to, if it sits in the standard layout."""
    run_file = Path(run_file)
    if run_file.name != RUN_FILE:
        return None
    return run_file.parent.parent.parent


def resolve_run(path: Path) -> Path:
    """Accept an episode folder or a run file."""
    path = Path(path)
    return path / RUN_FILE if path.is_dir() else path


def run_format(path: Path) -> str | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8")).get("format")
    except (OSError, json.JSONDecodeError, AttributeError):
        return None


def _duration(data: dict) -> float:
    times = [m.get("t", 0) for m in data.get("moves", [])]
    times += [m.get("t", 0) for m in data.get("messages", [])]
    return round(max(times, default=0.0), 1)


def index_row(data: dict, folder: str) -> dict | None:
    """One index row from a run file of any supported format."""
    kind = data.get("format")
    if kind not in (MAZE3D_FORMAT, MAZES_FORMAT):
        return None
    maze = data.get("maze", {})
    metrics = data.get("metrics") or {}
    efficiency = metrics.get("efficiency")
    extra = metrics.get("extra") or {}
    return {
        "started_at": data.get("started_at"),
        "client": data.get("client"),
        "model": data.get("model"),
        "maze": maze.get("label", "3d") if kind == MAZES_FORMAT else "3d",
        "constraints": ",".join(maze.get("constraints", [])),
        "size": maze.get("size"),
        "seed": maze.get("seed"),
        "outcome": data.get("outcome"),
        "attempts": metrics.get("attempts", len(data.get("moves", []))),
        "shortest_path": maze.get("shortest_path"),
        "wall_hits": metrics.get("wall_hits"),
        "reversals": metrics.get("reversals"),
        "efficiency": round(efficiency, 4) if efficiency is not None else None,
        "constraint_metrics": json.dumps(extra, sort_keys=True) if extra else "",
        "duration_s": _duration(data),
        "input_tokens": metrics.get("input_tokens"),
        "cached_input_tokens": metrics.get("cached_input_tokens"),
        "output_tokens": metrics.get("output_tokens"),
        "folder": folder,
    }


def write_index(root: Path) -> Path:
    """Rebuild ``index.csv`` from every run file under ``root``."""
    root = Path(root)
    rows = []
    for run_file in find_runs(root):
        try:
            data = json.loads(run_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        row = index_row(data, run_file.parent.relative_to(root).as_posix())
        if row is not None:
            rows.append(row)
    rows.sort(key=lambda row: row["started_at"] or "")
    root.mkdir(parents=True, exist_ok=True)
    index = root / INDEX_FILE
    with index.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=INDEX_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return index
