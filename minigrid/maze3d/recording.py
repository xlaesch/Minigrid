"""Save each episode as a small JSON run file, and check it before replaying.

A run file holds everything needed to animate an episode later without the
model: the maze (size, seed, and a copy of every open passage), the prompt, each
move attempt with its timestamp, the model's messages, and the final result.

``RunRecorder`` builds run files from the same events the runner already sends
to the audit callback, so recording never changes how an episode is played.
``replay`` rebuilds the maze from the stored passages and re-applies the moves
with ``Maze3D.move``. It raises ``ReplayError`` as soon as anything disagrees.
"""

from __future__ import annotations

import json
import re
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic
from typing import Callable, Iterator, Literal, get_args

from minigrid.maze3d.environment import (
    DIRECTIONS,
    Direction,
    Edge,
    Maze3D,
    MazeOutcome,
    Position,
)

FORMAT = "minigrid.maze3d.run"
VERSION = 1
MAZE_OUTCOMES: frozenset[str] = frozenset(get_args(MazeOutcome))
MessageKind = Literal["text", "reasoning"]


class ReplayError(ValueError):
    """The run file does not describe what the maze code would do."""


@dataclass
class Move:
    attempt: int
    direction: Direction
    position: Position
    blocked: bool
    outcome: str | None
    t: float
    """Seconds since the prompt was sent."""


@dataclass
class Message:
    t: float
    after_attempt: int
    """How many move attempts had happened when the message arrived."""
    kind: MessageKind
    text: str


@dataclass
class RunRecord:
    client: str
    model: str
    size: int
    seed: int
    edges: list[Edge]
    goal: Position
    shortest_path: int
    max_moves: int
    prompt: str
    started_at: str
    outcome: str
    detail: str | None = None
    metrics: dict = field(default_factory=dict)
    moves: list[Move] = field(default_factory=list)
    messages: list[Message] = field(default_factory=list)

    @property
    def duration(self) -> float:
        times = [m.t for m in self.moves] + [m.t for m in self.messages]
        return max(times, default=0.0)

    def to_dict(self) -> dict:
        return {
            "format": FORMAT,
            "version": VERSION,
            "client": self.client,
            "model": self.model,
            "started_at": self.started_at,
            "outcome": self.outcome,
            "detail": self.detail,
            "metrics": self.metrics,
            "maze": {
                "kind": "maze3d",
                "size": self.size,
                "seed": self.seed,
                "start": [0, 0, 0],
                "goal": list(self.goal),
                "shortest_path": self.shortest_path,
                "max_moves": self.max_moves,
                "edges": [list(edge) for edge in self.edges],
            },
            "prompt": self.prompt,
            "moves": [
                {**asdict(move), "position": list(move.position)} for move in self.moves
            ],
            "messages": [asdict(message) for message in self.messages],
        }

    @classmethod
    def from_dict(cls, data: dict) -> RunRecord:
        if data.get("format") != FORMAT:
            raise ReplayError("Not a maze run file")
        if data.get("version") != VERSION:
            raise ReplayError(f"Unsupported run file version {data.get('version')}")
        maze = data["maze"]
        if maze.get("kind") != "maze3d":
            raise ReplayError(f"Unsupported maze kind {maze.get('kind')!r}")
        return cls(
            client=data["client"],
            model=data["model"],
            size=maze["size"],
            seed=maze["seed"],
            edges=[(x, y, z, d) for x, y, z, d in maze["edges"]],
            goal=tuple(maze["goal"]),
            shortest_path=maze["shortest_path"],
            max_moves=maze["max_moves"],
            prompt=data["prompt"],
            started_at=data["started_at"],
            outcome=data["outcome"],
            detail=data.get("detail"),
            metrics=data.get("metrics") or {},
            moves=[
                Move(**{**move, "position": tuple(move["position"])})
                for move in data["moves"]
            ],
            messages=[Message(**message) for message in data.get("messages", [])],
        )

    def save(self, path: Path) -> None:
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: Path) -> RunRecord:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ReplayError(f"{path} is not valid JSON: {error}") from error
        try:
            return cls.from_dict(data)
        except (KeyError, TypeError, ValueError) as error:
            if isinstance(error, ReplayError):
                raise
            raise ReplayError(f"{path} is missing or has malformed fields: {error}")


def message_texts(event: dict) -> list[tuple[MessageKind, str]]:
    """The model-visible text in one Codex or Claude Code event."""
    kind = event.get("type")
    if kind == "item.completed":
        item = event.get("item") or {}
        text = item.get("text")
        if text and item.get("type") == "agent_message":
            return [("text", text)]
        if text and item.get("type") == "reasoning":
            return [("reasoning", text)]
    elif kind == "assistant":
        found: list[tuple[MessageKind, str]] = []
        for item in (event.get("message") or {}).get("content", []):
            if item.get("type") == "text" and item.get("text", "").strip():
                found.append(("text", item["text"]))
            elif item.get("type") == "thinking" and item.get("thinking", "").strip():
                found.append(("reasoning", item["thinking"]))
        return found
    return []


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "-", text).strip("-") or "model"


# ---- folder layout ------------------------------------------------------------
#
#   runs/
#     index.csv                       one row per run, rebuilt after every save
#     <client>-<model>/
#       <YYYYMMDD-HHMMSS>-size<N>-seed<S>/
#         run.json                    the replayable record
#         events.jsonl                every audit event of the episode
#         *.mp4, *.gif, *.png         renders (the render command's default)
#     comparisons/                    side-by-side renders

RUN_FILE = "run.json"
EVENTS_FILE = "events.jsonl"
INDEX_FILE = "index.csv"
COMPARISONS = "comparisons"
INDEX_COLUMNS = (
    "started_at",
    "client",
    "model",
    "size",
    "seed",
    "outcome",
    "attempts",
    "shortest_path",
    "wall_hits",
    "reversals",
    "efficiency",
    "duration_s",
    "input_tokens",
    "cached_input_tokens",
    "output_tokens",
    "folder",
)


def model_folder(client: str, model: str) -> str:
    return f"{_slug(client)}-{_slug(model)}"


def episode_folder(record: RunRecord) -> str:
    stamp = datetime.fromisoformat(record.started_at).strftime("%Y%m%d-%H%M%S")
    return f"{stamp}-size{record.size}-seed{record.seed}"


def new_episode_dir(root: Path, record: RunRecord) -> Path:
    """A fresh folder for this episode, numbered if one already exists."""
    parent = Path(root) / model_folder(record.client, record.model)
    base = episode_folder(record)
    path, counter = parent / base, 2
    while path.exists():
        path, counter = parent / f"{base}-{counter}", counter + 1
    path.mkdir(parents=True)
    return path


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


def write_index(root: Path) -> Path:
    """Rebuild ``index.csv`` from every run file under ``root``."""
    import csv

    root = Path(root)
    rows = []
    for run_file in find_runs(root):
        try:
            record = RunRecord.load(run_file)
        except ReplayError:
            continue
        metrics = record.metrics
        rows.append(
            {
                "started_at": record.started_at,
                "client": record.client,
                "model": record.model,
                "size": record.size,
                "seed": record.seed,
                "outcome": record.outcome,
                "attempts": metrics.get("attempts", len(record.moves)),
                "shortest_path": record.shortest_path,
                "wall_hits": metrics.get("wall_hits"),
                "reversals": metrics.get("reversals"),
                "efficiency": (
                    round(metrics["efficiency"], 4)
                    if metrics.get("efficiency") is not None
                    else None
                ),
                "duration_s": round(record.duration, 1),
                "input_tokens": metrics.get("input_tokens"),
                "cached_input_tokens": metrics.get("cached_input_tokens"),
                "output_tokens": metrics.get("output_tokens"),
                "folder": run_file.parent.relative_to(root).as_posix(),
            }
        )
    rows.sort(key=lambda row: row["started_at"])
    index = root / INDEX_FILE
    root.mkdir(parents=True, exist_ok=True)
    with index.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=INDEX_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return index


class RunRecorder:
    """An audit-event consumer that saves one episode folder per finished episode.

    ``directory`` is the runs root. Each episode gets
    ``<client>-<model>/<stamp>-size<N>-seed<S>/`` with ``run.json`` and
    ``events.jsonl``, and ``index.csv`` at the root is rebuilt.
    """

    def __init__(self, directory: Path, clock: Callable[[], float] = monotonic):
        self.directory = Path(directory)
        self._clock = clock
        self._draft: RunRecord | None = None
        self._events: list[dict] = []
        self._t0 = 0.0

    def __call__(self, event: dict) -> Path | None:
        kind = event.get("type")
        if kind == "maze.episode_started":
            self._events = []
            maze = Maze3D(event["size"], event["seed"])
            self._t0 = self._clock()
            self._draft = RunRecord(
                client=event["client"],
                model=event["model"],
                size=maze.size,
                seed=maze.seed,
                edges=maze.open_edges(),
                goal=maze.goal,
                shortest_path=maze.shortest_path,
                max_moves=maze.max_moves,
                prompt=event["prompt"],
                started_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                outcome="unfinished",
            )
            self._events.append({"t": 0.0, **event})
            return None
        draft = self._draft
        if draft is None:
            return None
        now = round(self._clock() - self._t0, 3)
        self._events.append({"t": now, **event})
        if kind == "maze.move":
            draft.moves.append(
                Move(
                    attempt=event["attempt"],
                    direction=event["direction"],
                    position=tuple(event["position"]),
                    blocked=event["blocked"],
                    outcome=event["outcome"],
                    t=now,
                )
            )
        elif kind == "maze.episode_finished":
            self._draft = None
            draft.outcome = event["outcome"]
            draft.detail = event.get("detail")
            draft.metrics = {
                key: event.get(key)
                for key in (
                    "attempts",
                    "wall_hits",
                    "reversals",
                    "efficiency",
                    "input_tokens",
                    "cached_input_tokens",
                    "output_tokens",
                )
            }
            return self._write(draft)
        else:
            for message_kind, text in message_texts(event):
                draft.messages.append(
                    Message(now, len(draft.moves), message_kind, text.strip())
                )
        return None

    def _write(self, record: RunRecord) -> Path:
        folder = new_episode_dir(self.directory, record)
        path = folder / RUN_FILE
        record.save(path)
        with (folder / EVENTS_FILE).open("w", encoding="utf-8") as stream:
            for event in self._events:
                print(json.dumps(event, ensure_ascii=False), file=stream)
        self._events = []
        write_index(self.directory)
        return path


def rebuild(record: RunRecord) -> Maze3D:
    """The recorded maze, built from its stored passages."""
    try:
        maze = Maze3D(record.size, record.seed, edges=record.edges)
    except (ValueError, RuntimeError) as error:
        raise ReplayError(f"The stored maze is invalid: {error}") from error
    for name, stored, actual in (
        ("goal", record.goal, maze.goal),
        ("shortest path", record.shortest_path, maze.shortest_path),
        ("move limit", record.max_moves, maze.max_moves),
    ):
        if stored != actual:
            raise ReplayError(f"Stored {name} {stored} but the maze gives {actual}")
    return maze


def generator_matches(record: RunRecord) -> bool:
    """Whether today's generator still carves the recorded layout from the seed."""
    return Maze3D(record.size, record.seed).open_edges() == record.edges


def replay(record: RunRecord) -> Iterator[Maze3D]:
    """Yield the maze before any move and then after each recorded move.

    The same Maze3D object is yielded each time, advanced in place.
    """
    maze = rebuild(record)
    yield maze
    for index, move in enumerate(record.moves, start=1):
        if move.attempt != index:
            raise ReplayError(f"Move {index} is numbered {move.attempt}")
        if move.direction not in DIRECTIONS:
            raise ReplayError(f"Move {index} has unknown direction {move.direction!r}")
        if maze.outcome is not None:
            raise ReplayError(
                f"Move {index} comes after the maze ended ({maze.outcome})"
            )
        moved = maze.move(move.direction)
        problems = []
        if maze.position != move.position:
            problems.append(
                f"recorded {list(move.position)}, maze gives {list(maze.position)}"
            )
        if move.blocked == moved:
            problems.append(f"recorded blocked={move.blocked}, maze gives {not moved}")
        if maze.outcome != move.outcome:
            problems.append(
                f"recorded outcome {move.outcome}, maze gives {maze.outcome}"
            )
        if problems:
            raise ReplayError(
                f"Move {index} ({move.direction}) does not match: "
                + "; ".join(problems)
            )
        yield maze


@dataclass
class Check:
    moves: int
    maze_outcome: str | None
    generator_matches: bool


def verify(record: RunRecord) -> Check:
    """Replay the whole run. Raise ReplayError if any part disagrees."""
    maze = None
    for maze in replay(record):
        pass
    assert maze is not None
    if record.outcome in MAZE_OUTCOMES:
        if maze.outcome != record.outcome:
            raise ReplayError(
                f"Recorded outcome {record.outcome}, replay ends with {maze.outcome}"
            )
    elif maze.outcome is not None and record.outcome != "tool_protocol_error":
        raise ReplayError(
            f"Recorded outcome {record.outcome}, but the maze ended with {maze.outcome}"
        )
    for name, actual in (
        ("attempts", maze.attempts),
        ("wall_hits", maze.wall_hits),
        ("reversals", maze.reversals),
    ):
        stored = record.metrics.get(name)
        if stored is not None and stored != actual:
            raise ReplayError(f"Recorded {name} {stored}, replay gives {actual}")
    return Check(len(record.moves), maze.outcome, generator_matches(record))


def shortest_route(maze: Maze3D) -> list[Position]:
    """Cells on the shortest path from the start to the goal, inclusive."""
    start: Position = (0, 0, 0)
    parents: dict[Position, Position | None] = {start: None}
    queue = deque([start])
    while queue:
        position = queue.popleft()
        if position == maze.goal:
            break
        for direction in DIRECTIONS:
            neighbor = maze.passage(position, direction)
            if neighbor is not None and neighbor not in parents:
                parents[neighbor] = position
                queue.append(neighbor)
    path: list[Position] = []
    node: Position | None = maze.goal
    while node is not None:
        path.append(node)
        node = parents[node]
    return path[::-1]
