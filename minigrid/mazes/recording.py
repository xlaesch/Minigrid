"""Save each constraint-maze episode as a replayable run, and check it.

Each move stores the full observation the model received, including every
constraint's fields. ``replay`` rebuilds the maze from the stored passages and
constraint layouts, re-applies the moves with ``Maze.move``, and raises
``ReplayError`` as soon as any observation differs. That check works for every
constraint without constraint-specific code.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic
from typing import Callable, Iterator

from minigrid.maze3d.recording import Message, ReplayError, message_texts
from minigrid.mazes import constraints as registry
from minigrid.mazes.catalog import (
    EVENTS_FILE,
    MAZES_FORMAT,
    RUN_FILE,
    new_episode_dir,
    stamp,
    write_index,
)
from minigrid.mazes.maze import DIRECTIONS, Maze

VERSION = 1
MAZE_OUTCOMES = frozenset({"goal", "visit_limit", "move_limit"})


def _plain(value):
    """JSON round trip, so tuples and lists compare equal."""
    return json.loads(json.dumps(value))


@dataclass
class MazeMove:
    attempt: int
    direction: str
    observation: dict
    """Exactly what the model was told after this move."""
    t: float

    @property
    def position(self) -> tuple[int, ...]:
        return tuple(self.observation["position"])

    @property
    def blocked(self) -> bool:
        return bool(self.observation["blocked"])

    @property
    def outcome(self) -> str | None:
        return self.observation.get("outcome")


@dataclass
class MazeRun:
    client: str
    model: str
    label: str
    size: int
    seed: int
    constraints: list[str]
    edges: list
    layouts: dict
    goal: tuple[int, ...]
    shortest_path: int
    max_moves: int
    prompt: str
    started_at: str
    outcome: str
    detail: str | None = None
    metrics: dict = field(default_factory=dict)
    moves: list[MazeMove] = field(default_factory=list)
    messages: list[Message] = field(default_factory=list)

    @property
    def duration(self) -> float:
        times = [m.t for m in self.moves] + [m.t for m in self.messages]
        return max(times, default=0.0)

    def build(self) -> Maze:
        """The recorded maze, from its stored passages and layouts."""
        try:
            maze = Maze(
                self.size,
                self.seed,
                registry.parse(self.constraints),
                edges=[tuple(edge) for edge in self.edges],
                layouts=self.layouts,
            )
        except (ValueError, RuntimeError, KeyError) as error:
            raise ReplayError(f"The stored maze is invalid: {error}") from error
        for name, stored, actual in (
            ("goal", tuple(self.goal), maze.goal),
            ("shortest path", self.shortest_path, maze.shortest_path),
            ("move limit", self.max_moves, maze.max_moves),
        ):
            if stored != actual:
                raise ReplayError(f"Stored {name} {stored} but the maze gives {actual}")
        return maze

    def to_dict(self) -> dict:
        return {
            "format": MAZES_FORMAT,
            "version": VERSION,
            "client": self.client,
            "model": self.model,
            "started_at": self.started_at,
            "outcome": self.outcome,
            "detail": self.detail,
            "metrics": self.metrics,
            "maze": {
                "kind": "2d",
                "label": self.label,
                "size": self.size,
                "seed": self.seed,
                "constraints": self.constraints,
                "start": [0, 0],
                "goal": list(self.goal),
                "shortest_path": self.shortest_path,
                "max_moves": self.max_moves,
                "edges": [list(edge) for edge in self.edges],
                "layouts": self.layouts,
            },
            "prompt": self.prompt,
            "moves": [
                {
                    "attempt": m.attempt,
                    "direction": m.direction,
                    "t": m.t,
                    "observation": m.observation,
                }
                for m in self.moves
            ],
            "messages": [m.__dict__ for m in self.messages],
        }

    @classmethod
    def from_dict(cls, data: dict) -> MazeRun:
        if data.get("format") != MAZES_FORMAT:
            raise ReplayError("Not a constraint-maze run file")
        if data.get("version") != VERSION:
            raise ReplayError(f"Unsupported run file version {data.get('version')}")
        maze = data["maze"]
        return cls(
            client=data["client"],
            model=data["model"],
            label=maze["label"],
            size=maze["size"],
            seed=maze["seed"],
            constraints=list(maze.get("constraints", [])),
            edges=maze["edges"],
            layouts=maze.get("layouts", {}),
            goal=tuple(maze["goal"]),
            shortest_path=maze["shortest_path"],
            max_moves=maze["max_moves"],
            prompt=data["prompt"],
            started_at=data["started_at"],
            outcome=data["outcome"],
            detail=data.get("detail"),
            metrics=data.get("metrics") or {},
            moves=[MazeMove(**move) for move in data["moves"]],
            messages=[Message(**m) for m in data.get("messages", [])],
        )

    def save(self, path: Path) -> None:
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: Path) -> MazeRun:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ReplayError(f"{path} is not valid JSON: {error}") from error
        try:
            return cls.from_dict(data)
        except ReplayError:
            raise
        except (KeyError, TypeError, ValueError) as error:
            raise ReplayError(f"{path} is missing or has malformed fields: {error}")


def snapshot(maze: Maze) -> dict:
    """The parts of a maze a run file stores."""
    return {
        "label": maze.label,
        "size": maze.size,
        "seed": maze.seed,
        "constraints": [c.spec for c in maze.constraints],
        "edges": maze.open_edges(),
        "layouts": {c.name: c.dump() for c in maze.constraints},
        "goal": maze.goal,
        "shortest_path": maze.shortest_path,
        "max_moves": maze.max_moves,
    }


class MazeRecorder:
    """An audit-event consumer that saves one episode folder per episode."""

    def __init__(self, directory: Path, clock: Callable[[], float] = monotonic):
        self.directory = Path(directory)
        self._clock = clock
        self._draft: MazeRun | None = None
        self._events: list[dict] = []
        self._t0 = 0.0

    def __call__(self, event: dict) -> Path | None:
        kind = event.get("type")
        if kind == "maze.episode_started":
            maze = Maze(
                event["size"], event["seed"], registry.parse(event.get("constraints"))
            )
            self._t0 = self._clock()
            self._events = [{"t": 0.0, **event}]
            self._draft = MazeRun(
                client=event["client"],
                model=event["model"],
                prompt=event["prompt"],
                started_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                outcome="unfinished",
                **snapshot(maze),
            )
            return None
        draft = self._draft
        if draft is None:
            return None
        now = round(self._clock() - self._t0, 3)
        self._events.append({"t": now, **event})
        if kind == "maze.move":
            observation = {
                k: v
                for k, v in event.items()
                if k not in ("type", "attempt", "direction")
            }
            draft.moves.append(
                MazeMove(event["attempt"], event["direction"], _plain(observation), now)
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
                    "extra",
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

    def _write(self, record: MazeRun) -> Path:
        name = f"{stamp(record.started_at)}-{record.label}-size{record.size}-seed{record.seed}"
        folder = new_episode_dir(self.directory, record.client, record.model, name)
        path = folder / RUN_FILE
        record.save(path)
        with (folder / EVENTS_FILE).open("w", encoding="utf-8") as stream:
            for event in self._events:
                print(json.dumps(event, ensure_ascii=False), file=stream)
        self._events = []
        write_index(self.directory)
        return path


def replay(record: MazeRun) -> Iterator[Maze]:
    """Yield the maze before any move and after each move, advanced in place."""
    maze = record.build()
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
        actual = _plain(
            {
                **maze.observe(),
                "blocked": not moved,
                "outcome": maze.outcome,
                **maze.move_report(),
            }
        )
        if actual != move.observation:
            differences = sorted(
                key
                for key in set(actual) | set(move.observation)
                if actual.get(key) != move.observation.get(key)
            )
            details = "; ".join(
                f"{key}: recorded {json.dumps(move.observation.get(key))}, "
                f"maze gives {json.dumps(actual.get(key))}"
                for key in differences
            )
            raise ReplayError(
                f"Move {index} ({move.direction}) does not match: {details}"
            )
        yield maze


@dataclass
class Check:
    moves: int
    maze_outcome: str | None
    generator_matches: bool


def generator_matches(record: MazeRun) -> bool:
    """Whether today's code still builds the recorded maze from its seed."""
    try:
        fresh = Maze(record.size, record.seed, registry.parse(record.constraints))
    except (ValueError, RuntimeError):
        return False
    stored = snapshot(fresh)
    return _plain(stored["edges"]) == _plain(record.edges) and _plain(
        stored["layouts"]
    ) == _plain(record.layouts)


def verify(record: MazeRun) -> Check:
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
