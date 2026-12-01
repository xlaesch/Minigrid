from __future__ import annotations

import json
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from queue import Empty, Queue
from time import monotonic
from typing import Any, Callable, Iterable, Literal

from minigrid.maze3d.clients import TOOL_NAME, ClientName, client_command
from minigrid.maze3d.environment import Maze3D, MazeOutcome
from minigrid.maze3d.native import native_claude_process, native_codex_process
from minigrid.maze3d.transport import (
    ClientExit,
    Events,
    MoveRequest,
    client_process,
    maze_server,
)
from minigrid.maze3d.viewer import MazeViewer

PROMPT = """Navigate the 3D maze to the goal using the move tool. Call it one direction
at a time and use each result before choosing the next move. Keep moving until
the maze reports that the episode has ended. Coordinates are [x, y, z].
East and west are +x and -x. South and north are +y and -y.
Up and down are +z and -z. wall_distances gives the number of consecutive
traversable cells in each direction. A distance of zero means a wall.
A move attempts one step even if the distance is greater than one.
A blocked move leaves you in place. After a terminal result, stop calling tools.
Initial observation:
"""

Outcome = (
    MazeOutcome
    | Literal["cancelled", "api_error", "context_limit", "tool_protocol_error"]
)
MAZE_OUTCOMES = {"goal", "visit_limit", "move_limit"}


@dataclass
class Episode:
    client: ClientName
    model: str
    size: int
    seed: int
    outcome: Outcome
    attempts: int
    wall_hits: int
    reversals: int
    shortest_path: int
    input_tokens: int | None
    cached_input_tokens: int | None
    output_tokens: int | None
    detail: str | None
    maze: str = "3d"
    """The maze kind, such as 3d, 2d, or 2d-doors_keys2."""
    extra: dict = field(default_factory=dict)
    """Counts specific to the maze's constraints."""

    @property
    def efficiency(self) -> float | None:
        return self.shortest_path / self.attempts if self.outcome == "goal" else None

    def to_json(self) -> str:
        return json.dumps({**asdict(self), "efficiency": self.efficiency})


def _failure(message: str) -> Outcome:
    text = message.lower()
    if any(
        marker in text
        for marker in (
            "context_length_exceeded",
            "context window",
            "context limit",
            "context length",
            "prompt is too long",
            "too many tokens",
        )
    ):
        return "context_limit"
    return "api_error"


@dataclass
class ClientReport:
    usage: dict | None = None
    outcome: Outcome | None = None
    detail: str | None = None

    def fail(self, outcome: Outcome, detail: str) -> None:
        self.outcome = outcome
        self.detail = detail

    def accept_event(self, client: ClientName, event: dict) -> None:
        kind = event.get("type")
        if kind == "maze.native_cancelled":
            self.fail("cancelled", "Native client turn interrupted or terminal closed")
            return
        if client == "codex":
            if kind == "turn.completed":
                self.usage = event.get("usage")
            elif kind == "turn.failed":
                message = event.get("error", {}).get("message", "Codex turn failed")
                self.fail(_failure(message), message)
            elif kind == "item.started":
                item = event.get("item", {})
                if item.get("type") == "context_compaction":
                    self.fail(
                        "context_limit", "Codex compacted the observation history"
                    )
                if item.get("type") == "mcp_tool_call":
                    if (item.get("server"), item.get("tool")) != ("maze", "move"):
                        self.fail(
                            "tool_protocol_error", "Codex attempted a non-maze tool"
                        )
                elif item.get("type") in {
                    "command_execution",
                    "file_change",
                    "web_search",
                    "collab_tool_call",
                }:
                    self.fail("tool_protocol_error", "Codex attempted a non-maze tool")
            return

        if kind == "system" and event.get("subtype") == "init":
            tools = set(event.get("tools", []))
            if tools != {TOOL_NAME}:
                self.fail(
                    "tool_protocol_error",
                    "Claude Code did not expose only the maze tool",
                )
        elif kind == "system" and event.get("subtype") == "compact_boundary":
            self.fail("context_limit", "Claude Code compacted the observation history")
        elif kind == "assistant":
            tools = [
                item.get("name")
                for item in event.get("message", {}).get("content", [])
                if item.get("type") == "tool_use"
            ]
            if any(tool != TOOL_NAME for tool in tools) or len(tools) > 1:
                self.fail("tool_protocol_error", "Expected one maze tool call per turn")
        elif kind == "result":
            usage = event.get("usage")
            if isinstance(usage, dict):
                cached = usage.get("cache_read_input_tokens", 0)
                self.usage = {
                    "input_tokens": usage.get("input_tokens", 0)
                    + usage.get("cache_creation_input_tokens", 0)
                    + cached,
                    "cached_input_tokens": cached,
                    "output_tokens": usage.get("output_tokens"),
                }
            if event.get("is_error"):
                message = event.get("result") or "; ".join(event.get("errors", []))
                message = message or "Claude Code turn failed"
                self.fail(_failure(message), message)
            elif event.get("permission_denials"):
                self.fail("tool_protocol_error", "Claude Code denied a tool call")


def play(
    client: ClientName,
    model: str,
    size: int,
    seed: int,
    cwd: str,
    env: dict[str, str],
    viewer: MazeViewer | None,
    audit: Callable[[dict], None] | None = None,
    *,
    native: bool = False,
    native_lifetime: ExitStack | None = None,
    make_maze: Callable[[int, int], Any] | None = None,
) -> Episode:
    """Play one episode. ``make_maze(size, seed)`` builds a maze other than the
    3D cube; it must provide ``prompt()``, ``directions``, and ``move_report()``.
    """
    maze = make_maze(size, seed) if make_maze is not None else Maze3D(size, seed)
    directions = getattr(maze, "directions", None)
    events: Events = Queue()
    report = ClientReport()
    deadline = monotonic() + 120
    if viewer is not None:
        viewer.show(maze, model, "Waiting for model")

    try:
        with maze_server(events, directions) as url:
            if hasattr(maze, "prompt"):
                prompt = maze.prompt()
            else:
                prompt = PROMPT + json.dumps(maze.observe())
            if audit is not None:
                audit(
                    {
                        "type": "maze.episode_started",
                        "client": client,
                        "model": model,
                        "size": size,
                        "seed": seed,
                        "maze": getattr(maze, "label", "3d"),
                        "constraints": [
                            c.spec for c in getattr(maze, "constraints", ())
                        ],
                        "prompt": prompt,
                    }
                )
            if native and client == "codex":
                session = native_codex_process(
                    model, url, prompt, cwd, env, events, native_lifetime
                )
            elif native:
                command = client_command(client, model, url, prompt, cwd, native=True)
                session = native_claude_process(
                    command, cwd, env, events, keep_open=native_lifetime is not None
                )
            else:
                command = client_command(client, model, url, prompt, cwd)
                session = client_process(command, cwd, env, events)
            with session:
                while report.outcome is None:
                    if viewer is not None and not viewer.tick():
                        if maze.outcome is None:
                            report.fail("cancelled", "Spectator window closed")
                        break
                    if monotonic() >= deadline:
                        if maze.outcome is None:
                            report.fail(
                                "api_error", "Timed out waiting for the model client"
                            )
                        break
                    try:
                        event = events.get(timeout=0.01 if viewer is not None else 0.1)
                    except Empty:
                        continue

                    if isinstance(event, ClientExit):
                        if event.returncode:
                            message = (
                                event.detail or "Model client exited with an error"
                            )
                            report.fail(_failure(message), message)
                        break
                    if isinstance(event, MoveRequest):
                        if not event.result.set_running_or_notify_cancel():
                            continue
                        blocked = False
                        if maze.outcome is None:
                            blocked = not maze.move(event.direction)
                            if viewer is not None:
                                status = maze.outcome or "Waiting for model"
                                viewer.show(
                                    maze, model, status.replace("_", " ").capitalize()
                                )
                            deadline = monotonic() + (30 if maze.outcome else 120)
                        observation = {
                            **maze.observe(),
                            "blocked": blocked,
                            "outcome": maze.outcome,
                        }
                        if hasattr(maze, "move_report"):
                            observation.update(maze.move_report())
                        if audit is not None:
                            audit(
                                {
                                    "type": "maze.move",
                                    "attempt": maze.attempts,
                                    "direction": event.direction,
                                    **observation,
                                }
                            )
                        event.result.set_result(observation)
                    else:
                        if audit is not None:
                            audit(event)
                        report.accept_event(client, event)
    except KeyboardInterrupt:
        if maze.outcome is None:
            report.fail("cancelled", "Interrupted")
    except (OSError, RuntimeError, TimeoutError) as error:
        report.fail("api_error", str(error))

    if report.outcome is None and maze.outcome is None:
        report.fail(
            "tool_protocol_error", "Model ended before reaching a maze limit or goal"
        )
    outcome = report.outcome
    if maze.outcome is not None and report.outcome != "tool_protocol_error":
        outcome = maze.outcome
    assert outcome is not None
    if viewer is not None and not viewer.closed:
        viewer.show(maze, model, outcome.replace("_", " ").capitalize())
    usage = report.usage or {}
    return Episode(
        client,
        model,
        size,
        seed,
        outcome,
        maze.attempts,
        maze.wall_hits,
        maze.reversals,
        maze.shortest_path,
        usage.get("input_tokens"),
        usage.get("cached_input_tokens"),
        usage.get("output_tokens"),
        report.detail,
        getattr(maze, "label", "3d"),
        maze.extra_metrics() if hasattr(maze, "extra_metrics") else {},
    )


def evaluate(
    full: bool,
    run: Callable[[int, int], Episode],
    record: Callable[[Episode], None],
    summary: Callable[[int, int, int, float | None], None],
    *,
    sizes: Iterable[int] | None = None,
    seeds: Callable[[int], Iterable[int]] | None = None,
) -> int:
    """Play one episode, or with ``full`` five seeds per size until a size
    has no solves. ``sizes`` and ``seeds(size)`` override the 3D defaults."""
    if sizes is None:
        sizes = range(5, 16) if full else (5,)
    if seeds is None:
        seeds = lambda _size: range(5) if full else (0,)  # noqa: E731
    for size in sizes:
        efficiencies = []
        completed = 0
        for seed in seeds(size):
            result = run(size, seed)
            record(result)
            if result.outcome not in MAZE_OUTCOMES:
                if completed:
                    mean = (
                        sum(efficiencies) / len(efficiencies) if efficiencies else None
                    )
                    summary(size, len(efficiencies), completed, mean)
                return 130 if result.outcome == "cancelled" else 1
            completed += 1
            if result.efficiency is not None:
                efficiencies.append(result.efficiency)
        mean = sum(efficiencies) / len(efficiencies) if efficiencies else None
        summary(size, len(efficiencies), completed, mean)
        if not efficiencies:
            break
    return 0
