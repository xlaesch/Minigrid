from __future__ import annotations

import json
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from queue import Empty, Queue
from time import monotonic
from typing import Any, Callable, Iterable, Literal

from minigrid.mazes.clients import TOOL_NAME, ClientName, client_command
from minigrid.mazes.maze import Maze, MazeOutcome
from minigrid.mazes.native import native_claude_process, native_codex_process
from minigrid.mazes.transport import (
    ClientExit,
    Events,
    MoveRequest,
    client_process,
    maze_server,
)

Outcome = (
    MazeOutcome
    | Literal[
        "gave_up", "cancelled", "api_error", "context_limit", "tool_protocol_error"
    ]
)
MAZE_OUTCOMES = {"goal", "visit_limit", "move_limit", "trap", "gave_up"}
"""Outcomes decided by the model in the maze. ``gave_up`` is the model ending
its session before the goal or a limit; it counts as unsolved. Any other
outcome means the run itself went wrong."""
PARALLEL_WAIT = 1.0
"""Seconds a move request waits for the client message that made it."""
CALLS_AFTER_END = 3
"""Move calls answered after the episode ends before the session is closed."""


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
    maze: str = "2d"
    """The maze kind, such as 2d, 3d, or 2d-doors_keys2."""
    extra: dict = field(default_factory=dict)
    """Counts specific to the maze's constraints."""

    @property
    def efficiency(self) -> float | None:
        return self.shortest_path / self.attempts if self.outcome == "goal" else None

    def to_json(self) -> str:
        return json.dumps({**asdict(self), "efficiency": self.efficiency})


def _codex_direction(item: dict) -> str | None:
    """The direction of a Codex move call, whose arguments may be JSON text."""
    arguments = item.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return None
    return arguments.get("direction") if isinstance(arguments, dict) else None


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
    seen_messages: set[str] = field(default_factory=set)
    open_calls: set[str] = field(default_factory=set)
    """Codex move calls started but not yet completed, by item id."""
    calls: list[tuple[str, bool]] = field(default_factory=list)
    """Move calls the client has made but the maze has not yet matched, as
    (direction, parallel). A call is parallel when the model sent it before it
    could read the result of another: for Claude Code, its API message already
    made another call; for Codex, it started while another move was running."""

    def take_call(self, direction: str) -> bool | None:
        """Match a move request to its call; None while the call is not yet seen."""
        for index, (called, parallel) in enumerate(self.calls):
            if called == direction:
                del self.calls[index]
                return parallel
        return None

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
                    else:
                        self.calls.append((_codex_direction(item), bool(self.open_calls)))
                        self.open_calls.add(str(item.get("id")))
                elif item.get("type") in {
                    "command_execution",
                    "file_change",
                    "web_search",
                    "collab_tool_call",
                }:
                    self.fail("tool_protocol_error", "Codex attempted a non-maze tool")
            elif kind == "item.completed":
                item = event.get("item", {})
                if item.get("type") == "mcp_tool_call":
                    self.open_calls.discard(str(item.get("id")))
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
            message_id = event.get("message", {}).get("id")
            for item in event.get("message", {}).get("content", []):
                if item.get("type") == "tool_use" and item.get("name") == TOOL_NAME:
                    direction = (item.get("input") or {}).get("direction")
                    parallel = message_id is not None and message_id in self.seen_messages
                    self.calls.append((direction, parallel))
                    if message_id is not None:
                        self.seen_messages.add(message_id)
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
    maze: Maze,
    cwd: str,
    env: dict[str, str],
    viewer: Any | None,
    audit: Callable[[dict], None] | None = None,
    *,
    native: bool = False,
    native_lifetime: ExitStack | None = None,
) -> Episode:
    """Play one episode of ``maze`` with the client.

    ``viewer`` is a live window with ``show(maze, model, status)`` and ``tick()``,
    or None to run headless.
    """
    events: Events = Queue()
    report = ClientReport()
    deadline = monotonic() + 120
    calls_after_end = 0
    waiting: list[tuple[MoveRequest, float]] = []
    if viewer is not None:
        viewer.show(maze, model, "Waiting for model")

    try:
        with maze_server(events, maze.directions) as url:
            prompt = maze.prompt()
            if audit is not None:
                audit(
                    {
                        "type": "maze.episode_started",
                        "client": client,
                        "model": model,
                        "size": maze.size,
                        "seed": maze.seed,
                        "dims": maze.dims,
                        "kind": maze.kind,
                        "maze": maze.label,
                        "constraints": [c.spec for c in maze.constraints],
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
                session = client_process(command, cwd, env, events, prompt)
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
                        event = None

                    if isinstance(event, ClientExit):
                        if event.returncode:
                            message = (
                                event.detail or "Model client exited with an error"
                            )
                            report.fail(_failure(message), message)
                        break
                    if event is None:
                        pass
                    elif isinstance(event, MoveRequest):
                        if event.result.set_running_or_notify_cancel():
                            waiting.append((event, monotonic()))
                    else:
                        if audit is not None:
                            audit(event)
                        report.accept_event(client, event)

                    stop = False
                    for request, since in list(waiting):
                        # Either client can send several calls in one turn. The
                        # first is a real move; the rest were sent before the
                        # model read its result, so they are refused, not played.
                        parallel = report.take_call(request.direction)
                        if parallel is None:
                            if monotonic() - since < PARALLEL_WAIT:
                                continue
                            parallel = False
                        waiting.remove((request, since))
                        if parallel:
                            observation = {
                                **maze.observe(),
                                "blocked": False,
                                "outcome": maze.outcome,
                                "events": [],
                                "blocked_by": None,
                                "refused": True,
                                "message": (
                                    "Not made: you sent more than one move in a "
                                    "turn. Make one move, read the result, then "
                                    "decide the next."
                                ),
                            }
                            if audit is not None:
                                audit(
                                    {
                                        "type": "maze.move_refused",
                                        "direction": request.direction,
                                        **observation,
                                    }
                                )
                            request.result.set_result(observation)
                            continue
                        blocked = False
                        ended = maze.outcome is not None
                        if not ended:
                            blocked = not maze.move(request.direction)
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
                            **maze.move_report(),
                        }
                        if ended:
                            calls_after_end += 1
                            observation["episode_ended"] = True
                            observation["message"] = (
                                f"The episode has already ended ({maze.outcome}). "
                                "Stop calling move."
                            )
                        if audit is not None:
                            audit(
                                {
                                    "type": "maze.move",
                                    "attempt": maze.attempts,
                                    "direction": request.direction,
                                    **observation,
                                }
                            )
                        request.result.set_result(observation)
                        if calls_after_end >= CALLS_AFTER_END:
                            # The model will not stop; the outcome is already decided.
                            report.detail = (
                                f"Session closed after {calls_after_end} move calls "
                                "made after the episode ended"
                            )
                            stop = True
                            break
                    if stop:
                        break
    except KeyboardInterrupt:
        if maze.outcome is None:
            report.fail("cancelled", "Interrupted")
    except (OSError, RuntimeError, TimeoutError) as error:
        report.fail("api_error", str(error))

    if report.outcome is None and maze.outcome is None:
        report.fail("gave_up", "Model ended before reaching a maze limit or goal")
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
        maze.size,
        maze.seed,
        outcome,
        maze.attempts,
        maze.wall_hits,
        maze.reversals,
        maze.shortest_path,
        usage.get("input_tokens"),
        usage.get("cached_input_tokens"),
        usage.get("output_tokens"),
        report.detail,
        maze.label,
        maze.extra_metrics(),
    )


def evaluate(
    run: Callable[[int, int], Episode],
    record: Callable[[Episode], None],
    summary: Callable[[int, int, int, float | None], None],
    sizes: Iterable[int],
    seeds: Callable[[int], Iterable[int]],
) -> int:
    """Play ``seeds(size)`` for each size in turn, stopping after the first
    size with no solves or the first run that fails outside the maze."""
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
