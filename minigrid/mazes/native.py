from __future__ import annotations

import json
import shutil
import subprocess
from contextlib import ExitStack, contextmanager
from pathlib import Path
from threading import Event, Thread
from typing import Iterator
from uuid import uuid4

from minigrid.mazes.clients import codex_options, isolated_codex_home
from minigrid.mazes.codex_server import codex_server
from minigrid.mazes.transport import ClientExit, Events


def _open_terminal(
    command: list[str], cwd: str, env: dict[str, str]
) -> subprocess.Popen:
    launcher = shutil.which("xdg-terminal-exec")
    if launcher is None:
        raise RuntimeError("Native windows require xdg-terminal-exec on Linux")
    return subprocess.Popen(
        [launcher, "--", *command],
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def _close_terminal(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=2)


@contextmanager
def native_codex_process(
    model: str,
    url: str,
    prompt: str,
    cwd: str,
    env: dict[str, str],
    events: Events,
    lifetime: ExitStack | None,
) -> Iterator[None]:
    with ExitStack() as local:
        owner = lifetime if lifetime is not None else local
        run_env = owner.enter_context(isolated_codex_home(env))
        app = owner.enter_context(codex_server(codex_options(cwd, url), cwd, run_env))
        from websockets.exceptions import ConnectionClosed

        thread = app.start(model, cwd)
        app.turn(thread, prompt)
        terminal = _open_terminal(
            ["codex", "resume", "--remote", app.address, "--no-alt-screen", thread],
            cwd,
            run_env,
        )
        owner.callback(_close_terminal, terminal)
        stop = Event()

        def watch() -> None:
            usage = None
            while not stop.is_set():
                try:
                    event = app.receive(0.15)
                except TimeoutError:
                    if terminal.poll() is not None:
                        events.put({"type": "maze.native_cancelled"})
                        return
                    continue
                except (OSError, ConnectionClosed) as error:
                    events.put(ClientExit(1, str(error)))
                    return
                method = event.get("method")
                params = event.get("params") or {}
                if method == "thread/tokenUsage/updated":
                    total = params.get("tokenUsage", {}).get("total", {})
                    usage = {
                        "input_tokens": total.get("inputTokens"),
                        "cached_input_tokens": total.get("cachedInputTokens"),
                        "output_tokens": total.get("outputTokens"),
                    }
                elif method == "item/started":
                    item = params.get("item") or {}
                    if item.get("type") == "mcpToolCall":
                        events.put(
                            {
                                "type": "item.started",
                                "item": {**item, "type": "mcp_tool_call"},
                            }
                        )
                    elif item.get("type") in {
                        "commandExecution",
                        "fileChange",
                        "webSearch",
                        "collabAgentToolCall",
                    }:
                        events.put(
                            {
                                "type": "item.started",
                                "item": {"type": "command_execution"},
                            }
                        )
                elif method == "item/completed":
                    item = params.get("item") or {}
                    if item.get("type") == "mcpToolCall":
                        # The runner needs the end of each move call to tell
                        # calls made one after another from calls made at once.
                        events.put(
                            {
                                "type": "item.completed",
                                "item": {**item, "type": "mcp_tool_call"},
                            }
                        )
                elif method == "turn/completed":
                    turn = params["turn"]
                    if turn["status"] == "interrupted":
                        events.put({"type": "maze.native_cancelled"})
                    elif turn["status"] == "failed":
                        events.put(
                            {"type": "turn.failed", "error": turn.get("error") or {}}
                        )
                    else:
                        events.put({"type": "turn.completed", "usage": usage})
                    events.put(ClientExit(0, ""))
                    return

        worker = Thread(target=watch, daemon=True)
        worker.start()
        try:
            yield
        finally:
            stop.set()
            worker.join(timeout=1)


@contextmanager
def native_claude_process(
    command: list[str],
    cwd: str,
    env: dict[str, str],
    events: Events,
    *,
    keep_open: bool,
) -> Iterator[None]:
    session = str(uuid4())
    command[-2:-2] = ["--session-id", session]
    projects = (
        Path(env.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude") / "projects"
    )
    process = _open_terminal(command, cwd, env)
    stop = Event()
    finished = Event()

    def watch() -> None:
        transcript = None
        offset = 0
        usage_by_request: dict[str, dict] = {}
        while not stop.wait(0.08):
            if transcript is None:
                transcript = next(projects.glob(f"*/{session}.jsonl"), None)
            if transcript is not None:
                with transcript.open(encoding="utf-8") as stream:
                    stream.seek(offset)
                    while line := stream.readline():
                        if not line.endswith("\n"):
                            break
                        offset = stream.tell()
                        try:
                            record = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if record.get("isSidechain"):
                            continue
                        if record.get("type") == "assistant":
                            message = record.get("message") or {}
                            request = record.get("requestId") or message.get("id")
                            if request and message.get("usage"):
                                usage_by_request[request] = message["usage"]
                            content = [
                                item
                                for item in message.get("content", [])
                                if item.get("type") in {"tool_use", "text"}
                            ]
                            events.put(
                                {"type": "assistant", "message": {"content": content}}
                            )
                        if (
                            record.get("type") == "system"
                            and record.get("subtype") == "turn_duration"
                        ):
                            finished.set()
                            if usage_by_request:
                                fields = (
                                    "input_tokens",
                                    "cache_creation_input_tokens",
                                    "cache_read_input_tokens",
                                    "output_tokens",
                                )
                                total = {
                                    key: sum(
                                        usage.get(key) or 0
                                        for usage in usage_by_request.values()
                                    )
                                    for key in fields
                                }
                                events.put(
                                    {
                                        "type": "result",
                                        "usage": total,
                                        "is_error": False,
                                    }
                                )
                            events.put(ClientExit(0, ""))
                            return
            if process.poll() is not None:
                events.put({"type": "maze.native_cancelled"})
                return

    worker = Thread(target=watch, daemon=True)
    worker.start()
    try:
        yield
    finally:
        stop.set()
        worker.join(timeout=1)
        if not (keep_open and finished.is_set()):
            _close_terminal(process)
