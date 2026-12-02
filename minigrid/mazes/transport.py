from __future__ import annotations

import asyncio
import json
import logging
import secrets
import socket
import subprocess
import tempfile
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass
from queue import Queue
from threading import Thread
from time import monotonic, sleep
from typing import Iterator, Literal, Sequence

import uvicorn
from mcp.server.fastmcp import FastMCP

from minigrid.mazes.executables import resolve_command
from minigrid.mazes.maze import Direction


@dataclass
class MoveRequest:
    direction: Direction
    result: Future[dict]


@dataclass
class ClientExit:
    returncode: int
    detail: str


Events = Queue[MoveRequest | ClientExit | dict]


@contextmanager
def maze_server(events: Events, directions: Sequence[str]) -> Iterator[str]:
    """Serve the move tool, accepting exactly ``directions`` (the maze's own)."""
    path = f"/{secrets.token_urlsafe(24)}/mcp"
    mcp = FastMCP(
        "maze",
        log_level="ERROR",
        stateless_http=True,
        json_response=True,
        streamable_http_path=path,
    )

    async def move(direction: Direction) -> str:
        """Attempt one step in the given direction and observe the result."""
        result: Future[dict] = Future()
        events.put(MoveRequest(direction, result))
        observation = await asyncio.wrap_future(result)
        return json.dumps(observation, separators=(",", ":"))

    allowed = tuple(directions)
    # The tool schema lists exactly the directions this maze accepts.
    move.__annotations__ = {"direction": Literal[allowed], "return": str}
    mcp.tool(structured_output=False)(move)

    app = mcp.streamable_http_app()

    async def serve_requests(scope, receive, send):
        if scope["type"] == "http" and scope["method"] == "GET":
            # The maze only replies to tool requests. It does not send SSE notifications.
            await send(
                {
                    "type": "http.response.start",
                    "status": 405,
                    "headers": [(b"allow", b"POST, DELETE")],
                }
            )
            await send({"type": "http.response.body", "body": b""})
            return
        await app(scope, receive, send)

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        server = uvicorn.Server(
            uvicorn.Config(
                serve_requests,
                log_level="error",
                timeout_graceful_shutdown=1,
            )
        )
        logging.getLogger("mcp.server").setLevel(logging.WARNING)
        worker = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        worker.start()
        try:
            deadline = monotonic() + 5
            while not server.started:
                if not worker.is_alive() or monotonic() >= deadline:
                    raise RuntimeError("Could not start the local maze MCP server")
                sleep(0.01)
            yield f"http://127.0.0.1:{port}{path}"
        finally:
            server.should_exit = True
            worker.join(timeout=3)


@contextmanager
def client_process(
    command: list[str],
    cwd: str,
    env: dict[str, str],
    events: Events,
    prompt: str | None = None,
) -> Iterator[None]:
    """Run a client, feeding ``prompt`` on stdin, and queue its JSON events."""
    def read_events() -> None:
        assert process.stdout is not None
        for line in process.stdout:
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict):
                events.put(data)
        returncode = process.wait()
        end = stderr.seek(0, 2)
        stderr.seek(max(0, end - 1024))
        detail = stderr.read().decode("utf-8", errors="replace").strip()
        events.put(ClientExit(returncode, detail))

    with tempfile.TemporaryFile(mode="w+b") as stderr:
        process = subprocess.Popen(
            resolve_command(command, env),
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL if prompt is None else subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr,
            encoding="utf-8",
            errors="replace",
        )
        reader = Thread(target=read_events, daemon=True)
        reader.start()
        if prompt is not None:
            assert process.stdin is not None
            try:
                process.stdin.write(prompt)
                process.stdin.close()
            except OSError:
                pass  # The client exited early; its exit is reported as usual.
        try:
            yield
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=2)
            reader.join(timeout=1)
            if process.stdout is not None:
                process.stdout.close()
