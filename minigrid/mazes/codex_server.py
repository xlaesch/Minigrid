from __future__ import annotations

import json
import subprocess
from contextlib import contextmanager
from pathlib import Path
from time import monotonic, sleep
from typing import Iterator

from minigrid.mazes.executables import resolve_command


class CodexServer:
    def __init__(self, connection, socket_path: Path):
        self.connection = connection
        self.address = f"unix://{socket_path}"
        self.request_id = 0

    def request(self, method: str, params: dict) -> dict:
        self.request_id += 1
        self.connection.send(
            json.dumps({"id": self.request_id, "method": method, "params": params})
        )
        deadline = monotonic() + 15
        while (remaining := deadline - monotonic()) > 0:
            message = self.receive(remaining)
            if message.get("id") == self.request_id:
                if "error" in message:
                    raise RuntimeError(message["error"]["message"])
                return message["result"]
        raise TimeoutError(f"Codex did not respond to {method}")

    def receive(self, timeout: float) -> dict:
        return json.loads(self.connection.recv(timeout=timeout))

    def start(self, model: str, cwd: str) -> str:
        response = self.request(
            "thread/start",
            {
                "model": model,
                "cwd": cwd,
                "environments": [],
                "approvalPolicy": "never",
                "sandbox": "read-only",
            },
        )
        return response["thread"]["id"]

    def turn(self, thread_id: str, prompt: str) -> None:
        self.request(
            "turn/start",
            {
                "threadId": thread_id,
                "input": [{"type": "text", "text": prompt}],
            },
        )


@contextmanager
def codex_server(
    options: list[str], cwd: str, env: dict[str, str]
) -> Iterator[CodexServer]:
    try:
        from websockets.sync.client import unix_connect
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "Install the native Codex dependency with pip install -e '.[mazes]'"
        ) from error

    socket_path = Path(env["CODEX_HOME"]) / "maze.sock"
    process = subprocess.Popen(
        resolve_command(
            ["codex", "app-server", "--listen", f"unix://{socket_path}", *options], env
        ),
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = monotonic() + 8
        while not socket_path.exists():
            if process.poll() is not None or monotonic() >= deadline:
                raise RuntimeError("Could not start the local Codex app server")
            sleep(0.05)
        with unix_connect(
            str(socket_path), open_timeout=5, close_timeout=1
        ) as connection:
            server = CodexServer(connection, socket_path)
            server.request(
                "initialize",
                {
                    "clientInfo": {"name": "minigrid-maze", "version": "1.0"},
                    "capabilities": {"experimentalApi": True},
                },
            )
            connection.send('{"method":"initialized"}')
            yield server
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=2)
