from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Thread
from typing import Iterator, Literal

from minigrid.mazes.codex_server import codex_server
from minigrid.mazes.executables import resolve_command

ClientName = Literal["codex", "claude"]
TOOL_NAME = "mcp__maze__move"
INSTRUCTIONS = (
    "You are a text-only maze navigation agent. The only action is the maze move tool."
)
CATALOG = "minigrid-model.json"


def subscription_environment() -> dict[str, str]:
    """Use the clients' signed-in accounts and avoid inherited API overrides."""
    excluded = {
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_BASE_URL",
        "CLAUDECODE",
        "CLAUDE_CODE_ENTRYPOINT",
        "CLAUDE_CODE_OAUTH_TOKEN",
        "CLAUDE_CODE_SIMPLE",
        "CLAUDE_CODE_USE_BEDROCK",
        "CLAUDE_CODE_USE_FOUNDRY",
        "CLAUDE_CODE_USE_VERTEX",
    }
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in excluded and (not key.startswith("CODEX_") or key == "CODEX_HOME")
    }
    env["ENABLE_TOOL_SEARCH"] = "false"
    env["DISABLE_AUTO_COMPACT"] = "1"
    return env


MINIMUM_VERSIONS: dict[str, tuple[int, ...]] = {
    "claude": (2, 1, 332),
    "codex": (0, 172, 0),
}
INSTALL_HINTS = {
    "claude": "npm i -g @anthropic-ai/claude-code",
    "codex": "npm i -g @openai/codex",
}


def client_version(
    client: ClientName, env: dict[str, str], cwd: str
) -> tuple[int, ...]:
    """The installed client's version, such as (2, 1, 333)."""
    result = subprocess.run(
        resolve_command([client, "--version"], env),
        env=env,
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    match = re.search(r"(\d+)\.(\d+)\.(\d+)", result.stdout + result.stderr)
    if result.returncode or match is None:
        raise RuntimeError(
            f"Could not read the {client} version: {result.stderr.strip()}"
        )
    return tuple(int(part) for part in match.groups())


def check_client(client: ClientName, env: dict[str, str], cwd: str) -> str:
    """Check that the client is installed, recent enough, and signed in.

    Returns the version text. Raises RuntimeError with the fix to run.
    """
    wanted = ".".join(map(str, MINIMUM_VERSIONS[client]))
    if shutil.which(client, path=env.get("PATH")) is None:
        raise RuntimeError(
            f"{client} is not installed. Install it with `{INSTALL_HINTS[client]}` "
            "and sign in with your subscription"
        )
    version = client_version(client, env, cwd)
    found = ".".join(map(str, version))
    if version < MINIMUM_VERSIONS[client]:
        where = shutil.which(client, path=env.get("PATH"))
        raise RuntimeError(
            f"{client} {found} at {where} is too old; the benchmark needs {wanted} or "
            f"later. Update it with `{INSTALL_HINTS[client]}`"
        )
    check_login(client, env, cwd)
    return found


def check_login(client: ClientName, env: dict[str, str], cwd: str) -> None:
    if shutil.which(client, path=env.get("PATH")) is None:
        raise RuntimeError(f"Install {client} and sign in with your subscription")
    command = (
        ["codex", "login", "status"]
        if client == "codex"
        else ["claude", "auth", "status"]
    )
    result = subprocess.run(
        resolve_command(command, env),
        env=env,
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if client == "codex":
        signed_in = "Logged in using ChatGPT" in result.stdout + result.stderr
    else:
        try:
            account = json.loads(result.stdout)
        except json.JSONDecodeError:
            account = {}
        signed_in = account.get("loggedIn") and account.get("authMethod") == "claude.ai"
    if result.returncode or not signed_in:
        login = "codex login" if client == "codex" else "claude auth login"
        raise RuntimeError(f"Sign in with your subscription using `{login}`")


def configure_codex_model(
    model: str, cwd: str, env: dict[str, str], *, show_reasoning: bool = False
) -> None:
    """Retain the subscription model while using Codex's direct-tool mode."""
    process = subprocess.run(
        resolve_command(
            ["codex", "debug", "models", "-c", "features.remote_models=false"], env
        ),
        env=env,
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    try:
        catalog = json.loads(process.stdout)["models"]
    except (json.JSONDecodeError, KeyError) as error:
        raise RuntimeError("Could not read the Codex model catalog") from error
    entry = next((item for item in catalog if item.get("slug") == model), None)
    if entry is None:
        raise RuntimeError(
            f"Codex model {model} is absent from the local model catalog"
        )
    entry.update(
        tool_mode="direct",
        shell_type="disabled",
        apply_patch_tool_type=None,
        experimental_supported_tools=[],
        supports_search_tool=False,
        node_repl_disabled=True,
        multi_agent_version="disabled",
        base_instructions=INSTRUCTIONS,
        model_messages=None,
    )
    if show_reasoning:
        entry["default_reasoning_summary"] = "detailed"
    (Path(cwd) / CATALOG).write_text(json.dumps({"models": [entry]}), encoding="utf-8")


def client_command(
    client: ClientName,
    model: str,
    url: str,
    prompt: str,
    cwd: str,
    *,
    native: bool = False,
) -> list[str]:
    """The command that starts one episode's client session.

    Headless sessions read the prompt from stdin, not from the command line:
    on Windows the clients are npm ``.cmd`` launchers, and a batch file drops
    everything after the first line break of an argument, so the model would
    only see the prompt's first line. Send ``prompt`` with ``client_process``.
    The interactive native clients (Linux) still take it as an argument.
    """
    if client == "claude":
        config = json.dumps({"mcpServers": {"maze": {"type": "http", "url": url}}})
        return [
            "claude",
            *(
                []
                if native
                else [
                    "--print",
                    "--output-format",
                    "stream-json",
                    "--verbose",
                    "--no-session-persistence",
                ]
            ),
            "--restricted",
            *([] if native else ["--disable-slash-commands"]),
            "--strict-mcp-config",
            "--mcp-config",
            config,
            "--tools",
            "",
            "--allowedTools",
            TOOL_NAME,
            "--permission-mode",
            "dontAsk",
            "--model",
            model,
            "--system-prompt",
            INSTRUCTIONS,
            # --print reads the prompt from stdin when none is given here.
            *(["--", prompt] if native else []),
        ]

    return [
        "codex",
        "exec",
        "--json",
        "--ephemeral",
        "--ignore-user-config",
        "--ignore-rules",
        "--skip-git-repo-check",
        "--sandbox",
        "read-only",
        "--model",
        model,
        *codex_options(cwd, url),
        "--",
        "-",  # Read the prompt from stdin.
    ]


def codex_options(cwd: str, url: str) -> list[str]:
    return [
        "--disable",
        "shell_tool",
        "--disable",
        "code_mode",
        "--disable",
        "code_mode_host",
        "--disable",
        "tool_suggest",
        "--disable",
        "apps",
        "--disable",
        "plugins",
        "--disable",
        "multi_agent",
        "--disable",
        "multi_agent_v2",
        "--disable",
        "goals",
        "--disable",
        "hooks",
        "--disable",
        "browser_use",
        "--disable",
        "computer_use",
        "--disable",
        "view_image",
        "--disable",
        "image_generation",
        "--disable",
        "sleep_tool",
        "-c",
        'approval_policy="never"',
        "-c",
        'web_search="disabled"',
        "-c",
        "hide_agent_reasoning=false",
        "-c",
        f"model_catalog_json={json.dumps(str(Path(cwd) / CATALOG))}",
        "-c",
        "include_environment_context=false",
        "-c",
        "include_permissions_instructions=false",
        "-c",
        "include_collaboration_mode_instructions=false",
        "-c",
        "tools.experimental_request_user_input.enabled=false",
        "-c",
        "multi_agent_v2.disable_native_tools=true",
        "-c",
        "model_auto_compact_token_limit=2147483647",
        "-c",
        f"mcp_servers.maze.url={json.dumps(url)}",
        "-c",
        "mcp_servers.maze.required=true",
        "-c",
        'mcp_servers.maze.enabled_tools=["move"]',
        "-c",
        'mcp_servers.maze.default_tools_approval_mode="approve"',
    ]


def _codex_tool_names(tools: list[dict], prefix: str = "") -> set[str]:
    names = set()
    for tool in tools:
        name = tool.get("name", tool.get("type", "unknown"))
        if tool.get("type") == "namespace":
            names.update(_codex_tool_names(tool.get("tools", []), f"{prefix}{name}."))
        else:
            names.add(f"{prefix}{name}")
    return names


@contextmanager
def isolated_codex_home(env: dict[str, str]) -> Iterator[dict[str, str]]:
    source = Path(env.get("CODEX_HOME") or Path.home() / ".codex") / "auth.json"
    if not source.is_file():
        raise RuntimeError("The native Codex window requires a file-backed Codex login")
    with tempfile.TemporaryDirectory(prefix="maze-codex-") as folder:
        (Path(folder) / "auth.json").symlink_to(source.resolve())
        yield {**env, "CODEX_HOME": folder}


def verify_codex_tools(
    model: str, url: str, cwd: str, env: dict[str, str], *, native: bool = False
) -> list[str]:
    """Inspect the exact tool schema using a disposable local model endpoint."""
    inventory = set()
    received = Event()

    class Probe(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def do_POST(self) -> None:
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            inventory.update(_codex_tool_names(payload.get("tools", [])))
            for item in payload.get("input", []):
                if item.get("type") == "additional_tools":
                    inventory.update(_codex_tool_names(item.get("tools", [])))
            body = b'{"error":{"message":"MiniGrid tool inventory check"}}'
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            received.set()

    with ThreadingHTTPServer(("127.0.0.1", 0), Probe) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        provider_options = [
            "-c",
            'model_provider="maze_probe"',
            "-c",
            'model_providers.maze_probe.name="Maze probe"',
            "-c",
            f'model_providers.maze_probe.base_url="http://127.0.0.1:{server.server_port}/v1"',
            "-c",
            'model_providers.maze_probe.env_key="MINIGRID_PROBE_KEY"',
            "-c",
            "model_providers.maze_probe.supports_websockets=false",
        ]
        try:
            probe_env = {**env, "MINIGRID_PROBE_KEY": "local"}
            if native:
                with isolated_codex_home(probe_env) as run_env:
                    with codex_server(
                        [*codex_options(cwd, url), *provider_options], cwd, run_env
                    ) as app:
                        app.turn(
                            app.start(model, cwd), "Validate maze tool availability."
                        )
                        received.wait(timeout=12)
            else:
                probe = "Validate maze tool availability."
                command = client_command("codex", model, url, probe, cwd)
                command[-2:-2] = provider_options
                subprocess.run(
                    resolve_command(command, probe_env),
                    env=probe_env,
                    cwd=cwd,
                    input=probe,
                    text=True,
                    encoding="utf-8",
                    capture_output=True,
                    timeout=20,
                    check=False,
                )
        finally:
            server.shutdown()
            worker.join()

    # Codex can list MCP metadata, but the maze server publishes no resources.
    # Input requests are unavailable in the CLI's default mode.
    permitted = {
        "mcp__maze.move",
        TOOL_NAME,
        "list_mcp_resources",
        "list_mcp_resource_templates",
        "read_mcp_resource",
        "functions.list_mcp_resources",
        "functions.list_mcp_resource_templates",
        "functions.read_mcp_resource",
        "request_user_input",
    }
    if (
        not inventory.intersection({"mcp__maze.move", TOOL_NAME})
        or inventory - permitted
    ):
        unexpected = ", ".join(sorted(inventory - permitted))
        detail = f" It exposes {unexpected}." if unexpected else ""
        raise RuntimeError(
            f"Cannot verify a maze-only tool session for Codex model {model}.{detail}"
        )
    return sorted(inventory)
