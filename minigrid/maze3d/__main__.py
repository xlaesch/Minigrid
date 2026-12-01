from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path
from queue import Queue

import pygame

from minigrid.maze3d.audit import print_audit
from minigrid.maze3d.clients import (
    check_login,
    configure_codex_model,
    subscription_environment,
    verify_codex_tools,
)
from minigrid.maze3d.recording import RunRecorder

try:
    from minigrid.maze3d.runner import Episode, evaluate, play
    from minigrid.maze3d.transport import maze_server
except ModuleNotFoundError as error:
    if error.name not in {"mcp", "uvicorn"}:
        raise
    raise SystemExit(
        "Install the benchmark dependencies with pip install -e '.[maze3d]'"
    ) from error

from minigrid.maze3d.viewer import MazeViewer


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run a model through a 3D MiniGrid maze."
    )
    parser.add_argument("--client", required=True, choices=["codex", "claude"])
    parser.add_argument(
        "--model", required=True, help="Model identifier accepted by the client"
    )
    parser.add_argument(
        "--full", action="store_true", help="Evaluate five seeds per size"
    )
    parser.add_argument(
        "--headless", action="store_true", help="Run without a spectator window"
    )
    parser.add_argument(
        "--native-cli",
        action="store_true",
        help="Open the interactive client in a terminal",
    )
    parser.add_argument(
        "--raw-events", action="store_true", help="Print client JSON events to stderr"
    )
    parser.add_argument(
        "--show-reasoning",
        action="store_true",
        help="Request detailed Codex reasoning summaries",
    )
    parser.add_argument(
        "--transcript",
        type=Path,
        help="Append the complete emitted session events as JSONL",
    )
    parser.add_argument(
        "--output", type=Path, help="Append episode JSONL to this file (default stdout)"
    )
    parser.add_argument(
        "--runs",
        type=Path,
        default=Path("runs"),
        help="Folder for replayable episodes and index.csv (default runs/)",
    )
    parser.add_argument("--no-runs", action="store_true", help="Do not save run files")
    args = parser.parse_args()
    if args.show_reasoning and args.client != "codex":
        parser.error("--show-reasoning is supported for Codex")
    if args.transcript is not None and args.output is not None:
        if args.transcript.resolve() == args.output.resolve():
            parser.error("--transcript and --output require separate files")

    try:
        with ExitStack() as stack:
            cwd = stack.enter_context(
                tempfile.TemporaryDirectory(prefix="minigrid-maze-")
            )
            env = subscription_environment()
            check_login(args.client, env, cwd)
            transcript = (
                stack.enter_context(args.transcript.open("a", encoding="utf-8"))
                if args.transcript is not None
                else None
            )

            recorder = None if args.no_runs else RunRecorder(args.runs)

            def audit(event: dict) -> None:
                if transcript is not None:
                    print(
                        json.dumps(event, ensure_ascii=False),
                        file=transcript,
                        flush=True,
                    )
                print_audit(args.client, event, raw=args.raw_events)
                if recorder is not None and (saved := recorder(event)) is not None:
                    print(f"Run saved to {saved}", file=sys.stderr, flush=True)

            if args.client == "codex":
                configure_codex_model(
                    args.model, cwd, env, show_reasoning=args.show_reasoning
                )
                with maze_server(Queue()) as url:
                    tools = verify_codex_tools(
                        args.model, url, cwd, env, native=args.native_cli
                    )
                audit({"type": "maze.tool_inventory", "tools": tools})
            output = (
                stack.enter_context(args.output.open("a", encoding="utf-8"))
                if args.output is not None
                else sys.stdout
            )
            viewer = None if args.headless else stack.enter_context(MazeViewer())

            def run(size: int, seed: int) -> Episode:
                print(
                    f"{args.client}/{args.model} | size {size}, seed {seed}",
                    file=sys.stderr,
                )
                return play(
                    args.client,
                    args.model,
                    size,
                    seed,
                    cwd,
                    env,
                    viewer,
                    audit,
                    native=args.native_cli,
                    native_lifetime=(
                        stack if viewer is not None and not args.full else None
                    ),
                )

            def record(result: Episode) -> None:
                print(result.to_json(), file=output, flush=True)
                audit({"type": "maze.episode_finished", **json.loads(result.to_json())})
                if result.detail:
                    print(result.detail, file=sys.stderr)

            def summary(
                size: int, solved: int, completed: int, efficiency: float | None
            ) -> None:
                text = f"Size {size}: {solved}/{completed} solved"
                if efficiency is not None:
                    text += f", mean efficiency {efficiency:.3f}"
                print(text, file=sys.stderr)

            status = evaluate(args.full, run, record, summary)
            if viewer is not None:
                while viewer.tick():
                    pass
            return status
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, subprocess.TimeoutExpired, pygame.error) as error:
        print(f"Maze benchmark: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
