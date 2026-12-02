"""Run a model through a maze: choose the model, the maze, and the constraints.

    python -m minigrid.mazes --client claude --model sonnet
    python -m minigrid.mazes --client claude --model sonnet --constraint doors_keys
    python -m minigrid.mazes --client claude --model sonnet --maze 3d --size 5
    python -m minigrid.mazes --client claude --model sonnet --maze 2d-large
    python -m minigrid.mazes --client codex --model gpt-6.2-sol --constraint doors_keys=2 --full
    python -m minigrid.mazes --list-constraints

Every episode is saved under runs/<client>-<model>/<time>-<maze>-size<N>-seed<S>/
and listed in runs/index.csv.
"""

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

from minigrid.mazes import constraints as registry
from minigrid.mazes.audit import print_audit
from minigrid.mazes.clients import (
    check_client,
    configure_codex_model,
    subscription_environment,
    verify_codex_tools,
)
from minigrid.mazes.maze import Maze, PlacementError, check_dimensions
from minigrid.mazes.recording import MazeRecorder

try:
    from minigrid.mazes.runner import Episode, evaluate, play
    from minigrid.mazes.transport import maze_server
except ModuleNotFoundError as error:
    if error.name not in {"mcp", "uvicorn"}:
        raise
    raise SystemExit(
        "Install the benchmark dependencies with pip install -e '.[mazes]'"
    ) from error

MAZES = {
    "2d": {"dims": 2, "size": 8, "full": (6, 8, 10, 12, 16, 20, 24, 30)},
    "2d-large": {"dims": 2, "size": 40, "full": (32, 40, 48, 56, 64)},
    "3d": {"dims": 3, "size": 5, "full": tuple(range(5, 16))},
}
SEEDS_PER_SIZE = 5


def fitting_seeds(
    size: int,
    specs: list[str],
    count: int,
    start: int = 0,
    dims: int = 2,
    kind: str | None = None,
) -> list[int]:
    """The first ``count`` seeds from ``start`` whose maze fits the constraints.

    A constraint such as doors_keys needs enough side branches, so some seeds
    cannot hold it. Those are skipped, and the seed used is always recorded.
    """
    seeds: list[int] = []
    seed = start
    while len(seeds) < count:
        if seed - start >= 50 * count:
            raise PlacementError(
                f"Only {len(seeds)} of the seeds {start}-{seed - 1} fit "
                f"{', '.join(specs)} in a size-{size} {kind or f'{dims}d'} maze"
            )
        try:
            Maze(size, seed, registry.parse(specs), dims=dims, kind=kind)
            seeds.append(seed)
        except PlacementError:
            pass
        seed += 1
    return seeds


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m minigrid.mazes",
        description="Run a model through a maze with the constraints you choose.",
    )
    choose = parser.add_argument_group("what to test")
    choose.add_argument("--client", choices=["claude", "codex"])
    choose.add_argument("--model", help="Model name the client accepts, e.g. sonnet")
    choose.add_argument(
        "--maze",
        choices=sorted(MAZES),
        default="2d",
        help="2d (default), 2d-large (the 2D maze at 32-64 cells per side), "
        "or 3d, Alex's cube",
    )
    choose.add_argument(
        "--constraint",
        action="append",
        default=[],
        metavar="NAME[=OPTION]",
        help="Constraint to add; repeat or comma-separate to combine "
        "(see --list-constraints)",
    )
    choose.add_argument(
        "--size",
        type=int,
        help="Cells per side (default 8 for 2d, 40 for 2d-large, 5 for 3d)",
    )
    choose.add_argument("--seed", type=int, default=0, help="First seed to try")
    choose.add_argument(
        "--full",
        action="store_true",
        help="Five seeds per size over the standard sizes, stopping after the "
        "first size with no solves",
    )
    choose.add_argument(
        "--list-constraints", action="store_true", help="Show the constraints and exit"
    )
    watch = parser.add_argument_group("watching")
    watch.add_argument("--headless", action="store_true", help="No live window")
    watch.add_argument(
        "--native-cli",
        action="store_true",
        help="Open the interactive client in a terminal (Linux)",
    )
    watch.add_argument(
        "--raw-events", action="store_true", help="Print client JSON events"
    )
    watch.add_argument(
        "--show-reasoning",
        action="store_true",
        help="Ask Codex for detailed reasoning summaries",
    )
    save = parser.add_argument_group("saving")
    save.add_argument(
        "--runs",
        type=Path,
        default=Path("runs"),
        help="Folder for episodes and index.csv (default runs/)",
    )
    save.add_argument("--no-runs", action="store_true", help="Do not save episodes")
    save.add_argument(
        "--output", type=Path, help="Also append episode JSONL to this file"
    )
    save.add_argument(
        "--transcript", type=Path, help="Also append every event as JSONL"
    )
    return parser


def check_arguments(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> tuple[list[str], int, tuple[int, ...]]:
    """The constraint specs, dimensions, and sizes to run, or a usage error."""
    if args.client is None or args.model is None:
        parser.error("--client and --model are required")
    try:
        specs = [c.spec for c in registry.parse(args.constraint)]
    except ValueError as error:
        parser.error(str(error))
    if args.show_reasoning and args.client != "codex":
        parser.error("--show-reasoning is supported for Codex")
    if (
        args.transcript
        and args.output
        and args.transcript.resolve() == args.output.resolve()
    ):
        parser.error("--transcript and --output need separate files")
    kind = MAZES[args.maze]
    dims = kind["dims"]
    if args.size is not None and args.size < 2:
        parser.error("--size must be at least 2")
    sizes = kind["full"] if args.full else (args.size or kind["size"],)
    try:
        for size in sizes:
            check_dimensions(registry.parse(specs), dims, size)
    except ValueError as error:
        parser.error(str(error))
    return specs, dims, sizes


def open_viewer(stack: ExitStack, dims: int):
    """The live window for this maze kind."""
    if dims == 2:
        from minigrid.mazes.scene import BoardViewer

        return stack.enter_context(BoardViewer())
    from minigrid.maze3d.viewer import MazeViewer

    return stack.enter_context(MazeViewer())


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_constraints:
        for name, kind in sorted(registry.REGISTRY.items()):
            print(f"{name:<14} {kind.summary}")
        print(f"\nMazes: {', '.join(sorted(MAZES))} (choose with --maze)")
        return 0
    specs, dims, sizes = check_arguments(parser, args)

    seed_cache: dict[int, list[int]] = {}

    def seeds(size: int) -> list[int]:
        if size not in seed_cache:
            count = SEEDS_PER_SIZE if args.full else 1
            seed_cache[size] = fitting_seeds(
                size, specs, count, args.seed, dims, args.maze
            )
            if not args.full and seed_cache[size][0] != args.seed:
                print(
                    f"Seed {args.seed} cannot hold {', '.join(specs)}; "
                    f"using seed {seed_cache[size][0]}",
                    file=sys.stderr,
                )
        return seed_cache[size]

    try:
        with ExitStack() as stack:
            cwd = stack.enter_context(
                tempfile.TemporaryDirectory(prefix="minigrid-maze-")
            )
            env = subscription_environment()
            version = check_client(args.client, env, cwd)
            print(f"{args.client} {version}, signed in", file=sys.stderr)
            recorder = None if args.no_runs else MazeRecorder(args.runs)
            transcript = (
                stack.enter_context(args.transcript.open("a", encoding="utf-8"))
                if args.transcript is not None
                else None
            )

            def audit(event: dict) -> None:
                if transcript is not None:
                    print(
                        json.dumps(event, ensure_ascii=False),
                        file=transcript,
                        flush=True,
                    )
                print_audit(args.client, event, raw=args.raw_events)
                if recorder is not None and (saved := recorder(event)) is not None:
                    print(f"Run saved to {saved.parent}", file=sys.stderr, flush=True)

            if args.client == "codex":
                configure_codex_model(
                    args.model, cwd, env, show_reasoning=args.show_reasoning
                )
                directions = Maze(2, 0, dims=dims).directions
                with maze_server(Queue(), directions) as url:
                    tools = verify_codex_tools(
                        args.model, url, cwd, env, native=args.native_cli
                    )
                audit({"type": "maze.tool_inventory", "tools": tools})
            output = (
                stack.enter_context(args.output.open("a", encoding="utf-8"))
                if args.output is not None
                else None
            )
            viewer = None if args.headless else open_viewer(stack, dims)

            def run(size: int, seed: int) -> Episode:
                maze = Maze(
                    size, seed, registry.parse(specs), dims=dims, kind=args.maze
                )
                print(
                    f"{args.client}/{args.model} | {maze.label} | "
                    f"size {size}, seed {seed}",
                    file=sys.stderr,
                )
                return play(
                    args.client,
                    args.model,
                    maze,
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
                if output is not None:
                    print(result.to_json(), file=output, flush=True)
                audit({"type": "maze.episode_finished", **json.loads(result.to_json())})
                if result.detail:
                    print(result.detail, file=sys.stderr)

            def summary(size: int, solved: int, completed: int, efficiency) -> None:
                text = f"Size {size}: {solved}/{completed} solved"
                if efficiency is not None:
                    text += f", mean efficiency {efficiency:.3f}"
                print(text, file=sys.stderr)

            status = evaluate(run, record, summary, sizes, seeds)
            if viewer is not None:
                while viewer.tick():
                    pass
            return status
    except KeyboardInterrupt:
        return 130
    except (
        PlacementError,
        OSError,
        RuntimeError,
        subprocess.TimeoutExpired,
        pygame.error,
    ) as error:
        print(f"Maze benchmark: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
