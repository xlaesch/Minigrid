"""Run a model through a 2D maze with the constraints you choose.

    python -m minigrid.mazes --client claude --model sonnet
    python -m minigrid.mazes --client claude --model sonnet --constraint doors_keys
    python -m minigrid.mazes --client claude --model sonnet --constraint doors_keys=2 --full
    python -m minigrid.mazes --list-constraints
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

from minigrid.maze3d.audit import print_audit
from minigrid.maze3d.clients import (
    check_login,
    configure_codex_model,
    subscription_environment,
    verify_codex_tools,
)
from minigrid.mazes import constraints as registry
from minigrid.mazes.maze import DIRECTIONS, Maze, PlacementError
from minigrid.mazes.recording import MazeRecorder

try:
    from minigrid.maze3d.runner import Episode, evaluate, play
    from minigrid.maze3d.transport import maze_server
except ModuleNotFoundError as error:
    if error.name not in {"mcp", "uvicorn"}:
        raise
    raise SystemExit(
        "Install the benchmark dependencies with pip install -e '.[maze3d]'"
    ) from error

FULL_SIZES = (6, 8, 10, 12, 16, 20, 24, 30)
SEEDS_PER_SIZE = 5


def fitting_seeds(size: int, specs: list[str], count: int, start: int = 0) -> list[int]:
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
                f"{', '.join(specs)} in a {size}x{size} maze"
            )
        try:
            Maze(size, seed, registry.parse(specs))
            seeds.append(seed)
        except PlacementError:
            pass
        seed += 1
    return seeds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m minigrid.mazes",
        description="Run a model through a 2D maze with constraints.",
    )
    parser.add_argument("--client", choices=["codex", "claude"])
    parser.add_argument("--model", help="Model identifier accepted by the client")
    parser.add_argument(
        "--constraint",
        action="append",
        default=[],
        metavar="NAME[=OPTION]",
        help="Constraint to test; repeat or comma-separate to combine. "
        "See --list-constraints",
    )
    parser.add_argument(
        "--list-constraints", action="store_true", help="Show the constraints and exit"
    )
    parser.add_argument(
        "--size", type=int, default=8, help="Cells per side (default 8)"
    )
    parser.add_argument("--seed", type=int, default=0, help="First seed to try")
    parser.add_argument(
        "--full",
        action="store_true",
        help=f"Five seeds per size from {FULL_SIZES[0]} to {FULL_SIZES[-1]}, "
        "stopping after the first size with no solves",
    )
    parser.add_argument("--headless", action="store_true", help="No live window")
    parser.add_argument(
        "--native-cli",
        action="store_true",
        help="Open the interactive client in a terminal (Linux)",
    )
    parser.add_argument("--raw-events", action="store_true")
    parser.add_argument("--show-reasoning", action="store_true", help="Codex only")
    parser.add_argument(
        "--output", type=Path, help="Append episode JSONL to this file (default stdout)"
    )
    parser.add_argument(
        "--runs",
        type=Path,
        default=Path("runs"),
        help="Folder for runs (default runs/)",
    )
    parser.add_argument("--no-runs", action="store_true", help="Do not save runs")
    args = parser.parse_args(argv)

    if args.list_constraints:
        for name, kind in sorted(registry.REGISTRY.items()):
            print(f"{name:<14} {kind.summary}")
        print(f"{'3d':<14} Not a constraint here yet; use python -m minigrid.maze3d")
        return 0
    if args.client is None or args.model is None:
        parser.error("--client and --model are required")
    if any(
        part.strip().startswith("3d")
        for chunk in args.constraint
        for part in chunk.split(",")
    ):
        parser.error(
            "3d is not available as a constraint yet; use python -m minigrid.maze3d"
        )
    try:
        specs = [c.spec for c in registry.parse(args.constraint)]
    except ValueError as error:
        parser.error(str(error))
    if args.size < 2:
        parser.error("--size must be at least 2")
    if args.show_reasoning and args.client != "codex":
        parser.error("--show-reasoning is supported for Codex")

    sizes = FULL_SIZES if args.full else (args.size,)
    seed_cache: dict[int, list[int]] = {}

    def seeds(size: int) -> list[int]:
        if size not in seed_cache:
            count = SEEDS_PER_SIZE if args.full else 1
            seed_cache[size] = fitting_seeds(size, specs, count, args.seed)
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
            check_login(args.client, env, cwd)
            recorder = None if args.no_runs else MazeRecorder(args.runs)

            def audit(event: dict) -> None:
                print_audit(args.client, event, raw=args.raw_events)
                if recorder is not None and (saved := recorder(event)) is not None:
                    print(f"Run saved to {saved}", file=sys.stderr, flush=True)

            if args.client == "codex":
                configure_codex_model(
                    args.model, cwd, env, show_reasoning=args.show_reasoning
                )
                with maze_server(Queue(), DIRECTIONS) as url:
                    tools = verify_codex_tools(
                        args.model, url, cwd, env, native=args.native_cli
                    )
                audit({"type": "maze.tool_inventory", "tools": tools})
            output = (
                stack.enter_context(args.output.open("a", encoding="utf-8"))
                if args.output is not None
                else sys.stdout
            )
            viewer = None
            if not args.headless:
                from minigrid.mazes.scene import BoardViewer

                viewer = stack.enter_context(BoardViewer())

            def run(size: int, seed: int) -> Episode:
                label = ", ".join(specs) or "no constraints"
                print(
                    f"{args.client}/{args.model} | {label} | size {size}, seed {seed}",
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
                    make_maze=lambda s, n: Maze(s, n, registry.parse(specs)),
                )

            def record(result: Episode) -> None:
                print(result.to_json(), file=output, flush=True)
                audit({"type": "maze.episode_finished", **json.loads(result.to_json())})
                if result.detail:
                    print(result.detail, file=sys.stderr)

            def summary(size: int, solved: int, completed: int, efficiency) -> None:
                text = f"Size {size}: {solved}/{completed} solved"
                if efficiency is not None:
                    text += f", mean efficiency {efficiency:.3f}"
                print(text, file=sys.stderr)

            status = evaluate(args.full, run, record, summary, sizes=sizes, seeds=seeds)
            if viewer is not None:
                while viewer.tick():
                    pass
            return status
    except KeyboardInterrupt:
        return 130
    except PlacementError as error:
        print(f"Maze benchmark: {error}", file=sys.stderr)
        return 1
    except (OSError, RuntimeError, subprocess.TimeoutExpired, pygame.error) as error:
        print(f"Maze benchmark: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
