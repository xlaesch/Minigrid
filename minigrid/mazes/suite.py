"""Run the benchmark suite for several models at once.

    python -m minigrid.mazes.suite                                   # the three Claude models
    python -m minigrid.mazes.suite --model codex:<sol id> --model codex:<astra id>
    python -m minigrid.mazes.suite --check                           # list the runs, play nothing

Each model gets its own stream, and a stream plays its mazes one after another,
so models run in parallel but two runs of one model never overlap. Pass 1 plays
the first two seeds of every maze. If every pass-1 run ended inside the maze
(solved, trap, a limit, or the model giving up), pass 2 plays the third seed. A run that fails
outside the maze (a client error, a usage limit, Ctrl+C) stops that model's
stream, and pass 2 does not start; run the same command again with ``--resume``
to play only what is missing.

Every run is saved to ``runs/`` as usual. The suite also keeps
``runs/suite/log.jsonl`` (one line per run, used by ``--resume``) and each run's
console output under ``runs/suite/logs/``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

from minigrid.mazes.catalog import model_folder, write_index

MAZE_OUTCOMES = frozenset({"goal", "visit_limit", "move_limit", "trap", "gave_up"})
"""Outcomes decided by the model in the maze, including giving up. Anything else
means the run itself went wrong."""

DEFAULT_MODELS = (
    "claude:claude-opus-5-5",
    "claude:claude-sonnet-5-5",
    "claude:claude-haiku-5-5",
)


@dataclass(frozen=True)
class Maze:
    name: str
    maze: str
    size: int
    constraints: tuple[str, ...]
    seeds: tuple[int, int, int]
    """Pass 1 plays the first two seeds, pass 2 the third."""


SUITE: tuple[Maze, ...] = (
    Maze("2d-plain", "2d", 8, (), (0, 1, 2)),
    Maze("2d-doors", "2d", 8, ("doors_keys",), (0, 1, 2)),
    Maze("2d-traps6", "2d", 10, ("traps=6",), (4, 33, 24)),
    Maze("2d-ice-doors", "2d", 8, ("ice", "doors_keys"), (1, 3, 2)),
    Maze("2d-doors2", "2d", 10, ("doors_keys=2",), (7, 15, 1)),
    Maze("3d-plain", "3d", 5, (), (0, 2, 1)),
    Maze("3d-doors", "3d", 4, ("doors_keys",), (0, 1, 2)),
    Maze("3d-traps", "3d", 4, ("traps",), (0, 2, 5)),
    Maze("3d-ice30-doors", "3d", 4, ("ice=30", "doors_keys"), (1, 2, 0)),
)


@dataclass(frozen=True)
class Job:
    client: str
    model: str
    maze: Maze
    seed: int
    stage: int

    @property
    def key(self) -> str:
        return f"{self.client}:{self.model}|{self.maze.name}|{self.seed}"

    @property
    def label(self) -> str:
        return f"{self.client}:{self.model} {self.maze.name} seed {self.seed}"

    def command(self, runs: Path, output: Path) -> list[str]:
        command = [
            sys.executable, "-m", "minigrid.mazes",
            "--client", self.client, "--model", self.model,
            "--maze", self.maze.maze, "--size", str(self.maze.size),
            "--seed", str(self.seed),
            "--headless", "--runs", str(runs), "--output", str(output),
        ]  # fmt: skip
        if self.maze.constraints:
            command += ["--constraint", ",".join(self.maze.constraints)]
        return command


@dataclass
class Result:
    job: Job
    ok: bool
    outcome: str
    detail: str = ""
    attempts: int | None = None
    efficiency: float | None = None

    def to_log(self) -> dict:
        return {
            "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "key": self.job.key,
            "client": self.job.client,
            "model": self.job.model,
            "maze": self.job.maze.name,
            "seed": self.job.seed,
            "pass": self.job.stage,
            "ok": self.ok,
            "outcome": self.outcome,
            "attempts": self.attempts,
            "efficiency": self.efficiency,
            "detail": self.detail,
        }


def parse_model(text: str) -> tuple[str, str]:
    client, sep, model = text.partition(":")
    if not sep or client not in ("claude", "codex") or not model:
        raise argparse.ArgumentTypeError(
            f"use claude:<model> or codex:<model>, not {text!r}"
        )
    return client, model


def plan(models: Sequence[tuple[str, str]], stage: int) -> dict[tuple[str, str], list[Job]]:
    """Each model's jobs for one pass, in suite order."""
    picks = (0, 1) if stage == 1 else (2,)
    return {
        (client, model): [
            Job(client, model, maze, maze.seeds[i], stage)
            for maze in SUITE
            for i in picks
        ]
        for client, model in models
    }


def check_suite() -> list[str]:
    """Problems with the suite's seeds: each must hold its constraints as given."""
    from minigrid.mazes.__main__ import fitting_seeds
    from minigrid.mazes.maze import PlacementError

    problems = []
    for maze in SUITE:
        dims = 3 if maze.maze == "3d" else 2
        for seed in maze.seeds:
            try:
                used = fitting_seeds(
                    maze.size, list(maze.constraints), 1, seed, dims, maze.maze
                )[0]
            except PlacementError as error:
                problems.append(f"{maze.name} seed {seed}: {error}")
                continue
            if used != seed:
                problems.append(
                    f"{maze.name} seed {seed} cannot hold its constraints "
                    f"(the benchmark would use seed {used})"
                )
    return problems


def optimal_moves(maze: Maze, seed: int) -> int:
    from minigrid.mazes import constraints as registry
    from minigrid.mazes.maze import Maze as Grid

    dims = 3 if maze.maze == "3d" else 2
    grid = Grid(
        maze.size, seed, registry.parse(list(maze.constraints)), dims=dims, kind=maze.maze
    )
    return len(grid.optimal_moves)


def play(job: Job, runs: Path, logs: Path) -> Result:
    """Play one job in its own process and read back how it ended."""
    log = logs / model_folder(job.client, job.model) / f"{job.maze.name}-seed{job.seed}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="maze-suite-") as folder:
        output = Path(folder) / "episode.jsonl"
        with log.open("w", encoding="utf-8") as stream:
            code = subprocess.run(
                job.command(runs, output),
                stdout=stream,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                check=False,
            ).returncode
        lines = output.read_text(encoding="utf-8").splitlines() if output.exists() else []
    if not lines:
        return Result(job, False, "no_episode", f"exit code {code}; see {log}")
    episode = json.loads(lines[-1])
    outcome = episode.get("outcome", "unknown")
    result = Result(
        job,
        ok=code == 0 and outcome in MAZE_OUTCOMES,
        outcome=outcome,
        attempts=episode.get("attempts"),
        efficiency=episode.get("efficiency"),
    )
    if episode.get("seed") != job.seed:
        result.ok = False
        result.detail = f"played seed {episode.get('seed')} instead of {job.seed}"
    elif not result.ok:
        result.detail = f"exit code {code}; see {log}"
    return result


class Suite:
    def __init__(
        self,
        runs: Path,
        per_client: int | None,
        player: Callable[[Job, Path, Path], Result] = play,
        echo: Callable[[str], None] = print,
        stagger: float = 1.0,
    ):
        self.runs = runs
        self.home = runs / "suite"
        self.log_file = self.home / "log.jsonl"
        self.player = player
        self.echo = echo
        self.stagger = stagger
        self._lock = threading.Lock()
        self._slots: dict[str, threading.Semaphore] = {}
        self._per_client = per_client

    def done(self) -> set[str]:
        """Keys of jobs that already ended inside the maze."""
        if not self.log_file.exists():
            return set()
        keys = set()
        for line in self.log_file.read_text(encoding="utf-8").splitlines():
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if entry.get("ok"):
                keys.add(entry["key"])
        return keys

    def _slot(self, client: str) -> threading.Semaphore | None:
        if not self._per_client:
            return None
        with self._lock:
            return self._slots.setdefault(client, threading.Semaphore(self._per_client))

    def _record(self, result: Result) -> None:
        with self._lock:
            self.home.mkdir(parents=True, exist_ok=True)
            with self.log_file.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(result.to_log()) + "\n")
            if result.ok:
                eff = "" if result.efficiency is None else f", efficiency {result.efficiency:.2f}"
                self.echo(
                    f"  done  {result.job.label}: {result.outcome}, "
                    f"{result.attempts} attempts{eff}"
                )
            else:
                self.echo(f"  FAIL  {result.job.label}: {result.outcome} ({result.detail})")

    def _stream(self, jobs: list[Job], failures: list[Result]) -> None:
        for job in jobs:
            slot = self._slot(job.client)
            if slot is not None:
                slot.acquire()
            try:
                self.echo(f"  start {job.label}")
                try:
                    result = self.player(job, self.runs, self.home / "logs")
                except Exception as error:  # noqa: BLE001 - reported, stream stops
                    result = Result(job, False, "suite_error", repr(error))
            finally:
                if slot is not None:
                    slot.release()
            self._record(result)
            if not result.ok:
                with self._lock:
                    failures.append(result)
                skipped = len(jobs) - jobs.index(job) - 1
                if skipped:
                    self.echo(
                        f"  stop  {job.client}:{job.model}: "
                        f"{skipped} remaining run(s) in this pass skipped"
                    )
                return

    def run_pass(self, stage: int, models: Sequence[tuple[str, str]], resume: bool) -> list[Result]:
        skip = self.done() if resume else set()
        planned = plan(models, stage)
        streams = {
            model: [job for job in jobs if job.key not in skip]
            for model, jobs in planned.items()
        }
        total = sum(len(jobs) for jobs in streams.values())
        already = sum(len(jobs) for jobs in planned.values()) - total
        self.echo(
            f"Pass {stage}: {total} run(s) across {len(streams)} model(s)"
            + (f", {already} already done" if already else "")
        )
        failures: list[Result] = []
        threads = [
            threading.Thread(target=self._stream, args=(jobs, failures), daemon=True)
            for jobs in streams.values()
            if jobs
        ]
        for thread in threads:
            thread.start()
            time.sleep(self.stagger)  # stagger client start-up
        for thread in threads:
            while thread.is_alive():
                thread.join(0.5)
        return failures


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m minigrid.mazes.suite",
        description="Run the maze suite for several models in parallel, in two passes.",
    )
    parser.add_argument(
        "--model",
        action="append",
        type=parse_model,
        metavar="CLIENT:MODEL",
        help="A model to run, such as claude:claude-opus-5-5 or codex:<model id>. "
        "Repeat for more. Default: Opus, Sonnet, and Haiku 5.5",
    )
    parser.add_argument(
        "--pass",
        dest="stage",
        choices=["1", "2", "both"],
        default="both",
        help="Which pass to play (default both: pass 2 only if pass 1 had no failures)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip runs that runs/suite/log.jsonl shows already ended inside the maze",
    )
    parser.add_argument(
        "--per-client",
        type=int,
        metavar="N",
        help="At most N runs at once per client (for example 2, to ease the Claude "
        "Pro usage limit). Default: one run per model at once",
    )
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="Default runs/")
    parser.add_argument(
        "--check", action="store_true", help="Check the seeds and list the runs, play nothing"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            # Line buffering shows progress at once even when output goes to a file.
            stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    args = build_parser().parse_args(argv)
    models = args.model or [parse_model(text) for text in DEFAULT_MODELS]
    if len(set(models)) != len(models):
        print("Each model can be given once", file=sys.stderr)
        return 2

    problems = check_suite()
    if problems:
        print("The suite's seeds do not fit:", *problems, sep="\n  ", file=sys.stderr)
        return 1
    if args.check:
        for maze in SUITE:
            moves = " / ".join(str(optimal_moves(maze, s)) for s in maze.seeds)
            seeds = ", ".join(map(str, maze.seeds[:2])) + f" | {maze.seeds[2]}"
            print(f"{maze.name:16} size {maze.size:<2} seeds {seeds:9} optimal {moves}")
        per_model = len(SUITE) * 3
        print(f"\n{per_model} runs per model ({len(SUITE) * 2} in pass 1), "
              f"{per_model * len(models)} in all for: "
              + ", ".join(f"{c}:{m}" for c, m in models))
        return 0

    suite = Suite(args.runs.resolve(), args.per_client)
    stages = [1, 2] if args.stage == "both" else [int(args.stage)]
    failures: list[Result] = []
    stopped = False
    try:
        for stage in stages:
            failures = suite.run_pass(stage, models, args.resume)
            if failures:
                print(f"\nPass {stage} had {len(failures)} failure(s) outside the maze:")
                for result in failures:
                    print(f"  {result.job.label}: {result.outcome} ({result.detail})")
                if stage == 1 and 2 in stages:
                    print("Pass 2 not started. Fix the cause, then rerun with --resume.")
                break
            print(f"Pass {stage} finished with every run ending inside the maze.")
    except KeyboardInterrupt:
        print("\nStopped. Rerun with --resume to continue.", file=sys.stderr)
        stopped = True
    finally:
        index = write_index(args.runs)
        print(f"Rebuilt {index}")
    return 130 if stopped else 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
