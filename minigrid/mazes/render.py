"""Animate saved runs of any maze kind as MP4, GIF, or a PNG of the final state.

    python -m minigrid.mazes.render runs/claude-sonnet/<episode folder>
    python -m minigrid.mazes.render runs/A --compare runs/B --captions
    python -m minigrid.mazes.render runs/claude-sonnet/<episode folder> --check

2D runs are drawn as a board, with each constraint drawing its own objects. 3D
runs use the live view, every floor side by side, or a see-through cube
(``--style``); the cube slowly orbits. Every run is
replayed through ``Maze`` before anything is drawn. If any observation the model
received differs from what the maze code produces, the run is refused.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Literal

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np  # noqa: E402
import pygame  # noqa: E402

from minigrid.maze3d.cube import (  # noqa: E402
    DEFAULT_YAW,
    ORBIT_DEGREES_PER_SECOND,
    CubeScene,
)
from minigrid.maze3d.floors import FloorMapScene  # noqa: E402
from minigrid.maze3d.viewer import MazeScene  # noqa: E402
from minigrid.mazes import legacy  # noqa: E402
from minigrid.mazes.catalog import COMPARISONS, resolve_run, runs_root  # noqa: E402
from minigrid.mazes.frames import ReplayFrame  # noqa: E402
from minigrid.mazes.palette import BACKGROUND, MUTED, PANEL, TEXT  # noqa: E402
from minigrid.mazes.recording import MazeRun, ReplayError, replay, verify  # noqa: E402
from minigrid.mazes.scene import BoardScene  # noqa: E402

Style = Literal["live", "floors", "cube"]
Timing = Literal["fixed", "real"]
CLIENT_LABELS = {"codex": "Codex CLI", "claude": "Claude Code"}
DEFAULT_SIZES: dict[str, tuple[int, int]] = {
    "board": (1280, 720),
    "live": (1120, 760),
    "floors": (1280, 720),
    "cube": (1280, 720),
}
CAPTION_HEIGHT = 132
INTRO, OUTRO = 1.0, 2.5


# ---- timing -----------------------------------------------------------------


@dataclass(frozen=True)
class Beat:
    start: float
    k: int
    """Moves applied."""
    caption: int | None
    """Index of the message on screen."""


@dataclass
class Timeline:
    beats: list[Beat]
    total: float

    def at(self, t: float) -> Beat:
        index = bisect_right([beat.start for beat in self.beats], t) - 1
        return self.beats[max(0, index)]


def reading_time(text: str) -> float:
    return min(6.0, max(1.5, len(text.split()) / 3.5))


def build_timeline(
    record: MazeRun,
    timing: Timing,
    *,
    step_seconds: float = 0.3,
    max_pause: float = 2.0,
    speed: float = 1.0,
    captions: bool = False,
) -> Timeline:
    """When each move and caption appears in the video.

    Fixed timing gives every move the same duration and holds each caption long
    enough to read. Real timing follows the recorded timestamps, capping long
    pauses (usually the model thinking) at ``max_pause`` seconds.
    """
    beats = [Beat(0.0, 0, None)]
    t = INTRO
    caption: int | None = None
    messages = record.messages if captions else []

    if timing == "fixed":
        for k in range(len(record.moves) + 1):
            if k:
                beats.append(Beat(t, k, caption))
                t += step_seconds / speed
            for index, message in enumerate(messages):
                if message.after_attempt == k:
                    caption = index
                    beats.append(Beat(t, k, caption))
                    t += reading_time(message.text) / speed
    else:
        events: list[tuple[float, int, str, int]] = [
            (move.t, 0, "move", k) for k, move in enumerate(record.moves, start=1)
        ]
        events += [
            (message.t, 1, "caption", index) for index, message in enumerate(messages)
        ]
        previous = 0.0
        k = 0
        for when, _, kind, value in sorted(events):
            t += min(max(0.0, when - previous), max_pause) / speed
            previous = when
            if kind == "move":
                k = max(k, value)
            else:
                caption = value
            beats.append(Beat(t, k, caption))
        if not record.moves:
            t += step_seconds / speed
    return Timeline(beats, t + OUTRO)


# ---- drawing ----------------------------------------------------------------


def _wrap(font: pygame.font.Font, text: str, width: int, lines: int) -> list[str]:
    words = " ".join(text.split()).split(" ")
    wrapped: list[str] = []
    line = ""
    for word in words:
        trial = f"{line} {word}".strip()
        if font.size(trial)[0] <= width:
            line = trial
            continue
        if line:
            wrapped.append(line)
        line = word
        if len(wrapped) == lines:
            break
    if line and len(wrapped) < lines:
        wrapped.append(line)
    if len(wrapped) == lines and " ".join(wrapped) != " ".join(words):
        last = wrapped[-1]
        while last and font.size(last + " …")[0] > width:
            last = last.rsplit(" ", 1)[0] if " " in last else last[:-1]
        wrapped[-1] = last + " …"
    return wrapped


class Player:
    """Draws one recorded run, advancing its replay as the video plays.

    A 2D run plays on the board. A 3D run plays in the live view or the floors
    view, chosen by ``style``. Captions, caching, and timing are shared.
    """

    def __init__(
        self,
        record: MazeRun,
        style: Style,
        size: tuple[int, int],
        captions: bool,
        orbit: float = ORBIT_DEGREES_PER_SECOND,
    ):
        self.record = record
        self.orbit = orbit
        """Degrees the cube turns per second of video."""
        width, height = size
        self.captions = captions
        self.canvas = pygame.Surface(
            (width, height + (CAPTION_HEIGHT if captions else 0))
        )
        scene_surface = self.canvas.subsurface((0, 0, width, height))
        client = CLIENT_LABELS.get(record.client, record.client)
        self.title = f"{record.model}  ·  {client}"
        self._replay: Iterator = self._start_replay()
        self.maze = next(self._replay)
        self.frame = ReplayFrame(
            self.maze, 0, len(record.moves), trail=[self.maze.position]
        )
        self._scene = self._make_scene(style, scene_surface)
        self.orbits = self.maze.dims == 3 and style in ("live", "cube") and orbit != 0
        """Whether the camera turns with video time, not only with moves."""
        self._font = pygame.font.Font(None, 25)
        self._small = pygame.font.Font(None, 19)
        self._drawn: tuple[int, int | None] | None = None
        self._pixels: np.ndarray | None = None

    def _start_replay(self) -> Iterator:
        return replay(self.record)

    def _make_scene(self, style: str, surface: pygame.Surface):
        if self.maze.dims == 2:
            return BoardScene(surface, self.title, self.maze)
        if style == "live":
            scene = MazeScene(surface)
            scene.cube_hint = "Turning slowly"
            # The first show binds the scene to this maze; later moves add to it.
            scene.show(self.maze, self.title, "")
            return scene
        if style == "cube":
            return CubeScene(surface, self.title, self.maze.optimal_route())
        return FloorMapScene(surface, self.title, self.maze.optimal_route())

    def _draw_scene(self, beat: Beat) -> None:
        if isinstance(self._scene, MazeScene):
            self._scene.mark_visited(self.frame.trail)
            if self.frame.outcome is not None:
                status = self.frame.outcome.replace("_", " ").capitalize()
            else:
                status = f"Replay  ·  move {beat.k} of {self.frame.n}"
            self._scene.show(self.maze, self.title, status)
        else:
            self._scene.show(self.frame)

    def _advance(self, k: int) -> None:
        if k < self.frame.k:
            raise ValueError("Replays only play forward")
        while self.frame.k < k:
            maze = next(self._replay)
            self.frame.k += 1
            if maze.last_blocked:
                assert maze.last_direction is not None
                self.frame.hits.append(
                    (maze.position, maze.last_direction, self.frame.k)
                )
            else:
                self.frame.trail.append(maze.position)
        self.frame.outcome = self.record.outcome if k == self.frame.n else None

    def pixels(self, beat: Beat, t: float = 0.0) -> np.ndarray:
        key: tuple = (beat.k, beat.caption)
        if self.orbits:
            yaw = round((DEFAULT_YAW + self.orbit * t) % 360, 1)
            self._scene.yaw = yaw
            key += (yaw,)
        if key == self._drawn and self._pixels is not None:
            return self._pixels
        self._advance(beat.k)
        self._draw_scene(beat)
        if self.captions:
            self._draw_caption(beat.caption)
        self._drawn = key
        self._pixels = np.ascontiguousarray(
            pygame.surfarray.array3d(self.canvas).swapaxes(0, 1)
        )
        return self._pixels

    def _draw_caption(self, index: int | None) -> None:
        width, height = self.canvas.get_size()
        band = pygame.Rect(0, height - CAPTION_HEIGHT, width, CAPTION_HEIGHT)
        self.canvas.fill(BACKGROUND, band)
        box = band.inflate(-40, -16)
        pygame.draw.rect(self.canvas, PANEL, box, border_radius=12)
        if index is None:
            heading, text = "Model messages appear here", ""
        else:
            message = self.record.messages[index]
            kind = "Reasoning summary" if message.kind == "reasoning" else "Model says"
            heading = f"{kind}  ·  after move {message.after_attempt}"
            text = message.text
        self.canvas.blit(
            self._small.render(heading, True, MUTED), (box.left + 14, box.top + 10)
        )
        y = box.top + 32
        for line in _wrap(self._font, text, box.width - 28, 3):
            self.canvas.blit(self._font.render(line, True, TEXT), (box.left + 14, y))
            y += 24


# ---- output -----------------------------------------------------------------


def _even(frame: np.ndarray) -> np.ndarray:
    height, width = frame.shape[:2]
    if height % 2 == 0 and width % 2 == 0:
        return frame
    return np.pad(frame, ((0, height % 2), (0, width % 2), (0, 0)), mode="edge")


def compose(players: list[Player], beats: list[Beat], t: float = 0.0) -> np.ndarray:
    frames = [player.pixels(beat, t) for player, beat in zip(players, beats)]
    if len(frames) == 1:
        return frames[0]
    gap = np.zeros((frames[0].shape[0], 6, 3), dtype=np.uint8)
    gap[:] = BACKGROUND
    parts = [frames[0]]
    for frame in frames[1:]:
        parts += [gap, frame]
    return np.concatenate(parts, axis=1)


def write(out: Path, players: list[Player], timelines: list[Timeline], fps: int) -> int:
    """Write the video and return the number of frames written."""
    out.parent.mkdir(parents=True, exist_ok=True)
    total = max(timeline.total for timeline in timelines)
    suffix = out.suffix.lower()

    if suffix == ".png":
        final = [timeline.beats[-1] for timeline in timelines]
        from PIL import Image

        Image.fromarray(compose(players, final, total)).save(out)
        return 1

    if suffix == ".gif":
        from PIL import Image

        starts = {beat.start for tl in timelines for beat in tl.beats} | {total}
        if any(player.orbits for player in players):
            # An orbiting camera changes the picture between moves too.
            starts |= {step / 10 for step in range(math.ceil(total * 10))}
        bounds = sorted(starts)
        images: list[Image.Image] = []
        durations: list[int] = []
        previous = None
        for start, end in zip(bounds, bounds[1:]):
            beats = [tl.at(start) for tl in timelines]
            key = tuple((beat.k, beat.caption) for beat in beats)
            if any(player.orbits for player in players):
                key += (round(start, 1),)
            milliseconds = max(20, round((end - start) * 1000))
            if key == previous:
                durations[-1] += milliseconds
                continue
            previous = key
            image = Image.fromarray(compose(players, beats, start))
            images.append(image.convert("P", palette=Image.ADAPTIVE, colors=255))
            durations.append(milliseconds)
        images[0].save(
            out,
            save_all=True,
            append_images=images[1:],
            duration=durations,
            loop=0,
            disposal=1,
        )
        return len(images)

    if suffix != ".mp4":
        raise ValueError("The output must end in .mp4, .gif, or .png")
    import imageio.v2 as imageio

    writer = imageio.get_writer(
        out,
        fps=fps,
        codec="libx264",
        quality=8,
        pixelformat="yuv420p",
        macro_block_size=1,
    )
    count = 0
    try:
        for index in range(math.ceil(total * fps)):
            t = index / fps
            writer.append_data(
                _even(compose(players, [tl.at(t) for tl in timelines], t))
            )
            count += 1
    finally:
        writer.close()
    return count


# ---- command line -----------------------------------------------------------


def load_run(path: Path) -> MazeRun:
    """Load a run file, converting a first-benchmark 3D run in memory."""
    import json

    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ReplayError(f"{path} is not valid JSON: {error}") from error
    if legacy.is_legacy(data):
        print(
            f"{path}: older 3D format; python -m minigrid.mazes.runs organize "
            "updates the file",
            file=sys.stderr,
        )
        return legacy.convert(data)
    return MazeRun.load(path)


def default_output(
    paths: list[Path], style: str, timing: str, captions: bool, suffix: str
) -> Path:
    """Where a render goes when --out is not given.

    A single run renders into its own episode folder, for example
    ``floors-captions.mp4``. A comparison goes to ``runs/comparisons/``.
    """
    name = (
        style
        + ("-real" if timing == "real" else "")
        + ("-captions" if captions else "")
    )
    if len(paths) == 1:
        return paths[0].parent / f"{name}.{suffix}"
    root = runs_root(paths[0]) or paths[0].parent
    label = "__vs__".join(f"{p.parent.parent.name}-{p.parent.name}" for p in paths)
    return root / COMPARISONS / f"{label}-{name}.{suffix}"


def _size(text: str) -> tuple[int, int]:
    try:
        width, height = (int(part) for part in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError("Use WIDTHxHEIGHT, for example 1280x720")
    if width < 480 or height < 360:
        raise argparse.ArgumentTypeError("The smallest size is 480x360")
    return width, height


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m minigrid.mazes.render",
        description="Replay saved maze runs as video after checking them.",
    )
    parser.add_argument(
        "run", type=Path, help="An episode folder, or its run.json, from runs/"
    )
    parser.add_argument("--compare", type=Path, help="A second run to play alongside")
    parser.add_argument(
        "--out",
        type=Path,
        help="Output .mp4, .gif, or .png (default: inside the episode folder, "
        "or runs/comparisons/ with --compare)",
    )
    parser.add_argument(
        "--format",
        choices=["mp4", "gif", "png"],
        default="mp4",
        help="File type when --out is not given",
    )
    parser.add_argument(
        "--check", action="store_true", help="Verify the runs without rendering"
    )
    parser.add_argument(
        "--style",
        choices=["live", "floors", "cube"],
        default="live",
        help="3D runs only. live: the spectator window's view; floors: every "
        "level side by side; cube: the whole maze as a see-through cube. live "
        "and cube orbit slowly. 2D runs always use the board",
    )
    parser.add_argument(
        "--timing",
        choices=["fixed", "real"],
        default="fixed",
        help="fixed: equal time per move; real: the recorded pace",
    )
    parser.add_argument("--step-seconds", type=float, default=0.3)
    parser.add_argument(
        "--max-pause",
        type=float,
        default=2.0,
        help="Longest recorded pause kept in real timing, in seconds",
    )
    parser.add_argument("--speed", type=float, default=1.0, help="Playback multiplier")
    parser.add_argument(
        "--orbit",
        type=float,
        default=ORBIT_DEGREES_PER_SECOND,
        metavar="DEGREES",
        help="3D live and cube styles: how far the cube turns per second of video "
        f"(default {ORBIT_DEGREES_PER_SECOND:g}, one turn every "
        f"{360 / ORBIT_DEGREES_PER_SECOND:g} s; 0 keeps it still)",
    )
    parser.add_argument(
        "--captions",
        action="store_true",
        help="Show the model's messages under the maze",
    )
    parser.add_argument("--fps", type=int, default=30, help="Frames per second for MP4")
    parser.add_argument(
        "--size", type=_size, help="Size of each run's view, WIDTHxHEIGHT"
    )
    args = parser.parse_args(argv)
    if args.speed <= 0 or args.step_seconds <= 0 or args.max_pause < 0 or args.fps <= 0:
        parser.error("--speed, --step-seconds and --fps must be positive")

    records = []
    paths = [resolve_run(args.run)]
    if args.compare is not None:
        paths.append(resolve_run(args.compare))
    for path in paths:
        try:
            record = load_run(path)
            check = verify(record)
        except (OSError, ReplayError) as error:
            print(f"Refusing to render {path}: {error}", file=sys.stderr)
            return 1
        print(
            f"{path}: {check.moves} moves match the maze "
            f"({record.client}/{record.model}, {record.label}, size {record.size}, "
            f"seed {record.seed}, outcome {record.outcome})",
            file=sys.stderr,
        )
        if not check.generator_matches:
            print(
                f"{path}: the maze generator no longer carves this layout from seed "
                f"{record.seed}; using the walls stored in the run file",
                file=sys.stderr,
            )
        records.append(record)
    if args.check:
        return 0

    boards = [record.dims == 2 for record in records]
    style = "board" if all(boards) else args.style
    # Side-by-side views must share one size.
    size = args.size or DEFAULT_SIZES["board" if any(boards) else args.style]
    if args.out is None:
        args.out = default_output(paths, style, args.timing, args.captions, args.format)
    pygame.font.init()
    try:
        players = [
            Player(record, args.style, size, args.captions, args.orbit)
            for record in records
        ]
        timelines = [
            build_timeline(
                record,
                args.timing,
                step_seconds=args.step_seconds,
                max_pause=args.max_pause,
                speed=args.speed,
                captions=args.captions,
            )
            for record in records
        ]
        frames = write(args.out, players, timelines, args.fps)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Could not write {args.out}: {error}", file=sys.stderr)
        return 1
    finally:
        pygame.font.quit()
    if args.out.suffix.lower() == ".png":
        print(f"Wrote {args.out}", file=sys.stderr)
    else:
        seconds = max(timeline.total for timeline in timelines)
        print(f"Wrote {args.out} ({frames} frames, {seconds:.1f} s)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
