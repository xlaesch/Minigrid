"""Draw a 2D constraint maze: the board, then each constraint on top of it.

``BoardScene`` draws onto any surface, for the replay renderer. ``BoardViewer``
puts the same drawing in a window that follows a live run.
"""

from __future__ import annotations

import pygame

from minigrid.mazes.frames import ReplayFrame, outcome_label
from minigrid.mazes.maze import Edge, Maze, Position
from minigrid.mazes.palette import (
    AGENT,
    BACKGROUND,
    FLOOR,
    GOAL,
    MUTED,
    OLD_HIT,
    OPTIMAL,
    PANEL,
    START,
    TEXT,
    TRAIL,
    WALL_HIT,
)

SIDE_WIDTH = 300


class BoardScene:
    def __init__(self, surface: pygame.Surface, title: str, maze: Maze):
        pygame.font.init()
        self.surface = surface
        self._title_text = title
        self._title = pygame.font.Font(None, 36)
        self._heading = pygame.font.Font(None, 27)
        self._text = pygame.font.Font(None, 23)
        self._small = pygame.font.Font(None, 19)
        width, height = surface.get_size()
        self.board = pygame.Rect(20, 84, width - 40 - SIDE_WIDTH - 14, height - 104)
        self.cell_px = max(
            6,
            min(
                (self.board.width - 40) // maze.size,
                (self.board.height - 40) // maze.size,
            ),
        )
        span = (maze.size - 1) * self.cell_px
        self._x0 = self.board.centerx - span // 2
        self._y0 = self.board.centery - span // 2
        self._overlay = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        route = maze.optimal_route()
        width = max(3, round(self.cell_px * 0.62))
        for a, b in zip(route, route[1:]):
            pygame.draw.line(
                self._overlay, OPTIMAL, self.cell_center(a), self.cell_center(b), width
            )
        for position in set(route):
            pygame.draw.circle(
                self._overlay, OPTIMAL, self.cell_center(position), width // 2
            )

    # ---- geometry used by constraints ---------------------------------------------

    def shows(self, position: Position) -> bool:
        """Whether this view draws the cell; the board shows every cell."""
        return True

    def cell_center(self, position: Position) -> tuple[int, int]:
        return (
            self._x0 + position[0] * self.cell_px,
            self._y0 + position[1] * self.cell_px,
        )

    def edge_center(self, edge: Edge) -> tuple[int, int]:
        x, y, direction = edge
        cx, cy = self.cell_center((x, y))
        half = self.cell_px // 2
        return (cx + half, cy) if direction == "east" else (cx, cy + half)

    # ---- drawing ----------------------------------------------------------------

    def show(self, frame: ReplayFrame) -> None:
        maze: Maze = frame.maze
        self.surface.fill(BACKGROUND)
        self._label(self._title_text, (20, 16), font=self._title)
        kind = " + ".join(c.spec for c in maze.constraints) or "no constraints"
        self._label(
            f"{maze.size}×{maze.size}   ·   Seed {maze.seed}   ·   {kind}   ·   "
            f"Shortest path {maze.shortest_path}   ·   North is up",
            (22, 52),
            MUTED,
        )
        pygame.draw.rect(self.surface, PANEL, self.board, border_radius=12)
        visited = set(frame.trail)
        self._draw_cells(maze, visited)
        self.surface.blit(self._overlay, (0, 0))
        self._draw_trail(frame.trail)
        self._draw_hits(frame.hits, frame.k)
        for constraint, state in zip(maze.constraints, maze.states):
            constraint.draw(self, maze, state)
        self._draw_markers(maze)
        self._draw_side(frame)

    def _draw_cells(self, maze: Maze, visited: set[Position]) -> None:
        cell = self.cell_px
        track = max(2, cell // 3)
        box = max(3, round(cell * 0.8))
        for y in range(maze.size):
            for x in range(maze.size):
                for direction in ("east", "south"):
                    other = maze.opening((x, y), direction)
                    if other is not None:
                        color = (
                            TRAIL if (x, y) in visited and other in visited else FLOOR
                        )
                        pygame.draw.line(
                            self.surface,
                            color,
                            self.cell_center((x, y)),
                            self.cell_center(other),
                            track,
                        )
        for y in range(maze.size):
            for x in range(maze.size):
                bounds = pygame.Rect(0, 0, box, box)
                bounds.center = self.cell_center((x, y))
                pygame.draw.rect(
                    self.surface,
                    TRAIL if (x, y) in visited else FLOOR,
                    bounds,
                    border_radius=max(1, cell // 10),
                )

    def _draw_trail(self, trail: list[Position]) -> None:
        width = max(2, self.cell_px // 6)
        for a, b in zip(trail, trail[1:]):
            pygame.draw.line(
                self.surface, AGENT, self.cell_center(a), self.cell_center(b), width
            )

    def _draw_hits(self, hits, k: int) -> None:
        cell = self.cell_px
        half, reach = cell // 2, max(2, round(cell * 0.36))
        for position, direction, attempt in hits:
            color = WALL_HIT if attempt == k else OLD_HIT
            width = max(2, cell // 7) + (1 if attempt == k else 0)
            px, py = self.cell_center(position)
            if direction in ("east", "west"):
                x = px + (half if direction == "east" else -half)
                pygame.draw.line(
                    self.surface, color, (x, py - reach), (x, py + reach), width
                )
            else:
                y = py + (half if direction == "south" else -half)
                pygame.draw.line(
                    self.surface, color, (px - reach, y), (px + reach, y), width
                )

    def _draw_markers(self, maze: Maze) -> None:
        cell = self.cell_px
        box = max(3, round(cell * 0.8))
        for position, color in ((maze.start, START), (maze.goal, GOAL)):
            bounds = pygame.Rect(0, 0, box + 4, box + 4)
            bounds.center = self.cell_center(position)
            pygame.draw.rect(
                self.surface, color, bounds, width=max(2, cell // 12), border_radius=3
            )
        px, py = self.cell_center(maze.position)
        pygame.draw.circle(self.surface, BACKGROUND, (px, py), max(3, cell // 4) + 2)
        pygame.draw.circle(self.surface, AGENT, (px, py), max(2, cell // 4))

    def _draw_side(self, frame: ReplayFrame) -> None:
        maze: Maze = frame.maze
        width, height = self.surface.get_size()
        side = pygame.Rect(width - 20 - SIDE_WIDTH, 84, SIDE_WIDTH, height - 104)
        pygame.draw.rect(self.surface, PANEL, side, border_radius=12)
        x, y = side.left + 16, side.top + 14
        self._label(f"Move {frame.k} / {frame.n}", (x, y), font=self._heading)
        y += 36
        rows: list[tuple[str, tuple[int, int, int]]] = [
            (f"Position {list(maze.position)}", TEXT)
        ]
        if maze.last_direction is not None:
            if maze.last_blocked:
                reason = maze.last_blocked_by or "wall"
                rows.append(
                    (f"Blocked by {reason} going {maze.last_direction}", WALL_HIT)
                )
            else:
                rows.append((f"Moved {maze.last_direction}", AGENT))
        for event in maze.last_events:
            rows.append((event.capitalize(), GOAL))
        rows += [
            ("", TEXT),
            (f"Wall hits  {maze.wall_hits}", WALL_HIT if maze.wall_hits else TEXT),
            (f"Reversals  {maze.reversals}", TEXT),
            (f"Cells visited  {len(set(frame.trail))} / {maze.size**2}", TEXT),
            (f"Shortest path  {maze.shortest_path}", TEXT),
        ]
        for constraint, state in zip(maze.constraints, maze.states):
            rows.append(("", TEXT))
            rows += constraint.side_lines(maze, state)
        if frame.outcome is not None:
            done = frame.outcome == "goal"
            rows += [
                ("", TEXT),
                (outcome_label(frame.outcome), GOAL if done else WALL_HIT),
            ]
            if done and maze.attempts:
                rows.append(
                    (f"Efficiency  {maze.shortest_path / maze.attempts:.2f}", TEXT)
                )
        for text, color in rows:
            if text:
                self._label(text, (x, y), color)
            y += 24

        legend = self._legend(maze)
        top = side.bottom - 22 * len(legend) - 10
        if top < y + 6:
            return
        y = top
        for text, draw in legend:
            draw(self.surface, x + 9, y + 8)
            self._label(text, (x + 26, y), MUTED, font=self._small)
            y += 22

    def _legend(self, maze: Maze):
        def optimal(surface, x, y):
            pygame.draw.line(surface, OPTIMAL[:3], (x - 8, y), (x + 8, y), 7)

        def trail(surface, x, y):
            pygame.draw.line(surface, AGENT, (x - 8, y), (x + 8, y), 3)

        def hit(surface, x, y):
            pygame.draw.line(surface, WALL_HIT, (x, y - 7), (x, y + 7), 3)

        def box(color):
            return lambda surface, x, y: pygame.draw.rect(
                surface, color, (x - 6, y - 6, 12, 12), width=2, border_radius=2
            )

        items = [
            ("Shortest path", optimal),
            ("Model's trail", trail),
            ("Blocked move", hit),
            ("Start", box(START)),
            ("Goal", box(GOAL)),
        ]
        for constraint in maze.constraints:
            items += constraint.legend()
        return items

    def _label(self, text: str, position, color=TEXT, *, font=None) -> None:
        self.surface.blit((font or self._text).render(text, True, color), position)


class BoardViewer:
    """A window that follows a live run with the replay board."""

    def __init__(self, title: str = "MiniGrid · Live constraint maze") -> None:
        pygame.display.init()
        pygame.font.init()
        try:
            self._screen = pygame.display.set_mode((1280, 760))
        except pygame.error:
            self.close()
            raise
        pygame.display.set_caption(title)
        self._clock = pygame.time.Clock()
        self._scene: BoardScene | None = None
        self._maze: Maze | None = None
        self._frame: ReplayFrame | None = None
        self.closed = False

    def __enter__(self) -> BoardViewer:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        pygame.display.quit()
        pygame.font.quit()

    def tick(self) -> bool:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            ):
                self.closed = True
        self._clock.tick(60)
        return not self.closed

    def show(self, maze: Maze, model: str, status: str) -> None:
        if maze is not self._maze:
            self._maze = maze
            self._scene = BoardScene(self._screen, model, maze)
            self._frame = ReplayFrame(maze, 0, maze.max_moves, trail=[maze.position])
        assert self._scene is not None and self._frame is not None
        frame = self._frame
        if maze.attempts > frame.k:
            frame.k = maze.attempts
            if maze.last_blocked and maze.last_direction is not None:
                frame.hits.append((maze.position, maze.last_direction, frame.k))
            else:
                frame.trail.append(maze.position)
        # While running, the count is out of the move budget.
        frame.n = maze.max_moves if maze.outcome is None else maze.attempts
        frame.outcome = maze.outcome
        self._scene.show(frame)
        label = self._scene._small.render(f"{status}   ·   Esc to close", True, MUTED)
        width, height = self._screen.get_size()
        self._screen.blit(label, (width - label.get_width() - 22, height - 18))
        pygame.display.flip()
