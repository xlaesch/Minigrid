from __future__ import annotations

import math
from typing import Iterable

import pygame

from minigrid.maze3d.environment import DIRECTIONS, Maze3D, Position
from minigrid.mazes.palette import (  # noqa: E402
    AGENT,
    BACKGROUND,
    DIM_FLOOR,
    FLOOR,
    GOAL,
    LIFT,
    MUTED,
    PANEL,
    START,
    TEXT,
    TRAIL,
    WALL_HIT,
)

Point = tuple[int, int]


class MazeScene:
    """Draw the active floor and its place in the cube onto any surface.

    The live window and the off-screen replay renderer share this drawing.
    """

    def __init__(self, surface: pygame.Surface) -> None:
        pygame.font.init()
        self._screen = surface
        self._title = pygame.font.Font(None, 38)
        self._heading = pygame.font.Font(None, 29)
        self._text = pygame.font.Font(None, 23)
        self._small = pygame.font.Font(None, 19)
        self._frame: tuple[Maze3D, str, str] | None = None
        self._visited: set[Position] = set()
        self._floor_view = (0, 0, 4, 0)
        """(x0, y0, cell size, level) of the floor panel, for constraints."""

    # ---- geometry used by constraints -------------------------------------------

    @property
    def cell_px(self) -> int:
        return self._floor_view[2]

    def shows(self, position: Position) -> bool:
        """Only the current floor is drawn."""
        return len(position) == 3 and position[2] == self._floor_view[3]

    def cell_center(self, position: Position) -> Point:
        x0, y0, cell, _ = self._floor_view
        return x0 + position[0] * cell, y0 + position[1] * cell

    def edge_center(self, edge) -> Point:
        *position, direction = edge
        cx, cy = self.cell_center(tuple(position))
        half = self.cell_px // 2
        return (cx + half, cy) if direction == "east" else (cx, cy + half)

    @property
    def surface(self) -> pygame.Surface:
        return self._screen

    def mark_visited(self, positions: Iterable[Position]) -> None:
        """Shade cells the agent passed between two calls to show."""
        self._visited.update(positions)

    def show(self, maze: Maze3D, model: str, status: str) -> None:
        if self._frame is None or self._frame[0] is not maze:
            self._visited.clear()
        self._visited.add(maze.position)
        self._frame = (maze, model, status)

        self._screen.fill(BACKGROUND)
        width, height = self._screen.get_size()
        self._label(model, (20, 16), font=self._title)
        self._label(
            f"{maze.size}×{maze.size}×{maze.size}   ·   Seed {maze.seed}   ·   "
            f"{maze.attempts}/{maze.max_moves} attempts   ·   {maze.wall_hits} wall hits",
            (22, 53),
            MUTED,
        )
        self._label(f"Goal on level {maze.goal[2] + 1}  {maze.goal}", (22, 77), GOAL)
        header = f"On level {maze.position[2] + 1}  {maze.position}"
        if maze.last_direction is not None:
            verb = "Blocked going" if maze.last_blocked else "Moved"
            header += f"   ·   {verb} {maze.last_direction}"
        self._label(header, (22, 101), WALL_HIT if maze.last_blocked else AGENT)

        panel_width = max(1, width - 40)
        panel_height = max(1, height - 178)
        floor = pygame.Rect(20, 132, panel_width, panel_height)
        if width >= 700:
            floor.width = round((panel_width - 12) * 0.56)
            stack = pygame.Rect(
                floor.right + 12,
                floor.top,
                panel_width - floor.width - 12,
                panel_height,
            )
            self._draw_stack(maze, stack)
        self._draw_floor(maze, floor)

        status_labels = {
            "Goal": "Goal reached",
            "Visit limit": "Visit limit reached",
            "Move limit": "Move limit reached",
        }
        status_color = GOAL if status == "Goal" else TEXT
        self._label(status_labels.get(status, status), (22, height - 29), status_color)

    def _label(self, text: str, position: Point, color=TEXT, *, font=None) -> None:
        self._screen.blit((font or self._text).render(text, True, color), position)

    def _panel(self, panel: pygame.Rect, title: str, subtitle: str) -> None:
        pygame.draw.rect(self._screen, PANEL, panel, border_radius=12)
        self._label(title, (panel.left + 14, panel.top + 12), font=self._heading)
        self._label(
            subtitle, (panel.left + 14, panel.top + 37), MUTED, font=self._small
        )

    def _draw_floor(self, maze: Maze3D, panel: pygame.Rect) -> None:
        level = maze.position[2]
        self._panel(
            panel,
            f"Current floor · Level {level + 1}/{maze.size}",
            "North is up  ·  Brighter tiles are visited",
        )
        cell = max(
            4, min((panel.width - 84) // maze.size, (panel.height - 154) // maze.size)
        )
        x0 = panel.centerx - (maze.size - 1) * cell // 2
        y0 = (
            panel.top
            + 70
            + max(0, (panel.height - 154 - maze.size * cell) // 2)
            + cell // 2
        )
        track = max(2, cell // 3)
        box = max(3, round(cell * 0.8))
        self._floor_view = (x0, y0, cell, level)

        for y in range(maze.size):
            for x in range(maze.size):
                origin = (x, y, level)
                point = (x0 + x * cell, y0 + y * cell)
                for direction in ("east", "south"):
                    neighbor = maze.passage(origin, direction)
                    if neighbor is not None:
                        end = (x0 + neighbor[0] * cell, y0 + neighbor[1] * cell)
                        color = (
                            TRAIL
                            if origin in self._visited and neighbor in self._visited
                            else FLOOR
                        )
                        pygame.draw.line(self._screen, color, point, end, track)

        for y in range(maze.size):
            for x in range(maze.size):
                position = (x, y, level)
                px, py = x0 + x * cell, y0 + y * cell
                bounds = pygame.Rect(0, 0, box, box)
                bounds.center = (px, py)
                pygame.draw.rect(
                    self._screen,
                    TRAIL if position in self._visited else FLOOR,
                    bounds,
                    border_radius=3,
                )
                if position == (0, 0, 0) or position == maze.goal:
                    color = GOAL if position == maze.goal else START
                    pygame.draw.rect(
                        self._screen,
                        color,
                        bounds,
                        width=max(1, cell // 15),
                        border_radius=3,
                    )
                for direction, side in (("up", -1), ("down", 1)):
                    if maze.passage(position, direction) is not None:
                        self._arrow(
                            px + side * box // 4, py + box // 3, max(2, cell // 9), side
                        )

        # Constraints draw on the current floor, under the model's marker.
        constraints = getattr(maze, "constraints", ())
        for constraint, state in zip(constraints, getattr(maze, "states", ())):
            constraint.draw(self, maze, state)
        px, py = self.cell_center(maze.position)
        pygame.draw.circle(self._screen, BACKGROUND, (px, py), max(3, cell // 5) + 2)
        pygame.draw.circle(self._screen, AGENT, (px, py), max(2, cell // 5))

        legend_y = panel.bottom - 40
        x = panel.left + 14
        for label, color in (
            ("Model", AGENT),
            ("Start", START),
            ("Goal", GOAL),
            ("Up", LIFT),
            ("Down", LIFT),
        ):
            point = (x + 5, legend_y - 12)
            if label == "Model":
                pygame.draw.circle(self._screen, color, point, 4)
            elif label in {"Up", "Down"}:
                self._arrow(*point, 4, -1 if label == "Up" else 1)
            else:
                pygame.draw.rect(
                    self._screen, color, (x + 1, legend_y - 16, 9, 9), width=1
                )
            legend = self._small.render(label, True, color)
            self._screen.blit(legend, (x + 15, legend_y - 18))
            x += 30 + legend.get_width()
        for constraint in constraints:
            for label, draw in constraint.legend():
                draw(self._screen, x + 5, legend_y - 12)
                legend = self._small.render(label, True, MUTED)
                self._screen.blit(legend, (x + 15, legend_y - 18))
                x += 30 + legend.get_width()
        distances = maze.observe()["wall_distances"]
        paths = "  ·  ".join(
            f"{d.title()} {distances[d]}" for d in DIRECTIONS if distances[d]
        )
        self._label(
            f"Open here (cells)   {paths}",
            (panel.left + 14, legend_y + 6),
            MUTED,
            font=self._small,
        )

    def _arrow(self, x: int, y: int, radius: int, side: int) -> None:
        pygame.draw.polygon(
            self._screen,
            LIFT,
            (
                (x, y + side * radius),
                (x - radius, y - side * radius),
                (x + radius, y - side * radius),
            ),
        )

    def _draw_stack(self, maze: Maze3D, panel: pygame.Rect) -> None:
        self._panel(panel, "3D cutaway", "The current level stays centered")
        level = maze.position[2]
        visible = range(max(0, level - 1), min(maze.size, level + 2))
        span = maze.size - 1
        center_y = (panel.top + 65 + panel.bottom - 21) / 2
        gap = max(10, (panel.height - 102) / 3)
        scale = max(
            2,
            min(
                (panel.width - 70) / (math.sqrt(3) * maze.size), gap * 0.78 / maze.size
            ),
        )

        def project(x: int, y: int, z: int) -> Point:
            return (
                round(panel.centerx + 12 + (x - y) * scale * math.sqrt(3) / 2),
                round(center_y + (level - z) * gap + (x + y - span) * scale / 2),
            )

        for z in visible:
            color = FLOOR if z == level else DIM_FLOOR
            for y in range(maze.size):
                for x in range(maze.size):
                    point = project(x, y, z)
                    pygame.draw.circle(
                        self._screen, color, point, max(2, round(scale * 0.26))
                    )
                    for direction in ("east", "south"):
                        neighbor = maze.passage((x, y, z), direction)
                        if neighbor is not None:
                            pygame.draw.line(
                                self._screen,
                                color,
                                point,
                                project(*neighbor),
                                max(2, round(scale * 0.23)),
                            )
            label_y = round(center_y + (level - z) * gap - scale * span / 2) - 2
            self._label(
                f"Level {z + 1}",
                (panel.left + 14, label_y),
                AGENT if z == level else MUTED,
                font=self._small,
            )

        # Constraints draw themselves on the visible levels through the projection.
        cutaway = _Cutaway(self._screen, project, visible, max(8, round(scale * 1.1)))
        for constraint, state in zip(
            getattr(maze, "constraints", ()), getattr(maze, "states", ())
        ):
            constraint.draw(cutaway, maze, state)

        # Constraint status (keys carried, doors opened) at the foot of the panel.
        lines = [
            line
            for constraint, state in zip(
                getattr(maze, "constraints", ()), getattr(maze, "states", ())
            )
            for line in constraint.side_lines(maze, state)
        ]
        for index, (text, color) in enumerate(lines):
            self._label(
                text,
                (panel.left + 14, panel.bottom - 24 - 22 * (len(lines) - 1 - index)),
                color,
                font=self._small,
            )

        if maze.goal[2] in visible:
            pygame.draw.circle(
                self._screen, GOAL, project(*maze.goal), max(4, round(scale * 0.32))
            )
        for direction in ("up", "down"):
            neighbor = maze.passage(maze.position, direction)
            if neighbor is not None:
                pygame.draw.line(
                    self._screen, LIFT, project(*maze.position), project(*neighbor), 2
                )
                pygame.draw.circle(self._screen, LIFT, project(*neighbor), 4, width=1)
        pygame.draw.circle(
            self._screen, AGENT, project(*maze.position), max(4, round(scale * 0.32))
        )


class _Cutaway:
    """The geometry constraints draw with, mapped onto the 3D cutaway's levels."""

    def __init__(self, surface, project, levels: range, cell_px: int) -> None:
        self.surface = surface
        self._project = project
        self._levels = levels
        self.cell_px = cell_px

    def shows(self, position: Position) -> bool:
        return len(position) == 3 and position[2] in self._levels

    def cell_center(self, position: Position) -> Point:
        return self._project(*position)

    def edge_center(self, edge) -> Point:
        *position, direction = edge
        a = self._project(*position)
        b = self._project(*Maze3D.neighbor(tuple(position), direction))
        return (a[0] + b[0]) // 2, (a[1] + b[1]) // 2


class MazeViewer(MazeScene):
    """Show the active floor and its place in the cube as the agent moves."""

    def __init__(self) -> None:
        pygame.display.init()
        pygame.font.init()
        try:
            screen = pygame.display.set_mode((1120, 760), pygame.RESIZABLE)
        except pygame.error:
            self.close()
            raise
        pygame.display.set_caption("MiniGrid · Live 3D Maze")
        super().__init__(screen)
        self._clock = pygame.time.Clock()
        self.closed = False

    def __enter__(self) -> MazeViewer:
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
            elif event.type == pygame.VIDEORESIZE and self._frame is not None:
                self._screen = pygame.display.get_surface() or self._screen
                self.show(*self._frame)
        self._clock.tick(60)
        return not self.closed

    def show(self, maze: Maze3D, model: str, status: str) -> None:
        super().show(maze, model, status)
        width, height = self._screen.get_size()
        dismiss = self._small.render("Esc to close", True, MUTED)
        self._screen.blit(dismiss, (width - dismiss.get_width() - 22, height - 26))
        pygame.display.flip()
