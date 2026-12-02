"""Every floor of the cube at once, for replays.

This is the flat counterpart to the live view. Each level is its own top-down
panel, with the shortest path shaded underneath, the model's trail on top, and
a red mark on every wall the model walked into. A side panel keeps the running
numbers. A cube with one level would show as a single 2D maze.
"""

from __future__ import annotations

import math

import pygame

from minigrid.mazes.frames import ReplayFrame, outcome_label
from minigrid.mazes.maze import Direction, Maze, Position
from minigrid.mazes.palette import (
    AGENT,
    BACKGROUND,
    FLOOR,
    GOAL,
    LIFT,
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

__all__ = ["FloorMapScene", "ReplayFrame", "outcome_label"]


def _grid_shape(count: int, width: int, height: int, size: int) -> tuple[int, int, int]:
    """Columns, rows and cell size that make the floors as large as possible."""
    best = (1, count, 1)
    for cols in range(1, count + 1):
        rows = math.ceil(count / cols)
        cell = min(
            (width / cols - 24) / size,
            (height / rows - 44) / size,
        )
        if cell > best[2]:
            best = (cols, rows, int(cell))
    return best


class FloorMapScene:
    def __init__(self, surface: pygame.Surface, title: str, route: list[Position]):
        pygame.font.init()
        self._screen = surface
        self._title_text = title
        self._route = route
        self._title = pygame.font.Font(None, 36)
        self._heading = pygame.font.Font(None, 27)
        self._text = pygame.font.Font(None, 23)
        self._small = pygame.font.Font(None, 19)
        self._layout: dict[int, tuple[pygame.Rect, int, int, int]] = {}
        self._overlay: pygame.Surface | None = None

    @property
    def surface(self) -> pygame.Surface:
        return self._screen

    # ---- layout -------------------------------------------------------

    def _prepare(self, maze: Maze) -> None:
        if self._layout:
            return
        width, height = self._screen.get_size()
        area = pygame.Rect(20, 84, width - 40 - SIDE_WIDTH - 14, height - 84 - 20)
        cols, rows, cell = _grid_shape(maze.size, area.width, area.height, maze.size)
        cell = max(4, cell)
        panel_w, panel_h = area.width // cols, area.height // rows
        for z in range(maze.size):
            row, col = divmod(z, cols)
            panel = pygame.Rect(
                area.left + col * panel_w + 4,
                area.top + row * panel_h + 4,
                panel_w - 8,
                panel_h - 8,
            )
            x0 = panel.centerx - (maze.size - 1) * cell // 2
            y0 = (
                panel.top
                + 34
                + max(0, (panel.height - 38 - maze.size * cell) // 2)
                + cell // 2
            )
            self._layout[z] = (panel, x0, y0, cell)

        self._overlay = pygame.Surface(self._screen.get_size(), pygame.SRCALPHA)
        width = max(3, round(cell * 0.62))
        for a, b in zip(self._route, self._route[1:]):
            if a[2] == b[2]:
                pygame.draw.line(
                    self._overlay, OPTIMAL, self._point(a), self._point(b), width
                )
            else:
                for end in (a, b):
                    pygame.draw.circle(
                        self._overlay, OPTIMAL, self._point(end), width // 2 + 2, 3
                    )
        for position in self._route:
            pygame.draw.circle(
                self._overlay, OPTIMAL, self._point(position), width // 2
            )

    def _point(self, position: Position) -> tuple[int, int]:
        _, x0, y0, cell = self._layout[position[2]]
        return x0 + position[0] * cell, y0 + position[1] * cell

    # ---- geometry used by constraints ---------------------------------------------

    def shows(self, position: Position) -> bool:
        """Whether this view draws the cell; every floor is shown."""
        return True

    @property
    def cell_px(self) -> int:
        return self._layout[0][3]

    def cell_center(self, position: Position) -> tuple[int, int]:
        return self._point(position)

    def edge_center(self, edge) -> tuple[int, int]:
        *position, direction = edge
        cx, cy = self._point(tuple(position))
        half = self.cell_px // 2
        return (cx + half, cy) if direction == "east" else (cx, cy + half)

    # ---- drawing ------------------------------------------------------

    def show(self, frame: ReplayFrame) -> None:
        maze = frame.maze
        self._prepare(maze)
        self._screen.fill(BACKGROUND)
        self._label(self._title_text, (20, 16), font=self._title)
        self._label(
            f"{maze.size}×{maze.size}×{maze.size}   ·   Seed {maze.seed}   ·   "
            f"Shortest path {maze.shortest_path}   ·   "
            f"Every level, North is up",
            (22, 52),
            MUTED,
        )
        visited = set(frame.trail)
        for z in range(maze.size):
            self._draw_level(maze, z, visited)
        assert self._overlay is not None
        self._screen.blit(self._overlay, (0, 0))
        self._draw_trail(frame.trail)
        self._draw_hits(frame.hits, frame.k)
        for constraint, state in zip(maze.constraints, maze.states):
            constraint.draw(self, maze, state)
        self._draw_markers(maze)
        self._draw_side(frame)

    def _draw_level(self, maze: Maze, z: int, visited: set[Position]) -> None:
        panel, x0, y0, cell = self._layout[z]
        current = maze.position[2] == z
        pygame.draw.rect(self._screen, PANEL, panel, border_radius=10)
        if current:
            pygame.draw.rect(self._screen, AGENT, panel, width=2, border_radius=10)
        self._label(
            f"Level {z + 1}",
            (panel.left + 12, panel.top + 10),
            AGENT if current else MUTED,
            font=self._small if cell < 14 else self._text,
        )
        track = max(2, cell // 3)
        box = max(3, round(cell * 0.8))
        for y in range(maze.size):
            for x in range(maze.size):
                origin = (x, y, z)
                point = (x0 + x * cell, y0 + y * cell)
                for direction in ("east", "south"):
                    neighbor = maze.passage(origin, direction)
                    if neighbor is not None:
                        end = (x0 + neighbor[0] * cell, y0 + neighbor[1] * cell)
                        color = (
                            TRAIL
                            if origin in visited and neighbor in visited
                            else FLOOR
                        )
                        pygame.draw.line(self._screen, color, point, end, track)
        for y in range(maze.size):
            for x in range(maze.size):
                bounds = pygame.Rect(0, 0, box, box)
                bounds.center = (x0 + x * cell, y0 + y * cell)
                pygame.draw.rect(
                    self._screen,
                    TRAIL if (x, y, z) in visited else FLOOR,
                    bounds,
                    border_radius=max(1, cell // 10),
                )

    def _draw_trail(self, trail: list[Position]) -> None:
        if not trail:
            return
        cell = self._layout[trail[0][2]][3]
        width = max(2, cell // 6)
        for a, b in zip(trail, trail[1:]):
            if a[2] == b[2]:
                pygame.draw.line(
                    self._screen, AGENT, self._point(a), self._point(b), width
                )

    def _draw_hits(self, hits: list[tuple[Position, Direction, int]], k: int) -> None:
        for position, direction, attempt in hits:
            color = WALL_HIT if attempt == k else OLD_HIT
            px, py = self._point(position)
            cell = self._layout[position[2]][3]
            half, reach = cell // 2, max(2, round(cell * 0.36))
            width = max(2, cell // 7) + (1 if attempt == k else 0)
            if direction in ("east", "west"):
                x = px + (half if direction == "east" else -half)
                pygame.draw.line(
                    self._screen, color, (x, py - reach), (x, py + reach), width
                )
            elif direction in ("north", "south"):
                y = py + (half if direction == "south" else -half)
                pygame.draw.line(
                    self._screen, color, (px - reach, y), (px + reach, y), width
                )
            else:
                # Up and down hits get a cross on the side of the cell where the
                # matching lift arrow would be.
                box = max(3, round(cell * 0.8))
                cx = px + (-1 if direction == "up" else 1) * box // 4
                cy = py - box // 4
                arm = max(2, cell // 9)
                pygame.draw.line(
                    self._screen,
                    color,
                    (cx - arm, cy - arm),
                    (cx + arm, cy + arm),
                    width,
                )
                pygame.draw.line(
                    self._screen,
                    color,
                    (cx - arm, cy + arm),
                    (cx + arm, cy - arm),
                    width,
                )

    def _draw_markers(self, maze: Maze) -> None:
        for z in range(maze.size):
            _, x0, y0, cell = self._layout[z]
            box = max(3, round(cell * 0.8))
            for y in range(maze.size):
                for x in range(maze.size):
                    position = (x, y, z)
                    px, py = x0 + x * cell, y0 + y * cell
                    if position == (0, 0, 0) or position == maze.goal:
                        bounds = pygame.Rect(0, 0, box + 4, box + 4)
                        bounds.center = (px, py)
                        pygame.draw.rect(
                            self._screen,
                            GOAL if position == maze.goal else START,
                            bounds,
                            width=max(2, cell // 12),
                            border_radius=3,
                        )
                    for direction, side in (("up", -1), ("down", 1)):
                        if maze.passage(position, direction) is not None:
                            self._arrow(
                                px + side * box // 4,
                                py + box // 3,
                                max(2, cell // 9),
                                side,
                                LIFT,
                            )
        px, py = self._point(maze.position)
        cell = self._layout[maze.position[2]][3]
        pygame.draw.circle(self._screen, BACKGROUND, (px, py), max(3, cell // 4) + 2)
        pygame.draw.circle(self._screen, AGENT, (px, py), max(2, cell // 4))

    def _draw_side(self, frame: ReplayFrame) -> None:
        maze = frame.maze
        width, height = self._screen.get_size()
        side = pygame.Rect(width - 20 - SIDE_WIDTH, 84, SIDE_WIDTH, height - 104)
        pygame.draw.rect(self._screen, PANEL, side, border_radius=12)
        x, y = side.left + 16, side.top + 14
        self._label(f"Move {frame.k} / {frame.n}", (x, y), font=self._heading)
        y += 36
        position = maze.position
        rows: list[tuple[str, tuple[int, int, int]]] = [
            (f"Position {list(position)}", TEXT),
            (f"Level {position[2] + 1} of {maze.size}", TEXT),
        ]
        if maze.last_direction is not None:
            if maze.last_blocked:
                rows.append((f"Blocked going {maze.last_direction}", WALL_HIT))
            else:
                rows.append((f"Moved {maze.last_direction}", AGENT))
        rows += [
            ("", TEXT),
            (f"Wall hits  {maze.wall_hits}", WALL_HIT if maze.wall_hits else TEXT),
            (f"Reversals  {maze.reversals}", TEXT),
            (f"Cells visited  {len(set(frame.trail))} / {maze.size**3}", TEXT),
            (f"Shortest path  {maze.shortest_path}", TEXT),
            (f"Goal  {list(maze.goal)}", GOAL),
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
            y += 26

        legend = self._legend()
        extra = [item for c in maze.constraints for item in c.legend()]
        top = side.bottom - 24 * (len(legend) + len(extra)) - 10
        if top < y + 6:
            return  # Too short for the legend; the numbers matter more.
        y = top
        for text, kind in legend:
            self._legend_icon(kind, x + 9, y + 8)
            self._label(text, (x + 26, y), MUTED, font=self._small)
            y += 24
        for text, draw in extra:
            draw(self._screen, x + 9, y + 8)
            self._label(text, (x + 26, y), MUTED, font=self._small)
            y += 24

    def _legend(self) -> list[tuple[str, str]]:
        """(label, icon kind) for the side panel's legend."""
        return [
            ("Shortest path", "optimal"),
            ("Model's trail", "trail"),
            ("Wall hit  (× = up or down)", "hit"),
            ("Up / down passage", "lift"),
            ("Start", "start"),
            ("Goal", "goal"),
        ]

    def _legend_icon(self, kind: str, cx: int, cy: int) -> None:
        if kind == "optimal":
            pygame.draw.line(
                self._screen, OPTIMAL[:3], (cx - 8, cy), (cx + 8, cy), 7
            )
        elif kind == "trail":
            pygame.draw.line(self._screen, AGENT, (cx - 8, cy), (cx + 8, cy), 3)
        elif kind == "hit":
            pygame.draw.line(self._screen, WALL_HIT, (cx, cy - 7), (cx, cy + 7), 3)
        elif kind == "lift":
            self._arrow(cx - 4, cy, 4, -1, LIFT)
            self._arrow(cx + 5, cy, 4, 1, LIFT)
        else:
            pygame.draw.rect(
                self._screen,
                START if kind == "start" else GOAL,
                (cx - 6, cy - 6, 12, 12),
                width=2,
                border_radius=2,
            )

    def _label(self, text: str, position, color=TEXT, *, font=None) -> None:
        self._screen.blit((font or self._text).render(text, True, color), position)

    def _arrow(self, x: int, y: int, radius: int, side: int, color) -> None:
        pygame.draw.polygon(
            self._screen,
            color,
            (
                (x, y + side * radius),
                (x - radius, y - side * radius),
                (x + radius, y - side * radius),
            ),
        )
