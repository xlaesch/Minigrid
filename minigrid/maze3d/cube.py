"""The 3D maze as a see-through cube, seen in perspective from above.

Every passage is a line between two cell centers, so a gap between cells is a
wall. Passages between levels are yellow. The model's level is drawn bright,
on a floor plate, with its walls as translucent panels; the other levels fade
back. The start, the goal, the model, and the model's trail stay bright
wherever they are. Constraints draw their own objects (keys, doors, ice,
traps) through the same projection.

The camera turns around the vertical axis (``yaw``) and looks down at
``pitch`` degrees. The live window turns it with the mouse; videos orbit.
"""

from __future__ import annotations

import math
from typing import Callable, Sequence

import pygame
import pygame.gfxdraw

from minigrid.maze3d.floors import SIDE_WIDTH, FloorMapScene
from minigrid.mazes.frames import ReplayFrame
from minigrid.mazes.maze import Maze, Position
from minigrid.mazes.palette import AGENT, BACKGROUND, GOAL, MUTED, START

LEVEL_GAP = 1.5
"""Vertical spacing of levels in cell widths; over 1 keeps the floors apart."""
DEFAULT_YAW = 32.0
DEFAULT_PITCH = 38.0
ORBIT_DEGREES_PER_SECOND = 4.0
"""Default video orbit speed: one full turn every 90 seconds."""
# The cube's colors. Structure stays in calm, cool slate tones, brightest on
# the model's level; warm color is kept for passages up and down.
EDGE = (58, 74, 96)
"""The cube's outline."""
PLATE = (34, 48, 68)
PLATE_EDGE = (88, 110, 140)
"""The floor plate under each level."""
PASSAGE = (158, 170, 188)
"""Passages on the model's level."""
PASSAGE_FAR = (98, 112, 134)
"""Passages on the other levels."""
VISITED = (96, 196, 210)
VISITED_FAR = (76, 138, 154)
"""Passages the model has walked, on its level and elsewhere."""
LIFT_NEAR = (214, 178, 118)
LIFT_FAR = (104, 94, 78)
"""Passages up and down: touching the model's level, and elsewhere."""
WALL_FILL = (118, 142, 172)
WALL_EDGE = (182, 200, 224)
"""The walls on the model's level."""
ROUTE = (78, 84, 134)
"""The shortest path: a soft indigo band under the passages."""
TRAIL_LINE = (126, 212, 236)
"""The model's trail."""

Color = tuple[int, int, int]


def mix(color: Sequence[int], other: Sequence[int], t: float) -> Color:
    return tuple(round(a + (b - a) * t) for a, b in zip(color[:3], other[:3]))


class Camera:
    """Perspective projection of maze coordinates into a screen rectangle."""

    def __init__(self, size: int, rect: pygame.Rect, yaw: float, pitch: float):
        self.center = (size - 1) / 2
        self.yaw, self.pitch = math.radians(yaw), math.radians(pitch)
        self.distance = size * 3.2
        self.rect = rect
        # Fit the cube's bounding sphere in the rectangle.
        radius = math.sqrt(2 * (size / 2) ** 2 + (size * LEVEL_GAP / 2) ** 2)
        self.focal = (
            min(rect.width, rect.height) * 0.6 * (self.distance - radius) / radius
        )

    def project(self, x: float, y: float, level: float) -> tuple[float, float, float, float]:
        """(screen x, screen y, depth, scale). East is +x, south +y, up +level."""
        wx = x - self.center
        wy = (level - self.center) * LEVEL_GAP
        wz = y - self.center
        cos_y, sin_y = math.cos(self.yaw), math.sin(self.yaw)
        rx = wx * cos_y - wz * sin_y
        rz = wx * sin_y + wz * cos_y
        cos_p, sin_p = math.cos(self.pitch), math.sin(self.pitch)
        ry = wy * cos_p + rz * sin_p
        depth = rz * cos_p - wy * sin_p + self.distance
        scale = self.focal / depth
        return (
            self.rect.centerx + rx * scale,
            self.rect.centery - ry * scale,
            depth,
            scale,
        )


class _Projected:
    """The geometry constraints draw with, mapped through the camera."""

    def __init__(self, surface: pygame.Surface, camera: Camera, cell_px: int):
        self.surface = surface
        self._camera = camera
        self.cell_px = cell_px

    def shows(self, position: Position) -> bool:
        return len(position) == 3

    def cell_center(self, position: Position) -> tuple[int, int]:
        x, y, _, _ = self._camera.project(*position)
        return round(x), round(y)

    def edge_center(self, edge) -> tuple[int, int]:
        *position, direction = edge
        a = self.cell_center(tuple(position))
        b = self.cell_center(Maze.neighbor(tuple(position), direction))
        return (a[0] + b[0]) // 2, (a[1] + b[1]) // 2


def draw_cube(
    surface: pygame.Surface,
    rect: pygame.Rect,
    maze: Maze,
    *,
    trail: Sequence[Position] = (),
    route: Sequence[Position] = (),
    yaw: float = DEFAULT_YAW,
    pitch: float = DEFAULT_PITCH,
    font: pygame.font.Font | None = None,
) -> None:
    """Draw ``maze`` as a see-through cube filling ``rect``."""
    n = maze.size
    level = maze.position[2]
    camera = Camera(n, rect, yaw, pitch)
    items: list[tuple[float, Callable[[], None]]] = []

    lo, hi = -0.5, n - 0.5
    corners = [(x, y, z) for x in (lo, hi) for y in (lo, hi) for z in (lo, hi)]
    depths = [camera.project(*c)[2] for c in corners]
    near, far = min(depths), max(depths)

    def fog(color, depth, strength=0.45) -> Color:
        """Fade toward the background with distance (depth may carry a sort bias)."""
        t = min(1.0, max(0.0, (depth - near) / (far - near + 1e-9)))
        return mix(color, BACKGROUND, strength * t)

    def line(a, b, color, width, cap, bias=0.0, fade=0.45):
        pa, pb = camera.project(*a), camera.project(*b)
        depth = (pa[2] + pb[2]) / 2 + bias

        def draw():
            w = max(1, min(cap, round(width * (pa[3] + pb[3]) / 2)))
            pygame.draw.line(surface, fog(color, depth, fade), pa[:2], pb[:2], w)

        items.append((depth, draw))

    def ball(p, color, radius, cap, outline=False, bias=0.0, fade=0.35):
        pp = camera.project(*p)
        depth = pp[2] + bias

        def draw():
            r = max(2, min(cap, round(radius * pp[3])))
            if outline:
                pygame.draw.circle(surface, BACKGROUND, pp[:2], r + 2)
            pygame.draw.circle(surface, fog(color, depth, fade), pp[:2], r)

        items.append((depth, draw))

    def panel(points, color, alpha, edge=None, edge_alpha=0):
        projected = [camera.project(*p) for p in points]
        depth = sum(p[2] for p in projected) / len(projected)

        def draw():
            polygon = [(round(p[0]), round(p[1])) for p in projected]
            pygame.gfxdraw.filled_polygon(
                surface, polygon, (*fog(color, depth, 0.35), alpha)
            )
            if edge_alpha:
                outline = fog(edge or color, depth, 0.35)
                pygame.gfxdraw.aapolygon(surface, polygon, (*outline, edge_alpha))

        items.append((depth, draw))

    # The cube's edges, drawn behind everything near them.
    for a in corners:
        for b in corners:
            if a < b and sum(i != j for i, j in zip(a, b)) == 1:
                line(a, b, EDGE, 0.02, 2, bias=5)

    # A faint plate under each level; the model's level is brighter.
    for z in range(n):
        h = z - 0.35 / LEVEL_GAP
        plate = [(lo, lo, h), (hi, lo, h), (hi, hi, h), (lo, hi, h)]
        here = z == level
        if here:
            panel(plate, PLATE, 150, PLATE_EDGE, 150)
        else:
            panel(plate, PLATE, 22, PLATE_EDGE, 34)

    # The shortest path, a soft band under the passages.
    for a, b in zip(route, route[1:]):
        line(a, b, ROUTE, 0.17, 8, bias=0.02, fade=0.3)

    # Passages: a line is an opening, a gap is a wall.
    visited = set(trail)
    nodes = n <= 9  # Dots on every cell only while they stay readable.
    for z in range(n):
        for y in range(n):
            for x in range(n):
                p = (x, y, z)
                for direction in ("east", "south", "up"):
                    other = maze.opening(p, direction)
                    if other is None:
                        continue
                    if direction == "up":
                        if level in (z, z + 1):
                            line(p, other, LIFT_NEAR, 0.06, 4)
                        else:
                            line(p, other, LIFT_FAR, 0.04, 2)
                        continue
                    walked = p in visited and other in visited
                    if z == level:
                        line(p, other, VISITED if walked else PASSAGE, 0.13, 7)
                    else:
                        line(p, other, VISITED_FAR if walked else PASSAGE_FAR, 0.06, 4)
                if nodes or p in visited:
                    if z == level:
                        color = VISITED if p in visited else PASSAGE
                        ball(p, color, 0.1, 6)
                    else:
                        color = VISITED_FAR if p in visited else PASSAGE_FAR
                        ball(p, color, 0.06, 3)

    # The walls of the model's level, as translucent panels.
    top = level + 0.3 / LEVEL_GAP
    bottom = level - 0.35 / LEVEL_GAP
    for y in range(n):
        for x in range(n):
            p = (x, y, level)
            for direction, (dx, dy) in (("east", (1, 0)), ("south", (0, 1))):
                if not maze.in_bounds((x + dx, y + dy, level)):
                    continue
                if maze.opening(p, direction) is not None:
                    continue
                if direction == "east":
                    a, b = (x + 0.5, y - 0.5), (x + 0.5, y + 0.5)
                else:
                    a, b = (x - 0.5, y + 0.5), (x + 0.5, y + 0.5)
                panel(
                    [(*a, bottom), (*b, bottom), (*b, top), (*a, top)],
                    WALL_FILL,
                    48,
                    WALL_EDGE,
                    170,
                )

    # The model's trail, the start, and the goal.
    for a, b in zip(trail, trail[1:]):
        here = a[2] == level and b[2] == level
        line(a, b, TRAIL_LINE, 0.05, 3 if here else 2, bias=-0.01, fade=0.4)
    ball(maze.start, START, 0.16, 9, outline=True, fade=0)
    ball(maze.goal, GOAL, 0.22, 12, outline=True, fade=0)

    clip = surface.get_clip()
    surface.set_clip(rect)
    for _, draw in sorted(items, key=lambda item: -item[0]):
        draw()

    # Constraints draw on top, through the projection, then the model.
    cell_px = max(10, min(36, round(camera.focal / camera.distance * 1.3)))
    projected = _Projected(surface, camera, cell_px)
    for constraint, state in zip(maze.constraints, maze.states):
        constraint.draw(projected, maze, state)
    px, py, _, scale = camera.project(*maze.position)
    radius = max(6, min(15, round(0.26 * scale)))
    pygame.draw.circle(surface, BACKGROUND, (px, py), radius + 3)
    pygame.draw.circle(surface, AGENT, (px, py), radius)
    pygame.draw.circle(surface, (226, 246, 255), (px, py), radius, width=1)

    if font is not None:
        # Each level's label sits left of its plate's leftmost corner on screen.
        for z in range(n):
            h = z - 0.35 / LEVEL_GAP
            x, y, _, _ = min(
                (camera.project(cx, cy, h) for cx in (lo, hi) for cy in (lo, hi)),
                key=lambda point: point[0],
            )
            label = font.render(f"Level {z + 1}", True, AGENT if z == level else MUTED)
            surface.blit(label, (round(x) - label.get_width() - 8, round(y) - 8))
    surface.set_clip(clip)


class CubeScene(FloorMapScene):
    """A replay of a 3D run as a see-through cube, with the floors view's side
    panel of running numbers. Set ``yaw`` to turn the camera."""

    def __init__(self, surface: pygame.Surface, title: str, route: list[Position]):
        super().__init__(surface, title, route)
        self.yaw = DEFAULT_YAW
        self.pitch = DEFAULT_PITCH

    def show(self, frame: ReplayFrame) -> None:
        maze = frame.maze
        self._screen.fill(BACKGROUND)
        self._label(self._title_text, (20, 16), font=self._title)
        self._label(
            f"{maze.size}×{maze.size}×{maze.size}   ·   Seed {maze.seed}   ·   "
            f"Shortest path {maze.shortest_path}   ·   "
            "Lines are passages, gaps are walls",
            (22, 52),
            MUTED,
        )
        width, height = self._screen.get_size()
        area = pygame.Rect(20, 84, width - 40 - SIDE_WIDTH - 14, height - 104)
        draw_cube(
            self._screen,
            area,
            maze,
            trail=frame.trail,
            route=self._route,
            yaw=self.yaw,
            pitch=self.pitch,
            font=self._small,
        )
        self._draw_side(frame)

    def _legend(self) -> list[tuple[str, str]]:
        return [
            ("Shortest path", "optimal"),
            ("Model's trail", "trail"),
            ("Walls on the model's level", "wall"),
            ("Up / down passage", "lift"),
            ("Start", "start"),
            ("Goal", "goal"),
        ]

    def _legend_icon(self, kind: str, cx: int, cy: int) -> None:
        if kind == "optimal":
            pygame.draw.line(self._screen, ROUTE, (cx - 8, cy), (cx + 8, cy), 7)
        elif kind == "trail":
            pygame.draw.line(self._screen, TRAIL_LINE, (cx - 8, cy), (cx + 8, cy), 3)
        elif kind == "wall":
            pygame.draw.rect(self._screen, WALL_EDGE, (cx - 3, cy - 8, 6, 16), width=1)
        elif kind == "lift":
            pygame.draw.line(self._screen, LIFT_NEAR, (cx, cy - 8), (cx, cy + 8), 3)
        else:
            super()._legend_icon(kind, cx, cy)
