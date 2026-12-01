"""Animate saved runs of any maze kind as MP4, GIF, or PNG.

    python -m minigrid.mazes.render runs/claude-sonnet/<episode folder>
    python -m minigrid.mazes.render runs/A --compare runs/B --captions

2D constraint runs are drawn as a board with each constraint's objects on it.
3D runs use the live or floors view (``--style``). Every run is replayed and
checked before anything is drawn.
"""

from __future__ import annotations

import sys
from typing import Iterator

import pygame

from minigrid.maze3d.render import Beat, Player, main
from minigrid.mazes.recording import MazeRun, replay
from minigrid.mazes.scene import BoardScene

BOARD_SIZE = (1280, 720)


class BoardPlayer(Player):
    """Plays a 2D constraint-maze run on the board."""

    record: MazeRun

    def _start_replay(self) -> Iterator:
        return replay(self.record)

    def _make_scene(self, style: str, surface: pygame.Surface) -> BoardScene:
        return BoardScene(surface, self.title, self.maze)

    def _draw_scene(self, beat: Beat) -> None:
        self._scene.show(self.frame)


__all__ = ["BoardPlayer", "main"]

if __name__ == "__main__":
    sys.exit(main())
