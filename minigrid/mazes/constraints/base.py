"""What every constraint provides.

A constraint is layered on the base 2D maze. It can

- lay out its objects in a new maze (``place``) or reload a recorded layout
  (``load``/``dump``), and put them in the MiniGrid grid (``install``);
- keep its own state, which must be hashable so the solver can search over it
  (``initial_state``);
- allow, block, or change a single move (``enter``), carry a move on in the
  same direction (``slides``), and mirror state changes back into the grid
  (``sync``);
- add fields to what the model observes (``observe``) and explain its rules in
  the prompt (``prompt``);
- report its own counts (``metrics``);
- draw itself on the replay board (``draw``, ``side_lines``, ``legend``).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, ClassVar

if TYPE_CHECKING:
    import pygame

    from minigrid.mazes.maze import Direction, Maze, Position
    from minigrid.mazes.scene import BoardScene

Color = tuple[int, int, int]


@dataclass
class Entry:
    """A constraint's verdict on one move."""

    state: Any = None
    events: list[str] = field(default_factory=list)
    blocked_by: str | None = None
    extra_cost: int = 0
    outcome: str | None = None
    """End the episode with this outcome when the move enters the cell (``trap``)."""


class Constraint:
    name: ClassVar[str]
    summary: ClassVar[str]
    """One line for --help and the README."""
    adds_loops: ClassVar[bool] = False
    """Whether ``place`` opens extra passages; such a constraint runs alone."""
    flat_only: ClassVar[bool] = False
    """Whether the constraint works only in 2D mazes."""
    fixed_size: ClassVar[int | None] = None
    """The only maze size the constraint's layout fits, if it has one."""

    def __init__(self, option: str | None = None):
        self.option = option

    @property
    def spec(self) -> str:
        """How this constraint is written on the command line."""
        return self.name if self.option is None else f"{self.name}={self.option}"

    # ---- layout ---------------------------------------------------------------

    def place(self, maze: Maze, rng: random.Random) -> None:
        """Choose where this constraint's objects go in a new maze."""

    def dump(self) -> dict:
        """The layout as JSON, so a recorded maze can be rebuilt exactly."""
        return {}

    def load(self, maze: Maze, data: dict) -> None:
        """Restore a layout written by ``dump``."""

    def install(self, maze: Maze) -> None:
        """Put this constraint's MiniGrid objects into ``maze.grid``."""

    # ---- rules ----------------------------------------------------------------

    def initial_state(self, maze: Maze) -> Any:
        return None

    def enter(
        self,
        maze: Maze,
        position: Position,
        direction: Direction,
        destination: Position,
        state: Any,
    ) -> Entry:
        """Decide a move through an open passage. The default allows it."""
        return Entry(state)

    def slides(
        self, maze: Maze, position: Position, direction: Direction, state: Any
    ) -> bool:
        """Whether a move that just entered ``position`` keeps going.

        If any constraint says yes, the move continues one more cell in the same
        direction, and stops in place when that next cell is blocked.
        """
        return False

    def sync(self, maze: Maze, before: Any, after: Any) -> None:
        """Mirror a change of state in the MiniGrid grid."""

    # ---- the model's view -----------------------------------------------------

    def observe(self, maze: Maze, state: Any) -> dict:
        return {}

    def prompt(self, maze: Maze) -> str:
        return ""

    def metrics(self, maze: Maze) -> dict:
        return {}

    # ---- drawing --------------------------------------------------------------

    def draw(self, scene: BoardScene, maze: Maze, state: Any) -> None:
        """Draw this constraint's objects on the board.

        Use ``scene.cell_center``, ``scene.edge_center``, and ``scene.cell_px``, and
        skip cells where ``scene.shows(position)`` is false: the live 3D view only
        shows the current floor.
        """

    def side_lines(self, maze: Maze, state: Any) -> list[tuple[str, Color]]:
        """Lines for the stats panel."""
        return []

    def legend(self) -> list[tuple[str, Callable[[pygame.Surface, int, int], None]]]:
        """(label, draw at center x, y) pairs for the legend."""
        return []
