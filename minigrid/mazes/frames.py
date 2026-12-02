"""What a replay draws at each point: the maze after ``k`` moves, and its trail."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

OUTCOME_LABELS = {
    "goal": "Goal reached",
    "visit_limit": "Visit limit reached",
    "move_limit": "Move limit reached",
    "trap": "Fell into a trap",
    "gave_up": "Model gave up",
    "cancelled": "Cancelled",
    "api_error": "API error",
    "context_limit": "Context limit reached",
    "tool_protocol_error": "Tool protocol error",
    "unfinished": "Unfinished",
}


@dataclass
class ReplayFrame:
    """The replay after ``k`` of ``n`` moves."""

    maze: Any
    k: int
    n: int
    trail: list[tuple[int, ...]] = field(default_factory=list)
    hits: list[tuple[tuple[int, ...], str, int]] = field(default_factory=list)
    """(position, direction, attempt) of every blocked move so far."""
    outcome: str | None = None
    """The recorded outcome, set only on the final frame."""


def outcome_label(outcome: str) -> str:
    return OUTCOME_LABELS.get(outcome, outcome.replace("_", " ").capitalize())
