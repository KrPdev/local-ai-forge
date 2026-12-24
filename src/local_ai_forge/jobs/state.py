"""The job state machine.

Terminal states are final. Resuming a job creates a NEW job linked to its parent
and to a verified checkpoint, so history is never rewritten and an ambiguous
operation is never silently run twice.
"""

from __future__ import annotations

QUEUED, RUNNING, CANCEL_REQUESTED = "queued", "running", "cancel_requested"
SUCCEEDED, FAILED, CANCELLED, INTERRUPTED = "succeeded", "failed", "cancelled", "interrupted"

MOVES: dict[str, frozenset[str]] = {
    QUEUED: frozenset({RUNNING, CANCELLED, FAILED, INTERRUPTED}),
    RUNNING: frozenset({CANCEL_REQUESTED, SUCCEEDED, FAILED, INTERRUPTED}),
    CANCEL_REQUESTED: frozenset({CANCELLED, SUCCEEDED, FAILED, INTERRUPTED}),
    SUCCEEDED: frozenset(),
    FAILED: frozenset(),
    CANCELLED: frozenset(),
    INTERRUPTED: frozenset(),
}
STATES = tuple(MOVES)
TERMINAL = frozenset(s for s, targets in MOVES.items() if not targets)
ACTIVE = frozenset({RUNNING, CANCEL_REQUESTED})


def can_move(current: str, target: str) -> bool:
    return target in MOVES.get(current, frozenset())
