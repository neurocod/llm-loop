"""Shared display policy for agent status listings."""

from typing import NamedTuple, Optional

STATUS_RECENT_DAYS = 3
STATUS_IDLE_LIMIT = 10


class StatusWindow(NamedTuple):
    days: float
    cutoff: Optional[float]
    sample: bool


def status_window(*, now: float, days: Optional[float], named: bool,
                  all_history: bool, running: bool) -> StatusWindow:
    """Only an implicit window samples idle agents. Zero requests all history."""
    sample = days is None and not (named or all_history or running)
    if days is None:
        days = STATUS_RECENT_DAYS
    cutoff = None if named or all_history or days <= 0 else now - days * 86400
    return StatusWindow(days, cutoff, sample)
