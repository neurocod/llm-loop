"""Attribute writes to a held server's worker report."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Union

from .main_turns import MainTurn, MainTurns
from .report_snapshots import (
    DisputeCopy, ReportSnapshots, Snapshot, _HeldBytes, _read_snapshot, publish_message,
)
from .subagents import ChildWriter, SubAgentTracker


@dataclass(frozen=True)
class ConfirmedMessage:
    thread_id: str
    turn_id: str
    text: str


@dataclass
class MessageReport:
    """Output only. Even a child's write before the first observation or
    bytes identical to a final message cannot establish authorship."""

    path: Path
    log: Callable[[dict], None]
    pending: list[DisputeCopy] = field(default_factory=list)
    copies: list[DisputeCopy] = field(default_factory=list)
    error: str = ""
    disputed: bool = False

    @property
    def observed(self) -> Optional[DisputeCopy]:
        return self.copies[-1] if self.copies else None

    def observe(self, *, previous: bool = False, final: bool = False) -> Optional[bytes]:
        try:
            candidate = _read_snapshot(self.path)
        except OSError as exc:
            self.error = type(exc).__name__
            self.log({"_meta": "report_disputed", "error": self.error,
                      "original": str(self.path)})
            if final:
                raise
            return None
        if candidate[1] is None:
            return None
        copy = self.observed
        if copy is None or copy.candidate != candidate:
            copy = DisputeCopy(candidate)
            self.copies.append(copy)
        if copy.event is None and all(item is not copy for item in self.pending):
            # Share the shutdown retry queue. A second writer may displace
            # this candidate even while its archive is temporarily locked.
            self.pending.append(copy)
            event = ReportSnapshots.archive_dispute(copy)
            if previous and "path" in event:
                event["_meta"] = "report_previous"
            else:
                self.disputed = True
            self.log({**event, "original": str(self.path)})
            if "path" in event:
                copy.event = event
                self.pending.remove(copy)
            else:
                self.error = event["error"]
        return candidate[1]

    def finish(self, answer: Optional[ConfirmedMessage]) -> str:
        """Called after shutdown, with the store already holding the answer."""
        try:
            current = self.observe(final=True)
            if answer:
                # Keep transient failures in the trace. Shutdown can finish a
                # pending archive, but writers could also change older copies.
                for copy in self.copies:
                    if copy.event is None or copy.target is None:
                        return self.error or "DisputeCopyPending"
                    if copy.target.read_bytes() != copy.candidate[1]:
                        return "DisputeCopyChanged"
                publish_message(self.path, answer.text, current)
        except (OSError, UnicodeError) as exc:
            self.error = type(exc).__name__
        return self.error or ("AmbiguousReportWriter" if self.disputed else "")


@dataclass(frozen=True)
class _PendingVerdict:
    turn: Optional[MainTurn]
    name: str
    observed: _HeldBytes
    owners: frozenset[str]
    child_finished: bool
    success: bool
    # Open during the interval that produced the observed bytes, even
    # if the child had already finished by the time of this verdict.
    child_open: bool = False


@dataclass
class _HeldReport:
    """Attribute changes between consecutive starts and verdicts.

    An unchanged snapshot keeps its original possible writers even as
    siblings come and go. The RPC reply can identify the requested turn
    after any number of these verdicts.
    """

    reports: ReportSnapshots
    report: Path
    # No checkpoint differs from confirmed absence (report, None).
    checkpoint: Optional[Snapshot]
    known_draft: Optional[Snapshot] = None
    first: Optional[str] = None
    boundary: Optional[_HeldBytes] = None
    active: set[str] = field(default_factory=set)
    owners: frozenset[str] = frozenset()
    possible_children: frozenset[ChildWriter] = frozenset()
    child_since_read: bool = False
    write_off_at_read: int = 0
    child_at_change: bool = False
    child_finished: bool = False
    pending: list[Union[_HeldBytes, _PendingVerdict]] = field(default_factory=list)
    selected: bool = False

    @classmethod
    def from_checkpoint(cls, reports: ReportSnapshots, report: Path,
                        previous: Optional[_HeldReport]) -> _HeldReport:
        return cls(reports, report, reports.report_restore,
                   known_draft=previous.known_draft if previous else None)

    def checkpoint_hold(self) -> None:
        if not self.confirm():
            return
        # Keep a known draft quarantined. Otherwise only an automatic start
        # should arm rollback, even on the second hold of the same server.
        assert self.reports.report_restore is not None
        self.checkpoint = self.reports.report_restore
        if not self.reports.failed_draft:
            self.reports.report_restore = None

    @classmethod
    def for_resend(cls, reports: ReportSnapshots, previous: Optional[_HeldReport],
                   *, live: bool, error: str, report: Optional[Path]) -> Optional[_HeldReport]:
        held = previous if live else None
        if live and reports.report_restore is not None:
            held = cls.from_checkpoint(reports, reports.report_restore[0], previous)
        # The old server is closed or the held main thread is idle. Only
        # bytes written after this point can resolve an earlier uncertainty.
        if error and report is not None:
            reports.uncertain(error, reports.read(report))
            if held is not None:
                # If the pause ended under a lock, the first start may
                # provide the first readable baseline for the resend.
                held.boundary = _HeldBytes(reports.failed_draft, error)
                held.matches_draft(reports.failed_draft)
        return held

    def observe(self, subs: SubAgentTracker) -> _HeldBytes:
        current = self.reports.capture(self.report)
        # A successful child can close without triggering a read. It can
        # account for a change up to this observation, never a later one.
        finished = self.child_since_read or subs.last_write_off > self.write_off_at_read
        self.write_off_at_read = subs.last_write_off
        self.child_since_read = False
        if self.boundary is not None:
            if self.boundary.snapshot is None:
                # Across any number of missed boundaries the first readable
                # bytes are only a baseline. Only a subsequent change can
                # be attributed to the writers active in a known interval.
                current = _HeldBytes(current.snapshot, self.boundary.error)
            elif current.snapshot == self.boundary.snapshot:
                return self.boundary
        self.owners = frozenset(self.active)
        # A child open when these bytes first appeared can still fail
        # after another start observes them. Later children cannot own them.
        self.possible_children = subs.open_writers()
        self.child_at_change = finished
        self.boundary = current
        return current

    def child_completed(self, subs: SubAgentTracker, turns: MainTurns, *,
                        paused: bool, awaiting_reply: bool) -> None:
        _, success, openings = subs.last_child_verdict
        if paused:
            if self.first is None:
                if success:
                    self.child_finished = False
                    self.checkpoint_hold()
                else:
                    self.child_finished = bool(subs.open_threads())
                    self.paused_verdict(False)
            elif not turns.ended(self.first):
                self.child_finished = True
                if not success:
                    self.paused_failure(True)
            return
        if self.selected:
            return
        if self.active:
            self.child_finished = True
            self.child_since_read = True
            if success:
                return
        if self.boundary is None:
            self.boundary = _HeldBytes(self.reports.failed_draft or self.checkpoint)
        previous = self.boundary
        current = self.observe(subs)
        # A failed child sharing the path cannot identify the writer.
        # Freeze the disputed bytes until a distinct replacement arrives.
        if (not success and (self.possible_children or self.active)
                and (current is not previous or openings & self.possible_children)
                and not current.error):
            self.boundary = current = _HeldBytes(current.snapshot, "AmbiguousReportWriter")
        self.pending.append(_PendingVerdict(
            None, "", current, self.owners, child_finished=False, success=success))
        if not awaiting_reply:
            self.settled(None)

    def started(self, name: str, automatic: bool, subs: SubAgentTracker) -> None:
        if automatic:
            self.reports.report_restore = self.checkpoint
            self.first = name
            return
        if self.first is None:
            self.first = name
        if self.boundary is None:
            self.boundary = _HeldBytes(self.reports.failed_draft or self.checkpoint)
        # Even the first start can follow an unreported write, for
        # example from a child cut without a terminal notification.
        if not self.selected:
            observed = self.observe(subs)
            # A pending verdict can establish a draft before this start.
            # Compare its bytes in event order even if the RPC replies late.
            if self.pending:
                self.pending.append(observed)
            else:
                self.matches_draft(observed.snapshot)
        self.active.add(name)

    def missed_read(self, error: str) -> None:
        # Keep a known draft across missed reads, never a disputed observation.
        if not self.reports.snapshot_error:
            self.known_draft = self.reports.failed_draft
        self.reports.uncertain(error)

    def matches_draft(self, current: Optional[Snapshot]) -> bool:
        # A missed read leaves the draft possible. A readable change ends
        # its lifetime, even if a later writer reproduces the same bytes.
        if current is None:
            return False
        if self.known_draft is None:
            # A snapshot error protects disputed bytes and drafts without
            # a readable checkpoint, even if a later turn reproduces them.
            if not self.reports.snapshot_error and current != self.reports.failed_draft:
                self.reports.failed_draft = None
            return False
        if current == self.known_draft:
            return True
        if self.reports.failed_draft == self.known_draft:
            self.reports.failed_draft = None
        self.known_draft = None
        return False

    def recover_draft(self, current: Snapshot) -> bool:
        if not self.matches_draft(current):
            return False
        self.clear_uncertainty()
        self.reports.failed_draft = current
        self.reports.report_restore = self.checkpoint
        return True

    def paused_failure(self, child_finished: bool) -> None:
        observed = self.reports.capture(self.report)
        if observed.snapshot is None:
            self.missed_read(observed.error)
        elif not self.recover_draft(observed.snapshot):
            self.failed(observed.snapshot, child_finished)

    def failed(self, current: Snapshot, child_finished: bool) -> None:
        if current == self.reports.failed_draft:
            return
        if current == self.checkpoint:
            # A failed child alone must not arm rollback during the pause.
            self.clear_uncertainty()
        elif self.reports.report_error:
            self.reports.uncertain(self.reports.report_error, current)
        elif child_finished or self.checkpoint is None:
            # Without a readable checkpoint a silent resend would otherwise
            # publish this failed draft directly from the live path.
            self.reports.uncertain("AmbiguousReportWriter", current)
        else:
            # A dispute belongs to the previous bytes. A missed read can
            # hide a child's report, so a failed writer cannot resolve it.
            if self.reports.snapshot_error == "AmbiguousReportWriter":
                self.clear_uncertainty()
            self.reports.report_restore = self.checkpoint
            self.reports.failed_draft = current

    def ended(self, turn: MainTurn, name: str, subs: SubAgentTracker, *,
              paused: bool, awaiting_reply: bool, requested: Optional[MainTurn]) -> None:
        success = turn.status == "completed" and not turn.error
        if not success and subs.open_threads():
            # An open child may already have written its report before
            # the automatic turn fails. Its verdict can arrive later.
            self.child_finished = True
        if paused or name not in self.active or self.selected:
            return
        current = self.observe(subs)
        self.active.remove(name)
        self.pending.append(_PendingVerdict(
            turn, name, current, self.owners, self.child_finished, success,
            child_open=bool(self.possible_children) or self.child_at_change))
        if not self.active:
            self.child_finished = False
        if not awaiting_reply:
            self.settled(requested)

    def settled(self, requested: Optional[MainTurn]) -> None:
        for event in self.pending:
            if self.selected:
                break
            if isinstance(event, _HeldBytes):
                self.matches_draft(event.snapshot)
            else:
                self._apply_verdict(event, requested)
        self.pending.clear()

    def _apply_verdict(self, event: _PendingVerdict, requested: Optional[MainTurn]) -> None:
        observed, owners = event.observed, event.owners
        idle_child = event.turn is None
        ours = not idle_child and event.turn is requested
        self.selected = ours and event.success
        current = observed.snapshot
        if current is None:
            self.missed_read(observed.error)
            return
        if self.recover_draft(current):
            return
        if current == self.checkpoint:
            self.confirm_bytes(current)
            return
        if current == self.reports.failed_draft:
            # A readable change during the requested turn can reproduce
            # disputed bytes. Silence retains the earlier owners. Use the
            # writers at observation even if the RPC reply arrives last.
            if (ours and event.success and owners == {event.name} and not observed.error
                    and not event.child_open):
                self.confirm_bytes(current)
            else:
                self.reports.report_restore = self.checkpoint
            return
        if observed.error:
            self.reports.uncertain(observed.error, current)
            return
        if idle_child and owners:
            return  # No change since the previous main verdict.
        elif len(owners) > 1 or (not owners and not idle_child):
            self.reports.uncertain("AmbiguousReportWriter", current)
        elif ours and not event.success and owners == {event.name}:
            return  # Only the resend's own partial can survive a drop.
        elif (idle_child or owners == {event.name}) and event.success:
            self.confirm_bytes(current)
        elif idle_child or owners == {event.name} or ours:
            # The requested answer must not inherit a still-running
            # sibling's draft, even when that sibling ends after the RPC.
            self.failed(current, event.child_finished)

    def confirm_bytes(self, current: Snapshot) -> None:
        self.checkpoint = self.reports.report_restore = current
        self.clear_uncertainty()

    def clear_uncertainty(self) -> None:
        self.known_draft = self.reports.failed_draft = None
        self.reports.report_error = ""
        self.reports.snapshot_error = ""
        self.reports.preserve_file = False

    def confirm(self) -> bool:
        # Never turn a previously unreadable draft into a checkpoint
        # just because the path became readable at a later verdict.
        if self.reports.report_error:
            current = self.reports.read(self.report)
            if current and self.recover_draft(current):
                return True
            self.reports.uncertain(self.reports.report_error, current)
            return False
        error = self.reports.save_report(self.report)
        if error:
            error = self.reports.save_report(self.report)
        if error:
            if not self.reports.failed_draft or error != self.reports.snapshot_error:
                self.missed_read(error)
            return False
        self.known_draft = None
        self.reports.snapshot_error = ""
        self.reports.preserve_file = False
        return True

    def paused_verdict(self, success: bool) -> None:
        if success:
            if self.confirm():
                assert self.reports.report_restore is not None
                self.checkpoint = self.reports.report_restore
        else:
            self.paused_failure(self.child_finished)
        self.first = None
        self.child_finished = False

    def stopped(self) -> None:
        if self.first is not None and self.child_finished:
            self.paused_verdict(False)

    @staticmethod
    def finish_resend(reports: ReportSnapshots, held: Optional[_HeldReport], *,
                      awaiting_reply: bool) -> None:
        if held is not None and awaiting_reply and held.first is not None:
            held.unanswered()
        if reports.report_restore is not None and not reports.report_error:
            # Timeout, refusal and Ctrl+C can all leave a new partial.
            reports.snapshot_error = reports.save_report(reports.report_restore[0])

    def unanswered(self) -> None:
        # A failed candidate is a draft whichever turn the reply would
        # have named. Preserve any subsequent write, including on Ctrl+C.
        self.settled(None)
        current = self.reports.read(self.report)
        if (current and not self.recover_draft(current)
                and current != self.checkpoint and current != self.reports.failed_draft):
            self.reports.uncertain("AmbiguousReportWriter", current)
