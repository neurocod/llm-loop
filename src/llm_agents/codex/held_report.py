"""Attribute writes to a held server's worker report."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

from .main_turns import MainTurn
from .report_snapshots import ReportSnapshots, Snapshot
from .subagents import ChildWriter, SubAgentTracker


@dataclass(frozen=True)
class _HeldBytes:
    snapshot: Optional[Snapshot]
    error: str = ""


@dataclass(frozen=True)
class _PendingVerdict:
    turn: Optional[MainTurn]
    name: str
    observed: _HeldBytes
    owners: frozenset[str]
    child_finished: bool
    success: bool


@dataclass
class _HeldReport:
    """Attribute changes between consecutive starts and verdicts.

    An unchanged snapshot keeps its original possible writers even as
    siblings come and go. The RPC reply can identify the requested turn
    after any number of these verdicts.
    """

    report: Path
    # No checkpoint differs from confirmed absence (report, None).
    checkpoint: Optional[Snapshot]
    known_draft: Optional[Snapshot] = None
    first: Optional[str] = None
    boundary: Optional[_HeldBytes] = None
    active: set[str] = field(default_factory=set)
    owners: frozenset[str] = frozenset()
    possible_children: frozenset[ChildWriter] = frozenset()
    child_finished: bool = False
    pending: list[Union[_HeldBytes, _PendingVerdict]] = field(default_factory=list)
    selected: bool = False

    @staticmethod
    def capture(report: Path) -> _HeldBytes:
        for retry in (False, True):
            try:
                return _HeldBytes((report, report.read_bytes()))
            except FileNotFoundError:
                return _HeldBytes((report, None))
            except OSError as exc:
                if retry:
                    return _HeldBytes(None, type(exc).__name__)
        raise AssertionError("unreachable")

    @staticmethod
    def read(reports: ReportSnapshots, report: Path) -> Optional[Snapshot]:
        current = _HeldReport.capture(report)
        if current.error:
            _HeldReport.uncertain(reports, current.error)
        return current.snapshot

    @staticmethod
    def uncertain(reports: ReportSnapshots, error: str,
                  current: Optional[Snapshot] = None) -> None:
        # With known bytes save_report can recognize a later replacement.
        # Without them, wait for a new baseline before trusting any read.
        reports.preserve_file = True
        reports.failed_draft = current
        # A dispute can retire on the next distinct failed draft. It must
        # not downgrade a missed read that still protects the live file.
        if error == "AmbiguousReportWriter" and reports.snapshot_error:
            error = reports.snapshot_error
        reports.snapshot_error = error
        reports.report_error = "" if current else error

    def observe(self, subs: SubAgentTracker) -> _HeldBytes:
        current = self.capture(self.report)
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
        self.boundary = current
        return current

    def child_completed(self, reports: ReportSnapshots, awaiting_reply: bool, success: bool,
                        subs: SubAgentTracker, openings: frozenset[ChildWriter]) -> None:
        if self.selected:
            return
        if self.active:
            self.child_finished = True
            if success:
                return
        if self.boundary is None:
            self.boundary = _HeldBytes(reports.failed_draft or self.checkpoint)
        previous = self.boundary
        current = self.observe(subs)
        # A failed child sharing the path cannot identify the writer.
        # Freeze the disputed bytes until a distinct replacement arrives.
        if (not success and (self.possible_children or self.active)
                and (current is not previous or openings & self.possible_children)
                and not current.error):
            self.boundary = current = _HeldBytes(current.snapshot, "AmbiguousReportWriter")
        self.pending.append(_PendingVerdict(None, "", current, self.owners, child_finished=False, success=success))
        if not awaiting_reply:
            self.settled(reports, None)

    def started(self, reports: ReportSnapshots, name: str, automatic: bool, subs: SubAgentTracker) -> None:
        if automatic:
            reports.report_restore = self.checkpoint
            self.first = name
            return
        if self.first is None:
            self.first = name
        if self.boundary is None:
            self.boundary = _HeldBytes(reports.failed_draft or self.checkpoint)
        # Even the first start can follow an unreported write, for
        # example from a child cut without a terminal notification.
        if not self.selected:
            observed = self.observe(subs)
            # A pending verdict can establish a draft before this start.
            # Compare its bytes in event order even if the RPC replies late.
            if self.pending:
                self.pending.append(observed)
            else:
                self.matches_draft(reports, observed.snapshot)
        self.active.add(name)

    def missed_read(self, reports: ReportSnapshots, error: str) -> None:
        # Keep a known draft across missed reads, never a disputed observation.
        if not reports.snapshot_error:
            self.known_draft = reports.failed_draft
        self.uncertain(reports, error)

    def matches_draft(self, reports: ReportSnapshots,
                      current: Optional[Snapshot]) -> bool:
        # A missed read leaves the draft possible. A readable change ends
        # its lifetime, even if a later writer reproduces the same bytes.
        if current is None:
            return False
        if self.known_draft is None:
            # A snapshot error protects disputed bytes and drafts without
            # a readable checkpoint, even if a later turn reproduces them.
            if not reports.snapshot_error and current != reports.failed_draft:
                reports.failed_draft = None
            return False
        if current == self.known_draft:
            return True
        if reports.failed_draft == self.known_draft:
            reports.failed_draft = None
        self.known_draft = None
        return False

    def recover_draft(self, reports: ReportSnapshots, current: Snapshot) -> bool:
        if not self.matches_draft(reports, current):
            return False
        self.clear_uncertainty(reports)
        reports.failed_draft = current
        reports.report_restore = self.checkpoint
        return True

    def paused_failure(self, reports: ReportSnapshots, child_finished: bool) -> None:
        observed = self.capture(self.report)
        if observed.snapshot is None:
            self.missed_read(reports, observed.error)
        elif not self.recover_draft(reports, observed.snapshot):
            self.failed(reports, observed.snapshot, child_finished)

    def failed(self, reports: ReportSnapshots, current: Snapshot,
               child_finished: bool) -> None:
        if current == reports.failed_draft:
            return
        if current == self.checkpoint:
            # A failed child alone must not arm rollback during the pause.
            self.clear_uncertainty(reports)
        elif reports.report_error:
            self.uncertain(reports, reports.report_error, current)
        elif child_finished or self.checkpoint is None:
            # Without a readable checkpoint a silent resend would otherwise
            # publish this failed draft directly from the live path.
            self.uncertain(reports, "AmbiguousReportWriter", current)
        else:
            # A dispute belongs to the previous bytes. A missed read can
            # hide a child's report, so a failed writer cannot resolve it.
            if reports.snapshot_error == "AmbiguousReportWriter":
                self.clear_uncertainty(reports)
            reports.report_restore = self.checkpoint
            reports.failed_draft = current

    def ended(self, reports: ReportSnapshots, turn: MainTurn, name: str,
              awaiting_reply: bool, requested: Optional[MainTurn], subs: SubAgentTracker) -> None:
        if name not in self.active or self.selected:
            return
        current = self.observe(subs)
        self.active.remove(name)
        success = turn.status == "completed" and not turn.error
        self.pending.append(_PendingVerdict(turn, name, current, self.owners, self.child_finished, success))
        if not self.active:
            self.child_finished = False
        if not awaiting_reply:
            self.settled(reports, requested)

    def settled(self, reports: ReportSnapshots, requested: Optional[MainTurn]) -> None:
        for event in self.pending:
            if self.selected:
                break
            if isinstance(event, _HeldBytes):
                self.matches_draft(reports, event.snapshot)
                continue
            observed, owners = event.observed, event.owners
            idle_child = event.turn is None
            ours = not idle_child and event.turn is requested
            self.selected = ours and event.success
            current = observed.snapshot
            if current is None:
                self.missed_read(reports, observed.error)
                continue
            if self.recover_draft(reports, current):
                continue
            if current == self.checkpoint:
                self.confirm_bytes(reports, current)
                continue
            if current == reports.failed_draft:
                reports.report_restore = self.checkpoint
                continue
            if observed.error:
                self.uncertain(reports, observed.error, current)
                continue
            if idle_child and owners:
                continue  # No change since the previous main verdict.
            elif len(owners) > 1 or (not owners and not idle_child):
                self.uncertain(reports, "AmbiguousReportWriter", current)
            elif ours and not event.success and owners == {event.name}:
                continue  # Only the resend's own partial can survive a drop.
            elif (idle_child or owners == {event.name}) and event.success:
                self.confirm_bytes(reports, current)
            elif idle_child or owners == {event.name} or ours:
                # The requested answer must not inherit a still-running
                # sibling's draft, even when that sibling ends after the RPC.
                self.failed(reports, current, event.child_finished)
        self.pending.clear()

    def confirm_bytes(self, reports: ReportSnapshots, current: Snapshot) -> None:
        self.checkpoint = reports.report_restore = current
        self.clear_uncertainty(reports)

    def clear_uncertainty(self, reports: ReportSnapshots) -> None:
        self.known_draft = reports.failed_draft = None
        reports.report_error = ""
        reports.snapshot_error = ""
        reports.preserve_file = False

    def confirm(self, reports: ReportSnapshots) -> bool:
        # Never turn a previously unreadable draft into a checkpoint
        # just because the path became readable at a later verdict.
        if reports.report_error:
            current = self.read(reports, self.report)
            if current and self.recover_draft(reports, current):
                return True
            self.uncertain(reports, reports.report_error, current)
            return False
        error = reports.save_report(self.report)
        if error:
            error = reports.save_report(self.report)
        if error:
            if not reports.failed_draft or error != reports.snapshot_error:
                self.missed_read(reports, error)
            return False
        self.known_draft = None
        reports.snapshot_error = ""
        reports.preserve_file = False
        return True

    def paused_verdict(self, reports: ReportSnapshots, success: bool) -> None:
        if success:
            if self.confirm(reports):
                assert reports.report_restore is not None
                self.checkpoint = reports.report_restore
        else:
            self.paused_failure(reports, self.child_finished)
        self.first = None
        self.child_finished = False

    def unanswered(self, reports: ReportSnapshots) -> None:
        # A failed candidate is a draft whichever turn the reply would
        # have named. Preserve any subsequent write, including on Ctrl+C.
        self.settled(reports, None)
        current = self.read(reports, self.report)
        if (current and not self.recover_draft(reports, current)
                and current != self.checkpoint and current != reports.failed_draft):
            self.uncertain(reports, "AmbiguousReportWriter", current)
