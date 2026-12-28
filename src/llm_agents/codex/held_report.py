"""Attribute writes to a held server's worker report."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryFile
from typing import BinaryIO, Callable, Optional, Union

from .main_turns import MainTurn, MainTurns
from .report_snapshots import (
    DisputeCopy, DisputeQueue, ReportSnapshots, Snapshot, _HeldBytes, _read_snapshot, publish_message,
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
    pending: DisputeQueue = field(default_factory=DisputeQueue)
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

        def log_observation(event: dict) -> None:
            if previous and "path" in event:
                event["_meta"] = "report_previous"
            else:
                self.disputed = True
            self.log({**event, "original": str(self.path)})
            if "path" not in event:
                self.error = event["error"]

        self.pending.observe(copy, log_observation)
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


# Keep ordinary reports in memory. 300 distinct 2 MiB verdicts before
# turn/start replied peaked at 602 MiB in a synthetic TurnRunner replay.
_PENDING_BYTES = 8 * 1024 * 1024


@dataclass(frozen=True)
class _Spilled:
    offset: Optional[int]
    size: int
    digest: bytes
    error: str
    write_error: str = ""


_Observation = Union[_HeldBytes, _Spilled]


class _PendingSnapshots:
    """One private append-only file per pending reply. The current boundary
    stays live for writer attribution, independently of the history budget."""

    def __init__(self) -> None:
        self.remaining = _PENDING_BYTES
        self.file: Optional[BinaryIO] = None
        self.last: Optional[_HeldBytes] = None
        self.saved: Optional[_Observation] = None

    def keep(self, observed: _HeldBytes) -> _Observation:
        if observed is self.last:
            assert self.saved is not None
            return self.saved
        saved: _Observation = observed
        if observed.snapshot and observed.snapshot[1]:
            data = observed.snapshot[1]
            if len(data) <= self.remaining:
                self.remaining -= len(data)
            else:
                saved = self._write(data, observed.error)
        self.last, self.saved = observed, saved
        return saved

    def _write(self, data: bytes, error: str) -> _Spilled:
        for retry in (False, True):
            try:
                if self.file is None:
                    self.file = TemporaryFile(buffering=0)
                offset = self.file.seek(0, 2)
                if self.file.write(data) != len(data):
                    raise OSError("Short pending report write")
                return _Spilled(offset, len(data), hashlib.sha256(data).digest(), error)
            except OSError as exc:
                if retry:
                    # The latest boundary remains available even on a
                    # full disk. Keep a gap in order if it is displaced.
                    logging.getLogger(__name__).warning("Cannot store pending report: %s", exc)
                    return _Spilled(None, len(data), b"", error, type(exc).__name__)
        raise AssertionError("unreachable")

    def load(self, saved: _Observation, report: Path) -> _HeldBytes:
        if isinstance(saved, _HeldBytes):
            return saved
        if saved is self.saved:
            assert self.last is not None
            return self.last
        if saved.offset is None:
            raise OSError(saved.write_error)
        assert self.file is not None
        for retry in (False, True):
            try:
                self.file.seek(saved.offset)
                data = self.file.read(saved.size)
                if len(data) != saved.size or hashlib.sha256(data).digest() != saved.digest:
                    raise OSError("Damaged pending report snapshot")
                return _HeldBytes((report, data), saved.error)
            except OSError:
                if retry:
                    raise
        raise AssertionError("unreachable")

    def close(self) -> None:
        if self.file is None:
            return
        try:
            self.file.close()
        except (KeyboardInterrupt, OSError) as exc:
            try:
                self.file.close()
            except OSError as cleanup:
                logging.getLogger(__name__).warning("Cannot close pending reports: %s", cleanup)
            if isinstance(exc, KeyboardInterrupt):
                raise


@dataclass(frozen=True)
class _PendingVerdict:
    turn: Optional[MainTurn]
    name: str
    observed: _Observation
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
    pending: list[Union[_Observation, _PendingVerdict]] = field(default_factory=list)
    history: _PendingSnapshots = field(default_factory=_PendingSnapshots)
    selected: bool = False
    finished: bool = False

    @classmethod
    def from_checkpoint(cls, reports: ReportSnapshots, report: Path,
                        previous: Optional[_HeldReport]) -> _HeldReport:
        return cls(reports, report, reports.report_restore,
                   known_draft=previous.known_draft if previous else None)

    def checkpoint_hold(self) -> None:
        if self._confirm_checkpoint():
            self.reports.checkpoint_held()

    def _confirm_checkpoint(self) -> bool:
        if not self.confirm():
            return False
        assert self.reports.report_restore is not None
        self.checkpoint = self.reports.report_restore
        return True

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
        if self.finished:
            # The interrupt drain can still deliver a child's write. No
            # reply can settle another queue or authorize replacing it.
            self.check_shutdown_report()
            return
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
        self._record_verdict(None, "", current, success, awaiting_reply=awaiting_reply,
                             requested=None)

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
                self.pending.append(self.history.keep(observed))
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
        if current == self.known_draft:
            return True
        self.reports.retire_draft(current, self.known_draft)
        self.known_draft = None
        return False

    def recover_draft(self, current: Snapshot) -> bool:
        if not self.matches_draft(current):
            return False
        self.known_draft = None
        self.reports.recover_draft(self.checkpoint, current)
        return True

    def paused_failure(self, child_finished: bool) -> None:
        observed = self.reports.capture(self.report)
        if observed.snapshot is None:
            self.missed_read(observed.error)
        elif not self.recover_draft(observed.snapshot):
            self.failed(observed.snapshot, child_finished)

    def failed(self, current: Snapshot, child_finished: bool) -> None:
        # Both verdict paths compare with the known draft before reaching here.
        assert self.known_draft is None
        self.reports.record_failure(self.checkpoint, current, child_finished=child_finished)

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
        self._record_verdict(turn, name, current, success, awaiting_reply=awaiting_reply,
                             requested=requested)

    def _record_verdict(self, turn: Optional[MainTurn], name: str, current: _HeldBytes,
                        success: bool, *, awaiting_reply: bool, requested: Optional[MainTurn]) -> None:
        main = turn is not None
        self.pending.append(_PendingVerdict(
            turn, name, self.history.keep(current) if awaiting_reply else current,
            self.owners, main and self.child_finished, success,
            child_open=main and (bool(self.possible_children) or self.child_at_change)))
        if main and not self.active:
            self.child_finished = False
        if not awaiting_reply:
            self.settled(requested)

    def settled(self, requested: Optional[MainTurn]) -> None:
        try:
            for event in self.pending:
                if self.selected:
                    break
                if isinstance(event, _PendingVerdict):
                    self._apply_verdict(event, requested)
                else:
                    self.matches_draft(self.history.load(event, self.report).snapshot)
        except OSError as exc:
            # A gap can hide a draft transition. Never substitute the live
            # path or publish the last checkpoint as the requested answer.
            self.reports.uncertain(type(exc).__name__)
            logging.getLogger(__name__).warning("Cannot replay pending report: %s", exc)
        except KeyboardInterrupt:
            self.reports.uncertain("KeyboardInterrupt")
            raise
        finally:
            self.clear_pending()

    def clear_pending(self) -> None:
        self.pending.clear()
        history, self.history = self.history, _PendingSnapshots()
        try:
            history.close()
        except KeyboardInterrupt:
            # Unanswered shutdown has not compared the live path yet.
            self.reports.uncertain("KeyboardInterrupt")
            raise

    def _apply_verdict(self, event: _PendingVerdict, requested: Optional[MainTurn]) -> None:
        observed, owners = self.history.load(event.observed, self.report), event.owners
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
        self.checkpoint = current
        self.known_draft = None
        self.reports.confirm_bytes(current)

    def confirm(self) -> bool:
        # Never turn a previously unreadable draft into a checkpoint
        # just because the path became readable at a later verdict.
        if self.reports.report_error:
            current = self.reports.read(self.report)
            if current and self.recover_draft(current):
                return True
            self.reports.uncertain(self.reports.report_error, current)
            return False
        error = self.reports.confirm_hold(self.report)
        if error:
            if not self.reports.failed_draft or error != self.reports.snapshot_error:
                self.missed_read(error)
            return False
        self.known_draft = None
        return True

    def paused_verdict(self, success: bool) -> None:
        if success:
            self._confirm_checkpoint()
        else:
            self.paused_failure(self.child_finished)
        self.first = None
        self.child_finished = False

    def stopped(self) -> None:
        if self.first is not None and self.child_finished:
            self.paused_verdict(False)

    def check_shutdown_report(self) -> None:
        # A hold disarms rollback until an automatic turn starts, but
        # retains the confirmed bytes (including confirmed absence).
        self._check_live_report(self.reports.report_restore or self.checkpoint)

    @staticmethod
    def finish_resend(reports: ReportSnapshots, held: Optional[_HeldReport], *,
                      awaiting_reply: bool) -> None:
        if held is not None and awaiting_reply:
            held.finished = True
            # A child can finish before any main turn starts. Replay its
            # verdict before checking for writes that nobody confirmed.
            held.unanswered()
            # A refresh here could promote a write made after the check
            # to the checkpoint used by the final shutdown comparison.
            return
        reports.finish_resend()

    def unanswered(self) -> None:
        # A failed candidate is a draft whichever turn the reply would
        # have named. Preserve any subsequent write, including on Ctrl+C.
        self.settled(None)
        self._check_live_report(self.checkpoint)

    def _check_live_report(self, checkpoint: Optional[Snapshot]) -> None:
        try:
            current = self.reports.read(self.report)
            if not current or self.recover_draft(current) or current == self.reports.failed_draft:
                return
            if current != checkpoint:
                # Carry the dispute into a silent retry on a fresh server.
                self.reports.uncertain("AmbiguousReportWriter", current)
            elif (self.reports.snapshot_error == "AmbiguousReportWriter"
                  and not self.reports.report_error and not self.reports.draft_error):
                # Only the displaced bytes were disputed. Reuse this read
                # so a subsequent write cannot become the checkpoint.
                self.confirm_bytes(current)
        except KeyboardInterrupt:
            self.reports.uncertain("KeyboardInterrupt")
            raise
