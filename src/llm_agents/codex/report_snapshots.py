"""Worker report snapshots across attempts and concurrent writers."""

from __future__ import annotations

import logging
import os
import tempfile
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Optional

# None in the data slot records confirmed absence. An optional snapshot
# can also be missing entirely when the path could not be read.
Snapshot = tuple[Path, Optional[bytes]]


def report_text(data: Optional[bytes]) -> str:
    """Decode a publishable report, preserving its original spacing."""
    if not data:
        return ""
    # PowerShell 5.1 redirection writes UTF-16; its UTF-8 encoding adds a BOM.
    encoding = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    text = data.decode(encoding, errors="replace")
    return text if text.strip() else ""


def _read_snapshot(report: Path) -> Snapshot:
    """Read once. Only a missing file establishes absence."""
    try:
        return report, report.read_bytes()
    except FileNotFoundError:
        return report, None


@dataclass(frozen=True)
class _HeldBytes:
    snapshot: Optional[Snapshot]
    error: str = ""


@dataclass(frozen=True)
class OriginalReport:
    """The entry left behind at the start of a chain of service retries."""

    uncleared_report: Optional[Snapshot] = None
    unlink_error: str = ""

    @classmethod
    def clear(cls, report: Path, log: Callable[[dict], None]) -> OriginalReport:
        try:
            report.unlink(missing_ok=True)
        except OSError as exc:
            error = type(exc).__name__
            log({"_meta": "report_unlink_error", "path": str(report), "error": error})
            # A previous restore may have failed. Compare with the actual
            # entry even when we published a saved checkpoint.
            try:
                return cls(_read_snapshot(report), error)
            except OSError:
                return cls(None, error)
        return cls()


@dataclass
class DisputeCopy:
    candidate: Snapshot
    target: Optional[Path] = None
    event: Optional[dict] = None


class DisputeQueue:
    """Keep unfinished archives and log writes across follow-ups and shutdown."""

    def __init__(self) -> None:
        self._pending: list[DisputeCopy] = []

    def enqueue(self, candidate: Snapshot) -> DisputeCopy:
        # Ctrl+C can leave the append committed but the wrapper marker unset.
        # Equal bytes from another wrapper still need their own copy.
        for copy in self._pending:
            if copy.candidate is candidate:
                return copy
        copy = DisputeCopy(candidate)
        self._pending.append(copy)
        return copy

    def observe(self, copy: DisputeCopy, log: Callable[[dict], None]) -> None:
        if copy.event is not None or any(item is copy for item in self._pending):
            return
        self._pending.append(copy)
        self._archive(copy, log)
        if copy.event is not None:
            self._pending.remove(copy)

    @staticmethod
    def _archive(copy: DisputeCopy, before_commit: Optional[Callable[[dict], None]] = None) -> dict:
        if copy.event is not None:
            return copy.event
        event = ReportSnapshots.archive_dispute(copy)
        # Only the initial message observation classifies and logs before
        # committing. An interrupted observation retries as a plain dispute.
        if before_commit is not None:
            before_commit(event)
        if "path" in event:
            copy.event = event
        return event

    def retry(self, log: Callable[[dict], bool]) -> None:
        # A locked copy must neither block a later candidate nor be displaced
        # by it. Commit first so a failed log retries the very same path.
        for copy in self._pending.copy():
            event = self._archive(copy)
            if log(event) and copy.event is not None:
                self._pending.remove(copy)


@dataclass
class AttemptReport:
    """Only the original file baseline carries over into a retry."""

    original: OriginalReport = OriginalReport()
    saved_report: Optional[Snapshot] = None
    report_error: str = ""
    # The read cache may contain a rejected original. Restore only the
    # selected file or its absence, including across a message-only reply.
    confirmed_report: Optional[Snapshot] = None
    selection_complete: bool = False

    def restore(self, *, only_if_missing: bool = False) -> None:
        if self.confirmed_report is not None:
            _restore_report(*self.confirmed_report, only_if_missing=only_if_missing)

    def read(self, report: Path) -> tuple[Optional[bytes], str]:
        # Publication must survive a failed restore (e.g. a locked file).
        if self.saved_report is None or self.saved_report[0] != report:
            if self.report_error:
                # Could not set the old file aside. A subsequent successful
                # read cannot establish that the follow-up replaced it.
                return None, self.report_error
            try:
                self.saved_report = _read_snapshot(report)
            except OSError as exc:
                # Interrupt recovery must not retry against a later writer.
                self.report_error = type(exc).__name__
                return None, self.report_error
        data = self.saved_report[1]
        if data is None:
            return None, self.report_error or "FileNotFoundError"
        original = self.original
        if original.unlink_error and (original.uncleared_report is None or
                                      original.uncleared_report == self.saved_report):
            return None, original.unlink_error
        return data, self.report_error


@dataclass
class ReportSnapshots:
    """Snapshots shared by the turns of one app-server session."""

    # The selected worker report before a continuation or child turn,
    # as (path, bytes or None for "absent").
    report_restore: Optional[Snapshot] = None
    # A failed continuation can leave a draft at the shared path. Compare
    # before accepting a successor's file. Never replace a live writer's entry.
    failed_draft: Optional[Snapshot] = None
    draft_error: str = ""
    # Snapshot errors expire on a confirmed read. A failed attempt to clear
    # the file for a requested replacement can also taint that answer.
    snapshot_error: str = ""
    report_error: str = ""
    # A failed refresh or automatic continuation can leave the only copy
    # of a child's report on disk. Publish the checkpoint but leave the
    # entry untouched: a draft at the same path is indistinguishable.
    preserve_file: bool = False
    final_report: Optional[Path] = None

    @staticmethod
    def capture(report: Path) -> _HeldBytes:
        for retry in (False, True):
            try:
                return _HeldBytes(_read_snapshot(report))
            except OSError as exc:
                if retry:
                    return _HeldBytes(None, type(exc).__name__)
        raise AssertionError("unreachable")

    def read(self, report: Path) -> Optional[Snapshot]:
        current = self.capture(report)
        if current.error:
            self.uncertain(current.error)
        return current.snapshot

    def uncertain(self, error: str, current: Optional[Snapshot] = None) -> None:
        # With known bytes save_report can recognize a later replacement.
        # Without them, wait for a new baseline before trusting any read.
        self.preserve_file = True
        self.failed_draft = current
        # A dispute can retire on the next distinct failed draft. It must
        # not downgrade a missed read that still protects the live file.
        if error == "AmbiguousReportWriter" and self.snapshot_error:
            error = self.snapshot_error
        self.snapshot_error = error
        self.report_error = "" if current else error

    def clear_uncertainty(self) -> None:
        self.failed_draft = None
        self.report_error = ""
        self.snapshot_error = ""
        self.preserve_file = False

    def confirm_bytes(self, current: Snapshot) -> None:
        self.report_restore = current
        self.clear_uncertainty()

    def checkpoint_held(self) -> None:
        # Keep a known draft quarantined. Otherwise only an automatic start
        # should arm rollback, even on the second hold of the same server.
        if not self.failed_draft:
            self.report_restore = None

    def retire_draft(self, current: Snapshot, known: Optional[Snapshot]) -> None:
        if known is not None:
            if self.failed_draft == known:
                self.failed_draft = None
        elif not self.snapshot_error and current != self.failed_draft:
            # A snapshot error protects disputed bytes and drafts without
            # a readable checkpoint, even if a later turn reproduces them.
            self.failed_draft = None

    def recover_draft(self, checkpoint: Optional[Snapshot], current: Snapshot) -> None:
        """A known draft survived a missed read. Keep it out of the answer."""
        self.clear_uncertainty()
        self.failed_draft = current
        self.report_restore = checkpoint

    def record_failure(self, checkpoint: Optional[Snapshot], current: Snapshot, *,
                       child_finished: bool) -> None:
        if current == self.failed_draft:
            return
        if current == checkpoint:
            # A failed child alone must not arm rollback during the pause.
            self.clear_uncertainty()
        elif self.report_error:
            self.uncertain(self.report_error, current)
        elif child_finished or checkpoint is None:
            # Without a readable checkpoint a silent resend would otherwise
            # publish this failed draft directly from the live path.
            self.uncertain("AmbiguousReportWriter", current)
        else:
            # A dispute belongs to the previous bytes. A missed read can
            # hide a child's report, so a failed writer cannot resolve it.
            if self.snapshot_error == "AmbiguousReportWriter":
                self.clear_uncertainty()
            self.report_restore = checkpoint
            self.failed_draft = current

    def confirm_hold(self, report: Path) -> str:
        error = self.save_report(report)
        if error:
            error = self.save_report(report)
        if not error:
            # An unchanged failed draft can leave the checkpoint valid.
            # Keep the draft for comparison with the next writer.
            self.snapshot_error = ""
            self.preserve_file = False
        return error

    def finish_resend(self) -> None:
        if self.report_restore is not None and not self.report_error:
            # Timeout, refusal and Ctrl+C can all leave a new partial.
            self.snapshot_error = self.save_report(self.report_restore[0])

    def preserve_automatic_report(self, *, interrupted: bool) -> None:
        self.preserve_file = True
        if interrupted and not (self.report_error or self.snapshot_error):
            self.report_error = "KeyboardInterrupt"

    def selected_report(self) -> Optional[Snapshot]:
        # Keep the previous snapshot during a failed read, but never
        # publish it as the file of a newly selected answer.
        return None if self.snapshot_error else self.report_restore

    def save_report(self, report: Path) -> str:
        """Replace the checkpoint only on a confirmed read or absence."""
        try:
            current = _read_snapshot(report)
        except OSError as exc:
            return type(exc).__name__
        if self.draft_error:
            return self.draft_error
        # Equality can reject a known draft. Different bytes alone cannot
        # identify the author when several writers share the path.
        if self.failed_draft == current:
            return self.snapshot_error or ("" if self.report_restore else "UnchangedDraft")
        self.report_restore = current
        self.failed_draft = None
        return ""

    def select_wrapper(self, *, overlapping: bool) -> None:
        if overlapping and self.snapshot_error:
            # A concurrent main turn can replace an unreadable file
            # before the retry. Keep the failed comparison in force.
            self.report_error = self.snapshot_error

    def select_report(self, report: Optional[Path], *, overlapping: bool,
                      frozen: bool, children_open: bool) -> None:
        # An unreadable draft cannot identify a replacement.
        if self.draft_error or self.report_error:
            self.snapshot_error = self.draft_error or self.report_error
        elif frozen:
            return
        elif report is not None and (
                self.failed_draft or self.snapshot_error or overlapping or children_open):
            try:
                self.snapshot_error = self.save_report(report)
            except KeyboardInterrupt:
                self.snapshot_error = "KeyboardInterrupt"
                raise
        else:
            self.report_restore = None

    def defer_refresh(self, report: Path) -> None:
        if (not self.report_error and not self.draft_error
                and (self.report_restore or self.snapshot_error)):
            self.preserve_file = True
            self.final_report = report

    def discard_draft(self) -> None:
        if self.report_restore is None:
            # Without a checkpoint we cannot distinguish the failed
            # writer's file from a later silent success.
            self.draft_error = self.snapshot_error
            return
        report, _ = self.report_restore
        self.draft_error = ""
        try:
            self.failed_draft = _read_snapshot(report)
        except OSError as exc:
            self.draft_error = type(exc).__name__

    def refresh_report(self, report: Path) -> str:
        """Protect a settled child's file until its snapshot is confirmed."""
        self.preserve_file = True
        try:
            error = self.save_report(report)
        except KeyboardInterrupt:
            self.report_error = "KeyboardInterrupt"
            raise
        if not error:
            self.preserve_file = False
        return error

    def finish_report(self) -> None:
        """Read after close, keeping draft history across a sharing violation."""
        report = self.final_report
        if report is None:
            return
        error = self.refresh_report(report)
        if error:
            # Leave any earlier snapshot error in force until a confirmed
            # replacement. A transient final error must not taint that read.
            error = self.refresh_report(report)
        self.snapshot_error = error

    def publish(self, attempt: AttemptReport) -> None:
        attempt.saved_report = self.selected_report()
        # With a valid checkpoint, failure to unlink the old file
        # is not a read error. A failed refresh still belongs in the log.
        if attempt.saved_report is None or self.preserve_file:
            attempt.report_error = self.report_error or self.snapshot_error

    def record_candidate(self, candidate: _HeldBytes, *, contested: bool) -> None:
        self.report_restore = candidate.snapshot
        if contested:
            self.report_error = candidate.error
        else:
            self.snapshot_error = candidate.error  # Retry after close if still alone.

    def dispute_wrapper(self, saved: Snapshot, error: str) -> None:
        self.report_restore = saved
        self.preserve_file = True
        self.snapshot_error = ""
        self.report_error = error or "AmbiguousReportWriter"

    @staticmethod
    def archive_dispute(dispute: DisputeCopy) -> dict:
        # The live entry may already contain a third version. Keep the
        # candidate separately without ever replacing a writer's path.
        path, data = dispute.candidate
        assert data is not None
        event = {"_meta": "report_disputed"}
        staged = None
        try:
            # Ctrl+C can land after the rename but before its return. Check
            # the intended destination before allocating another copy.
            if dispute.target is not None:
                try:
                    observed = _read_snapshot(dispute.target)
                except OSError as exc:
                    # The rename may have succeeded. Keep the lead without
                    # claiming a verified copy or publishing a duplicate.
                    event.update(unverified_path=str(dispute.target), error=type(exc).__name__)
                    return event
                if observed[1] == data:
                    event["path"] = str(dispute.target)
                    return event
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix="report.disputed.",
                                             suffix=".tmp", delete=False) as copy:
                staged = Path(copy.name)
                if copy.write(data) != len(data):
                    raise OSError("Short disputed report write")
            # Only a successful flush and close may publish a Markdown file.
            target = staged.with_suffix(".md")
            if target.exists():
                raise FileExistsError(target)
            dispute.target = target
            try:
                staged.rename(target)
            except OSError:
                # A failed rename leaves no copy of ours to verify.
                dispute.target = None
                raise
            event["path"] = str(target)
        except BaseException as exc:
            if staged is not None:
                try:
                    staged.unlink(missing_ok=True)
                except OSError as cleanup:
                    event.update(partial_path=str(staged), cleanup_error=type(cleanup).__name__)
                    if not isinstance(exc, OSError):
                        warnings.warn(f"Cannot remove partial report {staged}: {cleanup}")
            if not isinstance(exc, OSError):
                raise
            event["error"] = type(exc).__name__
        return event

    def restore_report(self, *, stopped: bool) -> None:
        """Restore only after shutdown. A timed-out writer may still be live."""
        if stopped:
            # A failed replacement does not invalidate the kept answer.
            selected = self.selected_report()
            if (selected is not None and self.preserve_file
                    and self.report_error in ("", "KeyboardInterrupt")):
                # A silent wrapper left the path vacant. After shutdown we
                # can restore it without displacing a possible child report.
                try:
                    selected[0].lstat()
                except FileNotFoundError:
                    self.preserve_file = False
                except OSError:
                    pass
            if selected is not None and not self.preserve_file:
                _restore_report(*selected)
            self.preserve_file = False
            self.final_report = None
            self.report_restore = None
            self.failed_draft = None
            self.draft_error = ""
            self.snapshot_error = ""
            self.report_error = ""

    def set_report_aside(self, report: Optional[Path], refresh: bool) -> Optional[bytes]:
        """Read and remove the worker's report before a turn that is asked for a
        new one, as `turn._send_follow_up` clears it: an unchanged file must not
        pass for the new answer. Return the prior bytes for `accept_wrapper`."""
        if report is None:
            return None
        if not refresh and self.snapshot_error:
            self.report_error = self.snapshot_error
            return None
        if refresh or self.report_restore is None:
            self.report_error = self.refresh_report(report)
            if self.report_error and self.report_restore:
                self.report_error = self.refresh_report(report)
            if self.report_error:
                return None  # Keep the previous snapshot for failure recovery.
            self.snapshot_error = ""
        assert self.report_restore is not None
        try:
            report.unlink(missing_ok=True)
        except OSError as exc:
            self.report_error = type(exc).__name__
        return self.report_restore[1]

    def accept_wrapper(self, report: Optional[Path], saved: Optional[bytes]) -> bool:
        """Return whether a silent wrapper should keep the previous answer's file."""
        if report is not None and saved is not None:
            # Windows may permit an in-place rewrite but deny deletion.
            # Only changed bytes then establish a replacement.
            current = None
            try:
                if self.report_error:
                    observed = self.capture(report)
                    if observed.snapshot is None:
                        self.report_error = observed.error
                        return False
                    current = observed.snapshot[1]
                    missing = (current is None or current == saved
                               or self.failed_draft == observed.snapshot)
                else:
                    report.stat()
                    missing = False
            except FileNotFoundError:
                missing = True
            except OSError as exc:
                self.report_error = type(exc).__name__
                self.report_restore = None
                return False
            self.report_error = ""
            if missing:
                # Keep the selected bytes in memory. Restoring here can
                # displace a child that opened the path just after stat().
                self.failed_draft = report, current
                return True
        self.report_restore = None
        self.failed_draft = None
        self.draft_error = ""
        return False


def _remove_staged_report(staged: Path) -> None:
    # Ctrl+C can leave the staging link behind. Retry once before propagating it.
    try:
        staged.unlink(missing_ok=True)
    except (OSError, KeyboardInterrupt) as first:
        try:
            staged.unlink(missing_ok=True)
        except OSError as cleanup:
            logging.getLogger(__name__).warning("Cannot remove %s: %s", staged, cleanup)
        if isinstance(first, KeyboardInterrupt):
            raise


@contextmanager
def _staged_report(report: Path, data: bytes, *, check_write: bool,
                   consumed_on_success: bool = False) -> Iterator[Path]:
    """Write beside the report so a replaced scratch link is never truncated."""
    target = tempfile.NamedTemporaryFile(dir=report.parent, delete=False)
    staged = Path(target.name)
    try:
        with target:
            written = target.write(data)
            if check_write and written != len(data):
                raise OSError("Short report write")
        yield staged
        if consumed_on_success:
            staged = None
    finally:
        if staged is not None:
            _remove_staged_report(staged)


def publish_message(report: Path, text: str, current: Optional[bytes]) -> None:
    """Publish a complete UTF-8 file without truncating through a link."""
    with _staged_report(report, text.encode("utf-8"), check_write=True) as staged:
        if current is None:
            os.link(staged, report)
        elif report.read_bytes() == current:
            staged.replace(report)
        else:
            raise FileExistsError("Report changed after shutdown")


def _restore_report(report: Optional[Path], data: Optional[bytes], *,
                    only_if_missing: bool = False) -> None:
    if report is None:
        return
    try:
        if data is None:
            if not only_if_missing:
                report.unlink(missing_ok=True)
        else:
            with _staged_report(report, data, check_write=False,
                                consumed_on_success=not only_if_missing) as staged:
                if only_if_missing:
                    # A writer may have created the entry since the missing snapshot.
                    try:
                        os.link(staged, report)
                    except FileExistsError:
                        pass
                else:
                    staged.replace(report)
    except OSError as exc:
        if only_if_missing:
            logging.getLogger(__name__).warning("Cannot restore missing report %s: %s", report, exc)
