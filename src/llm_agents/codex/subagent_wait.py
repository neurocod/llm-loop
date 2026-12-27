"""One attempt's sub-agent phase: wait for the children that outlived the
main answer, send the main thread the one turn about them, interrupt whatever
is left, and record what became of them in the attempt's `SubAgentAccount`.

The phase reaches the attempt only through `Attempt` and the app-server only
through `Server` — `turn.TurnRunner` and `protocol.AppServer` are one of each
— so that it can be driven by any loop that folds app-server events, not only
by `turn`'s. `turn._run_turn_logged` calls `await_main_and_sub_agents` once
the turn is started, and stopping the server (`turn._Servers.end`) calls
`settle_sub_agents` first. After a drop the service will be asked about again
the server is not stopped but held while children run on it
(`hold_sub_agents`, `pump_pause`, `ready_for_resend`).

Deadlines are kept per child (`subagents.SubAgentTracker`) and enforced in one
place that never reads the stream, `enforce_deadlines`: every loop here calls
it between messages, and a request awaiting its reply may too.

The bounds are read at call time from `subagents` (`SUB_AGENT_GRACE_S`,
`SUB_AGENT_INTERRUPT_S`), so tests shorten them by patching that module.
"""

from __future__ import annotations

import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Protocol

from ..answer_contract import follow_up_failed

from . import subagents
from .events import (
    SUB_AGENTS_CUT, SUB_AGENTS_END, SUB_AGENTS_FOLLOW_UP, SUB_AGENTS_META,
    SUB_AGENTS_WAITING,
)
from .protocol import M_TURN_INTERRUPT, M_TURN_START
from .report_snapshots import AttemptReport, DisputeCopy, ReportSnapshots, Snapshot, report_text
from .service import NetworkWait
from .subagent_report import SubAgentAccount, TurnFailure
from .subagents import SubAgentTracker

# How long `drain_queued` may read a stream that never pauses. What it is for
# is already queued on our side, so reading it takes milliseconds.
DRAIN_QUEUED_S = 1.0


class Server(Protocol):
    """What the phase uses of an app-server connection: three calls and `finished`."""
    finished: bool

    def pump(self, deadline: float, on_event: Callable[[dict], None]) -> None:
        ...

    def request(self, method: str, params: dict, *,
                on_event: Optional[Callable[[dict], None]] = None) -> dict:
        ...

    def send_request(self, method: str, params: Optional[dict] = None) -> int:
        ...


class MainAttempt:
    """Pair the waiter's state with the boundaries seen by children."""
    subs: SubAgentTracker

    @property
    def missing_confirmation(self) -> bool:
        """Only message-report workers require proof before keeping an answer."""
        return False

    def main_started(self) -> None:
        # A child ending before turn/started already ends inside this turn.
        self.done = False
        self.subs.main_started()

    def main_completed(self) -> None:
        self.done = True
        self.subs.main_completed()


class Attempt(Protocol):
    """What the phase needs of one attempt: its children, its main thread's
    state, its account, and a way to put a complete answer back when a
    later main turn of the same attempt fails."""
    # Fed by `on_event`.
    subs: SubAgentTracker
    # We no longer wait for the main turn. After a timeout _keep_first_answer
    # sets this even if turns.active still names a live turn. subs.main_running
    # tracks a generation that can read child results, or a busy held server.
    done: bool
    network: NetworkWait

    @property
    def missing_confirmation(self) -> bool: ...

    @property
    def sub_agents(self) -> SubAgentAccount:
        ...

    def main_started(self) -> None: ...

    def on_event(self, message: dict) -> None:
        ...

    def on_sub_agent_event(self, message: dict) -> None:
        """`on_event` for sub-agents' events only: the drain after the
        attempt's verdict is final."""

    def main_verdict(self) -> Optional[TurnFailure]:
        """The main thread's last failure, or None on success."""

    def answer(self) -> Any:
        """The current answer and verdict, opaque, for `restore_answer`."""

    def restore_answer(self, kept: Any) -> None:
        ...

    def message(self) -> str:
        """The main thread's own last message (never a report file's)."""


class HeldAttempt(Attempt, Protocol):
    """An attempt whose main turn was dropped and whose server is held."""

    def on_held_event(self, message: dict) -> None:
        """`on_event`, but the attempt's verdict stays the drop."""


@dataclass(frozen=True)
class _WrapperDecision:
    """One publication, including a retry interrupted after changing the selection."""
    fallback: Optional[Snapshot] = None
    error: str = ""
    reply: Optional[str] = None
    archive: Optional[Snapshot] = None


@dataclass
class _WrapperCandidate:
    """A legacy worker's wrapper turn with a previous file to fall back to."""
    boundary: int
    captured: int
    contested: bool
    saved: Snapshot
    account: SubAgentAccount
    reply: str
    candidate: Optional[Snapshot] = None
    silent: bool = False
    pending_selection: bool = True
    archived: Optional[DisputeCopy] = None

    def capture(self, reports: ReportSnapshots) -> None:
        report, saved = self.saved
        if reports.accept_wrapper(report, saved):
            self.account.reply = self.reply
            self.silent = True
            return
        # Presence at stat cannot distinguish a wrapper replacement from
        # an open child's partial write. Keep both until settlement.
        if reports.report_error:
            return  # No readable comparison. Never accept a blind reread.
        candidate = reports.capture(report)
        self.candidate = candidate.snapshot
        reports.record_candidate(candidate, contested=self.contested)

    def resume(self, reports: ReportSnapshots, *, overlapping: bool) -> bool:
        # Only the first selection is the wrapper's own answer. It already
        # froze a checkpoint or candidate before a late writer could start.
        if not self.pending_selection:
            return False
        self.pending_selection = False
        reports.select_wrapper(overlapping=overlapping)
        return True

    def decide(self, subs: SubAgentTracker, reports: ReportSnapshots) -> _WrapperDecision:
        # A child's first write can precede its start notification.
        # The same child could have written both versions of the file.
        uncertain = not self.silent and subs.unconfirmed_writer_since(self.boundary)
        error = self.disputed(subs, reports, uncertain)
        if not error:
            return _WrapperDecision()
        candidate = self.candidate
        if candidate and report_text(candidate[1]):
            if not self.contested and not uncertain:
                # A failed refresh does not invalidate a confirmed answer.
                return _WrapperDecision(candidate, error)
            return _WrapperDecision(self.saved, error, self.reply, candidate)
        return _WrapperDecision(self.saved, error, self.reply)

    def disputed(self, subs: SubAgentTracker, reports: ReportSnapshots, uncertain: bool) -> str:
        """Return the reason to fall back, or an empty string to publish."""
        final = reports.selected_report()
        error = reports.snapshot_error or reports.report_error
        if not final or (not self.silent and not self.candidate and not reports.final_report):
            return error or "AmbiguousReportWriter"
        if not report_text(final[1]):
            if error or uncertain:
                return error or "AmbiguousReportWriter"
            return "FileNotFoundError" if final[1] is None else "EmptyReport"
        if not uncertain:
            return ""
        # A failed sibling inside the wrapper cannot taint a later clean write.
        if (reports.final_report and not error and final != self.candidate
                and subs.last_child_completion > self.captured
                and not subs.unconfirmed_writer_since(self.captured)):
            return ""
        return error or "AmbiguousReportWriter"


@dataclass
class SubAgentWait:
    """The waits for sub-agents (`await_main_and_sub_agents`,
    `hold_sub_agents`), one at a time, and their `SUB_AGENTS_META` lines."""
    log: Callable[[dict], None]
    name: str
    # When the current attempt began waiting, None while it does not.
    started: Optional[float] = None
    # When the waiting stopped being for the children: the turn sent about
    # them is the main thread's work, not a wait (0 while still waiting).
    stopped: float = 0.0
    reports: ReportSnapshots = field(default_factory=ReportSnapshots)
    wrapper: Optional[_WrapperCandidate] = None
    pending_disputes: list[DisputeCopy] = field(default_factory=list)
    child_only: bool = False
    overlap_checkpoint: Optional[int] = None
    # Threads the last `SUB_AGENTS_END` line called unread: once a resend has
    # delivered them, the line of its own end says so.
    unread: frozenset[str] = frozenset()

    def log_line(self, phase: str, **fields: Any) -> None:
        self.log({"_meta": SUB_AGENTS_META, "phase": phase, "name": self.name,
                  **fields, "at": time.strftime("%Y-%m-%d %H:%M:%S")})

    def begin(self, subs: SubAgentTracker, **fields: Any) -> None:
        """Start waiting for the running children, on the attempt's window
        (`SubAgentTracker.open_window`)."""
        now = time.monotonic()
        self.started, self.stopped = now, 0.0
        subs.open_window(now + subagents.SUB_AGENT_GRACE_S)
        running = subs.open_threads()
        self.log_line(SUB_AGENTS_WAITING,
                      open=[subs.path(thread) for thread in running],
                      grace_s=round(max((subs.time_left(thread, now)
                                         for thread in running), default=0.0), 1),
                      **fields)

    def begin_child_wait(self, subs: SubAgentTracker) -> None:
        if self.started is None and subs.open_threads(late_only=True):
            self.begin(subs)

    def account_time(self, account: SubAgentAccount) -> None:
        """Close the current wait and add it to `account`."""
        if self.started is not None:
            account.wait_s += (self.stopped or time.monotonic()) - self.started
            self.started = None

    def select_report(self, subs: SubAgentTracker, report: Optional[Path], *,
                      overlapping: bool, frozen: bool) -> None:
        reports = self.reports
        self.child_only = not overlapping
        self.overlap_checkpoint = (
            subs.last_child_completion if report is not None and overlapping else None)
        if self.wrapper and self.wrapper.resume(reports, overlapping=overlapping):
            return
        # Supersede the wrapper verdict before any interruptible read.
        self.wrapper = None
        reports.select_report(report, overlapping=overlapping, frozen=frozen,
                              children_open=bool(report is not None and subs.open_threads()))

    def prepare_wrapper(self, subs: SubAgentTracker, kind: str,
                        report: Optional[Path]) -> Optional[bytes]:
        # A child may have finished the report since the main answer.
        saved = self.reports.set_report_aside(report, self.can_refresh(subs, kind))
        # The previous child wait remains on the accounting clock during
        # this request. Only the next selected answer can start a new wait.
        self.child_only = False
        self.overlap_checkpoint = None
        return saved

    def capture_wrapper(self, attempt: Attempt, boundary: int, report: Optional[Path],
                        saved: Optional[bytes], reply: str) -> None:
        subs = attempt.subs
        wrapper = None
        if report is not None and saved is not None:
            # Arm recovery before any interruptible stat or comparison read.
            wrapper = _WrapperCandidate(
                boundary, subs.writer_boundary(), subs.unconfirmed_writer_since(boundary),
                (report, saved), attempt.sub_agents, reply)
            self.wrapper = wrapper
        try:
            if wrapper:
                wrapper.capture(self.reports)
            else:
                self.reports.accept_wrapper(report, saved)
                self.wrapper = None
        except KeyboardInterrupt:
            self.reports.report_error = "KeyboardInterrupt"
            raise

    def finish_attempt(self, subs: SubAgentTracker, attempt: AttemptReport, *,
                       failed: bool, interrupted: bool, stopped: bool) -> None:
        # An overlapping automatic turn shares the path with children.
        # A child may confirm its write only during _cut_open. Earlier
        # completions cannot explain a draft written since the snapshot.
        checkpoint = self.overlap_checkpoint
        if (checkpoint is not None and (interrupted or failed)
                and subs.last_child_completion > checkpoint):
            self.reports.preserve_automatic_report(interrupted=interrupted)
        wrapper = self.wrapper
        # Reuse the decision only within this call. A failed close leaves
        # writers live and the next finish_attempt can see a new selection.
        decision = None

        def publish_report() -> None:
            nonlocal decision
            if wrapper and decision is None:
                decision = wrapper.decide(subs, self.reports)
            if wrapper and decision and decision.fallback:
                self.reports.dispute_wrapper(decision.fallback, decision.error)
                if decision.reply is not None:
                    wrapper.account.reply = decision.reply
            self.reports.publish(attempt)
            if decision and decision.archive:
                queue_dispute(decision.archive)

        def queue_dispute(archive: Snapshot) -> None:
            if not wrapper or wrapper.archived is not None:
                return
            # Ctrl+C can leave the append committed but the marker unset.
            # Equal bytes from another wrapper still need their own copy.
            for dispute in self.pending_disputes:
                if dispute.candidate is archive:
                    wrapper.archived = dispute
                    return
            dispute = DisputeCopy(archive)
            self.pending_disputes.append(dispute)
            wrapper.archived = dispute

        try:
            # Even Ctrl+C inside the archive or log must find the saved
            # answer. Otherwise interrupt recovery reads the live draft.
            publish_report()
        except KeyboardInterrupt:
            # After successful shutdown the outer retry only sees the queue.
            publish_report()
            raise
        self.retry_dispute()
        self.reports.restore_report(stopped=stopped)
        if stopped:
            self.wrapper = None
            self.overlap_checkpoint = None

    def retry_dispute(self) -> None:
        """Retry just the unfinished operation, even after server shutdown."""
        # Follow-ups share this wait. A still locked copy must neither
        # block a later candidate nor be displaced by it.
        for dispute in self.pending_disputes.copy():
            self._retry_copy(dispute)

    def _retry_copy(self, dispute: DisputeCopy) -> None:
        event = dispute.event
        if event is None:
            event = self.reports.archive_dispute(dispute)
            if "path" in event:
                dispute.event = event
        # A logger can be interrupted on either side of its write. Repeating
        # the same path is safer than losing it or creating a second copy.
        unwinding = sys.exc_info()[1]
        try:
            self.log(event)
        except OSError as error:
            # A failed diagnostic must not prevent publishing the answer.
            logging.getLogger(__name__).warning(
                "Cannot log dispute %s: %s", event.get("path", event), error)
            return
        except Exception as error:
            if isinstance(unwinding, KeyboardInterrupt):
                raise unwinding from error
            raise
        if dispute.event is not None:
            self.pending_disputes.remove(dispute)

    def can_refresh(self, subs: SubAgentTracker, kind: str) -> bool:
        # A natural failure is also "finished". Only a successful late
        # writer can replace the main answer's snapshot.
        return (self.child_only and kind == subagents.DONE_TURN
                and all(f.status == "completed" and not f.error and f.state != "cut"
                        for f in subs.fates() if not f.told))


def _over(deadline: float) -> None:
    """Raise the pump's own TimeoutError once `deadline` has passed.

    By the clock, not only by an empty queue: `Queue.get(timeout=0)` on a
    queue that always holds a message never expires, so a main thread or a
    child that keeps streaming (token usage, items) kept every loop of this
    kind past its deadline for as long as it streamed (found in review)."""
    if time.monotonic() >= deadline:
        raise TimeoutError("codex app-server did not answer turn in time")


def _pump_main(server: Server, attempt: Attempt, deadline: float,
               wait: SubAgentWait) -> None:
    """Pump until the main thread's turn completes; TimeoutError past
    `deadline`. A child that outlived an earlier main turn is interrupted
    on ITS deadline meanwhile — a main thread busy with a turn of its own
    does not extend the children's wait."""
    baseline_s = attempt.network.seconds(time.monotonic())
    while not attempt.done:
        extended = attempt.network.deadline(deadline, baseline_s, time.monotonic())
        _over(extended)
        enforce_deadlines(server, attempt, wait)
        due = attempt.subs.next_due()
        try:
            server.pump(extended if due is None else min(extended, due),
                        attempt.on_event)
        except TimeoutError:
            _over(attempt.network.deadline(deadline, baseline_s, time.monotonic()))
        # A completed answer already delivered before teardown wins the race
        # with the ceiling, even if another thread is still reconnecting.
        if not attempt.done:
            if not attempt.subs.main_running:
                wait.begin_child_wait(attempt.subs)
            attempt.network.deadline(deadline, baseline_s, time.monotonic())


def await_main_and_sub_agents(server: Server, attempt: Attempt,
                              turn_params: dict, timeout: float,
                              report: Optional[Path],
                              wait: SubAgentWait, *,
                              resume_main: Callable[[], bool]) -> None:
    """Pump until the main thread's turn completes — and, when sub-agents
    are still running then, until they are done or their deadline
    (`subagents.SUB_AGENT_GRACE_S`) passes.

    Then at most ONE more main turn per attempt (user decisions 2026-10-24):
    `DONE_TURN` with the results of the children that finished after the
    answer, or `RESTART_TURN` naming the ones that had to be cut, so the main
    thread can restart them or finish their work; its answer is the outcome
    (`_sub_agent_turn`). Children still running when that turn ends get no
    further wait after a restart turn, and only what is left of the deadline
    after a done turn; whatever is left open is cut by `settle_sub_agents`.

    A main thread that starts a turn by itself is a continuation, waited out
    under a re-armed `timeout` (rust-v0.164.0 does not do this by default:
    agent/control/api.rs, session/turn_input.rs; kept as a defensive path),
    and like the turn about the children it cannot cost the complete answer
    before it (`_continuation`). A main turn that did not complete is not
    waited past here: whether its children are held for a resend is
    `turn._run_turn_logged`'s. The children held keep the deadline they had;
    what a turn's text carried is told once that turn has answered
    (`SubAgentTracker.main_answered`).
    """
    subs = attempt.subs
    account = attempt.sub_agents
    deadline = time.monotonic() + timeout
    sibling_deadline = None
    try:
        while True:
            _pump_main(server, attempt, deadline, wait)
            if attempt.main_verdict():
                return
            subs.main_answered()
            kept = attempt.answer()
            # Either reader may have seen an overlapping turn before the
            # requested verdict. Save that verdict before waiting for idle.
            if resume_main():
                # A series of short automatic turns can keep handing us
                # back the same unfinished sibling. Give the entire drain
                # one turn budget, even if the selected answer changes.
                # _pump_main adds credit earned during its own call. Keep
                # credit from earlier calls on the same working-time clock.
                now = time.monotonic()
                now -= attempt.network.seconds(now)
                if sibling_deadline is None:
                    sibling_deadline = now + timeout
                if not _continuation(server, attempt, sibling_deadline - now, wait, kept):
                    return
                continue
            sibling_deadline = None
            if subs.open_threads(late_only=True):
                if account.turn == subagents.RESTART_TURN:
                    return  # no second wait: the settling cuts them
                if wait.started is None:
                    wait.begin(subs)
                if not _pump_idle_main(server, attempt, wait):
                    return  # the server died; the children died with it
                # The main thread started a turn of its own meanwhile — one
                # `pump` may even have read its failure too.
                if not attempt.done or attempt.main_verdict():
                    if not _continuation(server, attempt, timeout, wait, kept):
                        return
                continue
            if account.turn:
                # No more requests to send. A child of the wrapper turn
                # may itself have finished the report after that answer.
                if report is not None and wait.can_refresh(subs, account.turn):
                    wait.reports.defer_refresh(report)
                return  # one turn per attempt; the rest is the block's
            clause = (f", and write that complete report to {report} again"
                      if report is not None else "")
            planned = subs.turn_prompt(clause, wait.name)
            if planned is None:
                return
            wait.log_line(SUB_AGENTS_FOLLOW_UP, kind=planned.kind,
                          finished=planned.finished, cut=planned.cut)
            account.turn = planned.kind
            if wait.started is not None:
                wait.stopped = time.monotonic()
            if not _sub_agent_turn(server, attempt, turn_params, planned.text,
                                   planned.kind, timeout, report, wait):
                return  # untold: their results are quoted under the answer
    except KeyboardInterrupt:
        # An automatic turn can wake after a child finishes its file.
        # It clears attempt.done without setting the file aside. Only an
        # explicit wrapper request clears child_only before it starts.
        if report is not None and wait.child_only and wait.started is not None:
            wait.reports.preserve_automatic_report(interrupted=True)
        raise
    finally:
        wait.account_time(account)


def hold_sub_agents(attempt: Attempt, wait: SubAgentWait) -> bool:
    """Whether the server of an attempt whose main turn was dropped is worth
    keeping for the resend: children still run on it. Starts their wait. The
    results of those that ended need no server: the resend's text carries them
    wherever it goes (`resend_text`)."""
    if not attempt.subs.open_threads():
        return False
    wait.begin(attempt.subs, dropped=True)
    return True


def pump_pause(server: Server, attempt: HeldAttempt, wait: SubAgentWait,
               seconds: float, sleep: Callable[[float], None]) -> None:
    """The pause before a resend, on a held server: its events are read (and
    its requests answered), and children past their deadline are interrupted.
    A server that dies ends its children, not the pause: the rest of it is
    slept."""
    end = time.monotonic() + seconds
    while not server.finished:
        if time.monotonic() >= end:
            return
        enforce_deadlines(server, attempt, wait)
        due = attempt.subs.next_due()
        _pump_held(server, attempt, end if due is None else min(end, due))
    sleep(max(0.0, end - time.monotonic()))


def ready_for_resend(server: Server, attempt: HeldAttempt, wait: SubAgentWait,
                     timeout: float) -> bool:
    """Bring a held server to where the resend can be written and sent: what it
    sent during the reachability check is read, children past their deadline
    are cut (not named as running), and the main thread is idle.

    The main thread may have started a turn by itself meanwhile (a child's end
    woke it); a `turn/start` sent into it would open a second one. It is waited
    out under `timeout`, as `_continuation` does, and the resend is sent all
    the same: that turn answered the child, not necessarily the task. Stopping
    the server instead would cut every child still running. Children being cut
    are waited for on their own bound (`SubAgentTracker.interrupt_overdue`),
    whatever is left of `timeout`.

    False when the resend has to go to a fresh server: this one died, or that
    turn outlasted `timeout`."""
    main_end = time.monotonic() + timeout
    drained = time.monotonic() + DRAIN_QUEUED_S
    while not server.finished:
        enforce_deadlines(server, attempt, wait)
        now = time.monotonic()
        subs = attempt.subs
        if subs.main_running or subs.being_cut():
            if subs.main_running and now >= main_end:
                return False
            limits = [main_end] if subs.main_running else []
            due = subs.next_due()
            if due is not None:
                limits.append(due)
            _pump_held(server, attempt, min(limits))
            drained = time.monotonic() + DRAIN_QUEUED_S
        elif now >= drained or not _pump_held(server, attempt, now):
            return True
    return False


def _pump_held(server: Server, attempt: HeldAttempt, deadline: float) -> bool:
    """One message of a held server; False when none came by `deadline`."""
    try:
        server.pump(deadline, attempt.on_held_event)
    except TimeoutError:
        return False
    except RuntimeError:
        if not server.finished:
            raise
    except OSError:
        pass  # an answer to a dying server: its end of stream is read next
    return True


def resend_text(attempt: Attempt, wait: SubAgentWait, prompt: str) -> str:
    """`prompt`, the resend of `attempt`'s dropped turn, with what it must say
    about the children (`SubAgentTracker.retry_prompt`)."""
    subs = attempt.subs
    wait.account_time(attempt.sub_agents)
    planned = subs.retry_prompt(prompt, wait.name, time.monotonic())
    running = subs.open_threads()
    if planned.finished or planned.cut or running:
        wait.log_line(SUB_AGENTS_FOLLOW_UP, kind=planned.kind,
                      finished=planned.finished, cut=planned.cut,
                      open=[subs.path(thread) for thread in running])
    return planned.text


def _pump_idle_main(server: Server, attempt: Attempt,
                    wait: SubAgentWait) -> bool:
    """With the main thread idle, pump until its late children are all done,
    it starts a turn of its own, or the last of them was cut at its deadline.
    False when the server died meanwhile."""
    subs = attempt.subs
    while attempt.done:
        enforce_deadlines(server, attempt, wait)
        due = subs.next_due()
        if due is None:
            break
        try:
            server.pump(due, attempt.on_event)
        except TimeoutError:
            continue
        except RuntimeError:
            # The main answer is in; the server's death ends the children,
            # not the answer (the settling names them).
            if server.finished:
                return False
            raise
        except OSError:
            pass  # as in `_pump_held`
    return True


def _sub_agent_turn(server: Server, attempt: Attempt, turn_params: dict,
                    text: str, kind: str, timeout: float,
                    report: Optional[Path], wait: SubAgentWait) -> bool:
    """Send the main thread the one turn about its children, on the same
    server (a resume elsewhere would lose them and their results), and wait
    for it under its own `timeout`.

    A turn that is rejected, fails or times out does not fail the attempt:
    the complete first answer and its status are put back, the worker's
    report too — once the server is stopped (`ReportSnapshots.restore_report`),
    since a timed-out turn may still be writing it — and `sub_agents.note`
    says what was lost, so the gates still run and the exit code is the
    first answer's, as `turn._send_follow_up` keeps it. False then.

    A turn that completes without writing a new report keeps the first
    (complete) one, and its own message is joined under it
    (`sub_agents.reply`, `turn._read_report`)."""
    kept = attempt.answer()
    message_before = attempt.message()
    saved = wait.prepare_wrapper(attempt.subs, kind, report)
    boundary = attempt.subs.writer_boundary()
    # Before the request: its `turn/completed` may arrive while `request` is
    # still waiting for the reply.
    attempt.main_started()
    reason = _extra_main_turn(server, attempt, timeout, wait, {
        **turn_params, "input": [{"type": "text", "text": text}]})
    if reason:
        _keep_first_answer(attempt, kept, f"sub-agent {kind} turn", reason)
        return False
    reply = attempt.message() if attempt.message() != message_before else ""
    wait.capture_wrapper(attempt, boundary, report, saved, reply)
    return True


def _extra_main_turn(server: Server, attempt: Attempt, timeout: float,
                     wait: SubAgentWait,
                     start: Optional[dict] = None) -> Optional[TurnFailure]:
    """Pump a main turn after the attempt's first answer — the one sent
    with `start` as its `turn/start` params, or a continuation — under its
    own `timeout`: why it did not complete, None when it did."""
    try:
        if start is not None:
            server.request(M_TURN_START, start, on_event=attempt.on_event)
        _pump_main(server, attempt, time.monotonic() + timeout, wait)
    except (TimeoutError, RuntimeError, OSError) as exc:
        return TurnFailure(str(exc) or type(exc).__name__)
    return attempt.main_verdict()


def _keep_first_answer(attempt: Attempt, kept: Any, what: str,
                       reason: TurnFailure) -> None:
    """A main turn after the first answer failed: the answer and its status
    are put back, `sub_agents.note` names `what` was lost, and the main
    thread is no longer waited for."""
    attempt.restore_answer(kept)
    message = (f"{what} failed: {reason.message}" if attempt.missing_confirmation
               else follow_up_failed(what, reason.message))
    attempt.sub_agents.failure = TurnFailure(message, reason.kind)
    attempt.done = True


def _continuation(server: Server, attempt: Attempt, timeout: float,
                  wait: SubAgentWait, kept: Any) -> bool:
    """Wait out a turn the main thread started by itself after its answer.
    One that times out or fails costs the continuation, not the answer
    before it (`_keep_first_answer`, as for `_sub_agent_turn`) — a failed
    status would otherwise send a complete answer to
    `turn._retry_service_drops`. False then; the main thread may still be
    running, but the settling drain keeps the restored answer."""
    reason = _extra_main_turn(server, attempt, timeout, wait)
    if reason:
        # Overlapping turns are checked after the interrupt drain.
        if wait.reports.report_restore and wait.child_only:
            wait.reports.preserve_automatic_report(interrupted=False)
        _keep_first_answer(attempt, kept, "the main thread's own continuation",
                           reason)
    return not reason


def enforce_deadlines(server: Server, attempt: Attempt,
                      wait: SubAgentWait) -> None:
    """Interrupt the children past their deadline, and write off those that
    let `SUB_AGENT_INTERRUPT_S` pass after that, a bound children share
    (`SubAgentTracker.interrupt_overdue`). Reads nothing:
    what they do on the way out, and their ending, arrive with the messages the
    caller pumps. So it may run while a request awaits its reply
    (`turn._run_turn_logged`)."""
    now = time.monotonic()
    overdue = attempt.subs.interrupt_overdue(
        now, now + subagents.SUB_AGENT_INTERRUPT_S)
    try:
        # A newly addressable child may already be at the shared drain end.
        _interrupt(server, attempt, wait, overdue)
    finally:
        attempt.subs.write_off(now)


def _interrupt(server: Server, attempt: Attempt, wait: SubAgentWait,
               threads: dict[subagents.ChildKey, str]) -> None:
    """`turn/interrupt` each of `threads` (thread -> open turn id) on its own
    thread — interrupting the main one leaves them running. The tracker has
    them marked already, and the log line comes last: when it cannot be
    written, neither the marks nor the interrupts are lost.

    The server answers an interrupt when the turn aborts, just BEFORE that
    turn's `turn/completed` (app-server bespoke_event_handling.rs), so the
    reply is not waited for: the completion is
    (`SubAgentTracker.on_turn_completed`)."""
    targets = attempt.subs.pending_interrupts()
    if not server.finished:
        try:
            for thread, turn_id in targets.items():
                server.send_request(M_TURN_INTERRUPT,
                                    {"threadId": thread, "turnId": turn_id})
                attempt.subs.mark_interrupted(thread)
        except (RuntimeError, OSError, ValueError):
            pass  # a dying server: its end of stream is read next
    if not threads:
        return
    wait.log_line(SUB_AGENTS_CUT,
                  cut=[attempt.subs.path(thread) for thread in threads])


def _cut_open(server: Server, attempt: Attempt, wait: SubAgentWait) -> None:
    """Interrupt every child still open, deadline or not, and pump for up to
    `SUB_AGENT_INTERRUPT_S` so what they do on the way out is counted. The
    attempt's verdict, answer and context are final. The named worker still
    counts new main-thread work and usage (`Attempt.on_sub_agent_event`).
    However this ends — answered or not, a
    dead server, a log that cannot be written, a Ctrl+C — no child is left
    marked as running: the next prompt would tell the main thread to wait for
    it."""
    subs = attempt.subs
    end = time.monotonic() + subagents.SUB_AGENT_INTERRUPT_S
    try:
        while True:
            # Again for one opened meanwhile, by a child on its way out.
            _interrupt(server, attempt, wait, subs.interrupt_open(end))
            subs.write_off(time.monotonic())
            due = subs.next_due()
            if server.finished or due is None:
                break
            try:
                server.pump(due, attempt.on_sub_agent_event)
            except TimeoutError:
                continue
    except (RuntimeError, OSError, ValueError):
        pass
    finally:
        subs.interrupt_open(end)
        subs.write_off(end)


def settle_sub_agents(server: Server, attempt: Attempt,
                      wait: SubAgentWait) -> None:
    """Interrupt whatever sub-agent is still open as the attempt ends (its
    verdict stays final during `_cut_open`), then record the
    attempt's account of them and the `SUB_AGENTS_END` line. Runs from
    `finally` and never raises an OSError."""
    try:
        _cut_open(server, attempt, wait)
    finally:
        record_sub_agents(attempt, wait)


def record_sub_agents(attempt: Attempt, wait: SubAgentWait) -> None:
    """The attempt's account of its children and the `SUB_AGENTS_END` line; on
    its own for an attempt that got no server to settle them on."""
    account = attempt.sub_agents
    # Still counting when a held server is given up without a resend.
    wait.account_time(account)
    account.late = attempt.subs.fates()
    fates = attempt.subs.fates(wait.unread)

    def listed(state: str) -> list[dict]:
        return [fate.to_log() for fate in fates if fate.state == state]

    if fates:
        try:
            wait.log_line(SUB_AGENTS_END, cut=listed("cut"),
                          finished=listed("finished"),
                          waited_s=round(account.wait_s, 1),
                          turn=account.turn, note=account.note)
            wait.unread = frozenset(fate.thread_id for fate in fates if not fate.told)
        except OSError:
            pass
