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

import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Protocol

from ..answer_contract import follow_up_failed

from . import subagents
from .events import (
    SUB_AGENTS_CUT, SUB_AGENTS_END, SUB_AGENTS_FOLLOW_UP, SUB_AGENTS_META,
    SUB_AGENTS_WAITING,
)
from .protocol import M_TURN_INTERRUPT, M_TURN_START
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
    # The selected worker report before a continuation or child turn,
    # as (path, bytes or None for "absent").
    report_restore: Optional[tuple[Path, Optional[bytes]]] = None
    # A failed continuation can leave a draft at the shared path. Compare
    # before accepting a successor's file. Never replace a live writer's entry.
    failed_draft: Optional[tuple[Path, Optional[bytes]]] = None
    draft_error: str = ""
    child_only: bool = False
    overlap_checkpoint: Optional[int] = None
    # The wrapper already selected the checkpoint. Its first resume must
    # not snapshot a late child's write in progress as the wrapper's answer.
    silent_wrapper: bool = False
    # Snapshot errors expire on a confirmed read. A failed attempt to clear
    # the file for a requested replacement can also taint that answer.
    snapshot_error: str = ""
    report_error: str = ""
    # A failed refresh or automatic continuation can leave the only copy
    # of a child's report on disk. Publish the checkpoint but leave the
    # entry untouched: a draft at the same path is indistinguishable.
    preserve_file: bool = False
    final_report: Optional[Path] = None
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

    def preserve_automatic_report(self, *, interrupted: bool) -> None:
        self.preserve_file = True
        if interrupted and not (self.report_error or self.snapshot_error):
            self.report_error = "KeyboardInterrupt"

    def selected_report(self) -> Optional[tuple[Path, Optional[bytes]]]:
        # Keep the previous snapshot during a failed read, but never
        # publish it as the file of a newly selected answer.
        return None if self.snapshot_error else self.report_restore

    def save_report(self, report: Path) -> str:
        """Replace the checkpoint only on a confirmed read or absence."""
        try:
            data = report.read_bytes()
        except FileNotFoundError:
            data = None
        except OSError as exc:
            return type(exc).__name__
        if self.draft_error:
            return self.draft_error
        # Equality can reject a known draft. Different bytes alone cannot
        # identify the author when several writers share the path.
        if self.failed_draft == (report, data):
            return self.snapshot_error or ("" if self.report_restore else "UnchangedDraft")
        self.report_restore = report, data
        self.failed_draft = None
        return ""

    def discard_draft(self) -> None:
        if self.report_restore is None:
            # Without a checkpoint we cannot distinguish the failed
            # writer's file from a later silent success.
            self.draft_error = self.snapshot_error
            return
        report, _ = self.report_restore
        self.draft_error = ""
        try:
            self.failed_draft = report, report.read_bytes()
        except FileNotFoundError:
            self.failed_draft = report, None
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

    def can_refresh(self, subs: SubAgentTracker, kind: str) -> bool:
        # A natural failure is also "finished". Only a successful late
        # writer can replace the main answer's snapshot.
        return (self.child_only and kind == subagents.DONE_TURN
                and all(f.status == "completed" and not f.error and f.state != "cut"
                        for f in subs.fates() if not f.told))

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
            self.overlap_checkpoint = None
            self.silent_wrapper = False
            self.report_restore = None
            self.failed_draft = None
            self.draft_error = ""
            self.snapshot_error = ""
            self.report_error = ""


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
                if (report is not None and not wait.report_error and not wait.draft_error
                        and wait.can_refresh(subs, account.turn)
                        and (wait.report_restore or wait.snapshot_error)):
                    wait.preserve_file = True
                    wait.final_report = report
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
            wait.preserve_automatic_report(interrupted=True)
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


def _set_report_aside(report: Optional[Path], wait: SubAgentWait,
                      refresh: bool) -> Optional[bytes]:
    """Read and remove the worker's report before a turn that is asked for a
    new one, as `turn._send_follow_up` clears it: an unchanged file must not
    pass for the new answer. The bytes come back for `_restore_report`."""
    if report is None:
        return None
    if not refresh and wait.snapshot_error:
        wait.report_error = wait.snapshot_error
        return None
    if refresh or wait.report_restore is None:
        wait.report_error = wait.refresh_report(report)
        if wait.report_error and wait.report_restore:
            wait.report_error = wait.refresh_report(report)
        if wait.report_error:
            return None  # Keep the previous snapshot for failure recovery.
        wait.snapshot_error = ""
    assert wait.report_restore is not None
    try:
        report.unlink(missing_ok=True)
    except OSError as exc:
        wait.report_error = type(exc).__name__
    return wait.report_restore[1]


def _restore_report(report: Optional[Path], data: Optional[bytes]) -> None:
    if report is None:
        return
    try:
        if data is None:
            report.unlink(missing_ok=True)
        else:
            # A later turn may have replaced the scratch entry with a
            # link. Never truncate another file through it.
            target = tempfile.NamedTemporaryFile(dir=report.parent, delete=False)
            staged = Path(target.name)
            try:
                with target:
                    target.write(data)
                staged.replace(report)
            except BaseException:
                staged.unlink(missing_ok=True)
                raise
    except OSError:
        pass


def _sub_agent_turn(server: Server, attempt: Attempt, turn_params: dict,
                    text: str, kind: str, timeout: float,
                    report: Optional[Path], wait: SubAgentWait) -> bool:
    """Send the main thread the one turn about its children, on the same
    server (a resume elsewhere would lose them and their results), and wait
    for it under its own `timeout`.

    A turn that is rejected, fails or times out does not fail the attempt:
    the complete first answer and its status are put back, the worker's
    report too — once the server is stopped (`SubAgentWait.restore_report`),
    since a timed-out turn may still be writing it — and `sub_agents.note`
    says what was lost, so the gates still run and the exit code is the
    first answer's, as `turn._send_follow_up` keeps it. False then.

    A turn that completes without writing a new report keeps the first
    (complete) one, and its own message is joined under it
    (`sub_agents.reply`, `turn._read_report`)."""
    kept = attempt.answer()
    message_before = attempt.message()
    # A child may have finished the report since the main answer.
    # Refresh only after normal settlement with no competing main writer.
    saved = _set_report_aside(report, wait, wait.can_refresh(attempt.subs, kind))
    # The previous child wait remains on the accounting clock during
    # this request. Only the next selected answer can start a new wait.
    wait.child_only = False
    wait.overlap_checkpoint = None
    # Before the request: its `turn/completed` may arrive while `request` is
    # still waiting for the reply.
    attempt.main_started()
    reason = _extra_main_turn(server, attempt, timeout, wait, {
        **turn_params, "input": [{"type": "text", "text": text}]})
    if not reason:
        if report is not None and saved is not None:
            # Windows may permit an in-place rewrite but deny deletion.
            # Only changed bytes then establish a replacement.
            current = None
            try:
                if wait.report_error:
                    current = report.read_bytes()
                    missing = current == saved or wait.failed_draft == (report, current)
                else:
                    report.stat()
                    missing = False
            except FileNotFoundError:
                missing = True
            except OSError as exc:
                wait.report_error = type(exc).__name__
                wait.report_restore = None
                return True
            wait.report_error = ""
            if missing:
                # Keep the selected bytes in memory. Restoring here can
                # displace a child that opened the path just after stat().
                wait.failed_draft = report, current
                wait.silent_wrapper = True
                if attempt.message() != message_before:
                    attempt.sub_agents.reply = attempt.message()
                return True
        wait.report_restore = None
        wait.failed_draft = None
        wait.draft_error = ""
        return True
    _keep_first_answer(attempt, kept, f"sub-agent {kind} turn", reason)
    return False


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
    attempt.sub_agents.failure = TurnFailure(follow_up_failed(what, reason.message), reason.kind)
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
        if wait.report_restore and wait.child_only:
            wait.preserve_automatic_report(interrupted=False)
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
