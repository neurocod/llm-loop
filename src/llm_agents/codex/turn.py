"""One turn: run the app-server, fold events, retry and follow up, and log results.

This is where the wire (protocol.py) and the state (registry.py) meet, and the
only place that knows an event stream becomes a `TurnOutcome`. Permissions,
workspace preparation, briefings and escalation decisions belong to sandbox.py.

"One turn" is what the CALLER asked for, not what went over the wire: a turn the
service dropped is resent here (`_retry_service_drops`), so one `run_turn` may
be several attempts on one thread, folded into one outcome. What an attempt
does about sub-agents that outlive its main answer is `subagent_wait`'s.
"""

from __future__ import annotations

import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Union

from llm_loop.wire import CACHED_INPUT_TOKENS, INPUT_TOKENS, OUTPUT_TOKENS
from llm_loop.wire import codex_app_event_thread, codex_app_from_sub_agent, codex_app_total_counts
from .. import host_policy
from ..git import live_workers
from ..answer_contract import (
    EXPECT_FOLLOWUP_PROMPT, FINISH_TASK_CLAUSE, expect_follow_up, expect_verdict,
    follow_up_failed, join_answers, needs_expect_follow_up,
)

from . import gates as gates_module
from . import sandbox
from .subagent_wait import (
    DRAIN_QUEUED_S, MainAttempt, SubAgentWait, await_main_and_sub_agents, enforce_deadlines,
    hold_sub_agents, pump_pause, ready_for_resend, record_sub_agents, resend_text,
    settle_sub_agents, _restore_report,
)
from .main_turns import MainTurn, MainTurns
from .subagent_report import SubAgentAccount, TurnFailure
from .subagents import SUB_AGENT_INTERRUPT_S, ChildWriter, SubAgentTracker
from .steer import (
    SteerInbox, SteeringServer, carried_input, mark_carried, mark_not_carried,
    mark_sending, turn_id_of,
)
from .beacon import announce
from .events import (
    CONTEXT_META, END_META, FOLLOWUP_EXPECT, FOLLOWUP_GATES, FOLLOWUP_META, OPENER_DONE,
    OPENER_META, OPENER_THREAD_OPEN, REPORT_META, RETRY_META, TURN_META, NETWORK_WAIT_META, completed_item, item_work,
    CompletedWork, event_turn_id, update_context,
)
from .paths import host_root
from .protocol import (
    AppServer, M_INITIALIZE, M_INITIALIZED, M_THREAD_NAME_SET, M_THREAD_RESUME,
    M_THREAD_START, M_TURN_START, N_ERROR, N_RATE_LIMITS, N_THREAD_STARTED,
    N_TOKEN_USAGE, N_TURN_COMPLETED, N_TURN_STARTED, NOISY_NOTIFICATIONS,
    STARTUP_TIMEOUT_S, THREAD_OPEN_TIMEOUT_S,
)
from .registry import AgentRecord
from .store import AgentStore
from .service import (
    API_PROBE_TIMEOUT_S, NetworkWait, NetworkWaitTimeout, api_reachable,
    is_service_failure, retried_note,
)

# How long a single ATTEMPT may run before we give up on it. Generous because
# the whole point is delegating work that takes minutes; the caller can lower
# it. It is `run_turn`'s own default, not merely the CLI's: as an argparse
# default alone it governed `spawn`/`send` while a programmatic turn had no
# bound at all unless its caller happened to pass one.
#
# Per attempt, not per call: a turn the service dropped is resent with the same
# bound, because a resend that inherited only the remainder would be sent to
# redo the work with no time to do it. The worst case a caller budgeting
# wall-clock must allow for is therefore
# `(MAX_SERVICE_RETRIES + 1) * timeout + sum(SERVICE_RETRY_PAUSES_S)`, plus per
# resend `RESEND_OVERHEAD_S`, plus once — only the attempt that answers waits
# for sub-agents —
# `SUB_AGENT_GRACE_S + timeout + 2 * SUB_AGENT_INTERRUPT_S`: the wait, the one
# turn sent about the children, and two interrupt drains: at the wait's end,
# and of the children that turn left running
# (`subagent_wait.await_main_and_sub_agents`), each with one ceiling whatever
# its children spawn meanwhile (`SubAgentTracker.interrupt_overdue`). A dropped
# attempt's children are waited for within the pauses and the resends; what
# they can add is in `RESEND_OVERHEAD_S`.
# Like the attempt's own openers (`TURN_STARTUP_GRACE_S`), the formula leaves
# out the extra turn's `turn/start` request (up to
# `protocol.STARTUP_TIMEOUT_S`) and the server's teardown
# (`protocol.REAP_GRACE_S`, per stop); a held server that does not take the
# resend costs one such request and stop more, and a fresh server's openers.
# Network waits add at most `service.MAX_NETWORK_WAIT_S` across all attempts.
# A main thread continuing by itself, in the pause before a resend too
# (`subagent_wait.ready_for_resend`), re-arms `timeout`, each time, and may
# leave children to one more drain — which Codex does not do by default
# (`subagents.SUB_AGENT_GRACE_S`).
# A server that stops reading its input holds the write it does not take, and
# with it every deadline here, for `appserver.WRITE_TIMEOUT_S`; it is then ended,
# so that is once per server.
DEFAULT_TURN_TIMEOUT_S = 1800.0

# How long a turn may be silent BEFORE its own timeout starts counting.
# `run_turn` writes its opening log line first of all, and the turn's deadline
# is armed only after `turn/start` is accepted; the four openers in between
# (initialize, thread/start-or-resume, thread/name/set, turn/start) are each
# bounded separately and their RESPONSES are returned to the caller rather
# than dispatched (`AppServer.request`), so none of them writes anything to the
# event log. Four `protocol.STARTUP_TIMEOUT_S` cover them all but the thread's,
# which may wait for required MCP servers up to
# `protocol.THREAD_OPEN_TIMEOUT_S`: that one is bracketed by
# `events.OPENER_META` lines, and only between them is the log entitled to the
# extra silence (`THREAD_OPEN_GRACE_S`) — granted to every phase, it delayed
# the verdict on a worker that died mid-turn by ten minutes. A
# live-but-slow-starting turn can therefore leave the log untouched for this
# long, which is why
# `cli._turn_in_progress` adds it to the turn's timeout before calling a silent
# log the work of a killed process: judged by the turn timeout alone, a
# `--timeout 60` turn read as "killed?" while its server was still starting
# (review 2026-09-13). Erring long only delays that verdict; erring short
# reports a working agent as dead.
TURN_STARTUP_GRACE_S = 4 * STARTUP_TIMEOUT_S

# What the thread-open line adds to `TURN_STARTUP_GRACE_S` while its request
# is pending — so a new thread is allowed 840 s of silence from that line, more
# than the 780 s the rest of its openers can take from the turn's start.
THREAD_OPEN_GRACE_S = THREAD_OPEN_TIMEOUT_S

# How long to wait before each resend of a turn the SERVICE dropped, one entry
# per attempt — so the list's length IS the retry limit (user decision
# 2026-09-13: "a limit of 2, with pauses before resending").
#
# What the numbers stand on. The outage of 2026-09-13 failed three workers'
# turns within one minute of each other, each about three minutes into its turn
# (179 s, 192 s, 258 s), and an operator revived all three by hand with a
# `send` sent 23 s, 42 s and 74 s after the failure — every one of them
# finished its task on that second attempt, and the second attempts still saw
# the server reconnecting mid-turn. So a minute is measured to be enough for
# this outage, and no longer wait is measured at all: how long a BAD outage
# lasts is unknown, and the second pause errs long for that reason.
#
# Erring long costs wall-clock on a turn that is already lost (four minutes at
# worst, against a turn budget of thirty); erring short costs a whole thread
# resend — 1.2-1.7M input tokens on a worker — spent on a service still down.
#
# One ceiling to respect when raising these: a pause is a stretch in which the
# log is silent BY DESIGN, and `cli._turn_in_progress` calls a log silent for
# longer than the turn's timeout plus `TURN_STARTUP_GRACE_S` (240 s) the work
# of a killed process. The longest pause here stays under that grace, so the
# verdict holds even for a turn started with a one-second timeout — and the
# assert below is that sentence made mechanical, because the two constants are
# tuned by different people for different reasons and a `(60, 300)` here would
# otherwise report a live worker as dead with nothing turning red.
SERVICE_RETRY_PAUSES_S = (60.0, 180.0)

assert max(SERVICE_RETRY_PAUSES_S) < TURN_STARTUP_GRACE_S

MAX_SERVICE_RETRIES = len(SERVICE_RETRY_PAUSES_S)

# What a resend may take on top of its pause and its own attempt: the
# reachability check, reading what a held server sent meanwhile (before and
# after the first drain), and two interrupt drains — the children whose window
# ended, and the ones still open when the held server is given up.
RESEND_OVERHEAD_S = (API_PROBE_TIMEOUT_S + 2 * DRAIN_QUEUED_S
                     + 2 * SUB_AGENT_INTERRUPT_S)

# What the resent turn says. Not the original prompt: that would have the agent
# start its task over with a tree it has already half-edited. This exact text
# is the one an operator typed three times on 2026-09-13, and all three workers
# picked their work back up from it — which is the whole reason it names
# `git diff --stat` and the answer format rather than merely apologising.
SERVICE_RETRY_PROMPT = (
    "Your previous turn was cut off by a transient service error (\"stream "
    "disconnected: unable to verify model access\"), not by anything you did. "
    "The edits you already made are still in the working tree. Re-read `git "
    "diff --stat` to see where you stopped, then continue the same task from "
    "there to completion, including the gates and the final answer in the "
    "format the task asked for.\n"
)

# A local outage is not a model-access failure. Keep the continuation request
# explicit so the agent preserves its existing work and checks interrupted runs.
NETWORK_RETRY_PROMPT = (
    "Your previous turn timed out during a network outage while the CLI was "
    "waiting to reconnect. The edits you already made are still in the working "
    "tree. Re-read `git diff --stat` to see where you stopped. Check the logs "
    "of any interrupted commands before trusting their results, then continue "
    "the same task to completion, including its gates and requested report.\n"
)


# Measured 2026-09-13: four workers' final messages were not their reports.
# indoorlight and sections sent "read-only audit" notes despite edits,
# entrycount sent three lines after a follow-up, shadowlookup a self-instruction.
# Ask for a complete replacement file; the shared clause also requires the
# unfinished work to be completed before writing the report.
REPORT_FOLLOWUP_PROMPT = (
    "Your report is missing or incomplete: the selected answer does not "
    "match /{pattern}/. "
    f"{FINISH_TASK_CLAUSE}write the COMPLETE report as UTF-8 to "
    "{report}. Include every required section, including /{pattern}/. The "
    "wrapper reads that file as your answer.\n"
)


@dataclass
class TurnOutcome:
    thread_id: str = ""
    text: str = ""
    # This attempt's own final message, never inherited or replaced by a file.
    message_text: str = ""
    report_source: str = ""
    report_note: str = ""
    # None when no usable file was read; ignore surrounding whitespace.
    report_differs: Optional[bool] = None
    report_read_error: str = ""
    status: str = ""
    error: str = ""
    # How many follow-up turns `--expect` sent, and what it was looking for.
    follow_ups: int = 0
    expect: str = ""
    # Whether a completed answer satisfies `expect` once its follow-ups are
    # spent; None when nothing was judged (no expect, a failed turn or a
    # failed follow-up). False keeps the status — the answer is still owed to
    # the caller — but `cli.print_outcome` names the gap.
    expect_met: Optional[bool] = None
    # The server's own name for what went wrong (`codexErrorInfo`, folded to
    # one token by `service.error_kind`) — the field the retry decision reads,
    # because the human-facing `error` message is prose that changes.
    error_kind: str = ""
    # How many times this turn was resent after the service dropped it.
    service_retries: int = 0
    network_wait_s: float = 0.0
    network_wait_timeout: bool = False
    duration_s: float = 0.0
    commands: int = 0
    file_changes: int = 0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    context_tokens: int = 0   # what the thread occupies now (`last.totalTokens`)
    context_window: int = 0   # the model's window, when the server reports it
    context_invalidated: bool = False  # an accepted reading explicitly cleared occupancy
    log_path: str = ""
    items: list[str] = field(default_factory=list)
    # What the wrapper saw running the recorded gates after the turn
    # (`_check_gates`), the last run only; empty when the agent has none.
    gates: list[gates_module.GateRun] = field(default_factory=list)
    gate_follow_ups: int = 0
    # Why the recorded gates were NOT run, when they were not.
    gate_note: str = ""
    # Sub-agents still running when a main turn ended: this attempt's, and
    # once `run_turn` returns, every attempt's (`SubAgentAccount.fold`).
    sub_agents: SubAgentAccount = field(default_factory=SubAgentAccount)
    # Edits the wrapper refused to retry outside the sandbox, as logged
    # (`protocol.AppServer.file_decisions`), every attempt's: the agent heard
    # them as "rejected", so the caller is told whose refusal it was.
    declined_edits: list[dict] = field(default_factory=list)
    # File names of the `steer` notes still queued when the turn ended —
    # refused, unanswered or accepted but never seen read: the agent's next
    # turn carries them as input (`steer.carried_input`).
    steer_left: list[str] = field(default_factory=list)


@dataclass
class _PendingUsage:
    """Until turn/start replies, both an early reset without a start
    and the verdict that closes billing are provisional."""

    totals: dict[str, tuple[int, int, int]]
    readings: list[tuple[str, dict, str, bool]] = field(default_factory=list)
    billing_boundaries: dict[str, int] = field(default_factory=dict)
    context_boundary: int = 0


@dataclass(frozen=True)
class _HeldBytes:
    snapshot: Optional[tuple[Path, Optional[bytes]]]
    error: str = ""


@dataclass
class _HeldReport:
    """Attribute changes between consecutive starts and verdicts.

    An unchanged snapshot keeps its original possible writers even as
    siblings come and go. The RPC reply can identify the requested turn
    after any number of these verdicts.
    """

    report: Path
    # No checkpoint differs from confirmed absence (report, None).
    checkpoint: Optional[tuple[Path, Optional[bytes]]]
    known_draft: Optional[tuple[Path, Optional[bytes]]] = None
    first: Optional[str] = None
    boundary: Optional[_HeldBytes] = None
    active: set[str] = field(default_factory=set)
    owners: frozenset[str] = frozenset()
    possible_children: frozenset[ChildWriter] = frozenset()
    child_finished: bool = False
    pending: list[Union[_HeldBytes, tuple[
        Optional[MainTurn], str, _HeldBytes, frozenset[str], bool, bool]]] = field(default_factory=list)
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
    def read(wait: SubAgentWait, report: Path) -> Optional[tuple[Path, Optional[bytes]]]:
        current = _HeldReport.capture(report)
        if current.error:
            _HeldReport.uncertain(wait, current.error)
        return current.snapshot

    @staticmethod
    def uncertain(wait: SubAgentWait, error: str,
                  current: Optional[tuple[Path, Optional[bytes]]] = None) -> None:
        # With known bytes save_report can recognize a later replacement.
        # Without them, wait for a new baseline before trusting any read.
        wait.preserve_file = True
        wait.failed_draft = current
        # A dispute can retire on the next distinct failed draft. It must
        # not downgrade a missed read that still protects the live file.
        if error == "AmbiguousReportWriter" and wait.snapshot_error:
            error = wait.snapshot_error
        wait.snapshot_error = error
        wait.report_error = "" if current else error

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

    def child_completed(self, wait: SubAgentWait, awaiting_reply: bool, success: bool,
                        subs: SubAgentTracker, openings: frozenset[ChildWriter]) -> None:
        if self.selected:
            return
        if self.active:
            self.child_finished = True
            if success:
                return
        if self.boundary is None:
            self.boundary = _HeldBytes(wait.failed_draft or self.checkpoint)
        previous = self.boundary
        current = self.observe(subs)
        # A failed child sharing the path cannot identify the writer.
        # Freeze the disputed bytes until a distinct replacement arrives.
        if (not success and (self.possible_children or self.active)
                and (current is not previous or openings & self.possible_children)
                and not current.error):
            self.boundary = current = _HeldBytes(current.snapshot, "AmbiguousReportWriter")
        self.pending.append((None, "", current, self.owners, False, success))
        if not awaiting_reply:
            self.settled(wait, None)

    def started(self, wait: SubAgentWait, name: str, automatic: bool, subs: SubAgentTracker) -> None:
        if automatic:
            wait.report_restore = self.checkpoint
            self.first = name
            return
        if self.first is None:
            self.first = name
        if self.boundary is None:
            self.boundary = _HeldBytes(wait.failed_draft or self.checkpoint)
        # Even the first start can follow an unreported write, for
        # example from a child cut without a terminal notification.
        if not self.selected:
            observed = self.observe(subs)
            # A pending verdict can establish a draft before this start.
            # Compare its bytes in event order even if the RPC replies late.
            if self.pending:
                self.pending.append(observed)
            else:
                self.matches_draft(wait, observed.snapshot)
        self.active.add(name)

    def missed_read(self, wait: SubAgentWait, error: str) -> None:
        # Keep a known draft across missed reads, never a disputed observation.
        if not wait.snapshot_error:
            self.known_draft = wait.failed_draft
        self.uncertain(wait, error)

    def matches_draft(self, wait: SubAgentWait,
                      current: Optional[tuple[Path, Optional[bytes]]]) -> bool:
        # A missed read leaves the draft possible. A readable change ends
        # its lifetime, even if a later writer reproduces the same bytes.
        if current is None:
            return False
        if self.known_draft is None:
            # A snapshot error protects disputed bytes and drafts without
            # a readable checkpoint, even if a later turn reproduces them.
            if not wait.snapshot_error and current != wait.failed_draft:
                wait.failed_draft = None
            return False
        if current == self.known_draft:
            return True
        if wait.failed_draft == self.known_draft:
            wait.failed_draft = None
        self.known_draft = None
        return False

    def recover_draft(self, wait: SubAgentWait, current: tuple[Path, Optional[bytes]]) -> bool:
        if not self.matches_draft(wait, current):
            return False
        self.clear_uncertainty(wait)
        wait.failed_draft = current
        wait.report_restore = self.checkpoint
        return True

    def paused_failure(self, wait: SubAgentWait, child_finished: bool) -> None:
        observed = self.capture(self.report)
        if observed.snapshot is None:
            self.missed_read(wait, observed.error)
        elif not self.recover_draft(wait, observed.snapshot):
            self.failed(wait, observed.snapshot, child_finished)

    def failed(self, wait: SubAgentWait, current: tuple[Path, Optional[bytes]],
               child_finished: bool) -> None:
        if current == wait.failed_draft:
            return
        if current == self.checkpoint:
            # A failed child alone must not arm rollback during the pause.
            self.clear_uncertainty(wait)
        elif wait.report_error:
            self.uncertain(wait, wait.report_error, current)
        elif child_finished or self.checkpoint is None:
            # Without a readable checkpoint a silent resend would otherwise
            # publish this failed draft directly from the live path.
            self.uncertain(wait, wait.snapshot_error or "AmbiguousReportWriter", current)
        else:
            # A dispute belongs to the previous bytes. A missed read can
            # hide a child's report, so a failed writer cannot resolve it.
            if wait.snapshot_error == "AmbiguousReportWriter":
                self.clear_uncertainty(wait)
            wait.report_restore = self.checkpoint
            wait.failed_draft = current

    def ended(self, wait: SubAgentWait, turn: MainTurn, name: str,
              awaiting_reply: bool, requested: Optional[MainTurn], subs: SubAgentTracker) -> None:
        if name not in self.active or self.selected:
            return
        current = self.observe(subs)
        self.active.remove(name)
        success = turn.status == "completed" and not turn.error
        self.pending.append((turn, name, current, self.owners, self.child_finished, success))
        if not self.active:
            self.child_finished = False
        if not awaiting_reply:
            self.settled(wait, requested)

    def settled(self, wait: SubAgentWait, requested: Optional[MainTurn]) -> None:
        for event in self.pending:
            if self.selected:
                break
            if isinstance(event, _HeldBytes):
                self.matches_draft(wait, event.snapshot)
                continue
            candidate, name, observed, owners, child, success = event
            idle_child = candidate is None
            ours = not idle_child and candidate is requested
            self.selected = ours and success
            current = observed.snapshot
            if current is None:
                self.missed_read(wait, observed.error)
                continue
            if self.recover_draft(wait, current):
                continue
            if current == self.checkpoint:
                self.confirm_bytes(wait, current)
                continue
            if current == wait.failed_draft:
                wait.report_restore = self.checkpoint
                continue
            if observed.error:
                self.uncertain(wait, observed.error, current)
                continue
            if idle_child and owners:
                continue  # No change since the previous main verdict.
            elif len(owners) > 1 or (not owners and not idle_child):
                self.uncertain(wait, "AmbiguousReportWriter", current)
            elif ours and not success and owners == {name}:
                continue  # Only the resend's own partial can survive a drop.
            elif (idle_child or owners == {name}) and success:
                self.confirm_bytes(wait, current)
            elif idle_child or owners == {name} or ours:
                # The requested answer must not inherit a still-running
                # sibling's draft, even when that sibling ends after the RPC.
                self.failed(wait, current, child)
        self.pending.clear()

    def confirm_bytes(self, wait: SubAgentWait, current: tuple[Path, Optional[bytes]]) -> None:
        self.checkpoint = wait.report_restore = current
        self.clear_uncertainty(wait)

    def clear_uncertainty(self, wait: SubAgentWait) -> None:
        self.known_draft = wait.failed_draft = None
        wait.report_error = ""
        wait.snapshot_error = ""
        wait.preserve_file = False

    def confirm(self, wait: SubAgentWait) -> bool:
        # Never turn a previously unreadable draft into a checkpoint
        # just because the path became readable at a later verdict.
        if wait.report_error:
            current = self.read(wait, self.report)
            if current and self.recover_draft(wait, current):
                return True
            self.uncertain(wait, wait.report_error, current)
            return False
        error = wait.save_report(self.report)
        if error:
            error = wait.save_report(self.report)
        if error:
            if not wait.failed_draft or error != wait.snapshot_error:
                self.missed_read(wait, error)
            return False
        self.known_draft = None
        wait.snapshot_error = ""
        wait.preserve_file = False
        return True

    def paused_verdict(self, wait: SubAgentWait, success: bool) -> None:
        if success:
            if self.confirm(wait):
                assert wait.report_restore is not None
                self.checkpoint = wait.report_restore
        else:
            self.paused_failure(wait, self.child_finished)
        self.first = None
        self.child_finished = False

    def unanswered(self, wait: SubAgentWait) -> None:
        # A failed candidate is a draft whichever turn the reply would
        # have named. Preserve any subsequent write, including on Ctrl+C.
        self.settled(wait, None)
        current = self.read(wait, self.report)
        if (current and not self.recover_draft(wait, current)
                and current != self.checkpoint and current != wait.failed_draft):
            self.uncertain(wait, "AmbiguousReportWriter", current)


class TurnRunner(MainAttempt):
    """Collects one turn's events into a TurnOutcome.

    Only the MAIN thread's events decide the outcome: its `turn/completed` ends
    the turn, its `agentMessage` is the answer, its errors are the turn's. A
    sub-agent Codex spawns inside the turn (`wire.codex_app_from_sub_agent`) is
    activity — its commands and edits count, its tokens are billed — but its
    completion, answer and errors are the main thread's to act on, not ours
    (read as ours, a child's `turn/completed` ended the caller's turn with the
    CHILD's answer: `.codex-agents/review-a`, line 255).
    Its lifetime is the exception (`subs`): a child still running when the
    main thread completes keeps the server open
    (`subagent_wait.await_main_and_sub_agents`).
    """

    def __init__(self, earlier: Optional["TurnRunner"] = None, *,
                 resend_subs: Optional[SubAgentTracker] = None,
                 week_used: Optional[Callable[..., None]] = None,
                 servers: Optional["_Servers"] = None) -> None:
        """`earlier`: the attempt this one follows within the same caller
        turn (a service-drop resend or a follow-up), whose token readings
        this one inherits — see `_totals` and `SubAgentTracker.usage`.

        `week_used(percent, why)`: where the account's weekly utilisation
        goes (`agent_counter.Beacon.report_week_used`). Inherited from
        `earlier` too, so a resent attempt keeps feeding the badge.

        `servers`: where the caller turn's app-server is started and stopped,
        inherited likewise."""
        self.outcome = TurnOutcome()
        self._last_success = ""
        self._saved_turn: Optional[MainTurn] = None
        self._saved_answer: Optional[tuple] = None
        self.saved_report: Optional[tuple[Path, Optional[bytes]]] = None
        self.follow_up_kind = ""
        self.uncleared_report: Optional[tuple[Path, Optional[bytes]]] = None
        self.unlink_error = ""
        self.report_error = ""
        self._held_answer = None
        self._held_checkpoint: Optional[_HeldReport] = None
        # An earlier attempt has results the caller is owed, whatever becomes
        # of this one.
        self.follows = earlier is not None
        self._work = earlier._work if earlier else CompletedWork()
        self.servers = servers or (earlier.servers if earlier else None)
        self.network = NetworkWait(earlier.outcome.network_wait_s if earlier else 0.0)
        self.network.child_s = earlier.network.child_s if earlier else 0.0
        self.event_log: Callable[[dict], None] = lambda _message: None
        self.done = False
        # Whose words are whose; the outcome carries one turn's (`_report`).
        self.turns = MainTurns(
            earlier.turns if earlier else None,
            unattributed_error=lambda: self.event_log({"_meta": "unattributed_pre_reply_error"}))
        self._week_used = week_used or (earlier._week_used if earlier else None)
        # Main-thread cumulative `tokenUsage.total` (in, cached, out).
        # SubAgentTracker.usage holds the separate child readings
        # (measured on `.codex-agents/review-a`: the child's first reading
        # was 36k against the main thread's 115k), so the bill is their sum.
        # That holds only while a forked child's total starts at zero, i.e.
        # while threads stay paginated — the condition and its Codex source
        # are at `llm_loop.wire.codex_app_usage_sum`; `sandbox.thread_params`
        # must not add `historyMode` or `ephemeral`.
        #
        # Carry both stores across attempts. A resumed main thread replaces
        # its entry, but a child may never report again (starting empty
        # dropped 433k from the follow-up of review-a).
        self._totals: dict[str, tuple[int, int, int]] = (
            dict(earlier._totals) if earlier is not None else {})
        self._pending_usage: Optional[_PendingUsage] = None
        # Sub-agents of THIS attempt: its server's threads die with it. Only a
        # resend takes them over (`_next_attempt`): what the dropped turn did
        # not account for is still owed.
        self.subs = (resend_subs if resend_subs is not None
                     else SubAgentTracker(earlier.subs if earlier else None))
        self._sum_totals()
        # A held server did not take this resend's `turn/start`: the attempt
        # never began, and the next one follows at once on a fresh server.
        self.unstarted = False

    # --- `subagent_wait.Attempt`

    @property
    def sub_agents(self) -> SubAgentAccount:
        return self.outcome.sub_agents

    def main_verdict(self) -> Optional[TurnFailure]:
        if _completed(self.outcome):
            return None
        return TurnFailure(self.outcome.error or self.outcome.status or "not completed",
                           self.outcome.error_kind)

    def answer(self) -> tuple:
        """What a completed main turn answered, to put back if a later main
        turn of the same attempt (a continuation, the turn about the
        children) fails."""
        return (self.outcome.text, self.outcome.message_text,
                self.outcome.status, self.outcome.error,
                self.outcome.error_kind)

    def restore_answer(self, kept: tuple) -> None:
        (self.outcome.text, self.outcome.message_text, self.outcome.status,
         self.outcome.error, self.outcome.error_kind) = kept

    def message(self) -> str:
        return self.outcome.message_text

    def on_sub_agent_event(self, message: dict) -> None:
        """Handle children and late accounting in the interrupt drain after
        the attempt's verdict is final, where a late main `turn/completed`
        (a failure, even a service drop) must not overwrite a timeout or
        send the attempt to `_retry_service_drops`."""
        if codex_app_from_sub_agent(message, self.outcome.thread_id):
            self.on_event(message)
        elif event_turn_id(message.get("params")) is not None:
            if self.subs.identity_record(message):
                self._sum_totals()
            # The raw log includes the interrupt drain. Count newly delivered
            # work even here, without reopening the verdict or context.
            item = completed_item(message)
            if item is not None and not self._work.replay(
                    message, item, main=self.outcome.thread_id):
                self._count_work(item)
            elif message.get("method") == N_TOKEN_USAGE:
                self._on_usage(message.get("params") or {}, codex_app_event_thread(message),
                               occupancy=False, late=True)

    def on_held_event(self, message: dict) -> None:
        """`on_event` between a drop and its resend. The main thread may start
        a turn by itself then: it is tracked like any (`subs.main_running`),
        its work counts and its answer is kept for a resend that says nothing,
        but the verdict stays the drop, which is what will be resent — with the
        results of the children that ended inside that turn
        (`SubAgentTracker.main_answered`)."""
        outcome = self.outcome
        # Keep the dropped attempt's partial report for a silent resend.
        # Snapshot it once so a superseded held draft cannot replace it.
        if self._held_answer is None:
            self._held_answer = outcome.text, outcome.message_text
        verdict = outcome.status, outcome.error, outcome.error_kind
        outcome.status = outcome.error = outcome.error_kind = ""
        try:
            self.on_event(message)
        finally:
            outcome.status, outcome.error, outcome.error_kind = verdict
            # A resend can start after any event, even without a verdict.
            # Leave drafts on their MainTurn until _report selects a success.
            if self._last_success:
                outcome.text = outcome.message_text = self._last_success
            else:
                outcome.text, outcome.message_text = self._held_answer

    def checkpoint_hold(self, report: Path, *, refresh: bool = False) -> None:
        wait = self.servers.wait
        previous = self._held_checkpoint
        checkpoint = previous.checkpoint if refresh and previous else wait.report_restore
        held = self._held_checkpoint = _HeldReport(
            report, checkpoint, known_draft=previous.known_draft if previous else None)
        if not held.confirm(wait):
            return
        # Keep a known draft quarantined. Otherwise only an automatic start
        # should arm rollback, even on the second hold of the same server.
        assert wait.report_restore is not None
        held.checkpoint = wait.report_restore
        if not wait.failed_draft:
            wait.report_restore = None

    def on_event(self, message: dict) -> None:
        method = message.get("method")
        name = event_turn_id(message.get("params"))
        if name is None:
            return
        params = message.get("params") or {}
        child = codex_app_from_sub_agent(message, self.outcome.thread_id)
        item = completed_item(message)
        if not child:
            self.turns.request_event(name, method, params, item)
            # A new continuation can take over the network account on
            # this very start, before it sends any other progress.
            if method == N_TURN_STARTED:
                if not self.turns.started(name):
                    return
                held = self._held_checkpoint
                if held is not None:
                    held.started(self.servers.wait, name, self._held_answer is not None, self.subs)
                self.main_started()
                self._report()
        owner = self.turns.network_owner
        # A reconnect can carry a transport id never announced as a turn.
        # Exclude only known siblings and replays on the main thread.
        sibling = owner and name != owner and self.turns.announced(name)
        observe_network = child or not name or not (self.turns.ended(name) or sibling)
        if observe_network and self.network.observe(
                message, time.monotonic(), time.strftime("%Y-%m-%d %H:%M:%S"),
                self.outcome.thread_id):
            self.log_network_wait()
        if method == N_RATE_LIMITS:
            # Account-wide, so whichever thread it came from is irrelevant.
            self._on_rate_limits(params)
            return
        if child:
            child_completion = self.subs.last_child_verdict
            self._on_sub_agent(message, item)
            held = self._held_checkpoint
            if held is not None and self.subs.last_child_verdict != child_completion:
                _, success, openings = self.subs.last_child_verdict
                if self._held_answer is None:
                    held.child_completed(self.servers.wait, self._pending_usage is not None,
                                         success, self.subs, openings)
                elif held.first is None:
                    if success:
                        self.checkpoint_hold(held.report, refresh=True)
                    else:
                        held.child_finished = bool(self.subs.open_threads())
                        held.paused_verdict(self.servers.wait, False)
                elif not self.turns.ended(held.first):
                    held.child_finished = True
                    if not success:
                        held.paused_failure(self.servers.wait, True)
            return
        if method == N_THREAD_STARTED:
            # The first one is ours: a sub-agent's thread can only start
            # inside our turn, after `thread/start` has named the main one.
            self.outcome.thread_id = (self.outcome.thread_id
                                      or codex_app_event_thread(message))
        elif item is not None:
            if self._work.replay(message, item, main=self.outcome.thread_id):
                return
            self._on_item(item)
            if item.get("type") == "agentMessage":
                self._on_answer(method, params, name)
        elif method == N_TOKEN_USAGE:
            # A resume can replay totals before the new start, including
            # after a timeout with no verdict. An untagged live update
            # belongs to the active turn.
            late = self.turns.usage_late(name, resuming=self.follows, done=self.done)
            thread = codex_app_event_thread(message)
            if self._pending_usage is not None:
                self._pending_usage.readings.append((name, params, thread, late))
            self._on_usage(params, thread, late=late)
        elif method in (N_ERROR, N_TURN_COMPLETED):
            self._on_answer(method, params, name)

    def _on_answer(self, method: str, params: dict, turn_id: str) -> None:
        # A retryable error is already being handled by the server.
        if method == N_ERROR and params.get("willRetry"):
            return
        turn_id = turn_id or self.turns.active
        turn = self.turns.heard(method, params, turn_id)
        if turn is None:
            return
        reported = self.turns.reported
        if turn.ended:
            pending = self._pending_usage
            held = self._held_checkpoint
            if (held is not None and (turn.status != "completed" or turn.error)
                    and self.subs.open_threads()):
                # An open child may already have written its report before
                # the automatic turn fails. Its verdict can arrive later.
                held.child_finished = True
            if held is not None and self._held_answer is None:
                held.ended(self.servers.wait, turn, turn_id, pending is not None, reported, self.subs)
            if pending is not None and turn_id:
                pending.billing_boundaries[turn_id] = len(pending.readings)
            # While turn/start is pending even an announced completion may
            # be automatic. Keep the request open until the reply selects
            # its verdict, preserving the boundary for each candidate.
            if turn is reported or (
                    reported is not None and self.turns.announced(turn_id) and not self.turns.active):
                self._complete_turn(turn)
            else:
                turn.generation = self.subs.verdict_boundary()
        # During a sibling drain the selected verdict is already saved.
        # Reporting it again would stop the pump on a draft or loose error.
        if reported and reported.ended and turn is not reported and self.turns.active:
            return
        self._report()
        if turn.ended and turn is reported and self._held_answer is not None and held:
            held.paused_verdict(self.servers.wait, _completed(self.outcome))
        if (turn is reported and turn.ended and not turn.named and self.turns.active
                and self._saved_answer is not None and not _completed(self.outcome)):
            # A later automatic turn can still answer while the older one
            # works. Keep this failure until then, without adopting its draft.
            if self.servers is not None:
                self.servers.wait.discard_draft()
            self.done = False

    def resume_main(self, wait: SubAgentWait, report: Optional[Path]) -> bool:
        # Only a new selected success can replace the checkpoint. The
        # completion of an older sibling reports the same verdict again.
        if self.turns.reported is not self._saved_turn:
            self._saved_turn = self.turns.reported
            self._saved_answer = self.answer()
            # A new success supersedes the previous answer. If the failed
            # draft was unreadable, its bytes cannot identify a replacement.
            wait.child_only = not self.turns.active
            wait.overlap_checkpoint = (
                self.subs.last_child_completion if report is not None and self.turns.active else None)
            if wait.draft_error or wait.report_error:
                wait.snapshot_error = wait.draft_error or wait.report_error
            elif wait.silent_wrapper or (self._held_checkpoint and self._held_checkpoint.selected):
                # Already frozen at the first verdict or by the wrapper.
                wait.silent_wrapper = False
            elif report is not None and (
                    wait.failed_draft or wait.snapshot_error
                    or self.turns.active or self.subs.open_threads()):
                try:
                    wait.snapshot_error = wait.save_report(report)
                except KeyboardInterrupt:
                    wait.snapshot_error = "KeyboardInterrupt"
                    raise
            else:
                wait.report_restore = None
        self._held_checkpoint = None
        if not self.turns.active:
            return False
        wait.begin_child_wait(self.subs)
        self.done = False
        return True

    def _complete_turn(self, turn: MainTurn) -> None:
        self.main_completed()
        turn.closed = True
        if turn.generation is None:
            turn.generation = self.subs.answer_generation
        # A sibling that predates the answer is not a new generation
        # capable of reading late child results. A held service drop still
        # needs the busy marker to prevent a resend into a running turn.
        if self.turns.active and (self._held_answer is not None or (
                self._saved_answer is None and (turn.status != "completed" or turn.error))):
            self.main_started()

    def _report(self) -> None:
        """Make the outcome that of the turn the attempt reports, and of no
        other. One that says nothing keeps the answer before it (a silent
        continuation, a silent turn about the children)."""
        turn = self.turns.reported
        if turn is None:
            # A completion while awaiting the start reply need not be ours.
            self.done = False
            return
        if turn.generation is not None:
            self.subs.answer_generation = turn.generation
        self.outcome.status = turn.status
        self.outcome.error = turn.error
        self.outcome.error_kind = turn.error_kind
        # A live draft belongs only to its author. A silent successor
        # inherits the last successful answer, even across several starts.
        self.outcome.text = self.outcome.message_text = turn.text or self._last_success
        if turn.ended and _completed(self.outcome):
            self._last_success = self.outcome.message_text
        self.done = turn.ended

    # --- `steer.MainThread`

    @property
    def active_turn(self) -> str:
        """The main thread's turn in progress, "" between turns."""
        return self.turns.active

    def steer_target(self) -> tuple[str, str]:
        return self.outcome.thread_id, self.active_turn

    def turn_start_sent(self) -> None:
        self._pending_usage = _PendingUsage(self._totals.copy())
        self.turns.asked(self.subs)
        self.main_started()

    def turn_start_answered(self, turn_id: str) -> str:
        # A worker reply can reuse a retired ID only from this point on.
        # A pre-reply verdict is indistinguishable from the old turn's
        # completion, so we ignore it and never replay that ID's readings.
        reused = self.turns.retired(turn_id)
        turn = self.turns.answered(turn_id)
        held = self._held_checkpoint
        if held is not None:
            held.settled(self.servers.wait, turn)
        selected = self.turns.reported_id
        pending = self._pending_usage
        self._pending_usage = None
        if selected and pending is not None and pending.readings and not reused:
            # Match LoopWait's buffered replay. The named turn can reset
            # even before its announcement. After its verdict all readings
            # inherit counters from the last accepted snapshot.
            end = pending.billing_boundaries.get(selected, len(pending.readings))
            self._totals = pending.totals
            self._sum_totals()
            for index, (name, params, thread, late) in enumerate(pending.readings):
                guarded = index >= end or (late and name != selected)
                self._on_usage(params, thread, occupancy=False, late=guarded)
            # A named reply also admits a pre-announcement context. Keep
            # the last such reading only if no newer live context won.
            for name, params, _, late in reversed(pending.readings[pending.context_boundary:end]):
                if late and name == selected and self._record_context(params, selected):
                    break
        if not turn.ended:
            self.main_started()
        elif not turn.closed and self.subs.main_running:
            # Only the reply identified its verdict as ours.
            self._complete_turn(turn)
        self._report()
        return self.turns.reported_id or ""

    def turn_start_unanswered(self) -> Optional[str]:
        turn_id = self.turn_start_answered("")
        return turn_id if self.done else None

    def stop_network_wait(self) -> None:
        """Close the wait account: nothing reads this attempt's events now."""
        self.network.stop(time.monotonic())
        if self.network.total_s:
            self.log_network_wait()

    def log_network_wait(self) -> None:
        self.outcome.network_wait_s = self.network.seconds(time.monotonic())
        self.event_log({"_meta": NETWORK_WAIT_META,
                        "active": self.network.started is not None,
                        "since": self.network.since, "tries": self.network.tries,
                        "waited_s": self.outcome.network_wait_s})

    def _on_rate_limits(self, params: dict) -> None:
        """The weekly figure for the on-screen counter, from the turn's OWN
        stream: no second `codex app-server` per agent (what
        `CodexUsageSource` would start) and nothing on the start path.

        `parse_rate_limits` decides which window is the week — by duration,
        not by the name `primary`/`secondary` — and is imported here, on the
        first report, because importing it with this module cost every Codex
        start 129 ms (median 309 vs 180 ms over 7 runs, 2026-11-06: it pulls
        `llm_loop.usage` and `urllib.request` with it).

        The figure is optional telemetry (`agent_counter`: nothing there may
        break a turn), so a failed import or a report the parser cannot read
        (`resetsAt: 1e20` throws in `datetime.fromtimestamp`) becomes "no
        figure" with the reason, and the turn goes on."""
        if self._week_used is None:
            return
        try:
            from llm_loop.codex_usage import parse_rate_limits
            week = parse_rate_limits(params).week_all.percent
        except Exception as error:  # noqa: BLE001 — see the docstring
            self._week_used(None, f"{N_RATE_LIMITS} could not be read: "
                                  f"{type(error).__name__}: {error}")
            return
        self._week_used(week, "" if week is not None else
                        f"{N_RATE_LIMITS} carried no window of a day or longer")

    def _on_item(self, item: dict) -> None:
        kind = str(item.get("type") or "")
        self.outcome.items.append(kind)
        self.subs.on_record(item)
        if item.get("type") == "subAgentActivity":
            self._sum_totals()
        self._count_work(item)

    def _count_work(self, item: dict) -> None:
        # What counts as a command or an edit is `events.item_work`'s to say,
        # not this loop's: `status` re-derives the same numbers from the log
        # and the two are printed to the same caller about the same turn.
        commands, file_changes = item_work(item)
        self.outcome.commands += commands
        self.outcome.file_changes += file_changes

    def _on_sub_agent(self, message: dict, item: Optional[dict]) -> None:
        """A sub-agent's event: its work and its tokens count, nothing else.

        Only the child tracker keeps its errors. The main thread decides
        whether a child's failure should fail the parent turn.

        What it says about its own lifetime is kept, though — see `subs`: the
        main thread may answer before it is done. A grandchild's spawn is
        recorded on its parent's thread, so records count from any thread."""
        replay = self.subs.on_child_message(message)
        if item is not None and not replay:
            self._count_work(item)
        # Any addressed event can resolve a pending anonymous reading.
        self._sum_totals()

    def _on_usage(self, params: dict, thread: str = "", *,
                  occupancy: bool = True, late: bool = False) -> None:
        """Two different numbers arrive here, and confusing them misleads badly.

        `total` accumulates across every request the turn made, so it counts the
        same thread text once per request — it answers "what did this cost".
        `last` is the most recent request alone, which is what the thread
        OCCUPIES in the model's window right now. Measured on one review turn:
        total 1.10M against last 88.8k, in a 258.4k window. Reporting the
        million as if it were occupancy would suggest the agent had long overrun
        a window it was in fact a third into.

        During the interrupt drain, main usage updates only the bill (`occupancy=False`).
        Child readings go through SubAgentTracker and never set this window.
        """
        usage = params.get("tokenUsage") or {}
        total = usage.get("total") or {}
        prior = self._totals.get(thread)
        counts = codex_app_total_counts(total, prior)
        # Match the provider drain: reject a stale snapshot as a whole.
        # Live readings may explicitly reset individual counters to zero.
        if late and prior and counts and any(new < old for new, old in zip(counts, prior)):
            # A running sibling still owns context after the selected
            # verdict closes billing to resets. An ended turn owns neither.
            counts = None
        if counts is not None:
            self._totals[thread] = counts
            self._sum_totals()
        if occupancy and self._record_context(params, self.turns.context_turn):
            if self._pending_usage is not None:
                self._pending_usage.context_boundary = len(self._pending_usage.readings)

    def _record_context(self, params: dict, owner: Optional[str]) -> bool:
        if not update_context(self.outcome, params, owner):
            return False
        self.outcome.context_invalidated = not self.outcome.context_tokens
        self.event_log({"_meta": CONTEXT_META, "tokens": self.outcome.context_tokens,
                        "window": self.outcome.context_window})
        return True

    def _sum_totals(self) -> None:
        readings = list(self._totals.values())
        readings.extend((r.get(INPUT_TOKENS, 0), r.get(CACHED_INPUT_TOKENS, 0),
                         r.get(OUTPUT_TOKENS, 0)) for r in self.subs.usage.values())
        self.outcome.input_tokens = sum(r[0] for r in readings)
        self.outcome.cached_input_tokens = sum(r[1] for r in readings)
        self.outcome.output_tokens = sum(r[2] for r in readings)


# How long the end of a turn waits for the job's processes to be gone after
# terminating them (`WorkerJob.end`). Termination takes milliseconds; a
# process still there past this keeps its record, which keeps refusing the
# slot until the job is empty -- the safe side of a wrong guess.
JOB_END_WAIT_S = 10.0


def worker_roots(record: AgentRecord) -> list[Path]:
    """Every directory the worker starts in or may write, once: its cwd, the
    sandbox's writable roots (workspace, scratch, `--writable`) and its temp
    folder (`sandbox.sandbox_temp_dirs`, the one the policy grants and the
    app-server's TEMP names). The guard, the record
    and the overlap check all take this set, so none can miss a root another
    one counts."""
    roots = [Path(record.cwd or host_root()), *map(Path, record.writable),
             *sandbox.writable_roots(record), *sandbox.sandbox_temp_dirs(record)]
    return list(dict.fromkeys(roots))


@contextmanager
def _contained(record: AgentRecord):
    """The turn's worker job and live record (`live_workers`), which keep the
    worktree pool off the worker's tree while anything of it runs: (record,
    job). Refused before anything starts when the worker could write the
    live-worker folder, when no job can be made, or when a pool command holds
    the tree. One root set serves all three: `worker_roots`."""
    roots = worker_roots(record)
    live_workers.refuse_overlap(roots)
    try:
        job = live_workers.WorkerJob.create()
    except OSError as error:
        raise SystemExit(f"cannot create the job object the worker would run in ({error}); "
                         f"a worker that cannot be contained is not started") from error
    try:
        with live_workers.recorded(record.name, roots, job=job,
                                   ended=lambda: job.end(JOB_END_WAIT_S)) as live:
            yield live, job
    finally:
        job.close()


def run_turn(*, record: AgentRecord, prompt: str, resume: bool,
             timeout: float = DEFAULT_TURN_TIMEOUT_S, effort: str = "",
             expect: str = "",
             on_thread: Optional[Callable[[str], None]] = None,
             sleep: Callable[[float], None] = time.sleep,
             reachable: Callable[[], bool] = api_reachable,
             run_gate: Optional[gates_module.GateRunner] = None
             ) -> TurnOutcome:
    """Start (or resume) a thread, run one turn, return what it produced.

    `on_thread` fires the moment the thread id is known, minutes before the turn
    ends, so the caller can persist it. Waiting for the return value meant a
    Ctrl+C or a reboot mid-turn left a live Codex thread that no name pointed
    at — recoverable only through Codex's own history.

    A turn the SERVICE drops is resent here rather than reported — see
    `_retry_service_drops`. `sleep` and `reachable` are parameters so the gate
    can exercise that without waiting minutes or touching the network; nothing
    in production passes them. A pause with a held server is not slept but
    pumped by the clock (`subagent_wait.pump_pause`).

    `expect` is a regex the ANSWER must match (multiline); an answer that does
    not is followed up once on the same thread — `_follow_up_on_missing`.

    `record.gates` are then run by the wrapper itself — `_check_gates`;
    `run_gate` is a parameter for the same reason as `sleep`.

    The whole call, retries and follow-ups included, holds the agent's turn
    lock (`AgentStore.turn_lock`); SystemExit when another holder has it.
    """
    store = AgentStore(record.name)
    with store.turn_lock() as owned:
        if not owned:
            raise SystemExit(f"agent {record.name!r}: another process is "
                             f"running its turn (it holds {store.lock_path})")
        return _run_owned_turn(
            record=record, prompt=prompt, resume=resume, timeout=timeout,
            effort=effort, expect=expect, on_thread=on_thread, sleep=sleep,
            reachable=reachable, run_gate=run_gate, store=store)


def _run_owned_turn(*, record: AgentRecord, prompt: str, resume: bool,
                    timeout: float, effort: str, expect: str,
                    on_thread: Optional[Callable[[str], None]],
                    sleep: Callable[[float], None],
                    reachable: Callable[[], bool],
                    run_gate: Optional[gates_module.GateRunner],
                    store: AgentStore) -> TurnOutcome:
    """`run_turn` under the agent's turn lock (`AgentStore.turn_lock`)."""
    started = time.monotonic()

    # The on-screen counter is told here rather than in `cli`, so a turn started
    # programmatically is as visible as one started from the command line — the
    # invisibility this fixes belongs to the TURN, not to the way it was asked
    # for. The label names the checkout too: one badge serves every clone.
    with _contained(record) as (live, job), \
            announce(f"{record.name}@{host_root().name}") as counter, \
            store.event_log() as log:
        # `owned`: this turn ran under the lock, so once the lock is free an
        # unended trace is a killed process (`cli._turn_liveness`).
        log({"_meta": TURN_META, "name": record.name, "resume": resume,
             "prompt": prompt, "at": time.strftime("%Y-%m-%d %H:%M:%S"),
             "timeout": timeout, "owned": True})
        # The attempts of THIS turn, oldest first: a service drop is resent
        # (`_retry_service_drops` appends), and the last entry is always the
        # one that was running — including when an exception escapes.
        attempts = [TurnRunner(week_used=counter.report_week_used,
                               servers=_Servers(record, log, job, live.add_process))]
        report = sandbox.report_path(record)
        try:
            # Clear only at the caller-turn boundary, before any attempt: a
            # send must not inherit yesterday's report, but a service retry
            # must retain the file its interrupted attempt already wrote.
            if report is not None:
                _clear_report(attempts[0], report, log)
            try:
                _run_turn_logged(record, prompt,
                                 record.thread_id if resume else "",
                                 timeout, effort, on_thread, log, attempts[0],
                                 hold=MAX_SERVICE_RETRIES > 0)
                _retry_service_drops(
                    record=record, attempts=attempts, timeout=timeout,
                    effort=effort, on_thread=on_thread, log=log, sleep=sleep,
                    reachable=reachable)
            finally:
                # The one guard over a server held between two attempts: no
                # resend came (the API stayed unreachable), or an exception (a
                # Ctrl+C anywhere from the drop to the resend) came first.
                attempts[-1].servers.end(attempts[-1])
            if report is not None:
                _read_report(attempts[-1], report)
            _follow_up_on_missing(
                record=record, attempts=attempts, expect=expect,
                timeout=timeout, effort=effort, on_thread=on_thread, log=log,
                report=report)
            _check_gates(
                record=record, attempts=attempts, timeout=timeout,
                effort=effort, on_thread=on_thread, log=log, report=report,
                # Looked up per call, not bound as the default: a default is
                # evaluated once at import, and `cli` passes none.
                run_gate=run_gate or gates_module.run_gate)
        except KeyboardInterrupt as interrupt:
            runner = attempts[-1]
            outcome = runner.outcome
            if runner._saved_answer is not None and not _completed(outcome):
                runner.restore_answer(runner._saved_answer)
            if _completed(outcome) and not outcome.report_source and report is not None:
                _read_report(runner, report)
            if runner.follow_up_kind:
                base = attempts[-2]
                if not _completed(outcome) or not outcome.text:
                    # Keep the actual status of an unfinished follow-up.
                    # Only its answer and provenance come from the base.
                    _keep_answer(base.outcome, outcome)
                    if runner.follow_up_kind == FOLLOWUP_GATES:
                        _attach_gates(outcome, base.outcome.gates, 0)
                        outcome.gate_note = "gate follow-up interrupted"
                        outcome.text += "\n" + outcome.gate_note + "\n"
                    if base.saved_report is not None:
                        _restore_report(*base.saved_report)
                elif runner.follow_up_kind == FOLLOWUP_EXPECT:
                    _join_expect(base.outcome, outcome)
            if _completed(outcome) or runner.follow_up_kind:
                try:
                    _publish(attempts, record.name, store)
                except OSError as exc:
                    raise interrupt from exc
            raise
        finally:
            if attempts[-1].outcome.report_source:
                log({"_meta": REPORT_META, "name": record.name,
                     "path": str(report) if report is not None else None,
                     "source": attempts[-1].outcome.report_source,
                     "status": attempts[-1].outcome.status,
                     "differs": attempts[-1].outcome.report_differs,
                     **({"read_error": attempts[-1].outcome.report_read_error}
                        if attempts[-1].outcome.report_read_error else {})})
            # The closing line is what tells a turn in progress from one that
            # is over (`events.last_turn_trace`): without it `status` showed a
            # running worker as "0 turns · last -" for its whole first turn,
            # and a killed one as nothing at all (measured 2026-09-13). Written
            # on EVERY exit, including the operator-typo SystemExit that
            # `sandbox.prepare_workspace` raises for a missing workspace, so
            # an aborted turn does not read as one still running.
            log({"_meta": END_META, "name": record.name,
                 "status": attempts[-1].outcome.status or "aborted",
                 "at": time.strftime("%Y-%m-%d %H:%M:%S")})

    outcome = attempts[-1].outcome
    outcome.duration_s = time.monotonic() - started
    outcome.log_path = str(store.events_path)
    outcome.steer_left = [note.path.name for note in
                          SteerInbox(record.name).pending()]
    _publish(attempts, record.name, store)
    return outcome


def _publish(attempts: list[TurnRunner], name: str, store: AgentStore) -> None:
    outcome = attempts[-1].outcome
    outcome.sub_agents = SubAgentAccount.fold(
        [runner.outcome.sub_agents for runner in attempts])
    outcome.text = outcome.sub_agents.under_answer(outcome.text, name)
    if outcome.text:
        # Only a turn that SAID something replaces the stored answer. Writing
        # `text or ""` erased a good report whenever the next message hit a
        # usage limit or a timeout, and `result` then printed nothing at all —
        # indistinguishable from an agent that never answered.
        store.write_answer(outcome.text)


def _service_drop(outcome: TurnOutcome) -> str:
    """The service's own name for why it dropped this turn, or "" when the turn
    was not the service's to lose.

    Two things must hold, and the second is what carries the weight. The status
    must be `failed`: an ordinary `timeout` is our own bound expiring
    (`DEFAULT_TURN_TIMEOUT_S`), and resending a turn we cut off ourselves would
    buy a second full-length one. And the SERVER must have named the reason —
    which a purely local failure (the app-server process dying, an OSError)
    never does, so it is refused for want of a kind rather than by a rule of its
    own. A local death that FOLLOWS a service error keeps that error's kind and
    is retried, deliberately: the stream had already broken for the reason this
    exists for. The exception is a timeout while the CLI explicitly waits for
    network: `network_wait_timeout` permits the same reachability check and
    resend. Exhausting the caller-wide network allowance is terminal.
    """
    if outcome.status == "timeout" and outcome.network_wait_timeout:
        return "responseStreamDisconnected"
    if outcome.status != "failed":
        return ""
    if not is_service_failure(outcome.error_kind, outcome.error):
        return ""
    return outcome.error_kind


def _carry_over(dropped: TurnOutcome, resent: TurnOutcome) -> None:
    """Fold a dropped attempt into the attempt that replaced it.

    The caller asked for ONE turn and is owed one turn's numbers. The commands
    and the edits are OURS to count — one per item seen — so they are summed:
    the agent really ran them before the stream died.

    The token totals are not ours and are NOT summed here. `tokenUsage.total`
    accumulates over the THREAD, not over the turn, and a resumed thread
    carries on from where the dropped attempt left off: measured on
    worker-e's `events.jsonl`, the last usage line before the
    drop and the first after the resume both read 400 578 input, and the turn
    that followed grew from there. Adding them would have reported nearly twice
    the bill the account was charged. The resend's `TurnRunner` was handed the
    earlier readings in `TurnRunner._totals` and `SubAgentTracker.usage`, so each
    thread's newest reading counts once. The context numbers are a level
    rather than a total: the newest wins, the dropped attempt's kept only when
    the resend reported none at all.

    Text carries over only if the resend produced none, for the reason
    `run_turn` guards `last.md`: an empty answer must never erase a real one.
    """
    resent.commands += dropped.commands
    resent.file_changes += dropped.file_changes
    resent.declined_edits[:0] = dropped.declined_edits
    if not resent.text:
        _keep_answer(dropped, resent)
    resent.thread_id = resent.thread_id or dropped.thread_id
    if not resent.context_tokens and not resent.context_invalidated:
        resent.context_tokens = dropped.context_tokens
        resent.context_window = dropped.context_window
        resent.context_invalidated = dropped.context_invalidated


def _keep_answer(kept: TurnOutcome, into: TurnOutcome) -> None:
    """Make `into` carry `kept`'s answer and everything that says where that
    answer came from. One list for both callers: a provenance field copied by
    one and forgotten by the other dropped the `--expect` note ("follow-up
    answered in the message") from the summary of a failed gate follow-up."""
    into.text = kept.text
    into.report_source = kept.report_source
    into.report_differs = kept.report_differs
    into.report_note = kept.report_note
    into.report_read_error = kept.report_read_error


def _retry_service_drops(*, record: AgentRecord, attempts: list[TurnRunner],
                         timeout: float, effort: str,
                         on_thread: Optional[Callable[[str], None]],
                         log: Callable[[dict], None],
                         sleep: Callable[[float], None],
                         reachable: Callable[[], bool]) -> None:
    """Resend a turn the service dropped, up to `MAX_SERVICE_RETRIES` times.

    The failure this exists for: on 2026-09-13 OpenAI dropped three workers'
    turns inside a minute ("stream disconnected before completion: Unable to
    verify model access", after the server's own five reconnects), and the
    thread and the edits in the tree were all intact — an operator typed one
    `send` per worker and all three finished. This is that `send`, automatic.

    Each slot is a pause and then a reachability check, and the CHECK decides
    whether the slot is spent or used: with no route to OpenAI the resend is
    not made at all (user decision 2026-09-13), which costs nothing and leaves
    the same refusal the operator sees today, with the reason in its text.

    A dropped turn whose sub-agents still ran kept its server open
    (`_Servers.session`): the pause reads their events, and the resend is a
    `turn/start` on that server. If the server died meanwhile, or is not fit
    for the resend (`subagent_wait.ready_for_resend`), or does not take it
    (`TurnRunner.unstarted`: dead, refused, unanswered), it is stopped FIRST
    and the thread is resumed on a fresh one, as for any other drop, in the
    same slot: two servers must never work on one thread. Wherever it goes,
    the resend's text carries what became of the children
    (`subagent_wait.resend_text`). Whatever is still held when this ends is
    the caller's to stop.

    The attempt in progress is APPENDED to `attempts` rather than returned, so
    that `run_turn`'s closing line names the attempt that was really running
    even when an exception (a Ctrl+C during the pause, a server that will not
    start) escapes from the middle of this.
    """
    retries = 0
    unreachable = 0
    for slot, pause in enumerate(SERVICE_RETRY_PAUSES_S, start=1):
        ended = attempts[-1]
        servers, dropped = ended.servers, ended.outcome
        reason = _service_drop(dropped)
        if not reason:
            break
        thread_id = dropped.thread_id
        if not thread_id:
            # The drop landed before the thread existed, so there is nothing to
            # resume — and a fresh `thread/start` would be a different agent
            # answering the same prompt with none of its history.
            break
        slot_note = {"_meta": RETRY_META, "name": record.name, "attempt": slot,
                     "of": MAX_SERVICE_RETRIES, "reason": reason,
                     "paused_s": pause}
        # Written BEFORE the wait, and that is the point of there being two
        # lines: the dropped attempt has already logged its own failed
        # `turn/completed`, so for the whole of the pause `status` would
        # otherwise call this agent finished — and an operator who believes it
        # sends the next task into a thread that is about to wake up
        # (`events.last_turn_trace` reopens the turn on this line).
        log({**slot_note, "waiting": True,
             "at": time.strftime("%Y-%m-%d %H:%M:%S")})
        held = servers.session
        if held is None:
            sleep(pause)
        else:
            pump_pause(held.steering, ended, servers.wait, pause, sleep)
        alive = bool(reachable())
        retries += alive
        unreachable += not alive
        log({**slot_note, "reachable": alive,
             "at": time.strftime("%Y-%m-%d %H:%M:%S")})
        if not alive:
            continue
        prompt = (NETWORK_RETRY_PROMPT if dropped.network_wait_timeout
                  else SERVICE_RETRY_PROMPT)
        if held is not None:
            if not ready_for_resend(held.steering, ended, servers.wait, timeout):
                servers.end(ended)
            ended.stop_network_wait()
        while True:
            earlier = attempts[-1]
            text = _next_attempt(attempts, prompt)
            _run_turn_logged(record, text, thread_id, timeout,
                             effort, on_thread, log, attempts[-1],
                             hold=slot < len(SERVICE_RETRY_PAUSES_S))
            _carry_over(earlier.outcome, attempts[-1].outcome)
            if not attempts[-1].unstarted:
                break
    attempts[-1].outcome.service_retries = retries
    _note_retries_in_error(attempts[-1].outcome, retries, unreachable)


def _next_attempt(attempts: list[TurnRunner], prompt: str) -> str:
    """Append the attempt that resends the last one's turn and return its
    text: `prompt` with what became of the sub-agents. It takes their tracker
    over, so what one dropped turn after another did not account for reaches
    the first that completes, and their account is the last attempt's."""
    ended = attempts[-1]
    # A turn that timed out never said that it ended.
    ended.main_completed()
    text = resend_text(ended, ended.servers.wait, prompt)
    runner = TurnRunner(ended, resend_subs=ended.subs)
    wait = ended.servers.wait
    if ended.servers.session is not None:
        if wait.report_restore is not None:
            held = ended._held_checkpoint
            runner._held_checkpoint = _HeldReport(wait.report_restore[0], wait.report_restore,
                                                  known_draft=held.known_draft if held else None)
        else:
            runner._held_checkpoint = ended._held_checkpoint
    # The old server is closed or the held main thread is idle. Only
    # bytes written after this point can resolve an earlier uncertainty.
    error = wait.report_error if ended.servers.session else ended.report_error
    if error:
        report = sandbox.report_path(ended.servers.record)
        if report is not None:
            _HeldReport.uncertain(wait, error, _HeldReport.read(wait, report))
            if runner._held_checkpoint is not None:
                # If the pause ended under a lock, the first start may
                # provide the first readable baseline for the resend.
                runner._held_checkpoint.boundary = _HeldBytes(wait.failed_draft, error)
                runner._held_checkpoint.matches_draft(wait, wait.failed_draft)
    # Replays can cross the resend boundary with the children. Keep their
    # turn bindings (including conflicts), but start with no pending waits.
    runner.network.child_threads = dict(ended.network.child_threads)
    runner.unlink_error = ended.unlink_error
    runner.uncleared_report = ended.uncleared_report
    runner.subs.begin_resend(held=ended.servers.session is not None)
    attempts.append(runner)
    ended.sub_agents.late = []
    return text


def _clear_report(runner: TurnRunner, report: Path, log: Callable[[dict], None]) -> None:
    try:
        report.unlink(missing_ok=True)
    except OSError as exc:
        log({"_meta": "report_unlink_error", "path": str(report),
             "error": type(exc).__name__})
        runner.unlink_error = type(exc).__name__
        # A previous restore may have failed. Compare with the actual
        # entry left in place, even when we published a saved checkpoint.
        try:
            runner.uncleared_report = report, report.read_bytes()
        except FileNotFoundError:
            runner.uncleared_report = report, None
        except OSError:
            pass  # No trustworthy baseline for a replacement.


def _read_report(runner: TurnRunner, report: Optional[Path]) -> None:
    """Select the answer once after the service-attempt chain, before expect.

    A follow-up is another completed wire turn and gets its own read; neither
    persistence nor logging reopens the file. Failed attempts keep their
    message, because a partial write is not a completed report.
    """
    outcome = runner.outcome
    if outcome.message_text or not outcome.report_source:
        outcome.report_source = "message"
    if report is None or outcome.status != "completed" or outcome.error:
        return
    try:
        # Publication must survive a failed restore (e.g. a locked file).
        if runner.saved_report and runner.saved_report[0] == report:
            outcome.report_read_error = runner.report_error
            data = runner.saved_report[1]
            if data is None:
                outcome.report_read_error = runner.report_error or "FileNotFoundError"
                return
        else:
            if runner.report_error:
                # Could not set the old file aside. A subsequent successful
                # read cannot establish that the follow-up replaced it.
                outcome.report_read_error = runner.report_error
                return
            data = report.read_bytes()
            runner.saved_report = report, data
    except FileNotFoundError as exc:
        runner.saved_report = report, None
        outcome.report_read_error = type(exc).__name__
        return
    except OSError as exc:
        outcome.report_read_error = type(exc).__name__
        return
    if runner.unlink_error and (runner.uncleared_report is None or
                                runner.uncleared_report == runner.saved_report):
        outcome.report_read_error = runner.unlink_error
        return
    # PowerShell 5.1 redirection writes UTF-16; its UTF-8 encoding adds a BOM.
    encoding = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    text = data.decode(encoding, errors="replace")
    if text.strip():
        outcome.report_differs = text.strip() != outcome.message_text.strip()
        outcome.text = text
        outcome.report_source = "file"
        if outcome.sub_agents.reply:
            # The turn about the children wrote no report and the first one
            # was put back (`subagent_wait._sub_agent_turn`): its message —
            # the children's results, as the main thread used them — goes
            # under it HERE, where the answer is selected, so a later
            # follow-up that fails and keeps this answer (`_keep_answer`)
            # keeps the message too.
            outcome.text = (text.rstrip() + "\n\n"
                            + outcome.sub_agents.reply.strip() + "\n")


def _send_follow_up(*, record: AgentRecord, attempts: list[TurnRunner],
                    done: TurnOutcome, kind: str, meta: dict, prompt: str,
                    what: str, timeout: float, effort: str,
                    on_thread: Optional[Callable[[str], None]],
                    log: Callable[[dict], None],
                    report: Optional[Path]) -> bool:
    """One follow-up turn on `done`'s thread, appended to `attempts`.

    Writes the `FOLLOWUP_META` line of `kind` first (`meta` is what that kind
    carries), so both writers stamp the same envelope. With a report path the
    follow-up is asked for a replacement file, so the old one is cleared
    first and an unchanged report cannot pass as the new answer. The new
    outcome inherits `done`'s `--expect` count and pattern; the caller counts
    its own kind. False when the follow-up did not complete: the first answer
    is kept and the error names `what` was lost."""
    log({"_meta": FOLLOWUP_META, "kind": kind, "name": record.name, **meta,
         "at": time.strftime("%Y-%m-%d %H:%M:%S")})
    attempts.append(TurnRunner(attempts[-1]))
    attempts[-1].follow_up_kind = kind
    if report is not None:
        _clear_report(attempts[-1], report, log)
    try:
        _run_turn_logged(record, prompt, done.thread_id, timeout, effort,
                         on_thread, log, attempts[-1])
    finally:
        # A close that failed is tried again, as for the first turn's server
        # (`_run_owned_turn`); after one that did not, this does nothing.
        attempts[-1].servers.end(attempts[-1])
    followed = attempts[-1].outcome
    followed.follow_ups = done.follow_ups
    followed.expect = done.expect
    _carry_over(done, followed)
    if followed.status != "completed" or followed.error:
        _keep_answer(done, followed)
        followed.expect_met = done.expect_met
        followed.error = follow_up_failed(what, followed.error or followed.status)
        return False
    if report is not None:
        _read_report(attempts[-1], report)
    if kind != FOLLOWUP_EXPECT:
        attempts[-1].follow_up_kind = ""
    return True


def _follow_up_on_missing(*, record: AgentRecord, attempts: list[TurnRunner],
                          expect: str, timeout: float, effort: str,
                          on_thread: Optional[Callable[[str], None]],
                          log: Callable[[dict], None],
                          report: Optional[Path] = None) -> None:
    """Ask once more, on the same thread, when the answer lacks what the
    caller's `expect` regex names — the automatic form of the `send` "cover
    the remaining N" that a Codex reviewer given five questions or fifteen
    commits needed every time (three resends in the wave of 2026-09-13, and
    the day after a 15-commit breakdown answered one question of five).

    Only a COMPLETED answer is judged: a failed or timed-out turn has its own
    report, and prodding it would spend a thread resend on a turn that was
    not short of a section but of a result. The two answers are joined
    (`join_answers`); the follow-up's own failure keeps the first answer and
    says in the error what was lost.
    A worker with a report path instead writes a complete replacement file;
    its contents have already replaced the message before the regex is tested.
    A message-only follow-up extends the saved first report, with a note
    explaining that the joined answer includes a message.

    The last completed answer records `expect_met`, re-judged after the
    follow-up: two answers both lacking the section once read as completed
    with "the first answer lacked", i.e. as a gap closed.
    """
    done = attempts[-1].outcome
    done.expect = expect
    # This call's own count, not `follow_ups`: `_check_gates` runs this again
    # over the gate follow-up's replacement answer.
    sent = 0
    while needs_expect_follow_up(expect, done.text, sent,
                                 completed=_completed(done)):
        if not done.thread_id:
            break
        sent += 1
        prompt = (EXPECT_FOLLOWUP_PROMPT.format(pattern=expect) if report is None
                  else REPORT_FOLLOWUP_PROMPT.format(pattern=expect, report=report))
        ok = _send_follow_up(
            record=record, attempts=attempts, done=done, kind=FOLLOWUP_EXPECT,
            meta={"expect": expect, "report_source": done.report_source,
                  "report_differs": done.report_differs},
            prompt=prompt, what=expect_follow_up(expect), timeout=timeout,
            effort=effort, on_thread=on_thread, log=log, report=report)
        followed = attempts[-1].outcome
        followed.follow_ups += 1
        if not ok:
            return
        _join_expect(done, followed)
        attempts[-1].follow_up_kind = ""
        done = followed
    verdict = expect_verdict(expect, done.text, completed=_completed(done))
    if verdict is not None:
        done.expect_met = verdict


def _join_expect(done: TurnOutcome, followed: TurnOutcome) -> None:
    if followed.report_source != "file":
        followed.text = join_answers(done.text, followed.text)
        if done.report_source == "file" and followed.message_text:
            followed.report_source = "file"
            followed.report_differs = done.report_differs
            followed.report_note = "follow-up answered in the message"


def _completed(outcome: TurnOutcome) -> bool:
    """A turn with a result to judge: completed and without an error."""
    return outcome.status == "completed" and not outcome.error


def _attach_gates(outcome: TurnOutcome, results: list[gates_module.GateRun],
                  follow_ups: int) -> None:
    outcome.gates = results
    outcome.gate_follow_ups = follow_ups
    block = gates_module.render(results, follow_ups)
    outcome.text = (outcome.text.rstrip() + "\n\n" if outcome.text else "") + block + "\n"


def _check_gates(*, record: AgentRecord, attempts: list[TurnRunner],
                 timeout: float, effort: str,
                 on_thread: Optional[Callable[[str], None]],
                 log: Callable[[dict], None], report: Optional[Path],
                 run_gate: gates_module.GateRunner) -> None:
    """Run the recorded gates outside the sandbox and put what they said
    under the answer; on a red one, send ONE follow-up on the same thread with
    the output tail, then run them all again (`gates` says why the wrapper,
    not the worker).

    Only a COMPLETED turn is gated, for `_follow_up_on_missing`'s reason: a
    failed turn's problem is not its gates. Each run of the gates shares the
    turn's timeout (`gates.run_gates`). The follow-up asks for a complete
    replacement report, since the first one's `### Gates` describes a tree
    that has since changed, and that report is held to `expect` like the
    first; if the follow-up itself fails the first answer is kept, with the
    first run's results under it and the loss named in the error.

    Without a host (`host_policy.EMPTY`) only gates this invocation's caller
    passed run (`spawn --gates-from-prompt`): a `send` replaying recorded
    gates outside the sandbox is the wrapper's own decision, not the caller's.
    """
    commands = record.gates
    if not commands:
        return
    done = attempts[-1].outcome
    if host_policy.active() is host_policy.EMPTY and "gates" not in host_policy.explicit():
        done.gate_note = ("gates not run: no host policy, and this call passed "
                          "none (spawn --gates-from-prompt)")
        return
    if done.status != "completed" or done.error:
        done.gate_note = "gates not run: the turn did not complete"
        return
    project = Path(record.cwd or host_root())
    results = gates_module.run_gates(commands, project, timeout, run_gate, log)
    if all(result.passed for result in results) or not done.thread_id:
        _attach_gates(done, results, 0)
        return
    done.gates = results  # Still available if the gate follow-up is interrupted.
    ok = _send_follow_up(
        record=record, attempts=attempts, done=done, kind=FOLLOWUP_GATES,
        meta={"gates": [result.command for result in results
                        if not result.passed]},
        prompt=gates_module.follow_up_prompt(results, report),
        what="gate follow-up", timeout=timeout, effort=effort,
        on_thread=on_thread, log=log, report=report)
    if not ok:
        _attach_gates(attempts[-1].outcome, results, 1)
        return
    # The replacement answer owes the same contract as the first one: without
    # this a complete report replaced by "fixed" passed once the gate went
    # green (review 2026-09-30). The expect follow-up may edit the tree too,
    # so the gates run after it, on the last turn.
    _follow_up_on_missing(
        record=record, attempts=attempts, expect=done.expect, timeout=timeout,
        effort=effort, on_thread=on_thread, log=log, report=report)
    _attach_gates(attempts[-1].outcome,
                  gates_module.run_gates(commands, project, timeout, run_gate, log),
                  1)


def _note_retries_in_error(outcome: TurnOutcome, retries: int,
                           unreachable: int) -> None:
    """Say in the error itself what was spent before it.

    The error message is the half of the outcome that gets pasted into a
    report, so a turn that failed after minutes of waiting and a whole thread
    resent must say so there and not only in the summary line — including when
    the resend failed for some OTHER reason, which is the case the first draft
    stayed silent about.

    Guarded on `outcome.error` rather than on the count: appending to the empty
    error of a SUCCESSFUL retry would make `print_outcome` — which reads "no
    error" as the definition of ok — report the rescued turn as failed.
    """
    if not outcome.error:
        return
    notes = []
    if retries:
        notes.append(retried_note(retries))
    if unreachable:
        notes.append(f"service unreachable after {unreachable} check(s)")
    if notes:
        outcome.error = f"{outcome.error} ({'; '.join(notes)})"


@dataclass
class _Session:
    """One app-server and what belongs to it rather than to an attempt."""
    server: AppServer
    sandbox_policy: Optional[dict]
    # The connection as the attempt in progress steers it.
    steering: Optional[SteeringServer] = None


class _Servers:
    """The app-server of one caller turn: from `open` to `end` it is in
    `session`, whichever attempts run on it, so a server held from a drop to
    its resend is never between two owners. Before `open` has stored it the
    process is `job`'s, which ends whatever is left with the turn
    (`_contained`). One at a time: two would work on one thread."""

    def __init__(self, record: AgentRecord, log: Callable[[dict], None],
                 job: Optional[live_workers.WorkerJob],
                 on_server: Callable[[int], None]) -> None:
        """`job`: the job object every app-server starts in; `on_server(pid)`:
        told the pid of each (`live_workers.LiveRecord.add_process`)."""
        self.record = record
        self.log = log
        self.job = job
        self.on_server = on_server
        self.wait = SubAgentWait(log=log, name=record.name)
        self.session: Optional[_Session] = None

    def open(self) -> _Session:
        assert self.session is None, "the last app-server was not stopped"
        workspace, sandbox_policy = sandbox.prepare_workspace(self.record)
        self.session = _Session(AppServer(
            workspace, log=self.log, approve=sandbox.escalation_judge(self.record),
            approve_files=sandbox.file_change_judge(self.record), job=self.job,
            env=sandbox.agent_environment(self.record)), sandbox_policy)
        return self.session

    def end(self, runner: TurnRunner) -> None:
        """Settle the children, then stop the server, if one is open.

        The settling comes before the close: the close kills every thread on
        the server, and a child killed unnamed is a worker's half-made edits
        under a clean-looking report. Nested, because it pumps for up to
        `SUB_AGENT_INTERRUPT_S`: a second Ctrl+C in it must still not leave the
        app-server running, and neither must a third, in the close itself
        (`_close`). So one call is enough, and another does nothing — unless
        the close failed: the server is still ours then, and the outer guard's
        call tries again."""
        if self.session is None:
            return
        server = self.session.server
        interrupt = sys.exc_info()[1]  # the one this is called on the way out of
        try:
            settle_sub_agents(server, runner, self.wait)
        except KeyboardInterrupt as error:
            interrupt = error
            raise
        finally:
            try:
                try:
                    self._close(server, interrupt)
                finally:
                    # _close can re-raise Ctrl+C after a successful retry.
                    if self.session is None:
                        held = runner._held_checkpoint
                        if (held and runner._held_answer is not None and held.first is not None
                                and held.child_finished):
                            held.paused_verdict(self.wait, False)
                        self.wait.finish_report()
            finally:
                # An overlapping automatic turn shares the path with children.
                # A child may confirm its write only during _cut_open. Earlier
                # completions cannot explain a draft written since the snapshot.
                checkpoint = self.wait.overlap_checkpoint
                interrupted = isinstance(interrupt, KeyboardInterrupt)
                if (checkpoint is not None and (interrupted or runner.sub_agents.failure)
                        and runner.subs.last_child_completion > checkpoint):
                    self.wait.preserve_automatic_report(interrupted=interrupted)
                runner.saved_report = self.wait.selected_report()
                # With a valid checkpoint, failure to unlink the old file
                # is not a read error. A failed refresh still belongs in the log.
                if runner.saved_report is None or self.wait.preserve_file:
                    runner.report_error = self.wait.report_error or self.wait.snapshot_error
                self.wait.restore_report(stopped=self.session is None)
                if self.session is None:
                    runner.outcome.declined_edits.extend(
                        entry for entry in server.file_decisions
                        if entry.get("decision") != "accept")

    def _close(self, server: AppServer, unwinding: Optional[BaseException]) -> None:
        """Close `server`, starting over when a Ctrl+C lands inside, and raise
        that Ctrl+C only once the process has been ended: `AppServer.close` may
        be repeated, each pass is bounded (`protocol.REAP_GRACE_S`), and one
        over an exited process waits for nothing. A close that FAILS keeps the
        session, and its error does not replace a Ctrl+C — one of these, or the
        `unwinding` one that led here."""
        interrupt: Optional[KeyboardInterrupt] = None
        while self.session is not None:
            try:
                server.close()
                self.session = None
            except KeyboardInterrupt as error:
                interrupt = error
            except Exception as error:
                if interrupt is None and isinstance(unwinding, KeyboardInterrupt):
                    interrupt = unwinding
                if interrupt is None:
                    raise
                raise interrupt from error
        if interrupt is not None:
            raise interrupt


def _run_turn_logged(record: AgentRecord, prompt: str, resume_thread: str,
                     timeout: float, effort: str,
                     on_thread: Optional[Callable[[str], None]],
                     log: Callable[[dict], None], runner: TurnRunner, *,
                     hold: bool = False) -> None:
    """One attempt at the turn: `run_turn` owns the log and the closing line,
    this owns the server and fills `runner.outcome`.

    The thread to resume arrives as an ID rather than as a `resume` flag over
    `record.thread_id`, because a service-drop retry resumes the thread the
    attempt before it OPENED — which the record does not know about until its
    caller stores it (`on_thread`), and a programmatic caller need not.

    `hold`: a drop of this attempt is going to be resent. If its children
    still run then, the server is left open in `runner.servers` instead of
    being stopped, and the caller ends it. An attempt that STARTS with one
    open there is that resend: the thread is already open on it.

    Only a turn the server itself ended (`runner.done`) is held. A network
    timeout is resent too (`_service_drop`), but there the main turn is still
    open on the server, and a second `turn/start` would meet it.

    A server that cannot be started raises on the caller turn's first attempt.
    On a later one (`TurnRunner.follows`) it fails that attempt, so what the
    earlier ones produced still reaches the caller."""
    servers = runner.servers
    wait = servers.wait
    resent_here = servers.session is not None
    held = False
    runner.event_log = log
    try:
        try:
            session = servers.session or servers.open()
        # SystemExit: no `codex` on PATH (an upgrade under way), no workspace.
        except (RuntimeError, OSError, SystemExit) as exc:
            if not runner.follows:
                raise
            runner.outcome.status = "failed"
            runner.outcome.error = f"the app-server could not be started again: {exc}"
            record_sub_agents(runner, wait)
            return
        server = session.server
        try:
            if resent_here:
                thread_id = runner.outcome.thread_id = resume_thread
            else:
                # Inside the guard: a pid that cannot be recorded must not
                # leave its server running.
                servers.on_server(server.pid)
                thread_id = _open_thread(record, server, resume_thread, on_thread,
                                         log, runner)

            # Notes `steer` queued too late for the turn they were sent to go
            # out as this one's input, after the prompt (`steer.SteeringServer`).
            inbox = SteerInbox(record.name)
            carried = inbox.for_thread(thread_id, log)
            turn_params: dict[str, Any] = {
                "threadId": thread_id,
                "input": [{"type": "text", "text": prompt}, *carried_input(carried)],
            }
            # `effort`, not `reasoningEffort` (schema bundle of codex-cli
            # 0.149.0): a misspelt field is ignored in silence. Why
            # `sandboxPolicy` is an object here: `sandbox.turn_sandbox_policy`.
            if effort:
                turn_params["effort"] = effort
            if session.sandbox_policy is not None:
                turn_params["sandboxPolicy"] = session.sandbox_policy
            # Every main `turn/start` of the attempt goes through the steering
            # wrapper, the one about sub-agents included: it learns the turn id
            # from the reply (`TurnRunner.turn_start_answered`).
            steering = SteeringServer(server, inbox, runner, log,
                                      fresh=not resent_here)
            session.steering = steering
            mark_sending(carried)
            try:
                started = steering.request(
                    M_TURN_START, turn_params, on_event=runner.on_event,
                    # The children held may reach their deadline meanwhile.
                    on_poll=lambda: enforce_deadlines(steering, runner, wait))
            except (RuntimeError, OSError) as exc:
                # Refused, or not known to be taken: a turn that ended while we
                # waited may be the main thread's own. The caller stops the
                # server and resends on a fresh one (`_retry_service_drops`).
                runner.unstarted = resent_here
                mark_not_carried(carried, exc, log)
                raise
            mark_carried(carried, turn_id_of(started), log)
            report = sandbox.report_path(record)
            await_main_and_sub_agents(steering, runner, turn_params, timeout,
                                      report, wait,
                                      resume_main=lambda: runner.resume_main(wait, report))
            held = bool(hold and runner.done and _service_drop(runner.outcome)
                        and hold_sub_agents(runner, wait))
            if held and report is not None:
                # A child can wake the main thread during the pause. Keep
                # the file before pumping its events, even if it never ends.
                runner.checkpoint_hold(report)
        except TimeoutError as exc:
            runner.outcome.status = "timeout"
            runner.outcome.error = str(exc)
            runner.outcome.network_wait_timeout = (
                runner.outcome.thread_id in runner.network.pending)
            if isinstance(exc, NetworkWaitTimeout):
                runner.outcome.network_wait_timeout &= not exc.exhausted
                if exc.exhausted:
                    runner.outcome.status = "failed"
                    runner.outcome.error_kind = ""
        except (RuntimeError, OSError) as exc:
            runner.outcome.status = runner.outcome.status or "failed"
            runner.outcome.error = runner.outcome.error or str(exc)
    finally:
        try:
            if resent_here and not held and runner._saved_answer is None:
                checkpoint = runner._held_checkpoint
                if checkpoint and runner._pending_usage is not None and checkpoint.first is not None:
                    checkpoint.unanswered(wait)
                if wait.report_restore is not None and not wait.report_error:
                    # Timeout, refusal and Ctrl+C can all leave a new partial.
                    wait.snapshot_error = wait.save_report(wait.report_restore[0])
            runner.stop_network_wait()  # writes the log, which may fail
        finally:
            if not held:
                servers.end(runner)


def _open_thread(record: AgentRecord, server: AppServer, resume_thread: str,
                 on_thread: Optional[Callable[[str], None]],
                 log: Callable[[dict], None], runner: TurnRunner) -> str:
    """Shake hands with a fresh server and start the thread, or resume
    `resume_thread` on it; return the thread's id."""
    server.request(M_INITIALIZE, {
        "clientInfo": {"name": "codex_agent", "title": "codex_agent",
                       "version": "1.0.0"},
        "capabilities": {"optOutNotificationMethods": NOISY_NOTIFICATIONS},
    })
    server.notify(M_INITIALIZED, {})

    # Bracketed for `status` (`events.OPENER_META`): the done line is in
    # the `finally`, so a failed open does not leave the grace standing.
    log({"_meta": OPENER_META, "phase": OPENER_THREAD_OPEN,
         "threadId": resume_thread,
         "grace_s": THREAD_OPEN_GRACE_S,
         "at": time.strftime("%Y-%m-%d %H:%M:%S")})
    try:
        if resume_thread:
            # A child replay can precede both thread/started and the reply.
            # Route it against the inherited child work and usage immediately.
            runner.outcome.thread_id = resume_thread
            thread = server.request(
                M_THREAD_RESUME,
                {"threadId": resume_thread, **sandbox.thread_params(record)},
                timeout=THREAD_OPEN_TIMEOUT_S, on_event=runner.on_event)
        else:
            thread = server.request(M_THREAD_START,
                                    sandbox.thread_params(record),
                                    timeout=THREAD_OPEN_TIMEOUT_S,
                                    on_event=runner.on_event)
    finally:
        log({"_meta": OPENER_META, "phase": OPENER_DONE,
             "at": time.strftime("%Y-%m-%d %H:%M:%S")})
    thread_id = str((thread.get("thread") or {}).get("id") or "")
    if not thread_id:
        raise RuntimeError(f"{M_THREAD_START} returned no thread id")
    runner.outcome.thread_id = thread_id
    if on_thread is not None:
        on_thread(thread_id)

    if not resume_thread:
        # Best-effort: the name is for humans reading `codex agents`,
        # so a server that rejects it must not fail the turn.
        #
        # Only a rejection, though. A dead server must still be reported
        # as one: swallowing it here consumed the end-of-stream sentinel
        # (it arrives once), and the next request then waited out its
        # whole timeout and blamed a slow model for a crash whose stderr
        # had already been discarded.
        try:
            server.request(M_THREAD_NAME_SET,
                           {"threadId": thread_id, "name": record.name})
        except TimeoutError:
            pass
        except RuntimeError:
            if server.finished:
                raise
    return thread_id
