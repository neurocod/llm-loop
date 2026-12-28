"""Read an agent's event log, and decode what its lines mean.

Two jobs that belong together: the shapes the app-server sends (`completed_item`,
`text_of`, `item_work`) and the reading of the `events.jsonl` those shapes were
appended to (`iter_log`, `last_turn_trace`) — one module so that the writer
(`turn.run_turn`) has a single counterpart, and the readers (`cli.cmd_logs`,
`cli.cmd_status`) share one answer about what a line says.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional, Protocol

from llm_loop.wire import (APP_COMMAND_EXECUTION, APP_FILE_CHANGE,
                           codex_app_event_thread, codex_app_event_turn, codex_app_from_sub_agent,
                           codex_app_learn_main_thread, codex_app_turn_payload, codex_app_verdict)

from .protocol import N_ERROR, N_ITEM_COMPLETED, N_TURN_COMPLETED, N_TURN_STARTED
from .service import error_kind
from .subagent_report import logged_fates

# The bookkeeping lines `turn.run_turn` writes into `events.jsonl` around the
# server's own traffic, keyed by `_meta`. `TURN_META` opens a turn (prompt,
# time, timeout); `END_META` closes it with the outcome's status; `RETRY_META`
# stands between two attempts of ONE turn that the service dropped, and records
# what was waited and what the reachability check said. Their names live here
# because both the writer (`turn`) and the readers (`last_turn_trace`,
# `cli.cmd_logs`) spell them, and a turn whose end is spelled differently reads
# as one that never finished.
TURN_META = "turn"
# A reply-only start need not announce the main thread in a notification.
TURN_REQUEST_META = "turn_request"
TURN_REPLY_META = "turn_reply"
# Raw notifications include replays and main events ignored during child-only
# drains. Only the runner knows which readings reached the outcome.
CONTEXT_META = "context"
END_META = "end"
RETRY_META = "retry"
# Reconnect heartbeats and recovery/final accounting from TurnRunner.
NETWORK_WAIT_META = "network_wait"
# Stands between an answer and the follow-up turn sent on the same thread; its
# `kind` says why (`follow_up_kind`).
FOLLOWUP_META = "followup"
# The answer lacked what the caller's `--expect` named
# (`turn._follow_up_on_missing`); the line carries `expect`.
FOLLOWUP_EXPECT = "expect"
# A wrapper gate was red (`turn._check_gates`); the line carries `gates`.
FOLLOWUP_GATES = "gates"
_FOLLOWUP_KINDS = (FOLLOWUP_EXPECT, FOLLOWUP_GATES)
# One per caller turn: selected answer source and file/message disagreement.
REPORT_META = "report"
# Two per gate the wrapper runs after the turn (`gates.run_gates`): one as it
# starts (`running`), one with its exit code.
GATE_META = "gate"
# Sub-agents still running when the main thread's turn completed
# (`subagent_wait.await_main_and_sub_agents`); `phase` says which moment:
# `SUB_AGENTS_WAITING` opens the wait (`open`: their paths, `grace_s`, and
# `dropped` when the main turn did not answer but was dropped by the service),
# `SUB_AGENTS_CUT` is the moment `cut` were sent `turn/interrupt`,
# `SUB_AGENTS_FOLLOW_UP` stands before the one turn sent to the main thread
# about them (`kind`: `subagents.DONE_TURN` / `RESTART_TURN`, with the
# `finished` and `cut` paths it carries) or before a dropped turn's resend that
# speaks of them (`RETRY_TURN`, with the `open` ones too), and
# `SUB_AGENTS_END` closes the account of the server that stops (`cut` and
# `finished`: entries from `subagent_report.SubAgentFate.to_log`; `waited_s`,
# `turn`, `note`). A resend on a fresh server goes on
# with the same children, so a later line corrects an earlier one about the
# same thread. Waiting lasts from the first line to the last, across any main
# turn in between.
SUB_AGENTS_META = "subagents"
SUB_AGENTS_WAITING = "waiting"
SUB_AGENTS_CUT = "cut"
SUB_AGENTS_FOLLOW_UP = "follow_up"
SUB_AGENTS_END = "end"
# The attempt's thread opener (`turn._run_turn_logged`): `OPENER_THREAD_OPEN`
# is written just before `thread/start` or `thread/resume` and carries the
# extra silence that request may take (`grace_s`); `OPENER_DONE` follows it on
# every exit. Only between the two is the log entitled to that extra silence
# (`cli._turn_in_progress`) — a grace granted to every phase reported a worker
# that died mid-turn ten minutes late.
OPENER_META = "opener"
OPENER_THREAD_OPEN = "thread_open"
OPENER_DONE = "done"
# A queued `steer` note, one line per fate: the phases and fields are the
# `steer` module docstring's.
STEER_META = "steer"
STEER_ACCEPTED = "accepted"
STEER_CONSUMED = "consumed"
STEER_REFUSED = "refused"
STEER_UNKNOWN = "unknown"
STEER_CARRIED = "carried"
STEER_STALE = "stale"


def follow_up_kind(message: dict) -> str:
    """Why a `FOLLOWUP_META` line's follow-up was sent: `FOLLOWUP_EXPECT` or
    `FOLLOWUP_GATES`. One reader for `cli.cmd_logs` and `last_turn_trace`, so a
    third kind is added here and in the writer, not guessed from keys twice.

    A line written before `kind` existed is told apart by its `gates` list —
    only the gate follow-up ever wrote one. A `kind` this reader does not know
    raises instead: a third kind left out of `_FOLLOWUP_KINDS` would otherwise
    be counted silently as one of the two."""
    if "kind" not in message:
        return FOLLOWUP_GATES if message.get("gates") else FOLLOWUP_EXPECT
    kind = message["kind"]
    if kind not in _FOLLOWUP_KINDS:
        raise ValueError(f"unknown follow-up kind {kind!r} "
                         f"(known: {', '.join(_FOLLOWUP_KINDS)})")
    return kind


def event_turn_id(params: object) -> Optional[str]:
    """Return the turn ID, "" if absent, or None for unusable notifications.

    Only an absent ID may fall back to the active turn.
    """
    return codex_app_event_turn(params)


def logged_main_thread(message: dict, main: str) -> str:
    """A resume can replay work and unmarked child starts before its reply.
    Older openers lack the ID. Keep any thread learnt before a resend."""
    meta = message.get("_meta")
    if meta == TURN_REQUEST_META or (
            meta == OPENER_META and message.get("phase") == OPENER_THREAD_OPEN):
        return str(message.get("threadId") or main)
    return codex_app_learn_main_thread(message, main)


def logged_turn_id(message: dict) -> Optional[str]:
    """Reject unusable notifications only in derived views. Keep iter_log
    lossless so the original record remains available for diagnosis."""
    return event_turn_id(message.get("params"))


def completed_item(message: dict) -> Optional[dict]:
    """Return an `item/completed` payload, or None for another event."""
    if message.get("method") != N_ITEM_COMPLETED:
        return None
    params = message.get("params") or {}
    return params.get("item") or {}


def text_of(item: dict) -> str:
    """The visible text of an item, whichever shape it arrived in.

    An `agentMessage` carries a flat `text` (schema bundle of codex-cli
    0.149.0), not a content list; a reader that expects only the list turns
    a real answer into "the agent had nothing to say".
    """
    text = item.get("text")
    if isinstance(text, str) and text:
        return text
    content = item.get("content")
    if isinstance(content, list):
        parts = [str(part.get("text") or "") for part in content
                 if isinstance(part, dict) and part.get("type") == "text"]
        joined = "\n".join(p for p in parts if p)
        if joined:
            return joined
    message = item.get("message")
    return message if isinstance(message, str) else ""


def select_answer(item: dict, previous: str, finals: tuple[str, ...]) -> tuple[str, tuple[str, ...]]:
    """Prefer distinct finals from this turn, falling back to its last
    unphased answer. Ignore outer whitespace for comparison only, keeping
    the first spelling of each final. Blank messages never replace an answer."""
    phase = item.get("phase")
    text = text_of(item)
    key = text.strip()
    if key:
        if phase == "final_answer" and all(part.strip() != key for part in finals):
            finals += (text,)
            return "\n\n".join(finals), finals
        if not phase and not finals:
            return text, finals
    return previous, finals


def activity_turn(item: dict) -> str:
    """The child's turn, distinct from the parent turn carrying this item."""
    if item.get("type") == "subAgentActivity" and item.get("kind") == "completed":
        prefix = "subagent-completed-"
        tag = str(item.get("id") or "")
        if tag.startswith(prefix):
            return tag[len(prefix):]
    return ""


class CompletedWork:
    """Work identities for one caller turn, including resends and follow-ups."""

    def __init__(self) -> None:
        self._seen: set[tuple[str, str, str]] = set()
        # Missing means unknown, "" means conflicting. An address belongs
        # to the turn even if it has never delivered this particular item.
        self.threads: dict[str, str] = {}
        self._anonymous: dict[str, set[str]] = {}

    def note_thread(self, thread: str, name: str) -> bool:
        """True only on the first binding, when pending readings can move."""
        if not thread or not name:
            return False
        if name in self.threads:
            if self.threads[name] != thread:
                self.threads[name] = ""
            return False
        self.threads[name] = thread
        self._seen.update((thread, name, key) for key in self._anonymous.get(name, ()))
        return True

    def logged_replay(self, message: dict, item: Optional[dict], child: bool, main: str) -> bool:
        if child:
            self.note_thread(codex_app_event_thread(message), logged_turn_id(message) or "")
        if item and (name := activity_turn(item)):
            self.note_thread(str(item.get("agentThreadId") or ""), name)
        return item is not None and self.replay(message, item, child=child, main=main)

    def replay(self, message: dict, item: dict, *, child: bool = False, main: str = "") -> bool:
        if not is_work_item(item):
            return False
        name = logged_turn_id(message)
        item_id = item.get("id")
        # A late delivery can arrive under a different active turn. Only
        # declared IDs distinguish it from a new execution of the same text.
        if not name or not isinstance(item_id, str) or not item_id:
            return False
        thread = codex_app_event_thread(message)
        # Only a known main thread supplies a missing address. Anonymous
        # child work still waits for its own turn-to-thread binding.
        if not child and not thread:
            thread = main
        if child and not thread:
            seen = self._anonymous.setdefault(name, set())
            if item_id in seen:
                return True
            seen.add(item_id)
            thread = self.threads.get(name, "")
            if not thread:
                return False
        key = thread, name, item_id
        if key in self._seen:
            return True
        self._seen.add(key)
        return False


def is_work_item(item: dict) -> bool:
    """Identify replay candidates without inspecting the changes payload."""
    return item.get("type") in (APP_COMMAND_EXECUTION, APP_FILE_CHANGE)


def item_work(item: dict) -> tuple[int, int]:
    """How much work one completed item stands for: (commands, file changes).

    One function because two readers of the same stream count it: `TurnRunner`
    while the turn runs (its numbers reach the summary line) and
    `last_turn_trace` re-reading the log afterwards (its numbers reach
    `status`). The two are shown to the same caller about the same turn, so a
    second spelling of "a fileChange item is as many edits as it lists" is a
    way for `RUNNING … (3 edits)` and `3 cmd, 5 edits` to disagree.
    """
    kind = item.get("type")
    if kind == APP_COMMAND_EXECUTION:
        return 1, 0
    if kind == APP_FILE_CHANGE:
        # A fileChange with an empty (or missing) `changes` list is still one
        # edit: the server sends that shape, and counting zero would show a
        # turn that rewrote files as one that touched nothing.
        return 0, len(item.get("changes") or []) or 1
    return 0, 0


def edit_decision(entry: dict) -> str:
    """One line for a fileChange approval the wrapper answered
    (`protocol.AppServer._answer_file_change`), shared by `cli.cmd_logs` and
    the turn summary. "Declined by the wrapper" is the point: the agent saw
    "rejected by user", and the caller must not go looking for a user."""
    verdict = ("retried outside the sandbox (granted by the wrapper)"
               if entry.get("decision") == "accept"
               else "declined by the wrapper")
    paths = ", ".join(str(path) for path in entry.get("paths") or []) or "?"
    reason = f": {entry['reason']}" if entry.get("reason") else ""
    asked = (f" (sandbox: {entry['sandbox_reason']})"
             if entry.get("sandbox_reason") else "")
    return f"edit {verdict}{reason} — {paths}{asked}"


def changed_paths(item: dict) -> list[str]:
    """The files a `fileChange` item names, in order; [] for another item or
    a change that names none (counted all the same by `item_work`)."""
    if item.get("type") != "fileChange":
        return []
    return [str(change.get("path")) for change in item.get("changes") or []
            if isinstance(change, dict) and change.get("path")]


def capacity_retry_note(message: dict) -> str:
    """The server's own retry, independent of wrapper retries and network grace."""
    if message.get("method") == N_ERROR:
        params = message.get("params") or {}
        if (params.get("willRetry") is True
                and error_kind(params.get("error")) == "serverOverloaded"):
            note = "model at capacity (serverOverloaded), server retrying"
            # Only echo the protocol counter, never arbitrary service text.
            detail = params["error"].get("message")
            if isinstance(detail, str):
                attempt = re.fullmatch(r"Reconnecting\.\.\. ([0-9]+/[0-9]+)", detail)
                if attempt:
                    note += f" {attempt[1]}"
            # Use the event time rather than the start of this turn. The
            # server may stop sending updates after its first retry notice.
            stamp = message.get("emittedAtMs")
            if type(stamp) is int and stamp > 0:
                try:
                    at = datetime.fromtimestamp(stamp // 1000)
                except (OSError, OverflowError, ValueError):
                    pass
                else:
                    note += f" (reported {at:%Y-%m-%d %H:%M:%S})"
            return note
    return ""


class ContextUsage(Protocol):
    """Main-thread occupancy in a TurnOutcome or a status trace."""
    context_tokens: int
    context_window: int


def update_context(target: ContextUsage, params: dict, started: Optional[str]) -> bool:
    turn_id = event_turn_id(params)
    if started is None or turn_id is None or (turn_id and turn_id != started):
        return False
    usage = params.get("tokenUsage")
    if not isinstance(usage, dict):
        return False
    last = usage.get("last")
    if not isinstance(last, dict) or "totalTokens" not in last:
        return False
    # Both numbers describe one request. A missing window invalidates
    # the percentage even if the previous request supplied one.
    set_context(target, last.get("totalTokens"), usage.get("modelContextWindow"))
    return True


def set_context(target: ContextUsage, tokens: object, window: object) -> None:
    target.context_tokens = tokens if type(tokens) is int and tokens > 0 else 0
    target.context_window = window if type(window) is int and window > 0 else 0


@dataclass
class TurnTrace:
    """What the log says about an agent's LAST turn — enough for `status` to
    tell a turn in progress from one that ended, and how much it did so far."""
    started: str = ""        # the `at` stamp of the opening line
    timeout_s: float = 0.0   # the bound that turn was started with, 0 if unknown
    ended: bool = False
    # The turn ran under the agent's turn lock (`AgentStore.turn_lock`), so
    # whether it is still running is the lock's to say, not the log's age.
    owned: bool = False
    status: str = ""
    commands: int = 0
    file_changes: int = 0
    # Attempts this turn was resent after the service dropped it — the ones
    # that were actually SENT, so a slot the reachability check refused does
    # not read as work the agent redid.
    retries: int = 0
    reconnecting_since: str = ""
    reconnecting_tries: int = 0
    capacity_retry: str = ""
    # Follow-up turns sent because the answer lacked what `--expect` named —
    # the same count as `TurnOutcome.follow_ups`.
    follow_ups: int = 0
    # Follow-up turns sent because a wrapper gate was red — counted apart, as
    # `TurnOutcome.gate_follow_ups` is, so `status` and the summary line agree.
    gate_follow_ups: int = 0
    # Whether the wrapper is in its sub-agent phase (from the waiting line to
    # the closing one), at most how many it waits for, and how long that wait
    # may last: a log may stay silent for it on top of the turn's timeout.
    sub_agent_phase: bool = False
    waiting_sub_agents: int = 0
    sub_agent_grace_s: float = 0.0
    # Paths of the sub-agents this turn interrupted (`SubAgentAccount.cut`).
    cut_sub_agents: tuple[str, ...] = ()
    # The extra silence the pending thread opener may take (`OPENER_META`);
    # 0 outside it.
    opener_grace_s: float = 0.0
    wrapper_closed: bool = False
    context_tokens: int = 0
    context_window: int = 0


def iter_log(path: Path, *, start: int = 0):
    """Every parseable line of an events log from byte `start` on, in order.

    A torn line (the writer is mid-`write` when a reader arrives, or `start`
    landed inside a line) is skipped, not raised — including one torn inside a
    multi-byte character, which `errors="replace"` turns into a line
    `json.loads` refuses rather than a `UnicodeDecodeError` out of `status`
    (prompts here are non-ASCII; review 2026-09-13). The replace is what the
    narrow `except` below rests on: caught as `ValueError` — which
    `UnicodeDecodeError` also is — a strict decode would have read as a
    skippable line and hidden that this ever mattered.

    Opened in binary because `start` is a byte offset: text-mode `seek` accepts
    only opaque cookies its own `tell` returned.
    """
    with path.open("rb") as handle:
        if start:
            handle.seek(start)
        for raw in handle:
            try:
                yield json.loads(raw.decode("utf-8", "replace"))
            except json.JSONDecodeError:
                continue


# How much of a log's tail `_last_turn_offset` reads at a time, doubling until
# it finds a turn's opening line or reaches the start of the file. A turn's own
# records sit between that line and the end of the log, so one chunk covers an
# ordinary turn; a long one costs a doubling or two, and every doubling does
# step back into earlier turns — what the tail read buys is that the reading
# stops growing with the LOG, not that nothing before the last turn is ever
# touched. Both errors are cheap — too small buys another read, too large reads
# bytes nobody needed — so this is a round number rather than a measured one.
#
# What it saves: `status` calls `last_turn_trace` once per listed agent, and a
# log keeps every turn its agent ever ran. Measured 2026-09-13 (Windows, warm
# cache, 42 MB log of 120k event lines): reading it front-to-back took 0.178 s
# per agent, the tail read 0.0007 s. The point is less the ratio than the
# shape — the full parse grows with the log, the tail read does not.
_TAIL_CHUNK_BYTES = 256 * 1024


def _last_turn_offset(path: Path) -> int:
    """Byte offset of the last `TURN_META` line in `path` — a start for
    `iter_log` that skips the turns nobody asked about.

    0 when the log has no such line: `iter_log` then parses the whole file,
    having already read it here — the one shape where this costs rather than
    saves, and the reason it is worth keeping a log's opening line."""
    size = path.stat().st_size
    window = _TAIL_CHUNK_BYTES
    while True:
        start = max(0, size - window)
        with path.open("rb") as handle:
            handle.seek(start)
            chunk = handle.read(size - start)
        # Away from the file's start the window opens mid-line; drop that
        # fragment (and the whole window when it holds no line end at all). A
        # turn line the cut split is found by the next, wider window, because
        # losing it leaves this one with nothing to return.
        pos = 0
        if start:
            newline = chunk.find(b"\n")
            pos = len(chunk) if newline < 0 else newline + 1
        found = -1
        while pos < len(chunk):
            end = chunk.find(b"\n", pos)
            if end < 0:
                end = len(chunk)
            line = chunk[pos:end]
            # `b'"_meta"'` is the cheap filter: of a log full of server
            # traffic, only the few bookkeeping lines carry that key at all.
            if b'"_meta"' in line and _is_turn_line(line):
                found = start + pos
            pos = end + 1
        if found >= 0:
            return found
        if start == 0:
            return 0
        window *= 2


def _is_turn_line(line: bytes) -> bool:
    # Narrow, for `iter_log`'s reason: a `UnicodeDecodeError` swallowed here
    # would be a log the tail scan silently refuses to find a turn in.
    try:
        return json.loads(line.decode("utf-8", "replace")).get("_meta") == TURN_META
    except (json.JSONDecodeError, AttributeError):
        return False


def ends_with_turn_close(path: Path) -> bool:
    """Recognize a complete final END_META without replaying the turn.

    One page covers ordinary closing records. A longer line, torn write or
    legacy stream leaves the verdict to last_turn_trace.
    """
    try:
        with path.open("rb") as handle:
            start = max(0, handle.seek(0, 2) - 4096)
            handle.seek(start)
            tail = handle.read()
    except FileNotFoundError:
        return False
    if not tail.endswith(b"\n"):
        return False
    _, separator, line = tail[:-1].rpartition(b"\n")
    if start and not separator:
        return False
    try:
        message = json.loads(line.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False
    return isinstance(message, dict) and message.get("_meta") == END_META


@dataclass
class MainTurnErrors:
    """Loose errors have the same weight live and in the event log."""
    error: str = ""
    error_kind: str = ""
    _saw_error: bool = False

    def record_error(self, params: dict) -> None:
        error = params.get("error") or params
        detail = error.get("message") if isinstance(error, dict) else error
        self._saw_error = True
        self.error = self.error or str(detail or "")
        self.error_kind = self.error_kind or error_kind(error)

    def verdict(self, params: dict) -> dict:
        # Even a silent error rules out implicit success. Only a diagnostic
        # with text can contradict an explicit success from the server.
        prior = self._saw_error
        if prior and not self.error and codex_app_turn_payload(params).get("status"):
            prior = False
        return codex_app_verdict(params, prior_error=prior)


class MainTurnActivity:
    """Select the result independently of the current steer target.

    An unnamed reply follows every new announcement. A named request
    keeps its result until it ends and a new continuation starts.
    """

    def __init__(self, earlier: Optional["MainTurnActivity"] = None) -> None:
        self._open: dict[str, None] = {}
        # An error or item can create a turn long before its announcement.
        self._announced: dict[str, None] = {}
        self._ended: dict[str, str] = {}
        self._retired: set[str] = set()
        if earlier:
            self._retired.update(earlier._retired)
            self._retired.update(filter(None, earlier._ended))
        self._requested = ""
        self.selected: Optional[str] = ""
        self.pending = False
        self._unnamed_reply = False

    @property
    def current(self) -> str:
        return next(reversed(self._open), "")

    def finish_replay(self) -> None:
        # An interrupted turn can be replayed without a completion. It must
        # neither hold the new request open nor claim a late verdict.
        self._retired.update(self._open)
        self._open.clear()

    def asked(self) -> None:
        self._requested = ""
        self.selected = None
        self.pending = True
        self._unnamed_reply = False
        self._retired.update(filter(None, self._ended))
        self._announced = {name: None for name in self._announced if name in self._open}
        self._ended.clear()

    def buffered(self, name: str) -> None:
        # The output filter is known before replay. The reply must not
        # redirect untagged events until replay reaches it.
        if not self.pending:
            self.asked()
        self.selected = name

    def finish_buffer(self, name: str) -> None:
        # A later request may already have retired the initial stream.
        if not self.pending or name in self._retired:
            return
        if self.selected is None:
            # Cancelled or invalid RPC. Draining it selects no output.
            self.pending = False
            return
        self.answered(name)

    def announced(self, name: str) -> bool:
        return name in self._announced

    def last_announced(self) -> str:
        return next(reversed(self._announced), "")

    def ended(self, name: str) -> bool:
        return name in self._ended or name in self._retired

    def ended_named(self, name: str) -> bool:
        """Only a nonempty ID identifies a replay across anonymous starts."""
        return bool(name and self.ended(name))

    def started(self, name: str) -> bool:
        # A reply can activate a turn before its first start. Only an
        # actual announcement makes a later named start a replay.
        name = name or self.current
        if name and (self.announced(name) or self.ended(name)):
            return False
        if not name:
            # A server without turn IDs reuses the empty slot on every start.
            # Move it past any intervening named announcements.
            self._announced.pop("", None)
            self._ended.pop("", None)
        self._announced[name] = None
        if (not self.pending and self.selected is not None
                and (self._unnamed_reply or not self._requested or self.ended(self._requested))):
            self.selected = name
        if name:
            self._activate(name)
        return True

    def _activate(self, name: str) -> None:
        # Returning to an earlier turn is not a new continuation.
        self._open.pop(name, None)
        self._open[name] = None

    def answered(self, name: str, *, unnamed: bool = False) -> None:
        self._requested = name
        self.selected = name
        self.pending = False
        self._unnamed_reply = unnamed
        if not unnamed:
            self._retired.discard(name)
        if name and name not in self._ended:
            self._activate(name)

    def completed(self, name: str, status: str = "") -> None:
        if not name:
            if self.pending or self._unnamed_reply or self._requested:
                self._ended.setdefault("", status)
            return
        current = self.current
        self._ended.setdefault(name, status)
        self._open.pop(name, None)
        if name == current and self._requested in self._open:
            self._activate(self._requested)

    def verdict(self, fallback: str = "") -> str:
        if self.current or self.pending or self.selected is None:
            return ""
        # Only legacy logs without a request boundary use the last closer.
        if not self._requested and not self._unnamed_reply:
            return fallback
        return self._ended.get(self.selected, "")


def last_turn_trace(path: Path) -> Optional[TurnTrace]:
    """The trace of the last turn in `path`, or None without a log or a turn.

    A turn ends by its `END_META` line, written by `run_turn` whatever the
    outcome (completed, failed, timed out, aborted before the server started).
    A log written before that line existed ends at the server's own
    `turn/completed` instead, so an OLD finished turn is not reported as
    running; an old turn that failed or timed out has no end at all and reads
    as in progress — `cli._turn_in_progress` ages it out by the log's mtime.
    """
    if not path.exists():
        return None
    trace: Optional[TurnTrace] = None
    main = ""  # this turn's main thread (`codex_app_learn_main_thread`)
    active = MainTurnActivity()
    errors: dict[str, MainTurnErrors] = {}
    cut: dict[str, str] = {}  # thread -> path, by the last line that names it
    # From the last opening line, not from the top: everything before it
    # belongs to turns this function would only overwrite (`_TAIL_CHUNK_BYTES`).
    for message in iter_log(path, start=_last_turn_offset(path)):
        meta = message.get("_meta")
        if meta == TURN_META:
            work = CompletedWork()
            trace = TurnTrace(started=str(message.get("at") or ""),
                              timeout_s=float(message.get("timeout") or 0),
                              owned=bool(message.get("owned")))
            main = ""
            active = MainTurnActivity()
            errors.clear()
            cut = {}
            continue
        if message.get("method") and logged_turn_id(message) is None:
            continue
        main = logged_main_thread(message, main)
        if trace is None:
            continue
        method = message.get("method")
        if meta == TURN_REQUEST_META:
            active.asked()
            errors.pop("", None)
            trace.ended = False
            trace.status = ""
        elif meta == TURN_REPLY_META and isinstance(message.get("turnId"), str):
            # An accepted reply can name no turn. Use only the announcement
            # the worker selected at that instant, never a later notification.
            active.answered(str(message.get("turnId") or message.get("announced") or ""),
                            unnamed=not message.get("turnId"))
            trace.status = "" if trace.sub_agent_phase else active.verdict()
            trace.ended = bool(trace.status)
        elif meta == CONTEXT_META:
            set_context(trace, message.get("tokens"), message.get("window"))
        # Network accounting follows the error it observed and may cover a
        # different thread. Only main-thread progress ends a capacity retry.
        if meta in (END_META, RETRY_META, FOLLOWUP_META):
            trace.capacity_retry = ""
            active = MainTurnActivity(active if meta != END_META else None)
            errors.clear()
        elif method == N_TURN_STARTED and not codex_app_from_sub_agent(message, main):
            if active.started(logged_turn_id(message) or ""):
                trace.ended = False
                trace.status = ""
                trace.capacity_retry = ""
        elif method == N_ERROR or trace.capacity_retry:
            # Late work still counts below, but cannot end a live retry.
            name = logged_turn_id(message) or active.current
            if not codex_app_from_sub_agent(message, main) and not active.ended_named(name):
                if method == N_ERROR:
                    trace.capacity_retry = capacity_retry_note(message)
                    params = message.get("params") or {}
                    if not params.get("willRetry") and not active.ended(name):
                        errors.setdefault(name, MainTurnErrors()).record_error(params)
                elif str(method).startswith(("item/", "turn/")):
                    trace.capacity_retry = ""
        if meta == NETWORK_WAIT_META:
            trace.reconnecting_since = (str(message.get("since") or "")
                                        if message.get("active") else "")
            trace.reconnecting_tries = int(message.get("tries") or 0)
            continue
        if meta == END_META:
            trace.ended = True
            trace.wrapper_closed = True
            trace.status = str(message.get("status") or "")
            continue
        if meta == OPENER_META:
            if message.get("phase") == OPENER_DONE:
                active.finish_replay()
                errors.clear()
                trace.capacity_retry = ""
            trace.opener_grace_s = (float(message.get("grace_s") or 0)
                                    if message.get("phase") == OPENER_THREAD_OPEN
                                    else 0.0)
            continue
        if meta == RETRY_META:
            # Each attempt opens its own thread: nothing of the last
            # attempt's opener carries over into the pause before the next.
            trace.opener_grace_s = 0.0
            # A retry REOPENS the turn: the dropped attempt already wrote its
            # own `turn/completed`, and leaving that verdict standing would let
            # `status` report a turn as failed while its next attempt is
            # running. The closing line is written once, after the last
            # attempt. `reachable` false means the slot was spent waiting and
            # nothing was resent.
            trace.retries += bool(message.get("reachable"))
            trace.ended = False
            trace.status = ""
            continue
        if meta == FOLLOWUP_META:
            # Same reopening, for the same reason: the first answer's
            # `turn/completed` is on the log and the agent is busy again.
            if follow_up_kind(message) == FOLLOWUP_GATES:
                trace.gate_follow_ups += 1
            else:
                trace.follow_ups += 1
            trace.ended = False
            trace.status = ""
            continue
        if meta == GATE_META:
            # The wrapper is running a gate after the server's
            # `turn/completed`: the turn is not over until `END_META`.
            trace.ended = False
            trace.status = ""
            continue
        if meta == SUB_AGENTS_META:
            phase = message.get("phase")
            if phase == SUB_AGENTS_END:
                trace.sub_agent_phase = False
                trace.waiting_sub_agents = 0
                for fate in logged_fates(message):
                    key = str(fate.thread_id or fate.path)
                    if fate.state == "cut":
                        cut[key] = str(fate.path or "?")
                    else:
                        cut.pop(key, None)
                trace.cut_sub_agents = tuple(cut.values())
                continue
            # The main thread's `turn/completed` above is not the end of this
            # turn, and no main `turn/completed` is until the closing line.
            trace.sub_agent_phase = True
            trace.ended = False
            trace.status = ""
            if phase == SUB_AGENTS_WAITING:
                trace.waiting_sub_agents = len(message.get("open") or [])
                trace.sub_agent_grace_s += float(message.get("grace_s") or 0)
            else:
                # Cut, or the turn about them sent: no longer waiting.
                trace.waiting_sub_agents = 0
            continue
        item = completed_item(message)
        child = codex_app_from_sub_agent(message, main)
        if work.logged_replay(message, item, child, main):
            continue
        if message.get("method") == N_TURN_COMPLETED:
            if child:
                # A sub-agent finishing is not this turn ending (it is still
                # activity: its items below count like the main thread's).
                continue
            # A main turn inside the sub-agent phase (a continuation, or the
            # turn sent about the children) ends nothing: the wrapper may
            # still wait, interrupt or send.
            name = logged_turn_id(message) or active.current
            if active.ended_named(name):
                continue
            turn = errors.pop(name, MainTurnErrors()).verdict(message.get("params") or {})
            status = str(turn["status"])
            active.completed(name, status)
            trace.status = ("" if trace.sub_agent_phase or trace.opener_grace_s
                            else active.verdict(status))
            trace.ended = bool(trace.status)
            continue
        if item is None:
            continue
        commands, file_changes = item_work(item)
        trace.commands += commands
        trace.file_changes += file_changes
    return trace
