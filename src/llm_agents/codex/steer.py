"""Messages for a turn that is already running (`codex_agent steer`).

The bridge has no daemon (`llm_agents.codex`): the only process that can speak
to a running turn is the one that started its app-server, and it holds the
server's stdin alone. So `steer` does not talk to Codex at all. It drops a note
into the agent's inbox (`AgentStore.steer_dir`), and the running turn's own
process sends it as `turn/steer` the next time it looks (`SteeringServer`):
no second app-server, no change of transport, and a note that cannot be
delivered stays on disk rather than being lost.

What `turn/steer` does on the far end (codex-cli 0.172.0): the text joins the
active turn's pending input and is read before the turn's NEXT model request —
after the current response and its tool calls — as a user message inside the
same turn, whose `userMessage` item carries our `clientUserMessageId` as its
`clientId` (app-server-protocol v2/item.rs). A turn that ENDS with the note
still pending records it into the thread's history (`on_task_finished`,
core/src/tasks/mod.rs), but an interrupted turn, or a server we stop at our
timeout, drops it. The server refuses a note with no turn active, with a
different turn active than `expectedTurnId` names, and on a review or
compact turn.

Hence delivery is AT LEAST ONCE, never exactly once. A note leaves the inbox
only when its item shows it read (`STEER_CONSUMED`) or a new turn took it as
input (`STEER_CARRIED`). One that was sent and then not seen read — accepted
(`STEER_ACCEPTED`) and the turn ended, or the reply never came
(`STEER_UNKNOWN`, to a `turn/start` that carried it too) — goes into the next
turn's input under `REPEAT_PREFIX`, so the model knows it may have heard it
already. An explicit refusal
(`STEER_REFUSED`) means the server does not hold it: carried plainly. A note
addressed to another thread of the name is set aside unread (`STEER_STALE`).

Each fate is one `STEER_META` line in the agent's event log (`steer_line`):
`phase`, the note's `id`, `file`, `turn` and `text`, a `reason` for refused,
unanswered and set-aside notes, and `repeat` on a carried note that had been
sent before. The caller side — `queue_and_wait` and `fate_of` — reads its
note's fate back from that line; `WORDING` is how `steer` and `logs` say each
phase.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Protocol

from llm_loop import appserver
from llm_agents.ownership_lock import owned

from .events import (
    STEER_ACCEPTED, STEER_CARRIED, STEER_CONSUMED, STEER_META, STEER_REFUSED,
    STEER_STALE, STEER_UNKNOWN, TURN_REPLY_META, TURN_REQUEST_META, completed_item, event_turn_id, iter_log,
)
from .protocol import M_TURN_START, M_TURN_STEER, N_ITEM_STARTED
from .registry import Registry
from .store import AgentStore

# How often a running turn looks into its inbox, in seconds: also the longest
# a delivery waits on top of the server's own wait for the next model request.
# Measured 2026-12-01 (Windows, Python 3.15): one look costs 25 us without an
# inbox and 71 us with an empty one, and the idle wake that makes the look
# happen on a silent stream is one `Queue.get` timeout — under 0.03 % of a CPU
# at one per second. Shorter buys nothing the caller can see: the note is read
# only before the turn's next model request, seconds to minutes away.
STEER_POLL_S = 1.0

# How long `turn/steer` may go unanswered. The server answers it at once while
# the turn runs (`llm_loop.providers.APP_SERVER_RESPONSE_TIMEOUT`, the same
# request); a longer wait is a turn already ending. Never past the caller's
# own deadline (`SteeringServer.deliver`).
STEER_REPLY_TIMEOUT_S = 15.0

# How long `steer` waits to see its note taken (`queue_and_wait`): one inbox
# look of the running turn plus the server's reply bound, with a look to spare.
STEER_CONFIRM_S = 2 * STEER_POLL_S + STEER_REPLY_TIMEOUT_S

# Publishers hold the lock across a directory read and one atomic JSON write.
# Allow a busy filesystem time to finish before refusing input.
STEER_QUEUE_LOCK_S = 10.0

# Where notes addressed to another thread of the name go (`for_thread`).
STALE_DIR = "stale"

# Put before a note carried into a new turn after it was SENT to an earlier
# one: the server may have read it there already (module docstring).
REPEAT_PREFIX = ("[Sent while your previous turn ran; you may have received "
                 "this already. If so, ignore the repeat.]\n")


@dataclass(frozen=True)
class SteerNote:
    """One queued message: its file, its id (`clientUserMessageId` on the
    wire), its text, the turn it was last sent to ("" if never), and the
    thread it is addressed to — the agent as `steer` saw it running ("" for
    any)."""
    path: Path
    id: str
    text: str
    sent: str = ""
    thread: str = ""

    def write(self, sent: str) -> "SteerNote":
        """Rewrite the note, atomically, as sent to `sent` ("" = not sent)."""
        note = SteerNote(self.path, self.id, self.text, sent, self.thread)
        _write_json(self.path, note._json())
        return note

    def _json(self) -> dict:
        return {"id": self.id, "text": self.text,
                **({"sent": self.sent} if self.sent else {}),
                **({"thread": self.thread} if self.thread else {})}


def _write_json(path: Path, data: dict) -> None:
    """Written aside and renamed into place: a reader never sees half."""
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(partial, path)


class SteerQueueBusy(TimeoutError):
    """A publisher failed to acquire the inbox lock before writing a note."""


class SteerInbox:
    """The agent's queued messages, one JSON file each, delivered in name
    order (`<timestamp>-<id>.json`: the order they were published in)."""

    def __init__(self, name: str) -> None:
        self.dir = AgentStore(name).steer_dir
        self.lock_path = self.dir.with_name(f".{self.dir.name}.lock")

    def put(self, text: str, thread: str = "") -> SteerNote:
        note_id = uuid.uuid4().hex
        # Serialize publishers only. A timestamp tie (common on older Windows
        # Pythons) or wall-clock rollback would otherwise let a UUID put the
        # new note ahead of a pending one. The lock's name stays outside the
        # inbox directory and its timestamped archive names.
        deadline = time.monotonic() + STEER_QUEUE_LOCK_S
        while True:
            with owned(self.lock_path) as acquired:
                if acquired:
                    try:
                        names = os.listdir(self.dir)
                    except FileNotFoundError:
                        names = []
                    timestamp = time.time_ns()
                    for name in names:
                        prefix, sep, _ = name.partition("-")
                        if (name.endswith(".json") and sep
                                and len(prefix) == 20 and prefix.isdecimal()):
                            timestamp = max(timestamp, int(prefix) + 1)
                    note = SteerNote(self.dir / f"{timestamp:020d}-{note_id}.json",
                                     note_id, text, thread=thread)
                    self.dir.mkdir(parents=True, exist_ok=True)
                    _write_json(note.path, note._json())
                    return note
            if time.monotonic() >= deadline:
                raise SteerQueueBusy(f"steer note was not queued: {self.dir} is busy")
            time.sleep(0.05)

    def for_thread(self, thread: str, log: Callable[[dict], None],
                   turn: str = "") -> list[SteerNote]:
        """The queued notes `thread` may take, oldest first. One addressed to
        another thread — written for an agent this name no longer is — is
        moved to `stale/` with a `STEER_STALE` line, never delivered."""
        notes = []
        for note in self.pending():
            if note.thread and note.thread != thread:
                aside = self.dir / STALE_DIR
                aside.mkdir(exist_ok=True)
                try:
                    os.replace(note.path, aside / note.path.name)
                except FileNotFoundError:
                    continue  # gone since it was listed: not this turn's
                log(steer_line(STEER_STALE, note, turn,
                               reason=f"addressed to thread {note.thread}, "
                                      f"this agent runs {thread}"))
                continue
            notes.append(note)
        return notes

    def pending(self) -> list[SteerNote]:
        """Every queued note, oldest first. A file that is not a note (hand
        edited, torn by a crash) is skipped, never deleted: it is the
        operator's to look at."""
        try:
            names = sorted(name for name in os.listdir(self.dir)
                           if name.endswith(".json"))
        except FileNotFoundError:
            return []
        notes = []
        for name in names:
            path = self.dir / name
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                notes.append(SteerNote(path, str(data["id"]), str(data["text"]),
                                       str(data.get("sent") or ""),
                                       str(data.get("thread") or "")))
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return notes


def turn_id_of(result: Optional[dict]) -> str:
    """The turn id a `turn/start` reply names ("" when none)."""
    return str(((result or {}).get("turn") or {}).get("id") or "")


def start_reply_id(result: dict, thread: str) -> str:
    """Only a consistent reply on the requested thread can bind a turn."""
    turn = result.get("turn") or {}
    nested = result.get("thread") or {}
    turn_id = turn_id_of(result)
    if ((result.get("turnId") and str(result["turnId"]) != turn_id)
            or any(value and str(value) != thread for value in (
                result.get("threadId"), turn.get("threadId"), nested.get("id")))):
        raise RuntimeError("conflicting turn/start reply identifiers")
    return turn_id


def carried_input(notes: list[SteerNote]) -> list[dict]:
    """The `turn/start` input items for notes that missed the turn they were
    sent to: each one after the prompt, under `REPEAT_PREFIX` when it was
    sent before."""
    return [{"type": "text",
             "text": (REPEAT_PREFIX if note.sent else "") + note.text}
            for note in notes]


def mark_carried(notes: list[SteerNote], turn_id: str,
                 log: Callable[[dict], None]) -> None:
    """Notes that went out as a new turn's input: logged, then removed."""
    for note in notes:
        log(steer_line(STEER_CARRIED, note, turn_id,
                       **({"repeat": True} if note.sent else {})))
        note.path.unlink(missing_ok=True)


# `SteerNote.sent` of a note that went out with a `turn/start` whose reply has
# not named the turn.
UNNAMED_TURN = "?"


def mark_sending(notes: list[SteerNote]) -> None:
    """Notes about to go out as a new turn's input: on disk they count as sent
    from here on, so that whatever cuts the request short, the next turn
    carries them as a possible repeat. `notes` themselves stay as read."""
    for note in notes:
        if not note.sent:
            note.write(UNNAMED_TURN)


def mark_not_carried(notes: list[SteerNote], error: Exception,
                     log: Callable[[dict], None]) -> None:
    """The `turn/start` that carried `notes` failed. Refused, the server does
    not hold them; any other failure leaves that unknown."""
    for note in notes:
        if isinstance(error, appserver.RpcError):
            note.write(note.sent)
        else:
            log(steer_line(STEER_UNKNOWN, note, UNNAMED_TURN, reason=str(error)))


def steer_line(phase: str, note: SteerNote, turn_id: str, **fields) -> dict:
    """The `STEER_META` line for one fate of `note`."""
    return {"_meta": STEER_META, "phase": phase, "id": note.id,
            "file": note.path.name, "turn": turn_id, "text": note.text,
            **fields, "at": time.strftime("%Y-%m-%d %H:%M:%S")}


class MainThread(Protocol):
    """What the connection asks of, and tells, whoever follows the main thread."""

    def steer_target(self) -> tuple[str, str]:
        """(main thread, its active turn), "" for the turn when none runs."""

    def turn_start_sent(self) -> None:
        """A main `turn/start` is on its way: no turn is known to be its."""

    def turn_start_answered(self, turn_id: str) -> str:
        """Return the turn selected at the reply boundary, possibly unnamed."""

    def turn_start_unanswered(self) -> Optional[str]:
        """No reply will come, and no turn but the one asked for can have run:
        the id of the one that ran to its end, None when none did."""


class SteeringServer:
    """An app-server connection whose waits look into the agent's inbox.

    Stands in for `protocol.AppServer` in `subagent_wait`'s loops (its
    `Server`): `pump` still handles at least one message per call and raises
    `TimeoutError` only past the caller's deadline, but it waits in slices of
    `STEER_POLL_S` and, between them, sends each queued note as `turn/steer`
    into the active turn of `main`, the main thread, which it also tells what
    became of each `turn/start` it carries.

    Each note's fate is logged as the module docstring says; a refusal
    stops sending until another turn is active, an unanswered note does not
    hold up the next.
    """

    def __init__(self, server, inbox: SteerInbox,
                 main: MainThread, log: Callable[[dict], None], *,
                 fresh: bool = True) -> None:
        """`fresh`: no main turn was asked for on this server before."""
        self._server = server
        self._inbox = inbox
        self._main = main
        self._fresh = fresh
        self._log = log
        self._next_look = 0.0
        self._refused_turn = ""
        # Notes sent from this connection and not yet seen read, by id.
        self._sent: dict[str, SteerNote] = {}

    @property
    def finished(self) -> bool:
        return self._server.finished

    def request(self, method: str, params: dict, *,
                on_event: Optional[Callable[[dict], None]] = None,
                on_poll: Optional[Callable[[], None]] = None) -> dict:
        def send() -> dict:
            return self._server.request(method, params,
                                        on_event=self._watch(on_event), on_poll=on_poll)

        if method != M_TURN_START:
            return send()
        # On a server that has run a main turn the thread may run others by
        # itself, so one that ends there while the reply is awaited proves
        # nothing about ours.
        fresh, self._fresh = self._fresh, False
        self._main.turn_start_sent()
        self._log({"_meta": TURN_REQUEST_META, "threadId": params.get("threadId")})
        try:
            result = send()
        except appserver.RpcError:
            raise
        except (RuntimeError, OSError):
            ran = self._main.turn_start_unanswered() if fresh else None
            if ran is None:
                raise
            # The turn ran, and its completion — not the missing reply — is
            # the outcome.
            self._log({"_meta": TURN_REPLY_META, "turnId": ran, "recovered": True})
            return {"turn": {"id": ran}}
        turn_id = start_reply_id(result, params.get("threadId") or "")
        selected = self._main.turn_start_answered(turn_id)
        marker = {"_meta": TURN_REPLY_META, "turnId": turn_id}
        if not turn_id:
            marker["announced"] = selected
        self._log(marker)
        return result

    def send_request(self, method: str, params: Optional[dict] = None) -> int:
        return self._server.send_request(method, params)

    def pump(self, deadline: float, on_event: Callable[[dict], None]) -> None:
        dispatched = [0]

        def counted(message: dict) -> None:
            dispatched[0] += 1
            on_event(message)

        while True:
            now = time.monotonic()
            if now >= self._next_look:
                self._next_look = now + STEER_POLL_S
                self.deliver(deadline, counted)
                if dispatched[0]:
                    # Events read while a steer awaited its reply — maybe the
                    # turn's completion: the caller judges them before
                    # anything more is read.
                    return
            try:
                self._server.pump(min(deadline, self._next_look),
                                  self._watch(on_event))
                return
            except TimeoutError:
                if time.monotonic() >= deadline:
                    raise

    def _watch(self, on_event: Optional[Callable[[dict], None]]
               ) -> Callable[[dict], None]:
        """`on_event`, after noting any of our notes an item shows read."""
        def watched(message: dict) -> None:
            if self._sent:
                self._consumed(message)
            if on_event is not None:
                on_event(message)
        return watched

    def _consumed(self, message: dict) -> None:
        turn_id = event_turn_id(message.get("params"))
        if turn_id is None:
            return
        item = completed_item(message)
        if item is None and message.get("method") == N_ITEM_STARTED:
            item = (message.get("params") or {}).get("item")
        if not isinstance(item, dict) or item.get("type") != "userMessage":
            return
        note = self._sent.pop(str(item.get("clientId") or ""), None)
        if note is None:
            return
        self._log(steer_line(STEER_CONSUMED, note, turn_id or note.sent))
        note.path.unlink(missing_ok=True)

    def deliver(self, deadline: float, on_event: Callable[[dict], None]) -> None:
        """Send every queued, unsent note into the active main turn, oldest
        first, each reply awaited no longer than the caller's deadline."""
        thread, turn = self._main.steer_target()
        if not thread or not turn or turn == self._refused_turn:
            return
        for note in self._inbox.for_thread(thread, self._log, turn):
            if note.sent:
                continue  # sent before: carried, marked, by the next turn
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            note = note.write(turn)
            self._sent[note.id] = note
            try:
                result = self._server.request(
                    M_TURN_STEER,
                    {"threadId": thread, "expectedTurnId": turn,
                     "clientUserMessageId": note.id,
                     "input": [{"type": "text", "text": note.text}]},
                    timeout=min(STEER_REPLY_TIMEOUT_S, remaining),
                    on_event=self._watch(on_event))
            except appserver.RpcError as exc:
                # The server said no: it does not hold the note.
                # (`appserver.Closed` is not caught: a dead server is the
                # turn's failure, reported by the loop that pumps it.)
                self._sent.pop(note.id, None)
                note.write("")
                self._refused_turn = turn
                self._log(steer_line(STEER_REFUSED, note, turn, reason=exc.detail))
                return
            except TimeoutError as exc:
                self._log(steer_line(STEER_UNKNOWN, note, turn, reason=str(exc)))
                continue
            # Logged after a `STEER_CONSUMED` line when the item outran the
            # reply; the note file stays until that line.
            self._log(steer_line(STEER_ACCEPTED, note,
                                 str(result.get("turnId") or turn)))


# --- the caller side: queue a note, read its fate back ----------------------


@dataclass(frozen=True)
class Wording:
    """How one phase reads: `log` in `logs` (`--- steer <log> turn <id>`),
    `report` in `steer`'s answer, formatted with `turn`, `reason` and
    `path` (the note's file); `repeat_log`, when set, is `log` for a line
    with `repeat`."""
    log: str
    report: str
    repeat_log: str = ""


WORDING = {
    STEER_ACCEPTED: Wording(
        "accepted by",
        "accepted into turn {turn}: read before the model's next request"),
    STEER_CONSUMED: Wording("read by", "read by turn {turn}"),
    STEER_CARRIED: Wording(
        "carried as input of", "carried as input of turn {turn}",
        repeat_log="carried, marked as a possible repeat, as input of"),
    STEER_REFUSED: Wording(
        "refused, kept queued, by",
        "refused by turn {turn} ({reason}); kept queued for the next turn "
        "— {path}"),
    STEER_UNKNOWN: Wording(
        "unanswered, kept, by",
        "sent to turn {turn}, no reply ({reason}); kept, the next turn "
        "carries it marked as a possible repeat — {path}"),
    STEER_STALE: Wording("set aside, addressed elsewhere, at",
                         "set aside, not delivered ({reason})"),
}

# The phases in which the server took the note: `steer` exits 0 on them.
TAKEN = frozenset({STEER_ACCEPTED, STEER_CONSUMED, STEER_CARRIED})


def log_text(message: dict) -> str:
    """The `logs` line for one `STEER_META` line."""
    first = (str(message.get("text") or "").strip().splitlines()
             or [""])[0][:160]
    phase = str(message.get("phase"))
    wording = WORDING.get(phase)
    if wording is None:
        what = "?"
    elif message.get("repeat") and wording.repeat_log:
        what = wording.repeat_log
    else:
        what = wording.log
    reason = f" ({message['reason']})" if message.get("reason") else ""
    return (f"--- steer {what} turn {message.get('turn') or '?'}"
            f"{reason}: {first}")


@dataclass(frozen=True)
class NoteFate:
    """A note's recorded fate: the first `STEER_META` line about it."""
    phase: str
    turn: str
    reason: str

    @property
    def taken(self) -> bool:
        return self.phase in TAKEN

    def said(self, path: Path) -> str:
        """`steer`'s wording of this fate for the note file `path`."""
        return WORDING[self.phase].report.format(
            turn=self.turn, reason=self.reason, path=path)


def fate_of(store: AgentStore, note_id: str, offset: int) -> Optional[NoteFate]:
    """The fate of `note_id` from byte `offset` of the log on, None while no
    line names it."""
    if not store.events_path.exists():
        return None
    for message in iter_log(store.events_path, start=offset):
        if message.get("_meta") == STEER_META and message.get("id") == note_id:
            return NoteFate(str(message.get("phase") or ""),
                            str(message.get("turn") or "?"),
                            str(message.get("reason") or ""))
    return None


# `Queued.left` when no line names the note's fate yet:
LEFT_CHANGED = "changed"   # the turn ended or the agent was replaced meanwhile
LEFT_REMOVED = "removed"   # gone unread: `spawn` archived the queue
LEFT_QUEUED = "queued"     # still queued at the end of the wait


@dataclass(frozen=True)
class Queued:
    """What `queue_and_wait` learned of its note: the recorded `fate`, or,
    without one, why not (`left`, a `LEFT_*`)."""
    note: SteerNote
    fate: Optional[NoteFate]
    left: str = ""


def queue_and_wait(name: str, text: str, thread: str, wait: float) -> Queued:
    """Queue `text` for `name`'s running turn on `thread`, then wait up to
    `wait` seconds for the line that says its fate.

    Addressed to the thread the caller saw running: a replacement agent of
    the same name (another thread) never takes it (`SteerInbox.for_thread`).
    Once written the note is the worker side's alone — it may already be
    delivered, or being set aside — so this side never deletes it and
    reports what became of it instead. Re-checked after the write: a turn
    that ended or an agent replaced meanwhile ends the wait at once."""
    store = AgentStore(name)
    try:
        offset = store.events_path.stat().st_size
    except FileNotFoundError:
        offset = 0
    note = SteerInbox(name).put(text, thread)
    current = Registry().get(name)
    if not store.turn_running() or current is None \
            or current.thread_id != thread:
        fate = fate_of(store, note.id, offset)
        return Queued(note, fate, "" if fate is not None else LEFT_CHANGED)
    end = time.monotonic() + wait
    while True:
        fate = fate_of(store, note.id, offset)
        if fate is not None or not note.path.exists() \
                or time.monotonic() >= end:
            break
        time.sleep(0.1)
    if fate is not None:
        return Queued(note, fate)
    return Queued(note, None,
                  LEFT_REMOVED if not note.path.exists() else LEFT_QUEUED)
