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
and the turn ended, or the reply never came (`STEER_UNKNOWN`) — goes into the
next turn's input under `REPEAT_PREFIX`, so the model knows it may have heard
it already. An explicit refusal (`STEER_REFUSED`) means the server does not
hold it: carried plainly.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from llm_loop import appserver

from .events import (
    STEER_ACCEPTED, STEER_CARRIED, STEER_CONSUMED, STEER_META, STEER_REFUSED,
    STEER_STALE, STEER_UNKNOWN, completed_item,
)
from .protocol import M_TURN_START, M_TURN_STEER, N_ITEM_STARTED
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

# Put before a note carried into a new turn after it was SENT to an earlier
# one: the server may have read it there already (module docstring).
# Where notes addressed to another thread of the name go (`for_thread`).
STALE_DIR = "stale"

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


class SteerInbox:
    """The agent's queued messages, one JSON file each, delivered in name
    order (`<time_ns>-<id>.json`: the order they were queued in)."""

    def __init__(self, name: str) -> None:
        self.dir = AgentStore(name).steer_dir

    def put(self, text: str, thread: str = "") -> SteerNote:
        self.dir.mkdir(parents=True, exist_ok=True)
        note_id = uuid.uuid4().hex
        note = SteerNote(self.dir / f"{time.time_ns():020d}-{note_id}.json",
                         note_id, text, thread=thread)
        _write_json(note.path, note._json())
        return note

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


def steer_line(phase: str, note: SteerNote, turn_id: str, **fields) -> dict:
    """The `STEER_META` line for one fate of `note`."""
    return {"_meta": STEER_META, "phase": phase, "id": note.id,
            "file": note.path.name, "turn": turn_id, "text": note.text,
            **fields, "at": time.strftime("%Y-%m-%d %H:%M:%S")}


class SteeringServer:
    """An app-server connection whose waits look into the agent's inbox.

    Stands in for `protocol.AppServer` in `subagent_wait`'s loops (its
    `Server`): `pump` still handles at least one message per call and raises
    `TimeoutError` only past the caller's deadline, but it waits in slices of
    `STEER_POLL_S` and, between them, sends each queued note as `turn/steer`
    into the main thread's active turn (`active()` gives (thread, turn), ""
    for the turn when none runs). A `turn/start` it carries tells
    `started(turn_id)` the id its reply names.

    A note's fates are its `STEER_META` lines (module docstring): accepted
    and kept until read, refused and kept unsent (nothing more is sent until
    another turn is active), unanswered and kept as sent — which does not
    hold up the next note.
    """

    def __init__(self, server, inbox: SteerInbox,
                 active: Callable[[], tuple[str, str]],
                 started: Callable[[str], None],
                 done: Callable[[], bool],
                 log: Callable[[dict], None]) -> None:
        self._server = server
        self._inbox = inbox
        self._active = active
        self._started = started
        self._done = done
        self._log = log
        self._next_look = 0.0
        self._refused_turn = ""
        # Notes sent from this connection and not yet seen read, by id.
        self._sent: dict[str, SteerNote] = {}

    @property
    def finished(self) -> bool:
        return self._server.finished

    def request(self, method: str, params: dict, *,
                on_event: Optional[Callable[[dict], None]] = None) -> dict:
        try:
            result = self._server.request(method, params,
                                          on_event=self._watch(on_event))
        except TimeoutError:
            # The turn this start asked for completed while its reply was
            # awaited (the caller clears `done` before every main start), and
            # the reply never came: the turn ran, and its completion — not a
            # timeout — is the outcome.
            if method == M_TURN_START and self._done():
                return {}
            raise
        if method == M_TURN_START:
            self._started(turn_id_of(result))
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
        item = completed_item(message)
        if item is None and message.get("method") == N_ITEM_STARTED:
            item = (message.get("params") or {}).get("item")
        if not isinstance(item, dict) or item.get("type") != "userMessage":
            return
        note = self._sent.pop(str(item.get("clientId") or ""), None)
        if note is None:
            return
        params = message.get("params") or {}
        self._log(steer_line(STEER_CONSUMED, note,
                             str(params.get("turnId") or note.sent)))
        note.path.unlink(missing_ok=True)

    def deliver(self, deadline: float, on_event: Callable[[dict], None]) -> None:
        """Send every queued, unsent note into the active main turn, oldest
        first, each reply awaited no longer than the caller's deadline."""
        thread, turn = self._active()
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
