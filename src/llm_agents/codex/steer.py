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
same turn, which then ends with one `turn/completed`. The server refuses it
with no turn active, with a different turn active than `expectedTurnId`
names, and on a review or compact turn.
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

from .events import STEER_CARRIED, STEER_DELIVERED, STEER_META, STEER_REFUSED
from .protocol import M_TURN_STEER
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
# request); a longer wait is a turn already ending, and the note stays queued.
STEER_REPLY_TIMEOUT_S = 15.0


@dataclass(frozen=True)
class SteerNote:
    """One queued message: its file, its id (`clientUserMessageId` on the
    wire) and its text."""
    path: Path
    id: str
    text: str


class SteerInbox:
    """The agent's queued messages, one JSON file each, delivered in name
    order (`<time_ns>-<id>.json`: the order they were queued in)."""

    def __init__(self, name: str) -> None:
        self.dir = AgentStore(name).steer_dir

    def put(self, text: str) -> SteerNote:
        """Queue `text`. Written aside and renamed into place, so a reader
        never sees half a note."""
        self.dir.mkdir(parents=True, exist_ok=True)
        note_id = uuid.uuid4().hex
        path = self.dir / f"{time.time_ns():020d}-{note_id}.json"
        partial = path.with_suffix(".tmp")
        partial.write_text(json.dumps({"id": note_id, "text": text},
                                      ensure_ascii=False), encoding="utf-8")
        os.replace(partial, path)
        return SteerNote(path, note_id, text)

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
                notes.append(SteerNote(path, str(data["id"]), str(data["text"])))
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return notes


def carried_input(notes: list[SteerNote]) -> list[dict]:
    """The `turn/start` input items for notes that missed the turn they were
    sent to: each one after the prompt, in its own words."""
    return [{"type": "text", "text": note.text} for note in notes]


def mark_carried(notes: list[SteerNote], turn_id: str,
                 log: Callable[[dict], None]) -> None:
    """Notes that went out as a new turn's input: logged, then removed."""
    for note in notes:
        log(_line(STEER_CARRIED, note, turn_id))
        note.path.unlink(missing_ok=True)


def _line(phase: str, note: SteerNote, turn_id: str, **fields) -> dict:
    return {"_meta": STEER_META, "phase": phase, "id": note.id,
            "turn": turn_id, "text": note.text, **fields,
            "at": time.strftime("%Y-%m-%d %H:%M:%S")}


class SteeringServer:
    """An app-server connection whose waits look into the agent's inbox.

    Stands in for `protocol.AppServer` in `subagent_wait`'s loops (its
    `Server`): `pump` still reads one message and raises `TimeoutError` only
    past the caller's deadline, but it waits in slices of `STEER_POLL_S` and,
    between them, sends each queued note as `turn/steer` into the main
    thread's active turn (`active()` gives (thread, turn), "" for the turn
    when none runs). A note is removed only once the server accepted it. A
    refusal — the turn just ended, or cannot be steered — keeps it, and
    nothing more is sent until another turn is active: the next turn of this
    run takes it then, or the next `send` carries it as input (`carried_input`).
    """

    def __init__(self, server, inbox: SteerInbox,
                 active: Callable[[], tuple[str, str]],
                 log: Callable[[dict], None]) -> None:
        self._server = server
        self._inbox = inbox
        self._active = active
        self._log = log
        self._next_look = 0.0
        self._refused_turn = ""

    @property
    def finished(self) -> bool:
        return self._server.finished

    def request(self, method: str, params: dict, *,
                on_event: Optional[Callable[[dict], None]] = None) -> dict:
        return self._server.request(method, params, on_event=on_event)

    def send_request(self, method: str, params: Optional[dict] = None) -> int:
        return self._server.send_request(method, params)

    def pump(self, deadline: float, on_event: Callable[[dict], None]) -> None:
        while True:
            now = time.monotonic()
            if now >= self._next_look:
                self._next_look = now + STEER_POLL_S
                self.deliver(on_event)
            try:
                self._server.pump(min(deadline, self._next_look), on_event)
                return
            except TimeoutError:
                if time.monotonic() >= deadline:
                    raise

    def deliver(self, on_event: Callable[[dict], None]) -> None:
        """Send every queued note into the active main turn, oldest first."""
        thread, turn = self._active()
        if not thread or not turn or turn == self._refused_turn:
            return
        for note in self._inbox.pending():
            try:
                result = self._server.request(
                    M_TURN_STEER,
                    {"threadId": thread, "expectedTurnId": turn,
                     "clientUserMessageId": note.id,
                     "input": [{"type": "text", "text": note.text}]},
                    timeout=STEER_REPLY_TIMEOUT_S, on_event=on_event)
            except (appserver.RpcError, TimeoutError) as exc:
                # Not `appserver.Closed`: a dead server is the turn's failure,
                # reported by the loop that pumps it.
                self._refused_turn = turn
                self._log(_line(STEER_REFUSED, note, turn, reason=str(exc)))
                return
            self._log(_line(STEER_DELIVERED, note,
                            str(result.get("turnId") or turn)))
            note.path.unlink(missing_ok=True)
