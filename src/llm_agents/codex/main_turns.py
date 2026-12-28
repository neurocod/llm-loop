"""Whose turn it is: what each turn of the main thread said, by turn id.

The main thread runs the turns we ask for with `turn/start` and may run turns
of its own beside them, and their events interleave with the reply that names
ours in any order: ours may complete before its reply, another may start before
ours completes. So nothing is decided by "a turn has ended". Every answer,
error and verdict is kept under the turn it belongs to, and the attempt reports
exactly one turn (`MainTurns.reported`): the one the reply named, and, once that
has ended, the one the main thread goes on with.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Iterator, Optional

from .events import MainTurnActivity, MainTurnErrors, select_answer
from .protocol import N_ERROR, N_ITEM_STARTED, N_TURN_COMPLETED, N_TURN_STARTED
from .service import error_kind

if TYPE_CHECKING:
    from .subagents import SubAgentTracker


def identifies_turn(params: dict, thread: str, name: str) -> bool:
    """An inferred active turn or thread cannot certify a worker report."""
    turn = params.get("turn") or {}
    return bool(thread and name and params.get("threadId") == thread
                and (params.get("thread") or {}).get("id", thread) == thread
                and turn.get("threadId", thread) == thread
                and params.get("turnId", name) == name and turn.get("id", name) == name)


@dataclass
class MainTurn(MainTurnErrors):
    """What one main turn has said so far."""
    generation: Optional[tuple[int, int]] = None  # child accounting at this verdict
    closed: bool = False  # already applied the main lifecycle transition
    named: bool = False      # the reply to our `turn/start` named it
    ended: bool = False
    status: str = ""
    text: str = ""
    _finals: tuple[str, ...] = ()
    identified_verdict: bool = False

    def hear(self, method: str, params: dict) -> None:
        if method == N_ERROR:
            self.record_error(params)
        elif method == N_TURN_COMPLETED:
            self._on_verdict(self.verdict(params))
        else:
            self._on_message(params["item"])

    def _on_verdict(self, turn: dict) -> None:
        self.ended = True
        self.status = str(turn["status"])
        if self.status == "completed":
            self.error_kind = ""
            return
        error = turn.get("error") or {}
        detail = error.get("message") if isinstance(error, dict) else error
        # `or self.error` because a failed verdict may carry no error object at
        # all, and the loose `error` notification that preceded it is then the
        # only thing that named the reason — overwriting it with the word
        # "failed" threw away both the message and (with it) the retry.
        # The verdict's own kind wins over the one a loose `error` notification
        # left: they agree on a service drop (measured 2026-09-13), and when
        # they do not, the turn's is the reason the turn ended.
        self.error_kind = error_kind(error) or self.error_kind
        self.error = str(detail or self.error or self.error_kind or self.status)

    def _on_message(self, item: dict) -> None:
        self.text, self._finals = select_answer(item, self.text, self._finals)


class _PendingStart:
    """Child result boundaries for one turn/start, in notification order."""

    def __init__(self, subs: SubAgentTracker) -> None:
        self.subs = subs
        self.first: dict[str, int] = {}
        self.starts: set[str] = set()
        self.completed = False

    def observe(self, turn_id: str, *, started: bool = False, ended: bool = False) -> None:
        # After an announced automatic turn ends, only positive evidence
        # of our turn puts children inside it. A replayed verdict alone
        # establishes no gap.
        if turn_id and turn_id not in self.first:
            self.first[turn_id] = self.subs.split_answer() if self.completed else 0
        if started:
            self.starts.add(turn_id)
        if ended and turn_id in self.starts:
            self.completed = True

    def finish(self, turn_id: str) -> None:
        self.observe(turn_id)
        self.subs.answer_from(self.first.get(turn_id, 0))


class MainTurns:
    """The main thread's turns as one attempt sees them.

    A turn is known by its id, "" standing for the one of a server that names
    none. An event without an id belongs to the `active` turn."""

    def __init__(self, earlier: Optional["MainTurns"] = None, *,
                 unattributed_error: Callable[[], None] = lambda: None) -> None:
        self._unattributed_error = unattributed_error
        # The turn in progress, "" between turns: the one a `steer` note is
        # sent into.
        self._activity = MainTurnActivity(earlier._activity if earlier else None)
        self._turns: dict[str, MainTurn] = {}
        self._pending: Optional[_PendingStart] = None

    @property
    def active(self) -> str:
        return self._activity.current

    @property
    def awaiting_reply(self) -> bool:
        return self._activity.pending

    @property
    def context_turn(self) -> Optional[str]:
        """Only a start notification or a named reply admits usage. A resume
        can replay usage even after the opener returns. An announced turn
        on an old server has id "", distinct from no active turn."""
        turn = self._turns.get(self.active)
        if turn and not turn.ended and (self.announced(self.active) or turn.named):
            return self.active
        return None

    @property
    def reported_id(self) -> Optional[str]:
        return self._activity.selected

    @property
    def network_owner(self) -> Optional[str]:
        """Retry and recovery share one account per thread. Once the
        selected turn ends, its active sibling owns that account, even
        during buffered replay before steering catches up."""
        if self.reported and self.reported.ended:
            return self.active
        return self.reported_id

    @property
    def reported(self) -> Optional[MainTurn]:
        name = self.reported_id
        return None if name is None else self._turns.get(name)

    def finish_replay(self) -> None:
        self._activity.finish_replay()
        self._turns.clear()

    def asked(self, subs: SubAgentTracker) -> None:
        """A `turn/start` is on its way."""
        self._pending = _PendingStart(subs)
        self._activity.asked()
        self._turns = {turn_id: turn for turn_id, turn in self._turns.items()
                       if turn_id and not turn.ended}

    def request_event(self, turn_id: str, method: str, params: dict,
                      item: Optional[dict]) -> None:
        """Observe main notifications in arrival order, before applying their
        effects. Even a tool start can be the first sign of our turn after
        an automatic one. An untagged event cannot identify the request."""
        if self._pending is None or not turn_id or self.ended(turn_id):
            return
        started = method == N_TURN_STARTED
        ended = method == N_TURN_COMPLETED
        error = method == N_ERROR and not params.get("willRetry")
        if method == N_ITEM_STARTED:
            item = params.get("item")
        if started or ended or error or (isinstance(item, dict) and item.get("type")):
            self._pending.observe(turn_id, started=started, ended=ended)

    @contextmanager
    def buffered_start(self, subs: SubAgentTracker, on_event: Callable[[dict], None]
                       ) -> Iterator[Callable[[dict], None]]:
        """Select output before replay, then apply the reply after replay.

        Even a cancelled or rejected RPC can have delivered work and children.
        """
        messages: list[dict] = []
        self.asked(subs)
        try:
            yield messages.append
        finally:
            selected = self.reported_id or ""
            try:
                for message in messages:
                    on_event(message)
            finally:
                self.finish_request(selected)

    def finish_request(self, turn_id: str) -> None:
        """Apply the reply only after the last pre-reply event. A buffered
        reader knows the output filter earlier than the owner of loose errors."""
        self._finish_tracking(turn_id)
        self._activity.finish_buffer(turn_id)

    def _finish_tracking(self, turn_id: str) -> None:
        if self._pending is not None:
            self._pending.finish(turn_id)
            self._pending = None

    def answered(self, turn_id: str, *, buffered: bool = False) -> MainTurn:
        """The reply names the turn that took our input: a new one, or the
        active one when Codex joined it to that. The turn may have ended
        already. A reply that names none ("", an old server) means the last one
        announced, or the next."""
        named = bool(turn_id)
        turn_id = turn_id or self._activity.last_announced()
        turn = self._turns.setdefault(turn_id, MainTurn())
        turn.named = named
        if buffered:
            self._activity.buffered(turn_id)
        else:
            self._finish_tracking(turn_id)
            self._activity.answered(turn_id, unnamed=not named)
        return turn

    def announced(self, turn_id: str) -> bool:
        return self._activity.announced(turn_id)

    def retired(self, turn_id: str) -> bool:
        # asked() dropped previous verdicts. A turn that finished during
        # this RPC still has its record and can own pre-reply readings.
        return self.ended(turn_id) and turn_id not in self._turns

    def ended(self, turn_id: str) -> bool:
        """A replay of this named turn can no longer start or finish work."""
        return self._activity.ended_named(turn_id)

    def usage_late(self, name: str, *, resuming: bool, done: bool) -> bool:
        """Overlapping turns can reset billing until the selected verdict."""
        if self.reported and self.reported.ended:
            return True
        name = name or self.active
        turn = self._turns.get(name)
        # A replayed message can create a record before any live start.
        if turn and (turn.named or self.announced(name)):
            return turn.ended
        return bool(name) or resuming or done

    def started(self, turn_id: str) -> bool:
        """Accept each named announcement once, even across requests."""
        turn_id = turn_id or self.active
        if not self._activity.started(turn_id):
            return False
        turn = self._turns.get(turn_id)
        if turn is None or turn.ended:
            self._turns[turn_id] = MainTurn()
        return True

    def heard(self, method: str, params: dict, turn_id: str) -> Optional[MainTurn]:
        """Keep an answer, an error or a verdict under its turn, and return
        that turn; None when it is over."""
        turn_id = turn_id or self.active
        if (method == N_ERROR and not turn_id and self._activity.pending
                and self.context_turn is None):
            self._unattributed_error()
        if self.ended(turn_id):
            return None
        turn = self._turns.setdefault(turn_id, MainTurn())
        if turn.ended:
            return None
        turn.hear(method, params)
        if turn.ended:
            self._activity.completed(turn_id)
        return turn
