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

from dataclasses import dataclass
from typing import Callable, Optional

from llm_loop.wire import codex_app_verdict

from .events import MainTurnActivity
from .subagents import SubAgentTracker, select_answer
from .protocol import N_ERROR, N_ITEM_STARTED, N_TURN_COMPLETED, N_TURN_STARTED
from .service import error_kind


@dataclass
class MainTurn:
    """What one main turn has said so far."""
    generation: Optional[tuple[int, int]] = None  # child accounting at this verdict
    closed: bool = False  # already applied the main lifecycle transition
    announced: bool = False  # its `turn/started` was read
    named: bool = False      # the reply to our `turn/start` named it
    ended: bool = False
    status: str = ""
    error: str = ""
    error_kind: str = ""
    text: str = ""
    _finals: tuple[str, ...] = ()

    def hear(self, method: str, params: dict) -> None:
        if method == N_ERROR:
            error = params.get("error") or params
            detail = error.get("message") if isinstance(error, dict) else error
            self.error = self.error or str(detail)
            self.error_kind = self.error_kind or error_kind(error)
        elif method == N_TURN_COMPLETED:
            self._on_verdict(codex_app_verdict(params, prior_error=bool(self.error)))
        else:
            self._on_message(params["item"])

    def _on_verdict(self, turn: dict) -> None:
        self.ended = True
        self.status = str(turn["status"])
        if self.status == "completed":
            return
        error = turn.get("error") or {}
        detail = error.get("message") if isinstance(error, dict) else error
        # `or self.error` because a failed verdict may carry no error object at
        # all, and the loose `error` notification that preceded it is then the
        # only thing that named the reason — overwriting it with the word
        # "failed" threw away both the message and (with it) the retry.
        self.error = str(detail or self.error or self.status)
        # The verdict's own kind wins over the one a loose `error` notification
        # left: they agree on a service drop (measured 2026-09-13), and when
        # they do not, the turn's is the reason the turn ended.
        self.error_kind = error_kind(error) or self.error_kind

    def _on_message(self, item: dict) -> None:
        self.text, self._finals = select_answer(item, self.text, self._finals)


class MainTurns:
    """The main thread's turns as one attempt sees them.

    A turn is known by its id, "" standing for the one of a server that names
    none. An event without an id belongs to the `active` turn."""

    def __init__(self, earlier: Optional["MainTurns"] = None, *,
                 unattributed_error: Callable[[], None] = lambda: None) -> None:
        self._unattributed_error = unattributed_error
        # The turn in progress, "" between turns: the one a `steer` note is
        # sent into.
        self._activity = MainTurnActivity()
        self._turns: dict[str, MainTurn] = {}
        # Turns that ended before the last `turn/start`, those of `earlier`
        # attempts included: a late or replayed event of one, on the same
        # server or a resumed thread, says nothing.
        self._over: set[str] = earlier._ended() if earlier else set()
        # The id of the turn the attempt reports, None while a `turn/start`
        # awaits its reply: until then no turn is known to be ours.
        self._reported: Optional[str] = ""
        self._pending: Optional[SubAgentTracker] = None

    @property
    def active(self) -> str:
        return self._activity.current

    @property
    def awaiting_reply(self) -> bool:
        return self._activity.pending

    def _ended(self) -> set[str]:
        return self._over | {turn_id for turn_id, turn in self._turns.items()
                             if turn_id and turn.ended}

    @property
    def context_turn(self) -> Optional[str]:
        """Only a start notification or a named reply admits usage. A resume
        can replay usage even after the opener returns. An announced turn
        on an old server has id "", distinct from no active turn."""
        turn = self._turns.get(self.active)
        if turn and not turn.ended and (turn.announced or turn.named):
            return self.active
        return None

    @property
    def reported_id(self) -> Optional[str]:
        return self._reported

    @property
    def network_owner(self) -> Optional[str]:
        """Retry and recovery share one account per thread. Once the
        selected turn ends, its active sibling owns that account, even
        during buffered replay before steering catches up."""
        if self.reported and self.reported.ended:
            return self.active
        return self._reported

    @property
    def reported(self) -> Optional[MainTurn]:
        return None if self._reported is None else self._turns.get(self._reported)

    def asked(self, subs: SubAgentTracker) -> None:
        """A `turn/start` is on its way."""
        self._pending = subs
        self._activity.asked()
        subs._request_sent()
        self._over = self._ended()
        self._turns = {turn_id: turn for turn_id, turn in self._turns.items()
                       if turn_id and not turn.ended}
        self._reported = None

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
            self._pending._request_event(turn_id, started=started, ended=ended)

    def finish_request(self, turn_id: str) -> None:
        """Apply the reply only after the last pre-reply event. A buffered
        reader knows the output filter earlier than the owner of loose errors."""
        if self._pending is not None:
            self._pending._request_answered(turn_id)
            self._pending = None
        # A buffered reader can reach the reply after the verdict, or even
        # after a later request has retired the turn.
        if turn_id not in self._over:
            self._activity.answered(turn_id)

    def answered(self, turn_id: str, *, buffered: bool = False) -> MainTurn:
        """The reply names the turn that took our input: a new one, or the
        active one when Codex joined it to that. The turn may have ended
        already. A reply that names none ("", an old server) means the last one
        announced, or the next."""
        named = bool(turn_id)
        turn_id = turn_id or self.last_announced()
        self._over.discard(turn_id)  # ids are the server's own: a new one may reuse them
        turn = self._turns.setdefault(turn_id, MainTurn())
        turn.named = named
        self._reported = turn_id
        if buffered:
            # Initial streams have no explicit asked() before replay.
            if not self._activity.pending:
                self._activity.asked()
        else:
            self.finish_request(turn_id)
        return turn

    def last_announced(self) -> str:
        return next((turn_id for turn_id, turn in reversed(self._turns.items())
                     if turn.announced), "")

    def announced(self, turn_id: str) -> bool:
        turn = self._turns.get(turn_id)
        return bool(turn and turn.announced)

    def ended(self, turn_id: str) -> bool:
        """A replay of this named turn can no longer start or finish work."""
        turn = self._turns.get(turn_id)
        return turn_id in self._over or bool(turn_id and turn and turn.ended)

    def started(self, turn_id: str) -> bool:
        """A `turn/started` was read; False for a turn that is already over.
        It is the reported one unless we wait for the turn we asked for."""
        turn_id = turn_id or self.active
        turn = self._turns.get(turn_id)
        if self.ended(turn_id):
            return False
        if turn is None or turn.ended:
            turn = self._turns[turn_id] = MainTurn()
        turn.announced = True
        self._activity.started(turn_id)
        ours = self.reported
        if not self._activity.pending and self._reported is not None and not (
                ours is not None and ours.named and not ours.ended):
            self._reported = turn_id
        return True

    def heard(self, method: str, params: dict, turn_id: str) -> Optional[MainTurn]:
        """Keep an answer, an error or a verdict under its turn, and return
        that turn; None when it is over."""
        turn_id = turn_id or self.active
        if (method == N_ERROR and not turn_id and self._activity.pending
                and self.context_turn is None):
            self._unattributed_error()
        if turn_id in self._over:
            return None
        turn = self._turns.setdefault(turn_id, MainTurn())
        if turn.ended:
            return None
        turn.hear(method, params)
        if turn.ended:
            self._activity.completed(turn_id)
        return turn
