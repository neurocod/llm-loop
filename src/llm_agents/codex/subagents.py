"""Sub-agents of a turn's main thread: which still run, what they touched,
what the main thread has been told about them.

Bookkeeping only, fed event by event by `turn.TurnRunner` and `loop_wait.LoopWait`,
with outcomes in `subagent_report`. Waiting for them, interrupting
them and the turns sent about them are `subagent_wait`'s, which reads the
bounds below at call time — tests shorten them by patching this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Collection, Iterator, Optional, Union

from llm_loop.wire import (
    codex_app_event_thread, codex_app_token_usage, codex_app_turn_payload, codex_app_verdict,
)

from .protocol import N_ERROR, N_ITEM_STARTED, N_TOKEN_USAGE, N_TURN_COMPLETED, N_TURN_STARTED
from .service import error_kind
from .events import CompletedWork, activity_turn, text_of, changed_paths, completed_item, event_turn_id
from .subagent_report import (
    ANSWER_CHARS, PROMPT_CHARS, SubAgentFate, _capped, _verdict, full_text_hint,
)

# How long the wrapper keeps the app-server open after the MAIN thread's turn
# completed while sub-agents it (or they) spawned still have a turn open. User
# decision 2026-10-24: the standard 600 s, as Claude CLI waits for its own.
#
# Why wait at all: closing the server kills every thread on it, and the
# children's results were lost three times by 2026-10-24
# (reviewer rev-a's log line 708, `rev-b` 821, `rev-c` 475) — the
# main thread had answered after a short `wait_agent` timeout (10 s, 60 s; the
# model chooses it) or without waiting. Codex does not wake the main thread
# when a child finishes later (`wake_on_agent_messages` is off by default in
# rust-v0.164.0), so the wrapper sends it a turn itself (`DONE_TURN`).
#
# One window per attempt, counted from its first main turn that ended —
# answered, or dropped by the service — with children running
# (`SubAgentTracker.open_window`), and enforced whatever the main thread does
# meanwhile: a main turn that continues by itself does not extend it (a review
# reproduced 1000 s of waiting under a 600 s grace when it did). A child keeps
# the deadline it got, so the resend of a dropped turn on the same server
# (`subagent_wait.hold_sub_agents`) does not extend it either; the children the
# resend itself starts get its own window. What a shift costs:
# shorter cuts children that were going to finish (a worker's half-made
# edits, a reviewer's findings); longer only delays a caller whose child
# hangs. The `SUB_AGENTS_META` waiting line names it, so `status` does not
# call the silent log a killed process.
SUB_AGENT_GRACE_S = 600.0

# How long interrupted children get to report their aborted turn before they
# are written off as cut: Codex itself gives every thread 10 s to stop when
# its stdin closes (rust-v0.164.0), so waiting longer buys nothing. A child
# that ignores the interrupt costs exactly this, once per cut.
SUB_AGENT_INTERRUPT_S = 10.0

# The `kind` of the `SUB_AGENTS_FOLLOW_UP` line of a dropped turn's resend that
# speaks of its children (`SubAgentTracker.retry_prompt`). The caller's task
# continued, not a turn about the children: it does not use up the one below.
RETRY_TURN = "retry"

# The two turns the wrapper may send the main thread about its children, at
# most ONE per attempt: `DONE_TURN` when every child that outlived the answer
# finished, `RESTART_TURN` when some had to be cut (user decision 2026-10-24:
# "the worker can track it and restart its sub-agent"). Their names are the
# `kind` of the `SUB_AGENTS_FOLLOW_UP` log line.
DONE_TURN = "done"
RESTART_TURN = "restart"

# Both carry the children's results IN THE TEXT rather than trusting the main
# thread's inbox: Codex emits a child's terminal event before it routes the
# result (core/src/session/mod.rs:2522, agent/control/completion.rs), so a
# turn sent on that event may start before the result is queued, and a
# grandchild's result goes to its direct parent only — never to the main
# thread. `{report}` is the worker's report clause, `{children}` the list.
DONE_PROMPT = (
    "The sub-agents below finished only after your final answer, or left a "
    "message you were not sent, so you have not used their results yet; they "
    "are quoted here. Take them into account "
    "and give your COMPLETE final answer again, in the format the task asked "
    "for{report}. Do not start new sub-agents for this.\n\n{children}"
)
RESTART_PROMPT = (
    "Some sub-agents you started were still running when the wrapper's wait "
    "for them ran out, and were interrupted: their work is unfinished, and "
    "the edits they made so far are in the tree. For each interrupted one "
    "below, if its work is still needed, restart it (and wait for it with "
    "`wait_agent` before answering) or finish that work yourself. Then give "
    "your COMPLETE final answer again, in the format the task asked "
    "for{report}. Sub-agents still running when this turn ends are "
    "interrupted without another wait.\n\n{children}"
)

# What the resend of a dropped turn adds to its own text: the children that
# ended with no completed main turn to account for them, and the ones still
# running, each with the time it has left (`{running}`).
RETRY_NEWS_PROMPT = (
    "\nThe sub-agents below ended before this message, and no completed turn "
    "of yours accounts for their results; they are quoted here. Take the "
    "finished ones into account, unless you already have. An interrupted "
    "one's work is unfinished, and the edits it made "
    "so far are in the tree: if that work is still needed, restart it (and "
    "wait for it with `wait_agent` before answering) or finish it yourself."
    "\n\n{children}"
)
RETRY_OPEN_PROMPT = (
    "\nThese sub-agents you started are still running: {running}. Do not start "
    "them again; wait for them with `wait_agent` before answering. The wrapper "
    "interrupts each one when its time is up.\n"
)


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


@dataclass
class _Messages:
    """What a child said in one of its turns."""
    answer: str = ""
    finals: tuple[str, ...] = ()
    commentary: str = ""
    # A late link can interleave another stream even after completion.
    live: list[tuple[int, dict]] = field(default_factory=list)
    snapshot: list[dict] = field(default_factory=list)

    def receive(self, order: int, item: dict) -> None:
        self.live.append((order, item))
        self.observe(item)

    def _final_events(self) -> frozenset[int]:
        """Identify the live occurrence that supplied each distinct final.
        Snapshot-only finals require a match of the complete quote."""
        first = {}
        for order, item in self.live:
            if item.get("phase") == "final_answer":
                first.setdefault(text_of(item).strip(), order)
        if any(part.strip() not in first for part in self.finals):
            return frozenset()
        return frozenset(first[part.strip()] for part in self.finals)

    def observe(self, item: dict) -> None:
        if item.get("type") == "agentMessage":
            if item.get("phase") == "commentary":
                text = text_of(item)
                if text.strip():
                    self.commentary = text
                return
            self.answer, self.finals = select_answer(item, self.answer, self.finals)

    def replay(self, items: list) -> None:
        # Completion can fill gaps before an already streamed final. Use
        # shared messages as anchors and retain live-only messages in order.
        live = self.finals
        progress = self.commentary
        self.finals = ()
        self.snapshot = [item for item in items
                         if isinstance(item, dict) and item.get("type") == "agentMessage"]
        # A draft before a shared message is older than the live answer.
        # Only the unphased suffix after the last anchor can replace it.
        streamed = {text_of(item).strip() for _, item in self.live if not item.get("phase")}
        streamed.discard("")
        anchor = max((i for i, item in enumerate(self.snapshot)
                      if not item.get("phase") and text_of(item).strip() in streamed), default=-1)
        for i, item in enumerate(self.snapshot):
            if not item.get("phase") and i <= anchor:
                continue
            self.observe(item)
        self.commentary = progress or self.commentary
        if live:
            # Anchor the replay to the original spelling of each live final.
            original = {text.strip(): text for text in live}
            self.finals = tuple(original.get(text.strip(), text) for text in self.finals)
            # A live suffix can see a repeated final first. Order shared
            # slots by first occurrence in the replay, keeping live-only slots.
            shared = iter(text for text in self.finals if text in live)
            merged = [next(shared) if text in self.finals else text for text in live]
            before = len(merged)
            for text in reversed(self.finals):
                if text in live:
                    before = merged.index(text)
                else:
                    merged.insert(before, text)
            self.finals = tuple(merged)
            self.answer = "\n\n".join(merged)

    def merge(self, other: _Messages) -> None:
        """Keep both streams when a child becomes identifiable."""
        self.live = sorted(self.live + other.live)
        self.answer = self.commentary = ""
        self.finals = ()
        for _, item in self.live:
            self.observe(item)
        self.replay(self.snapshot + other.snapshot)


# A rootTurnId can identify a child without giving an interrupt address.
# Keep these keys disjoint even if a real thread id equals a turn id.
ChildKey = Union[str, tuple[str]]
# Start numbers are tracker-wide, even across a late thread link.
# Before the first start only the spawning thread identifies the child.
ChildWriter = Union[ChildKey, int]


def _error_text(error: object) -> str:
    detail = error.get("message") if isinstance(error, dict) else error
    return str(detail or "")


@dataclass(frozen=True)
class _Opening:
    order: int
    after: int
    stamp: Optional[tuple[int, int]]
    # Also identifies the drain group for starts between main turns.
    generation: int
    deadline: Optional[float]


@dataclass
class _SpawnDrain:
    opening: int
    cut_after: int
    late: bool
    generation: int
    opened_in: Optional[tuple[int, int]]
    # The anonymous start may already have its own drain before the merge.
    successor_cut_by: Optional[float] = None
    successor_cut_after: int = 0
    successor_late_since: Optional[int] = None
    successor_deadline: Optional[float] = None
    sent: bool = False
    successor_expired: bool = False

    def apply_to(self, result: "_Result") -> None:
        result.late |= self.late
        result.cut |= result.interrupted_after(self.cut_after)
        if result.cut:
            result.maybe_read = False


@dataclass
class _Child:
    thread: str
    path: str = "?"
    # Only the latest start identifies a live turn. A spawn has no start yet.
    turn_id: str = ""
    # Prefer the first directly tagged stream for a preview or a nameless
    # verdict. A named verdict can still select a different stream.
    owner: str = ""
    # Chronology includes nameless starts. Only turn_id supplies an RPC address.
    opened: int = 0
    # Position in the shared stream of starts, messages and ends.
    opened_at: int = 0
    opened_in: Optional[tuple[int, int]] = None
    # A reply can identify the answering main turn after several child
    # starts. Only the latest start per verdict interval matters. An
    # answered start settles cuts strictly before it, even across a late link.
    reopened_in: dict[tuple[int, int], int] = field(default_factory=dict)
    settled: int = 0
    # Only messages with an established owner are consumed. A delayed
    # identity can insert a boundary anywhere in the unassigned stream.
    early: dict[str, list[tuple[int, dict]]] = field(default_factory=dict)
    # Named errors can precede a start or outlive a cut. An untagged
    # error on a nameless start belongs only to that opening.
    errors: dict[Union[str, int], tuple[int, object]] = field(default_factory=dict)
    unassigned: list[tuple[int, dict]] = field(default_factory=list)
    openings: dict[int, int] = field(default_factory=dict)
    # A tagged spawn or displaced start can own a prefix before there
    # is a result to display it. Keep the claim even across replacement.
    claims: dict[str, int] = field(default_factory=dict)
    # A withdrawn timeout still has an address for late events. Keep
    # its stream out of the candidates for a nameless successor.
    displaced: dict[str, "_Result"] = field(default_factory=dict)
    spawn_drain: Optional[_SpawnDrain] = None
    running: bool = False
    # Completed or superseded without a pending cut: a repeated completion says
    # nothing, and a `turn/started` replayed for one opens nothing.
    ended: set[str] = field(default_factory=set)
    files: list[str] = field(default_factory=list)
    # How its turns ended, oldest first.
    results: list["_Result"] = field(default_factory=list)
    # The result of the latest observed spawn or turn. A verdict without
    # a start belongs in history but cannot displace this result.
    observed: Optional["_Result"] = None
    # Keep the prompt's original reference until the late start ends again.
    provisional: Optional["_Result"] = None
    linked_start: Optional[_LinkedStart] = None
    # A nameless start after an owner was identified can introduce a successor.
    pending_start: Optional[_Opening] = None
    # The rest is of the current turn, set when the child (re)opens.
    # `late_since`: it runs on a deadline since the main turn of this number
    # ended — it was open then, or opened while the main thread was idle after
    # it (a grandchild spawned during the wait); None: not late. A child
    # opened inside a main turn belongs to that turn instead: the restart turn
    # resuming a cut child must not see it interrupted at once against the
    # deadline that cut it. `deadline`: the end of the window that was open
    # when it became late, its own from then on. `cut_by`: it was interrupted,
    # and is written off then.
    late_since: Optional[int] = None
    deadline: Optional[float] = None
    cut_by: Optional[float] = None
    # Last result already received when this drain began. A late link
    # cannot turn a failure received before the drain into an interruption.
    cut_after: int = 0
    # A spawn may already have competing tags when its drain begins.
    # Its first named start can identify one of those candidates.
    cut_candidates: frozenset[str] = frozenset()
    interrupt_sent: bool = False

    @property
    def restarted(self) -> bool:
        # A late verdict or identity link can retire a provisional cut.
        last = self.last
        return any(result.cut and result is not last for result in self.results)

    def begin_drain(self, cut_by: float, ends: int) -> None:
        self.cut_by = cut_by
        self.cut_after = ends
        self.cut_candidates = frozenset(self.early) if not self.opened else frozenset()

    def linked_clock(self) -> Optional[_LinkedStart]:
        if self.running:
            return self.linked_start
        if self.observed and self.observed.written_off:
            return self.observed.linked_start
        return None

    def reports(self) -> Iterator[_Report]:
        intervals = self.interval_messages()
        for result in self.results:
            yield _Report(result, intervals.get(result, []))

    def interval_messages(self) -> dict[_Result, list[tuple[int, dict]]]:
        """Partition by original event order, independently of link order.

        Idle output leads into the next start or verdict. A write-off
        previews its stream through the next start, but a verdict can
        close it earlier. A provisional preview shares its result's owner.
        """
        if not self.unassigned:
            return {}
        # The child stands for a live or displaced owner without a result.
        boundaries = {at: ("start", self) for at in self.openings.values()}
        for at in self.claims.values():
            boundaries[at] = ("start", self)
        for result in self.results:
            for part in (result, *result._previews()):
                if part.turn_id in self.claims:
                    boundaries[self.claims[part.turn_id]] = ("start", result)
                if part.opened:
                    boundaries[self.openings[part.opened]] = ("start", result)
                if part.linked_start:
                    boundaries[part.linked_start.at] = ("start", result)
                # A delayed verdict can precede a provisional timeout.
                # Only a write-off before the verdict opened a preview.
                if part.written_off_at and (not result.status or part.written_off_at < result.ended_at):
                    boundaries[part.written_off_at] = ("preview", result)
                if part.status:
                    boundaries[part.ended_at] = ("end", result)
        if self.running:
            preview = self.provisional
            while preview:
                boundaries[preview.written_off_at] = ("preview", self)
                preview = preview.provisional
        items = {}
        active = None
        previewing = False
        seen = set()
        index = 0
        for at, (kind, owner) in sorted(boundaries.items()):
            # A link can retire a drain after its successor already
            # started or even finished. Neither the write-off nor the
            # verdict can reopen a displaced owner's interval.
            # Live previews use the unhashable child itself as their owner.
            if kind != "start" and owner is not self and owner in seen and owner is not active:
                continue
            successor = kind == "end" and previewing
            recipient = owner if successor or active is None else active
            while index < len(self.unassigned) and self.unassigned[index][0] <= at:
                if recipient is not self:
                    items.setdefault(recipient, []).append(self.unassigned[index])
                index += 1
            if kind != "end":
                active = owner
                previewing = kind == "preview"
                if owner is not self:
                    seen.add(owner)
            elif active is owner or successor:
                active = None
                previewing = False
        if active is not None and active is not self:
            items.setdefault(active, []).extend(self.unassigned[index:])
        return items

    def message_owner(self) -> str:
        """Without a direct tag, only a sole candidate can supply an ID."""
        candidates = self.early
        return self.owner or (next(iter(candidates)) if len(candidates) == 1 else "")

    def verdict_owner(self) -> str:
        """Only a sole error from this opening can name an otherwise
        unidentified completion. Never use it to select a message stream."""
        if self.owner or self.early:
            return self.message_owner()
        names = [name for name, (order, _) in self.errors.items()
                 if isinstance(name, str) and name not in self.displaced and order > self.opened_at]
        return names[0] if len(names) == 1 else ""

    def early_messages(self, turn_id: str, *, consume: bool) -> _Messages:
        stream = self.early.pop(turn_id, []) if consume else self.early.get(turn_id, [])
        said = _Messages()
        for order, item in sorted(stream):
            said.receive(order, item)
        return said

    def past(self, turn_id: str) -> bool:
        return (turn_id in self.ended or turn_id in self.displaced
                or any(r.turn_id == turn_id for r in self.results))

    @property
    def last(self) -> Optional["_Result"]:
        """How its last turn ended; None while it runs (or before its first)."""
        if self.running or not self.results:
            return None
        return self.observed or self.results[-1]


@dataclass(frozen=True)
class _Sent:
    """What one prompt said of a result. A copy: the result may change after."""
    cut: bool
    # The message it quoted, "" when there was none; None when it was omitted.
    text: Optional[str]
    # Quoted to its end.
    whole: bool
    verdict: str = ""
    owner: str = ""
    # Individual finals in a complete quote can survive a later identity split.
    finals: frozenset[int] = frozenset()


@dataclass(frozen=True)
class _Quote:
    owner: str
    # Last event before the explicit restart request, if any.
    restart_boundary: Optional[int]


@dataclass
class _LinkedStart:
    """A second address for a live opening, until an earlier start intervenes."""
    order: int
    at: int
    cut_after: Optional[int]
    borrowed_drain: bool = False
    opened_in: Optional[tuple[int, int]] = None
    late_since: Optional[int] = None
    deadline: Optional[float] = None
    own_cut_by: Optional[float] = None
    own_cut_after: int = 0
    expired: bool = False

    @classmethod
    def capture(cls, source: _Child, cut_after: Optional[int]) -> _LinkedStart:
        return cls(source.opened, source.opened_at, cut_after,
                   cut_after is not None and source.cut_by is None,
                   source.opened_in, source.late_since, source.deadline,
                   source.cut_by, source.cut_after, bool(source.last and source.last.written_off))


@dataclass(frozen=True)
class _OwnVerdict:
    """The turn's evidence before borrowing an earlier opening."""
    status: str
    error: str
    error_kind: str
    cut: bool


@dataclass(eq=False)
class _Result:
    """How one turn of a child ended, kept whatever the child does next. What
    an answered prompt said of it (`told`) is compared with what it is NOW, so
    whatever changes afterwards is owed again, and nothing else is:

        event                    a cut without a verdict   any other result
        message of that turn     its text is chosen anew   ignored
        verdict "completed"      finished                  ignored
        any other verdict        cut, its text final       ignored
        prompt answered          told: what it said        the same
        child reopened inside    settled: nothing is owed  the same for a cut;
        a main turn that answers   unless it completes       else unaffected
        ended inside a main      stays owed                the same for a cut; a
        turn that answers                                    finished one is
                                                             `maybe_read`: not
                                                             sent back

    A cut that names no turn becomes provisional when the child's first
    turn starts. Its delivery still counts if that turn is cut again."""
    child: _Child
    # A late identity link can retire an older turn after a newer verdict.
    # Zero means only a verdict was seen. It cannot supersede a live turn.
    opened: int
    # "" when it was written off before its turn was announced.
    turn_id: str
    # A report also includes messages that arrived after the write-off.
    said: _Messages
    # Interrupted, and did not complete by itself.
    cut: bool
    late: bool
    # The main turn it ended inside, by number; None with the main thread idle.
    main_turn: Optional[tuple[int, int]]
    # Which end (or write-off) this was, over all children: prompts quote in
    # this order.
    order: int
    # A late link can establish succession without changing quote order.
    history_order: int = 0
    # A verdict without a start can only identify openings already seen.
    starts_seen: int = 0
    ended_at: int = 0
    # Keep the original boundary when a late verdict updates ended_at.
    written_off_at: int = 0
    # A late link can still identify a start observed before this verdict.
    pending_before_end: Optional[_Opening] = None
    # Preserve the original drain boundary across later restarts.
    cut_after: int = 0
    # The turn's own verdict; "" when it was written off without one.
    status: str = ""
    explicit_status: bool = False
    error: str = ""
    error_kind: str = ""
    told: Optional[_Sent] = None
    # The preview's identity at prompt construction, indexed by the main
    # turn that received it. A failed turn still explains a later start.
    quoted_in: dict[int, _Quote] = field(default_factory=dict)
    # Keep the original prompt reference separate until a late identity
    # link can no longer move it to an earlier start.
    provisional: Optional["_Result"] = None
    # It ended inside a main turn that answered, which may have read it.
    maybe_read: bool = False
    # A superseded start has no verdict to hold this preview. An earlier
    # start identified later can still claim it.
    preview_until: int = 0
    own_verdict: Optional[_OwnVerdict] = None
    linked_start: Optional[_LinkedStart] = None
    # A superseded start can identify a timeout without timing out itself.
    borrowed_cut: bool = False

    def interrupted_after(self, cut_after: int) -> bool:
        return cut_after < self.order and self.status != "completed"

    def apply_errors(self, child: _Child) -> None:
        """Identity can arrive after the verdict. Only earlier diagnostics
        can fill gaps, and only an implicit success can become a failure."""
        self._apply_error(child.errors.pop(self.turn_id, None))
        if self.linked_start:
            self._inherit_opening(child, self.opened, self.linked_start.cut_after)
        else:
            self._apply_error(child.errors.pop(self.opened, None))
        # A late link may identify an opening already written off under
        # another address. A start after that write-off can be a restart.
        started = child.openings.get(self.opened)
        for preview in self._previews():
            if not started or started >= preview.written_off_at:
                break
            self._inherit_opening(child, preview.opened, preview.cut_after)

    def _inherit_opening(self, child: _Child, opened: int, cut_after: Optional[int]) -> None:
        # Opening numbers are unique. Leave the diagnostic at its
        # source until all earlier starts have been identified.
        if not self.own_verdict:
            self.own_verdict = _OwnVerdict(self.status, self.error, self.error_kind, self.cut)
        self._apply_error(child.errors.get(opened))
        if cut_after is not None and self.interrupted_after(cut_after):
            self.cut = True
            self.maybe_read = False

    def _apply_error(self, pending: Optional[tuple[int, object]]) -> None:
        if pending is None or pending[0] >= self.ended_at:
            return
        error = pending[1]
        self.error = self.error or _error_text(error)
        self.error_kind = self.error_kind or error_kind(error)
        if not self.explicit_status:
            self.status = "failed"

    def bind_opening(self, child: _Child) -> None:
        """Compare the opening and verdict, regardless of when the address arrived."""
        self.opened = child.opened
        # A held spawn can already be late when its first start arrives.
        # Only lateness acquired at the end of the verdict's turn is spurious.
        if child.late_since is not None:
            self.late |= not (child.opened_in and self.main_turn
                              and child.opened_in[0] == self.main_turn[0] == child.late_since)

    def close_pending(self) -> None:
        # Even a natural finish can precede the address of a replacement
        # already observed on another stream.
        if self.turn_id == self.child.owner:
            self.pending_before_end = self.child.pending_start
        self.child.pending_start = None

    @property
    def written_off(self) -> bool:
        return self.cut and not self.status

    def _messages(self, items: list[tuple[int, dict]]) -> _Messages:
        said = self.said
        if self.written_off and not self.turn_id and self is self.child.last:
            said = self.child.early_messages(self.child.message_owner(), consume=False)
            said.merge(self.said)
        if self.provisional or items:
            merged = _Messages(live=items)
            for previous in self._previews():
                merged.live.extend(previous.said.live)
            merged.merge(said)
            said = merged
        return said

    def _previews(self) -> Iterator[_Result]:
        previous = self.provisional
        while previous:
            yield previous
            previous = previous.provisional


@dataclass(frozen=True)
class _Preview:
    result: _Result
    # None means the preview occupies its own slot in the child's history.
    attached_to: Optional[Union[_Child, _Result]]


def _find_preview(known: _Child, boundary: int, *, verdict_only: bool) -> Optional[_Preview]:
    """Find the preview preceding a late link without moving it or its quotes."""
    for successor in [known, *known.results]:
        if successor.opened > boundary:
            # Later previews and their quotes stay with the successor.
            parent = successor
            while parent.provisional and parent.provisional.opened > boundary:
                parent = parent.provisional
            if parent.provisional:
                return _Preview(parent.provisional, attached_to=parent)
        elif isinstance(successor, _Result) and boundary < successor.preview_until:
            # A verdict can identify the last opening already seen. A new
            # start can only claim history strictly before its own opening.
            if verdict_only:
                if successor.written_off and not successor.turn_id:
                    return _Preview(successor, attached_to=None)
            elif successor.opened < boundary:
                return _Preview(successor, attached_to=None)
    return None


@dataclass
class _Report:
    """One query's view of a result. A late link can change even old intervals."""
    result: _Result
    items: list[tuple[int, dict]]

    @cached_property
    def messages(self) -> _Messages:
        return self.result._messages(self.items)

    @cached_property
    def text(self) -> str:
        partial = self.result.cut or self.result.status in ("failed", "interrupted")
        return self.messages.answer or (self.messages.commentary if partial else "")

    @cached_property
    def message(self) -> str:
        return self.text.strip()

    @cached_property
    def finals(self) -> frozenset[int]:
        return self.messages._final_events()

    def _quoted_text(self, sent: _Sent) -> bool:
        if sent.text == self.message:
            return True
        return sent.whole and bool(sent.finals) and bool(self.finals) and self.finals <= sent.finals

    def cut_delivery(self, *records: Optional[_Sent]) -> tuple[Optional[_Sent], bool]:
        """A prompt may have announced the cut and quoted its message under
        separate identities. Keep the best actual quote and whether it matches."""
        sent = [record for record in records if record is not None]
        if not sent:
            return None, False
        matches, quote = max(((self._quoted_text(record), record) for record in sent),
                             key=lambda pair: (pair[0], pair[1].whole))
        return (_Sent(any(record.cut for record in sent), quote.text, quote.whole,
                      finals=quote.finals), matches)

    @cached_property
    def delivery(self) -> tuple[Optional[_Sent], bool]:
        result = self.result
        if result.cut and result.provisional:
            return self.cut_delivery(result.told, *(p.told for p in result._previews()))
        sent = result.told
        return sent, sent is not None and self._quoted_text(sent)

    @cached_property
    def end_told(self) -> bool:
        sent, _ = self.delivery
        return (sent is not None and sent.cut == self.result.cut
                and (sent.cut or sent.verdict == _verdict(self.result)))

    @cached_property
    def text_told(self) -> bool:
        return self.delivery[1] or not self.message

    @property
    def fully_told(self) -> bool:
        return self.end_told and self.text_told

    @property
    def told_part(self) -> bool:
        sent, _ = self.delivery
        return self.end_told and sent is not None and not (sent.whole and self.text_told)

    @property
    def owed(self) -> bool:
        """No main turn that answered accounts for it, or for all of it. One
        that ended inside such a turn is quoted to the caller instead
        (`SubAgentTracker.fates`), not sent back."""
        result = self.result
        if result.maybe_read or (result.cut and result.opened < result.child.settled):
            return False
        return not self.fully_told


@dataclass(frozen=True)
class Prompt:
    """A turn to send the main thread; `finished` and `cut` are the paths of
    the children whose results its text delivers."""
    kind: str
    text: str
    finished: list[str]
    cut: list[str]


class SubAgentTracker:
    """Every thread but the main one, keyed by thread id — grandchildren
    included, since a grandchild's spawn and turns are announced on the same
    connection, on its own and its parent's threads.

    What the main thread is owed is kept per RESULT (`_Result`), not per child:
    a result stays owed until a main turn that answered had it in its prompt
    (`main_answered`), saw it end, or restarted the cut child."""

    def __init__(self, earlier: Optional["SubAgentTracker"] = None) -> None:
        self._children: dict[ChildKey, _Child] = {}
        # A follow-up inherits the bill but starts with a fresh child roster.
        # Keep resolved verdicts, including those delivered without an ID.
        self._ended_children: set[tuple[str, str]] = set()
        self._late_before_collision: dict[str, str] = {}
        self._bound_report_verdicts: dict[str, str] = {}
        self._report_starts: set[tuple[str, str]] = set()
        self._child_work = earlier._child_work if earlier else CompletedWork()
        self.usage: dict[ChildKey, dict] = dict(earlier.usage) if earlier else {}
        # Share pending readings with the turn identities across attempts.
        # Binding clears the history even in attempts kept for their outcomes.
        self._pending_usage: dict[str, list[tuple[dict, bool]]] = (
            earlier._pending_usage if earlier else {})
        if earlier:
            self._ended_children.update(earlier._ended_children)
            self._late_before_collision.update(earlier._late_before_collision)
            self._bound_report_verdicts.update(earlier._bound_report_verdicts)
            for child in earlier._children.values():
                # Match _Child.past: a cut can be written off without a verdict.
                past = child.ended.union(child.displaced, (r.turn_id for r in child.results))
                self._ended_children.update((child.thread, name) for name in past if name)
                # Usage can identify a verdict without joining its roster
                # entry. Snapshot that address before the next turn starts.
                if not child.thread:
                    for name in past:
                        if thread := self._child_work.threads.get(name):
                            self._bound_report_verdicts.setdefault(name, thread)
                if child.last:
                    self._ended_children.add((child.thread, ""))
        # An item or parent record can identify a thread before turn/started
        # without claiming the spawn's messages or opening a turn.
        self._linked_threads: dict[str, str] = {}
        # What the prompt sent last says, until its turn has answered.
        self._carried: dict[_Result, _Sent] = {}
        self._carried_in: Optional[int] = None
        self._restart_prompt = False
        self.main_running = False
        self._main_turns = 0
        # The reported answer can predate the current automatic continuation.
        self._verdicts = 0
        self.answer_generation = (0, 0)
        self._ends = 0
        self._starts = 0
        # One clock survives links between independently observed threads.
        self._event_order = 0
        # A checkpoint can outlive an overlapping main turn. Count only
        # newly accepted completions, never replays or interrupt requests.
        self.last_child_completion = 0
        self.last_write_off = 0
        self.last_child_verdict = (0, False, frozenset())
        self._answered: dict[int, int] = {}
        self._answer_from: dict[int, int] = {}
        self._request_starts: set[str] = set()
        self._request_first: Optional[dict[str, int]] = None
        self._request_completed = False
        # When the window of the attempt in progress ends, None until a main
        # turn of it ends with children running (`open_window`).
        self.window: Optional[float] = None
        # (window end, `_Child.late_since`) -> when the children interrupted at
        # that end are written off (`interrupt_overdue`).
        self._drains: dict[tuple[float, Optional[int]], float] = {}

    def _child(self, thread: ChildKey) -> _Child:
        address = thread if isinstance(thread, str) else ""
        return self._children.setdefault(thread, _Child(address))

    def _retire_drain(self, child: _Child, turn_id: str) -> None:
        if child.running and child.cut_by is not None and (
                child.opened or turn_id not in child.cut_candidates):
            self._end(child, child.owner)
        elif (child.running and child.provisional and child.provisional.opened
              and child.opened_at < child.provisional.written_off_at):
            # This start identified a drain already written off before
            # the link. Its successor must still leave room for a verdict.
            result = self._end(child, child.owner)
            result.cut = result.borrowed_cut = True

    @staticmethod
    def _restore_history(child: _Child, result: _Result, preview_until: int = 0) -> None:
        """An earlier result discovered after its successor opened."""
        result.child = child
        result.preview_until = preview_until
        child.results.append(result)

    def _confirm_start(self, child: _Child, start: _Opening) -> None:
        child.openings[start.order] = start.after
        child.opened = start.order
        child.opened_at = start.after
        child.opened_in = start.stamp
        # Proof can arrive on either side of the main answer.
        if self._covered(start.stamp):
            child.settled = max(child.settled, start.order)
        elif start.stamp is not None:
            child.reopened_in[start.stamp] = start.order

    @staticmethod
    def _pending_for_open(child: _Child, turn_id: str, opened_in: Optional[tuple[int, int]],
                          source: Optional[_Child], *, superseded: bool, verdict: bool) -> Optional[_Opening]:
        # Retiring the old owner (here or by timeout) leaves the nameless
        # start available for a different owner to confirm.
        pending = child.pending_start if child.running or superseded else None
        if not pending or verdict or not child.last or not opened_in:
            return pending
        # A named start in the requested restart can be fresh. A verdict
        # alone only identifies a start, as does a tag seen before the request.
        quote = child.last.quoted_in.get(opened_in[0])
        boundary = quote.restart_boundary if quote else None
        if boundary is None or pending.after > boundary:
            return pending
        # Linking a completed turn finds its tagged stream in the result.
        stream = source.last.said.live if source and source.last else ()
        if any(order <= boundary for items in (child.early.get(turn_id, ()), stream)
               for order, _ in items):
            return pending
        return None

    def _set_opening_clock(self, child: _Child, pending: Optional[_Opening]) -> None:
        # A replacement belongs to the generation that saw its start, even
        # if its owner is still running or no deadline has been set yet.
        generation = pending.generation if pending else self._main_turns
        inside = self.main_running and generation == self._main_turns
        child.late_since = None if inside else generation
        child.deadline = pending.deadline if pending else (None if inside else self.window)

    def _open(self, child: _Child, turn_id: str, *, source: Optional[_Child] = None,
              spawn: bool = False, verdict: bool = False) -> None:
        superseded = bool(child.owner and turn_id and turn_id != child.owner)
        opened_in = source.opened_in if source else self._main_turn()
        pending = self._pending_for_open(child, turn_id, opened_in, source,
                                         superseded=superseded, verdict=verdict)
        if superseded:
            self._retire_drain(child, turn_id)
        # A spawn has no start yet. Once live, only a different owner
        # proves succession. Naming a turn cannot change when it began.
        new_start = not child.running or not child.opened or superseded
        if new_start:
            child.linked_start = None
        elif source and not child.owner and child.opened < source.opened:
            child.linked_start = _LinkedStart.capture(
                source, child.cut_after if child.cut_by is not None else None)
        tentative = not turn_id and bool(child.owner)
        if (new_start or tentative) and not (source or spawn or pending):
            self._starts += 1
            self._event_order += 1
        opened = source.opened if source else self._starts
        opened_at = source.opened_at if source else self._event_order
        if pending and pending.order > opened:
            pending = None
        if child.running and not child.opened:
            if child.cut_by is not None:
                # This start might identify the interrupted spawn itself. Only
                # an earlier verdict proves the drain belonged to a predecessor.
                drain = _SpawnDrain(opened, child.cut_after,
                                    child.late_since is not None, self._main_turns, opened_in)
                if source:
                    drain.successor_cut_by = source.cut_by
                    drain.successor_cut_after = source.cut_after
                    drain.successor_late_since = source.late_since
                    drain.successor_deadline = source.deadline
                    drain.successor_expired = bool(source.last and source.last.written_off)
                child.spawn_drain = drain
        if not child.running:
            last = child.last
            if last is not None and last.written_off and not last.turn_id:
                # A start inside the restart prompt may be the requested
                # replacement. Only an earlier matching tag identifies it.
                quote = last.quoted_in.get(opened_in[0]) if opened_in else None
                # Even after a failed prompt, a different turn cannot take
                # its tagged quote. A nameless start may be a replacement,
                # so keep waiting for it even if the quoted owner finishes.
                if quote is None:
                    quote = next((q for q in last.quoted_in.values() if q.owner), None)
                quoted = quote.owner if quote else None
                identified = turn_id and (turn_id == quoted or turn_id in child.cut_candidates)
                if quoted is not None and not identified:
                    # Keep the predecessor owed until the restart answers.
                    last.said = child.early_messages(quoted, consume=True)
                    last.turn_id = quoted
                    if not quoted:
                        last.preview_until = opened
                else:
                    child.results.remove(last)
                    child.provisional = last
                    child.observed = None
                    last = None
            if last is not None:
                child.owner = ""
                if last.cut and source and source.results:
                    self._place_after(last, source.results[0])
            child.cut_by = None
        elif superseded:
            if child.provisional:
                # A live turn with no verdict cannot carry its predecessor's
                # preview into the next turn. Restore the original history.
                self._restore_history(child, child.provisional, child.opened)
                child.provisional = None
            child.ended.add(child.owner)
            child.errors.pop(child.owner, None)
            child.early.pop(child.owner, None)
        # Even a sole message tag can be stale. Until a start is observed
        # the first name inherits the held spawn's clock. An active drain
        # has its own candidate snapshot, handled by _retire_drain above.
        fresh = not child.running or (superseded and bool(child.opened))
        if fresh:
            self._set_opening_clock(child, pending)
        if not child.running or superseded:
            child.interrupt_sent = False
        if source:
            # Keep the anonymous turn's clock, including any drain already
            # underway. A spawn can have an earlier deadline of its own.
            if (fresh and not pending) or (source.deadline is not None and (
                    child.deadline is None or source.deadline < child.deadline)):
                child.late_since = source.late_since
                child.deadline = source.deadline
            if source.cut_by is not None and (
                    child.cut_by is None or source.cut_by < child.cut_by):
                child.begin_drain(source.cut_by, source.cut_after)
        # Either stream can announce the replacement first. Keep its
        # message boundary and main-turn stamp together through the link.
        start = pending or _Opening(opened, opened_at, opened_in, self._main_turns,
                                    None if self.main_running else self.window)
        if spawn:
            child.opened_in = opened_in
        elif new_start:
            self._confirm_start(child, start)
        child.pending_start = start if not turn_id and child.owner else None
        child.turn_id = turn_id
        child.owner = turn_id or child.owner
        child.running = True

    def _end(self, child: _Child, turn_id: Optional[str] = None, *, verdict: bool = False) -> _Result:
        """The child's current turn is over: a cut if it was interrupted, until
        a verdict says that it completed."""
        child.running = False
        # Only a write-off without an owner still needs a reversible preview.
        tentative = turn_id is None and not child.owner
        turn_id = turn_id or child.owner
        said = _Messages() if tentative else child.early_messages(turn_id, consume=True)
        self._ends += 1
        self._event_order += 1
        child.results.append(_Result(
            child, child.opened, turn_id, said, cut=child.cut_by is not None,
            late=child.late_since is not None, main_turn=self._main_turn(),
            order=self._ends, cut_after=child.cut_after, ended_at=self._event_order,
            written_off_at=0 if verdict else self._event_order))
        child.observed = child.results[-1]
        child.observed.linked_start, child.linked_start = child.linked_start, None
        child.observed.provisional = child.provisional
        child.provisional = None
        return child.observed

    def _inherit_delivery(self, provisional: Optional[_Result], result: _Result) -> None:
        if provisional is None:
            return
        sent = self._carried.pop(provisional, None)
        if result.cut and (sent or provisional.told or result.told or result in self._carried):
            report = _Report(result, result.child.interval_messages().get(result, []))
            result.told, _ = report.cut_delivery(result.told, provisional.told)
            # An in-flight quote counts only if this main turn answers.
            carried = self._carried.get(result)
            if sent or carried:
                delivery, _ = report.cut_delivery(carried, sent, result.told)
                assert delivery is not None
                self._carried[result] = delivery

    def _main_turn(self) -> Optional[tuple[int, int]]:
        return (self._main_turns, self._verdicts) if self.main_running else None

    def verdict_boundary(self) -> tuple[int, int]:
        """Split child accounting at every candidate verdict, without
        ending a running turn until the reply identifies its owner."""
        boundary = self._main_turns, self._verdicts
        self._verdicts += 1
        return boundary

    def _covered(self, stamp: Optional[tuple[int, int]]) -> bool:
        return (stamp is not None and self._answer_from.get(stamp[0], 0)
                <= stamp[1] <= self._answered.get(stamp[0], -1))

    def _request_sent(self) -> None:
        self._request_first = {}
        self._request_starts.clear()
        self._request_completed = False

    def _request_event(self, turn_id: str, *, started: bool = False, ended: bool = False) -> None:
        """An announced automatic turn can finish while turn/start is pending.
        After that, only positive evidence of the requested turn can put
        children inside it. A replayed verdict alone establishes no gap."""
        first = self._request_first
        if first is None or not turn_id:
            return
        if turn_id not in first:
            if self._request_completed:
                self.verdict_boundary()
            first[turn_id] = self._verdicts if self._request_completed else 0
        if started:
            self._request_starts.add(turn_id)
        if ended and turn_id in self._request_starts:
            self._request_completed = True

    def _request_answered(self, turn_id: str) -> None:
        self._request_event(turn_id)
        if self._request_first is not None:
            self._answer_from[self._main_turns] = self._request_first.get(turn_id, 0)
            self._request_first = None

    def _written_off(self, child: _Child, turn_id: str) -> Optional[_Result]:
        """The cut without a verdict that an event of turn `turn_id` is about;
        an event or a cut that names no turn is of the child's last one."""
        return next((result for result in child.results if result.written_off
                     and (turn_id and result.turn_id == turn_id or result is child.last
                          and not (turn_id and result.turn_id))), None)

    # --- events

    def identity_record(self, message: dict) -> bool:
        """Parent links remain useful after the parent's answer is final."""
        item = completed_item(message)
        if item and activity_turn(item):
            self.on_record(item)
            return True
        return False

    def _note_thread(self, thread: str, name: str) -> None:
        # A collision makes future anonymous readings ambiguous. Preserve
        # the known address of a closed bill before note_thread clears it.
        prior = self._child_work.threads.get(name)
        if thread and prior and prior != thread and self.usage_late(prior, name):
            self._late_before_collision[name] = prior
        if self._child_work.note_thread(thread, name):
            self.usage.pop((name,), None)
            # Each snapshot must respect the bill at binding. _apply_usage
            # replaces dictionaries, so live resets never move this floor.
            floor = self.usage.get(thread, {})
            for reading, late in self._pending_usage.pop(name, ()):
                if not self._stale_usage(floor, reading):
                    self._apply_usage(thread, reading, late=late)

    @staticmethod
    def _stale_usage(prior: dict, reading: dict) -> bool:
        return any(value < prior.get(field, 0) for field, value in reading.items())

    def _apply_usage(self, key: ChildKey, reading: dict, *, late: bool) -> None:
        prior = self.usage.get(key, {})
        if isinstance(key, tuple) and key[0] and key[0] not in self._child_work.threads:
            # The provisional total can hide a decrease in an earlier snapshot.
            # Keep sparse fields and delivery order until the address is known.
            self._pending_usage.setdefault(key[0], []).append((reading, late))
        if not late or not self._stale_usage(prior, reading):
            self.usage[key] = {**prior, **reading}

    def _bind_report_verdict(self, thread: str, name: str) -> None:
        # Usage can name a new turn before its anonymous start joins the
        # roster. Until then it cannot prove who owned the old verdict.
        if (thread and name and ("", name) in self._ended_children
                and ("", name) not in self._report_starts
                and (thread, name) not in self._report_starts):
            self._bound_report_verdicts.setdefault(name, thread)

    def observe_usage(self, message: dict, *, late: bool = False) -> None:
        thread = codex_app_event_thread(message)
        name = event_turn_id(message.get("params"))
        if name is None:
            return
        self._note_thread(thread, name)
        self._bind_report_verdict(thread, name)
        reading = codex_app_token_usage(message, sparse=True)
        if reading:
            key = thread or self._child_work.threads.get(name) or (name,)
            self._apply_usage(key, reading, late=late or self.usage_late(thread, name))

    def usage_late(self, thread: str, name: str) -> bool:
        thread = thread or self._child_work.threads.get(name, "")
        child = self._children.get(thread)
        inherited = (thread, name) in self._ended_children
        if not name:
            # An identity record alone cannot reopen an inherited bill.
            if child and child.running and child.opened:
                return False
            return inherited or (child is not None and child.last is not None)
        if inherited or (child and child.past(name)):
            return True
        if child and child.running and child.turn_id == name:
            return False
        if thread and self._child_work.threads.get(name) == "":
            return self._late_before_collision.get(name) == thread
        # A reading can be the only event carrying the thread ID.
        # Consult the anonymous verdict without changing the roster.
        anonymous = self._children.get((name,))
        return ("", name) in self._ended_children or (
            anonymous is not None and anonymous.past(name))

    def on_child_message(self, message: dict) -> bool:
        """A notification already classified as a child's, including records
        of grandchildren on their parent's thread. Return whether work repeated."""
        thread = codex_app_event_thread(message)
        turn_id = event_turn_id(message.get("params"))
        if turn_id is None:
            return False
        if message.get("method") == N_TOKEN_USAGE:
            self.observe_usage(message)
            return False
        self._note_thread(thread, turn_id)
        params = message.get("params") or {}
        item = completed_item(message)
        if thread and turn_id and message.get("method") == N_ITEM_STARTED:
            # The envelope gives the address even before a long MCP call
            # returns. Only join an existing turn, never claim a message.
            self._linked_threads.setdefault(turn_id, thread)
            self._turn_key(thread, turn_id)
        if item:
            if thread and turn_id and item.get("type") in ("fileChange", "commandExecution"):
                self._linked_threads.setdefault(turn_id, thread)
            self.on_record(item)
            # A replay can still link an anonymous turn to its thread.
            key = self._turn_key(thread, turn_id)
            if self._child_work.replay(message, item, child=True):
                return True
            self.on_item(key, turn_id, item)
        elif message.get("method") in (N_TURN_STARTED, N_TURN_COMPLETED, N_ERROR):
            if not thread and not turn_id:
                return False
            if message["method"] == N_ERROR and params.get("willRetry"):
                return False
            key = self._turn_key(thread, turn_id)
            if message["method"] == N_ERROR:
                child = self._child(key)
                if not turn_id:
                    if not child.running or not child.opened or child.pending_start:
                        return False
                    turn_id = child.turn_id
                if turn_id not in child.ended:
                    self._event_order += 1
                    child.errors.setdefault(turn_id or child.opened,
                                            (self._event_order, params.get("error") or params))
            elif message["method"] == N_TURN_STARTED:
                self.on_turn_started(key, turn_id)
            else:
                turn = codex_app_turn_payload(params)
                self.on_turn_completed(key, {**turn, "id": turn_id})
        return False

    def _turn_key(self, thread: str, turn_id: str) -> ChildKey:
        # A spawn alone proves no association, even with only one open
        # spawn: the anonymous turn could be another child's restart.
        anonymous = (turn_id,)
        if not thread:
            if self._child_work.threads.get(turn_id) == "":
                return anonymous
            for key, child in self._children.items():
                if (child.turn_id == turn_id or child.past(turn_id) or turn_id in child.early
                        or (turn_id and child.running and child.owner == turn_id)):
                    return key
            linked = self._linked_threads.get(turn_id)
            if linked:
                return linked
            candidates = [key for key, child in self._children.items() if turn_id in child.errors]
            return candidates[0] if len(candidates) == 1 else anonymous
        if turn_id and anonymous in self._children and self._child_work.threads.get(turn_id) != "":
            if ("", turn_id) in self._report_starts:
                self._report_starts.remove(("", turn_id))
                self._report_starts.add((thread, turn_id))
            child = self._children.pop(anonymous)
            known = self._children.get(thread)
            if known is None:
                self._children[thread] = child
                child.thread = thread
            elif not known.past(turn_id):
                self._join(known, child, turn_id)
        return thread

    def _detach_preview(self, known: _Child, candidate: _Preview) -> None:
        parent = candidate.attached_to
        if parent is None:
            known.results.remove(candidate.result)
            return
        parent.provisional = None
        if isinstance(parent, _Child):
            return
        if parent.written_off and parent.borrowed_cut:
            # This start had no timeout of its own. The earlier start
            # takes the cut, and the displaced turn stays superseded.
            self._inherit_delivery(parent, candidate.result)
            if parent.written_off_at:
                # Linked before its successor, so it already owned a stream.
                self._undo_timeout(known, parent)
            else:
                known.ended.add(parent.turn_id)
                known.results.remove(parent)
        else:
            self._restore_verdict(parent)

    def _restore_verdict(self, parent: _Result) -> None:
        if own := parent.own_verdict:
            parent.status, parent.error, parent.error_kind = own.status, own.error, own.error_kind
            parent.cut = own.cut and own.status != "completed"
            parent.maybe_read = not parent.cut and self._covered(parent.main_turn)
            parent.own_verdict = None

    def _split_start(self, known: _Child, child: _Child) -> None:
        """Give the earlier linked turn first claim on a live opening."""
        for later in [known, *known.results]:
            start = later.linked_start
            if not start or not later.opened < child.opened < start.order:
                continue
            original = later.opened
            current = known.opened == later.opened
            if current:
                known.opened, known.opened_at = start.order, start.at
                known.opened_in = start.opened_in
                known.late_since, known.deadline = start.late_since, start.deadline
            known.openings[start.order] = start.at
            if child.running and (child.cut_by is not None or start.cut_after is not None):
                earlier = self._end(child)
                if child.cut_by is None:
                    earlier.cut = earlier.borrowed_cut = True
            if child.last:
                child.last.linked_start = _LinkedStart.capture(child, start.cut_after)
                child.last.opened = original
                child.last.provisional, later.provisional = later.provisional, None
                if child.last.status:
                    child.last.apply_errors(known)
            later.opened = start.order
            later.linked_start = None
            if isinstance(later, _Result):
                later.late = start.late_since is not None
                if later.written_off and (start.borrowed_drain or (
                        current and start.own_cut_by is not None and not start.expired)):
                    self._undo_timeout(known, later)
                else:
                    self._restore_verdict(later)
            if current and (start.borrowed_drain or start.own_cut_by is not None):
                known.cut_by, known.cut_after = start.own_cut_by, start.own_cut_after
            break

    def _undo_timeout(self, child: _Child, result: _Result) -> None:
        """Withdraw an inherited timeout without reopening over a successor."""
        self._carried.pop(result, None)
        child.results.remove(result)
        if child.observed is result:
            child.observed = None
        if child.opened == result.opened:
            if result.said.live:
                child.early.setdefault(result.turn_id, []).extend(result.said.live)
            child.running = True
            child.cut_by = None
        else:
            result.cut = False
            result.written_off_at = 0
            child.displaced[result.turn_id] = result

    def _join_preview(self, known: _Child, child: _Child, turn_id: str, candidate: _Preview) -> None:
        """Bind the earlier start to its preview or preserve the cut in history."""
        preview = candidate.result
        if child.running:
            # A start first seen during the drain has no interrupt
            # of its own. Its late verdict can still resolve the cut
            # on the thread that was written off before the link.
            if (preview.opened and preview.written_off
                    and not preview.turn_id
                    and child.opened_at < preview.written_off_at):
                # Keep both opening boundaries on the same report.
                # A still earlier link can move the preview again.
                bound = _Result(known, child.opened, turn_id, _Messages(), cut=True,
                                late=preview.late, main_turn=preview.main_turn,
                                order=preview.order, cut_after=preview.cut_after, borrowed_cut=True)
                self._replay_early(child, turn_id, bound)
                child.results.append(bound)
                child.running = False
                child.observed = bound
            else:
                known.ended.add(child.turn_id)
        # A start inside the restart prompt is a replacement.
        inside = child.opened_in and child.opened_in[0] in preview.quoted_in
        if child.last and (candidate.attached_to is not None or not inside):
            self._detach_preview(known, candidate)
            child.last.provisional = preview
            if child.last.status:
                child.last.apply_errors(known)
        elif candidate.attached_to is None:
            preview.preview_until = child.opened
        else:
            # A superseded live turn has no verdict to carry
            # the earlier cut. Keep it in its own history slot.
            self._detach_preview(known, candidate)
            self._restore_history(known, preview, child.opened)

    def _join(self, known: _Child, child: _Child, turn_id: str) -> None:
        """Only the thread address was missing. Keep the original result
        objects: an in-flight prompt may already refer to them."""
        known.files.extend(child.files)
        known.errors.update(child.errors)
        # A verdict alone may have identified the spawn provisionally.
        # An earlier event gets first claim, just as if linked immediately.
        first = child.opened_at or (child.last.ended_at if child.last else 0)
        if first:
            last = known.last
            if (last and last.pending_before_end
                    and last.pending_before_end.after < first < last.ended_at):
                known.pending_start = last.pending_before_end
            for later in known.results:
                preview = later.provisional
                if (preview and not later.opened and first < later.ended_at
                        and not preview.opened and not preview.turn_id):
                    later.provisional = None
                    later.cut = False
                    self._restore_history(known, preview, known.opened)
                    if known.observed is later:
                        known.observed = preview
                    break
        if child.opened:
            self._split_start(known, child)
        older = bool(child.opened and known.opened > child.opened)
        if not older:
            for tag, items in child.early.items():
                known.early.setdefault(tag, []).extend(items)
        if (child.last and child.last.status and known.running and not known.opened
                and known.owner != turn_id and known.claims.get(known.owner, 0) > child.last.ended_at):
            known.owner = ""
        if not child.opened:
            # A verdict alone cannot open a turn. It can identify a spawn
            # or confirm a successor's earlier nameless start.
            if child.results:
                result, = child.results
                self._join_unstarted(known, result, turn_id)
            return
        if not older:
            self._open(known, turn_id, source=child)
            if child.results:
                known.running = False
                result = child.results[-1]
                known.observed = result
                result.bind_opening(known)
                result.linked_start, known.linked_start = known.linked_start, None
                result.provisional = known.provisional
                known.provisional = None
                if result.status:
                    result.apply_errors(known)
                    if known.cut_by is not None and result.interrupted_after(known.cut_after):
                        result.cut = True
                        result.maybe_read = False
                if known.spawn_drain and known.spawn_drain.opening == result.opened:
                    known.spawn_drain.apply_to(result)
                self._replay_early(known, turn_id, result)
        elif child.cut_by is not None and child.running:
            self._end(child)
        if older:
            if (child.last and child.last.status and known.spawn_drain
                    and child.last.starts_seen < known.spawn_drain.opening):
                self._reclaim_drain(known, child.last, known.spawn_drain)
            known.openings.update(child.openings)
            candidate = _find_preview(known, child.opened, verdict_only=False)
            if candidate:
                self._join_preview(known, child, turn_id, candidate)
            elif child.running:
                known.ended.add(child.turn_id)
        # A name added to an existing live start supplied no new opening.
        if older or known.opened == child.opened:
            known.settled = max(known.settled, child.settled)
            for stamp, start in child.reopened_in.items():
                known.reopened_in[stamp] = max(known.reopened_in.get(stamp, 0), start)
        known.ended.update(child.ended)
        for result in child.results:
            if older:
                self._restore_history(known, result)
            else:
                result.child = known
                known.results.append(result)
        self._order_history(known)

    def _reclaim_drain(self, known: _Child, result: _Result, drain: _SpawnDrain) -> None:
        known.spawn_drain = None
        drain.apply_to(result)
        # A dispatched interrupt also belongs to the addressed turn.
        if drain.sent and drain.successor_cut_by is None:
            return
        current = known.opened == drain.opening
        if current:
            known.cut_by = drain.successor_cut_by
            known.cut_after = drain.successor_cut_after
            known.cut_candidates = frozenset()
            inside = known.opened_in and self._main_turns == drain.generation and self.main_running
            known.late_since = None if inside else drain.generation
            known.deadline = None if inside else self.window
            if drain.successor_late_since is not None:
                known.late_since = drain.successor_late_since
                known.deadline = drain.successor_deadline
        last = next((r for r in known.results if r.opened == drain.opening), None)
        if last:
            if last.written_off:
                if not current or drain.successor_expired:
                    return
                self._undo_timeout(known, last)
                known.cut_by = drain.successor_cut_by
            elif drain.successor_cut_by is None:
                last.cut = False
                last.late = not (drain.opened_in and last.main_turn
                                 and last.main_turn[0] == drain.opened_in[0])
                last.maybe_read = self._covered(last.main_turn)

    def _reclaim_spawn(self, known: _Child, result: _Result) -> None:
        """Recover only the spawn's stream, leaving the successor live or finished."""
        if known.spawn_drain and result.starts_seen < known.spawn_drain.opening:
            self._reclaim_drain(known, result, known.spawn_drain)
        candidate = _find_preview(known, result.starts_seen, verdict_only=True)
        if candidate is None:
            return
        preview = candidate.result
        self._detach_preview(known, candidate)
        result.opened = preview.opened
        result.apply_errors(known)
        result.late |= preview.late
        result.cut = result.interrupted_after(preview.cut_after)
        if result.cut:
            result.maybe_read = False
        self._resolve_preview(preview, result)

    def _resolve_preview(self, preview: _Result, result: _Result) -> None:
        if not preview.opened and not preview.turn_id:
            # Keep the original prompt reference until the first event
            # on this thread is known, including verdict-only turns.
            result.provisional = preview
            return
        preview.said.merge(result.said)
        result.said = preview.said
        result.written_off_at = preview.written_off_at
        result.provisional = preview.provisional
        self._inherit_delivery(preview, result)

    def _join_unstarted(self, known: _Child, result: _Result, turn_id: str) -> None:
        provisional = self._written_off(known, turn_id)
        # Linking later cannot make an earlier verdict evidence for a
        # nameless successor. A matching owner can still finish its own turn.
        opening = provisional.opened if provisional else known.opened
        if known.pending_start and turn_id != known.owner:
            opening = known.pending_start.order
        if opening > result.starts_seen:
            self._reclaim_spawn(known, result)
            self._restore_history(known, result)
            known.ended.add(turn_id)
            self._order_history(known)
            return
        resolved = provisional is not None or self._resolve_running(known, turn_id)
        if resolved:
            result.bind_opening(known)
            if provisional:
                result.opened = provisional.opened
            result.apply_errors(known)
            known.running = False
            known.turn_id = turn_id
            self._replay_early(known, turn_id, result)
            result.cut = known.cut_by is not None and result.interrupted_after(known.cut_after)
            if result.cut:
                result.maybe_read = False
            if provisional:
                result.child = known
                known.results[known.results.index(provisional)] = result
                self._resolve_preview(provisional, result)
                if known.observed is provisional:
                    known.observed = result
                    result.close_pending()
            else:
                result.provisional = known.provisional
                known.provisional = None
        if not provisional:
            self._append_verdict(known, result, resolved=resolved)
        known.ended.add(turn_id)
        self._order_history(known)

    @staticmethod
    def _place_after(predecessor: _Result, replacement: _Result) -> None:
        """A delayed link can retire the predecessor after its replacement finished."""
        # Stable history sort keeps the already recorded predecessor first.
        replacement.history_order = max(predecessor.history_order or predecessor.order,
                                        replacement.order)

    def _append_verdict(self, child: _Child, result: _Result, *, resolved: bool = False) -> None:
        """A replacement can finish before its named start is observed."""
        last = child.last
        # Only a nameless start can be resolved by a different turn's
        # verdict alone. A named drain keeps its place across a late link.
        if last and last.cut and (resolved or (
                child.pending_start and result.order > child.cut_after)):
            if not resolved:
                result.late |= child.late_since is not None
            resolved = True
            self._place_after(last, result)
        if resolved:
            child.observed = result
            child.pending_start = None
        result.child = child
        child.results.append(result)

    @staticmethod
    def _order_history(child: _Child) -> None:
        # Keep verdict-only slots in arrival order. For observed starts,
        # a late link may have written off an earlier turn out of order.
        history = sorted(child.results, key=lambda result: result.history_order or result.order)
        started = iter(sorted((r for r in history if r.opened), key=lambda r: r.opened))
        child.results = [next(started) if r.opened else r for r in history]

    def on_record(self, item: dict) -> None:
        """A parent's `subAgentActivity` record (on the parent's thread).

        `started` opens the child: its `turn/started` may not have arrived
        yet. The other kinds close nothing: `interrupted` is an interrupt
        SUBMITTED, not one carried out, and `completed` (id
        `subagent-completed-<turnId>`) duplicates the child's own
        `turn/completed`, the one signal sent whatever the turn's status."""
        if item.get("type") != "subAgentActivity":
            return
        thread = str(item.get("agentThreadId") or "")
        if not thread:
            return
        if item.get("kind") != "started":
            # A duplicate can supply identity, never the verdict itself.
            if turn_id := activity_turn(item):
                self._note_thread(thread, turn_id)
                self._linked_threads[turn_id] = thread
                self._turn_key(thread, turn_id)
                child = self._child(thread)
                # A completed activity can identify the old verdict even
                # after another child has started with the same ID.
                self._bind_report_verdict(thread, turn_id)
                if child.path == "?":
                    child.path = str(item.get("agentPath") or "?")
            return
        child = self._child(thread)
        child.path = str(item.get("agentPath") or child.path)
        if not (child.running or child.results or child.ended):
            self._open(child, "", spawn=True)

    def on_turn_started(self, thread: ChildKey, turn_id: str) -> None:
        child = self._child(thread)
        if turn_id and ("", turn_id) in self._ended_children:
            self._report_starts.add((child.thread, turn_id))
        if turn_id and child.past(turn_id):
            return
        self._open(child, turn_id)

    @staticmethod
    def _replay_early(child: _Child, turn_id: str, result: _Result) -> None:
        if child.early:
            said = child.early_messages(turn_id, consume=True)
            said.merge(result.said)
            result.said = said

    def _resolve_running(self, child: _Child, turn_id: str) -> bool:
        """Can this verdict close the live turn? Retire a superseded drain first."""
        if (child.pending_start and (child.cut_by is not None or not child.running)
                and turn_id and turn_id != child.owner):
            # A late link can restore the replacement's opening after the
            # owner finished. Consume it here, before another turn starts.
            self._open(child, turn_id, verdict=True)
            return True
        if not child.running or child.turn_id not in ("", turn_id):
            return False
        if turn_id and child.owner and turn_id != child.owner:
            # Only a nameless start can introduce a replacement.
            if not child.pending_start:
                return False
            child.claims.setdefault(child.owner, child.opened_at)
            self._set_opening_clock(child, child.pending_start)
            self._confirm_start(child, child.pending_start)
        return child.running

    def on_turn_completed(self, thread: ChildKey, turn: dict) -> None:
        """Keep unseen verdicts in history. A superseded or repeated
        verdict cannot change an answer or retire another turn."""
        child = self._child(thread)
        turn_id = str(turn.get("id") or "")
        if turn_id and turn_id in child.ended:
            return
        result = child.displaced.pop(turn_id, None)
        if result is not None:
            child.results.append(result)
            self._order_history(child)
        else:
            result = self._written_off(child, turn_id)
        if result and not result.opened and not result.turn_id:
            preview = result
            self._ends += 1
            result = _Result(child, 0, turn_id, _Messages(), cut=preview.cut,
                             late=preview.late, main_turn=self._main_turn(), order=self._ends,
                             provisional=preview)
            child.results[child.results.index(preview)] = result
            child.observed = result
        if result is None and self._resolve_running(child, turn_id):
            result = self._end(child, turn_id or child.verdict_owner(), verdict=True)
        else:
            if result is None:
                if not turn_id:
                    return
                self._ends += 1
                result = _Result(child, 0, turn_id, _Messages(),
                                 cut=False, late=not self.main_running,
                                 main_turn=self._main_turn(), order=self._ends)
                self._append_verdict(child, result)
            result.main_turn = self._main_turn()
            result.turn_id = turn_id or result.turn_id or child.verdict_owner()
            self._replay_early(child, result.turn_id, result)
            self._event_order += 1
            result.ended_at = self._event_order
        if result.turn_id:
            child.ended.add(result.turn_id)
        verdict = codex_app_verdict({"turn": turn}, child=True)
        error = turn.get("error")
        result.said.replay(verdict.get("items") or [])
        result.status = str(verdict["status"])
        result.explicit_status = bool(turn.get("status"))
        result.error = _error_text(error)
        result.error_kind = error_kind(error)
        if result.borrowed_cut or (result.linked_start and result.linked_start.borrowed_drain):
            result.cut = False
        result.apply_errors(child)
        result.starts_seen = self._starts
        if result is child.last:
            result.close_pending()
        result.cut = result.cut and result.status != "completed"
        if not self._inherited_completion(result):
            completed = result.status == "completed"
            openings: set[ChildWriter] = {result.opened or thread}
            # A spawn may have been observed before its first turn/started.
            # A later turn on the same thread cannot claim that interval.
            if (result.opened and child.results[0] is result
                    and result.opened == min(child.openings, default=0)):
                openings.add(thread)
            self.last_child_verdict = (self._event_order, completed and not result.error,
                                       frozenset(openings))
            if completed:
                self.last_child_completion = self._event_order

    def _inherited_completion(self, result: _Result) -> bool:
        # A follow-up can hear an earlier verdict on a fresh roster.
        # It cannot confirm a write since this attempt's checkpoint.
        name = result.turn_id
        thread = result.child.thread or self._child_work.threads.get(name, "")
        if not name:
            return not result.opened and (thread, "") in self._ended_children
        owner = self._bound_report_verdicts.get(name)
        # Replaying a known pair may include its start as well as its end.
        if thread and ((thread, name) in self._ended_children or owner == thread):
            return True
        # An explicit start cannot identify an anonymous predecessor.
        # Preserve a possible new report when ownership is ambiguous.
        if owner or result.opened or ("", name) not in self._ended_children:
            return False
        return self._child_work.threads.get(name) != ""

    def on_item(self, thread: ChildKey, turn_id: str, item: dict) -> None:
        """A completed item on a child's own thread (`turn_id` as the event
        declares it, "" when it does not): a message is its current turn's
        answer or that of one written off (`_Result`); every edit counts."""
        child = self._child(thread)
        written_off = child.displaced.get(turn_id) or self._written_off(child, turn_id)
        if item.get("type") == "agentMessage":
            self._event_order += 1
            if written_off is not None and written_off.turn_id and (turn_id or child.pending_start):
                written_off.said.receive(self._event_order, item)
            elif turn_id not in child.ended and (turn_id or child.running or child.last):
                # A tentative start keeps the previous owner's stream until
                # confirmed. Otherwise a late link can still insert a successor
                # even while a named turn appears live.
                if child.running and child.pending_start and not turn_id:
                    turn_id = child.owner
                if turn_id:
                    if child.running and not child.owner:
                        if not child.opened:
                            child.claims[turn_id] = self._event_order
                        child.owner = turn_id
                    child.early.setdefault(turn_id, []).append((self._event_order, item))
                else:
                    child.unassigned.append((self._event_order, item))
        if item.get("type") == "fileChange":
            child.files += (changed_paths(item)
                            or ["(an edit the server named no file for)"])

    def main_started(self) -> None:
        """A main turn starts; again for the same turn, it changes nothing."""
        if not self.main_running:
            self._main_turns += 1
            if self._carried and self._carried_in is None:
                self._carried_in = self._main_turns
                for result, sent in self._carried.items():
                    boundary = self._event_order if self._restart_prompt and sent.cut else None
                    result.quoted_in[self._main_turns] = _Quote(sent.owner, boundary)
        self.main_running = True

    def main_completed(self) -> None:
        """The main turn in progress ended, whatever its verdict. Again for the
        same turn, it changes nothing."""
        self.main_running = False
        self.answer_generation = self.verdict_boundary()
        for child in self._children.values():
            if child.running and child.late_since is None:
                child.late_since = self._main_turns
        self._stamp()

    def main_answered(self) -> None:
        """The main turn that ended last is one whose answer counts. Exactly
        what its prompt carried is told, the results of the children that
        ended inside it may have been read, and the cut children restarted
        inside it are dealt with. Not called for a turn that failed, nor for
        one the main thread ran by itself between a drop and its resend: what
        ended inside those stays owed."""
        generation, boundary = self.answer_generation
        self._answered[generation] = boundary
        if generation == self._carried_in:
            for result, sent in self._carried.items():
                result.told = sent
            self._carried = {}
        for child in self._children.values():
            for stamp, start in child.reopened_in.items():
                if self._covered(stamp):
                    child.settled = max(child.settled, start)
            child.reopened_in = {stamp: start for stamp, start in child.reopened_in.items()
                                 if stamp[0] > generation}
            for report in child.reports():
                result = report.result
                if not result.cut and report.owed:
                    result.maybe_read = self._covered(result.main_turn)

    def begin_resend(self, *, held: bool) -> None:
        """Held children keep their deadlines. A dead server cannot resume a start."""
        self.window = None
        if not held:
            for child in self._children.values():
                child.pending_start = None

    def open_window(self, end: float) -> None:
        """The attempt starts waiting: `end` is the deadline of every late child
        that has none yet, now or later. Only the first call counts."""
        if self.window is None:
            self.window = end
        self._stamp()

    def _stamp(self) -> None:
        for child in self._children.values():
            # Keep the second opening's first window even while the
            # earlier deadline controls the visible child.
            clock = child.linked_clock()
            if clock and clock.deadline is None:
                if not self.main_running and clock.late_since is None:
                    clock.late_since = self._main_turns
                if clock.late_since is not None:
                    clock.deadline = self.window
            pending = child.pending_start
            if (pending and pending.deadline is None and self.window is not None
                    and (not self.main_running or pending.generation < self._main_turns)):
                child.pending_start = replace(pending, deadline=self.window)
            if (child.running and child.late_since is not None
                    and child.deadline is None):
                child.deadline = self.window

    # --- deadlines

    def interrupt_overdue(self, now: float, cut_by: float) -> dict[ChildKey, str]:
        """Mark the open children past their deadline as interrupted; return
        them (thread -> open turn id) for `turn/interrupt`. Each is cut when
        its turn ends other than `completed` (`on_turn_completed`; one that
        completed meanwhile finished by itself), or when it is written off.

        `cut_by` is when these are written off, unless a drain has begun for
        the same window and the same ended main turn: the children that
        children on their way out spawn share its end, passed or not, and do
        not extend it. Those a LATER main turn leaves running past the window
        get a drain of their own, so there is at most one per window and main
        turn that ended."""
        overdue = {}
        for thread, child in self._children.items():
            if (child.running and child.cut_by is None
                    and child.deadline is not None and now >= child.deadline):
                deadline = self._drains.setdefault(
                    (child.deadline, child.late_since), cut_by)
                # The earlier clock can expire after the addresses merged.
                # Only a deadline already due on the second stream (or an
                # actual dispatch) independently interrupts that turn.
                if clock := child.linked_start:
                    clock.cut_after = self._ends
                    clock.borrowed_drain = clock.deadline is None or now < clock.deadline
                    if not clock.borrowed_drain:
                        clock.own_cut_by = self._drains.setdefault(
                            (clock.deadline, clock.late_since), cut_by)
                        clock.own_cut_after = self._ends
                child.begin_drain(deadline, self._ends)
                overdue[thread] = child.turn_id
        return overdue

    def interrupt_open(self, cut_by: float) -> dict[ChildKey, str]:
        """`interrupt_overdue` for every open child, deadline or not."""
        threads = {thread: child.turn_id for thread, child in self._children.items()
                   if child.running and child.cut_by is None}
        for thread in threads:
            self._children[thread].begin_drain(cut_by, self._ends)
        return threads

    def being_cut(self) -> bool:
        return any(child.running and child.cut_by is not None
                   for child in self._children.values())

    def pending_interrupts(self) -> dict[str, str]:
        """A drain may have begun before the server gave us an address."""
        return {c.thread: c.turn_id for c in self._children.values()
                if c.running and c.cut_by is not None and c.thread and c.turn_id
                and not c.interrupt_sent}

    def mark_interrupted(self, thread: str) -> None:
        child = self._children[thread]
        child.interrupt_sent = True
        # Dispatch makes the interrupt this turn's own. Keep that fact
        # with the opening when a successor resets interrupt_sent.
        if child.linked_start and child.linked_start.borrowed_drain:
            child.linked_start.borrowed_drain = False
        if child.spawn_drain and child.opened == child.spawn_drain.opening:
            child.spawn_drain.sent = True

    def write_off(self, now: float) -> None:
        """Cut the interrupted children whose time to answer has passed."""
        for child in self._children.values():
            # A provisional write-off can precede the successor's own deadline.
            drain = child.spawn_drain
            if drain and drain.successor_cut_by is not None and now >= drain.successor_cut_by:
                drain.successor_expired = True
            clock = child.linked_clock()
            if clock and clock.own_cut_by is not None and now >= clock.own_cut_by:
                clock.expired = True
            if child.running and child.cut_by is not None and now >= child.cut_by:
                self._end(child)
                # A late verdict can replace the result or its end order.
                # Keep the original write-off visible to report observers.
                self.last_write_off = self._event_order

    def next_due(self) -> Optional[float]:
        """When the next child has to be interrupted or written off; None when
        no open child has a deadline."""
        return min((child.deadline if child.cut_by is None else child.cut_by
                    for child in self._children.values()
                    if child.running
                    and (child.cut_by is not None or child.deadline is not None)),
                   default=None)

    def time_left(self, thread: ChildKey, now: float) -> float:
        deadline = self._child(thread).deadline
        return max(0.0, deadline - now) if deadline is not None else 0.0

    # --- questions

    def writer_boundary(self) -> int:
        return self._event_order

    def unconfirmed_writer_since(self, boundary: int) -> bool:
        # A child can start and fail entirely inside the request. Its
        # result may already be marked as told or hidden by a successor.
        return bool(self.open_writers()) or any(
            result.ended_at > boundary and (result.status != "completed" or result.error)
            and not self._inherited_completion(result)
            for child in self._children.values() for result in child.results)

    def open_writers(self) -> frozenset[ChildWriter]:
        """An opening keeps its identity when its missing turn id arrives."""
        writers: set[ChildWriter] = set()
        for thread, child in self._children.items():
            if child.running:
                writers.add(child.opened or thread)
            # A later link can assign a threadless start to this earlier
            # opening, even after the previous owner has finished.
            if child.pending_start:
                writers.add(child.pending_start.order)
        return frozenset(writers)

    def open_threads(self, *, late_only: bool = False) -> dict[ChildKey, str]:
        """thread -> open turn id ("" before its `turn/started`)."""
        return {thread: child.turn_id for thread, child in self._children.items()
                if child.running and (child.late_since is not None
                                      or not late_only)}

    def path(self, thread: ChildKey) -> str:
        child = self._children.get(thread)
        return child.path if child is not None else "?"

    def _owed(self) -> list[_Report]:
        """What the main thread is owed, cut ones first, each kind in the order
        it ended."""
        return sorted((report for child in self._children.values()
                       for report in child.reports() if report.owed),
                      key=lambda report: (not report.result.cut, report.result.order))

    def turn_prompt(self, report_clause: str, agent: str) -> Optional[Prompt]:
        """The one turn to send the main thread about its children, or None
        when it is owed nothing. It asks for a restart only when it is the
        first to tell of a cut."""
        owed = self._owed()
        if not owed:
            return None
        cut = any(report.result.cut and not report.end_told for report in owed)
        return self._prompt(
            RESTART_TURN if cut else DONE_TURN,
            (RESTART_PROMPT if cut else DONE_PROMPT).format(
                report=report_clause, children=self._quoted(owed, agent)))

    def retry_prompt(self, prompt: str, agent: str, now: float) -> Prompt:
        """`prompt`, the resend of a turn the service dropped, with what the
        main thread is owed and the children still running."""
        quoted = self._quoted(self._owed(), agent)
        if quoted:
            prompt += RETRY_NEWS_PROMPT.format(children=quoted)
        running = [f"{self.path(thread)} (about "
                   f"{self.time_left(thread, now):.0f} s left)"
                   for thread in self.open_threads()]
        if running:
            prompt += RETRY_OPEN_PROMPT.format(running=", ".join(running))
        return self._prompt(RETRY_TURN, prompt)

    def _prompt(self, kind: str, text: str) -> Prompt:
        self._restart_prompt = kind in (RESTART_TURN, RETRY_TURN)
        return Prompt(kind, text, *(
            [result.child.path for result in self._carried if result.cut is cut]
            for cut in (False, True)))

    def _quoted(self, reports: list[_Report], agent: str) -> str:
        """Each result's verdict, the child's files and its message, capped, for
        the next prompt. What it delivers becomes `_carried`: a message left
        out for want of room is not delivered by the command that prints it,
        though the news of a cut is."""
        self._carried = {}
        self._carried_in = None
        parts, room = [], PROMPT_CHARS
        for report in reports:
            result = report.result
            child = result.child
            files = ", ".join(child.files) if child.files else "none"
            verdict = "" if result.cut else _verdict(result)
            since = "" if result is child.last else " (it was given another turn since)"
            if result.cut and report.end_told:
                since += " (you were told of this; its message is what you were not sent)"
            message = report.message
            quote = _capped(message, ANSWER_CHARS, agent, child.path) or "(no message)"
            fits = agent is None or len(quote) <= room
            if fits:
                room -= len(quote)
            else:
                quote = (f"(omitted: one prompt quotes at most {PROMPT_CHARS} "
                         f"characters of messages; "
                         f"{full_text_hint(agent, child.path, 'it')})")
            if fits or result.cut:
                self._carried[result] = _Sent(
                    result.cut, message if fits else None,
                    whole=quote in (message, "(no message)"),
                    verdict=verdict,
                    owner=result.turn_id or child.message_owner(),
                    finals=report.finals if fits else frozenset())
            label = ("Its last message:" if result.status == "completed"
                     else "Its last message (PARTIAL — its turn did not "
                          "complete):")
            parts.append(f"### {'Interrupted' if result.cut else 'Finished'}"
                         f"{verdict}: {child.path}{since}\n"
                         f"Files it changed: {files}\n{label}\n{quote}\n")
        return "\n".join(parts)

    def fates(self, named: Collection[str] = ()) -> list[SubAgentFate]:
        """Every result still owed, whenever it ended, and the last one of each
        child that outlived a main turn, was cut, was restarted after a cut, or
        is among the threads `named`; in spawn order. One that ran and ended
        inside one main turn that answered is not news."""
        fates = []
        for child in self._children.values():
            for report in child.reports():
                result = report.result
                last = result is child.last
                restarted = last and child.restarted
                if report.owed or (last and (result.late or result.cut or restarted
                                             or child.thread in named)):
                    fates.append(SubAgentFate(
                        path=child.path, thread_id=child.thread,
                        state="cut" if result.cut else "finished",
                        files=list(child.files), told=report.end_told,
                        told_part=report.told_part, late=result.late,
                        maybe_read=result.maybe_read,
                        answer="" if report.fully_told else report.text,
                        status=result.status, error=result.error,
                        error_kind=result.error_kind, restarted=restarted))
        return fates
