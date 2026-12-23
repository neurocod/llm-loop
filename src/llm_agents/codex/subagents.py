"""Sub-agents of a turn's main thread: which still run, what they touched,
what the main thread has been told about them.

Bookkeeping only, fed event by event by `turn.TurnRunner`, and the account of
them an outcome carries (`SubAgentAccount`); waiting for them, interrupting
them and the turns sent about them are `subagent_wait`'s, which reads the
bounds below at call time — tests shorten them by patching this module.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Collection, Optional

from ..answer_contract import LIMIT_ADVICE
from .service import error_kind, usage_limited
from .events import text_of, changed_paths
from .paths import bridge_command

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

# How much of one child's message the turn about it (and the account under
# the answer) quotes, and how much all of them together may take. Codex
# rejects a `turn/start` whose text exceeds 1 048 576 characters
# (`MAX_USER_INPUT_TEXT_CHARS`, rust-v0.164.0), and a rejected turn loses the
# results it carried (`subagent_wait._sub_agent_turn` keeps the first answer); 20 000
# characters is several pages of findings, and the total leaves the limit a
# fivefold margin for the prompt around them. The rest is printed by
# `full_text_command`.
ANSWER_CHARS = 20_000
PROMPT_CHARS = 200_000

# Heading of the account under the answer (`render_block`); worded to hold
# when there is no answer above it at all.
BLOCK_HEADING = "### Sub-agents unfinished or unread when a main turn ended"


@dataclass
class SubAgentFate:
    """What became of a sub-agent that was still running when a main turn ended,
    or whose result reached nobody. An earlier result that reached nobody has
    an entry of its own."""
    path: str
    thread_id: str
    # "finished" (its turn ended while the wrapper waited, on its own) or
    # "cut" (interrupted: the wait ran out, or the main turn ended otherwise).
    state: str = "finished"
    files: list[str] = field(default_factory=list)
    # Whether a turn the wrapper sent the main thread — one that COMPLETED —
    # carried it: its result, or the news of its cut. Its last message is in
    # `answer`, for the caller, when no such turn carried THAT: of a cut the
    # news may have gone without it.
    told: bool = False
    # Told, but not its whole message: the turn carried the first
    # `ANSWER_CHARS` characters and the command that prints the rest, or, of a
    # cut, an earlier message or none.
    told_part: bool = False
    # Whether it outlived a main turn. One that did not is here because the
    # main turn it ended inside gave no answer and no later one was sent it.
    late: bool = True
    # Not told, but it ended inside a main turn that completed: that turn may
    # have read its result by itself (`wait_agent`), which the wrapper cannot
    # see.
    maybe_read: bool = False
    answer: str = ""
    # Its last turn's own verdict ("completed", "failed", "interrupted"; ""
    # when none came) and error: a message of a turn that did not complete
    # is partial, and is labelled so.
    status: str = ""
    error: str = ""
    # Cut once and then given a new turn — the main thread restarting it.
    restarted: bool = False
    error_kind: str = ""


@dataclass(frozen=True)
class TurnFailure:
    message: str
    kind: str = ""


@dataclass
class SubAgentAccount:
    """What the sub-agents came to: one attempt's (`turn.TurnOutcome.
    sub_agents`, filled by `subagent_wait`), or a caller turn's once its
    attempts are folded (`fold`)."""
    # Sub-agents still running when a main turn ended, and results that
    # reached nobody (`SubAgentTracker.fates`).
    late: list[SubAgentFate] = field(default_factory=list)
    # Wall-clock spent after a main answer because of them.
    wait_s: float = 0.0
    # Which turn was sent the main thread about them (`DONE_TURN` /
    # `RESTART_TURN`, "" for none).
    turn: str = ""
    # Why that turn's (or a continuation's) answer is not the one kept, when
    # it failed.
    failure: Optional[TurnFailure] = None
    # Their account when there is no answer text to put it under
    # (`under_answer`).
    block: str = ""
    # The turn about the children's own message when it wrote no report and
    # the first, complete report was put back: joined under that report
    # (`turn._read_report`).
    reply: str = ""

    # The CLI can omit its own advice only if this rendering included it.
    shows_limit: bool = False

    @property
    def note(self) -> str:
        return self.failure.message if self.failure else ""

    @property
    def cut(self) -> list[SubAgentFate]:
        """The late sub-agents that were interrupted: for a worker, edits in
        the tree that the answer may not describe."""
        return [fate for fate in self.late if fate.state == "cut"]

    @classmethod
    def fold(cls, attempts: list["SubAgentAccount"]) -> "SubAgentAccount":
        """One caller turn's account from its attempts' (oldest first), each
        field by its own rule in `_FOLD`. A field without a rule raises
        rather than being dropped: the caller turn's outcome is a NEW
        account, so a field nobody folds would read as empty."""
        folded = {}
        for item in dataclasses.fields(cls):
            rule = _FOLD.get(item.name)
            if rule is None:
                raise TypeError(f"SubAgentAccount.{item.name} has no rule "
                                f"in subagents._FOLD")
            folded[item.name] = rule([getattr(attempt, item.name)
                                      for attempt in attempts])
        return cls(**folded)

    def under_answer(self, text: str, agent: str) -> str:
        """`text` with the account (`render_block`) under it — after the
        gates block, because it describes the tree as the children left it.

        With no answer text the block stays in `block`, which
        `cli.print_outcome` prints: as the text it would be stored as the
        agent's answer, and `last.md` must never trade a real answer of an
        earlier turn for a list of children (`turn.run_turn`'s guard)."""
        self.block = ""
        self.shows_limit = False
        if not self.late and not self.note:
            return text
        verdicts: list[SubAgentFate] = []
        block = render_block(self.late, self.note, agent, verdicts=verdicts)
        note_limit = self.failure and usage_limited(self.failure.kind, self.note)
        if agent is not None and (note_limit or any(
                usage_limited(fate.error_kind, fate.error) for fate in verdicts)):
            block += LIMIT_ADVICE + "\n"
            self.shows_limit = True
        if text:
            return text.rstrip() + "\n\n" + block
        self.block = block
        return text


def _last_set(values: list[str]) -> str:
    """The last attempt's value that is set, or ""."""
    return next((value for value in reversed(values) if value), "")


# How `SubAgentAccount.fold` folds each field over the attempts. Every field
# has a line here, checked below at import: a field folded by nobody was the
# way a new one got lost in the hand-written fold this replaced.
_FOLD = {
    "late": lambda values: [fate for value in values for fate in value],
    "wait_s": sum,
    # The last attempt that sent one: a later attempt without one (a
    # follow-up) does not unsay the turn the children got.
    "turn": _last_set,
    "failure": lambda values: next((v for v in reversed(values) if v), None),
    # Rendered after the fold (`under_answer`); no attempt sets it.
    "block": lambda values: "",
    "shows_limit": lambda values: False,
    # The last attempt's own: `turn._read_report` has already joined each
    # attempt's reply under that attempt's report.
    "reply": lambda values: values[-1] if values else "",
}

assert set(_FOLD) == {item.name for item in dataclasses.fields(SubAgentAccount)}


def select_answer(item: dict, previous: str, finals: tuple[str, ...]) -> tuple[str, tuple[str, ...]]:
    """Prefer distinct finals from this turn, falling back to its last
    unphased answer. Keep the previous answer until real text arrives."""
    phase = item.get("phase")
    text = text_of(item)
    if text.strip():
        if phase == "final_answer" and text not in finals:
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
        for item in items:
            if isinstance(item, dict):
                self.observe(item)
        self.commentary = progress or self.commentary
        if live:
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


@dataclass
class _Child:
    thread: str
    path: str = "?"
    # The open turn's id; "" while the child is known only from its parent's
    # `subAgentActivity started` record, which can precede its `turn/started`
    # by long enough for the main turn to complete in between (rev-a: lines
    # 52 and 57, 36 ms).
    turn_id: str = ""
    # Between spawn and turn/started the first tagged message supplies a
    # provisional interrupt target. Keep other candidates until confirmation.
    early: Optional[list[tuple[str, dict]]] = None
    running: bool = False
    # Turn ids that reached `turn/completed`: a repeated completion says
    # nothing, and a `turn/started` replayed for one opens nothing.
    ended: set[str] = field(default_factory=set)
    files: list[str] = field(default_factory=list)
    # How its turns ended, oldest first.
    results: list["_Result"] = field(default_factory=list)
    # The rest is of the current turn, set when the child (re)opens.
    # `late_since`: it runs on a deadline since the main turn of this number
    # ended — it was open then, or opened while the main thread was idle after
    # it (a grandchild spawned during the wait); None: not late. A child
    # opened inside a main turn belongs to that turn instead: the restart turn
    # resuming a cut child must not see it interrupted at once against the
    # deadline that cut it. `deadline`: the end of the window that was open
    # when it became late, its own from then on. `cut_by`: it was interrupted,
    # and is written off then.
    said: _Messages = field(default_factory=_Messages)
    late_since: Optional[int] = None
    deadline: Optional[float] = None
    cut_by: Optional[float] = None
    # Across turns: it was cut and then reopened.
    restarted: bool = False

    @property
    def last(self) -> Optional["_Result"]:
        """How its last turn ended; None while it runs (or before its first)."""
        return self.results[-1] if self.results and not self.running else None


@dataclass(frozen=True)
class _Sent:
    """What one prompt said of a result. A copy: the result may change after."""
    cut: bool
    # The message it quoted, "" when there was none; None when it was omitted.
    text: Optional[str]
    # Quoted to its end.
    whole: bool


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

    A cut that names no turn is dropped when the child's first turn starts: it
    was written off before that start arrived, and this is that turn."""
    child: _Child
    # "" when it was written off before its turn was announced.
    turn_id: str
    # Read through: a message that arrives after the write-off is in `text`.
    said: _Messages
    # Interrupted, and did not complete by itself.
    cut: bool
    late: bool
    # The main turn it ended inside, by number; None with the main thread idle.
    main_turn: Optional[int]
    # Which end (or write-off) this was, over all children: prompts quote in
    # this order.
    order: int
    # The turn's own verdict; "" when it was written off without one.
    status: str = ""
    error: str = ""
    error_kind: str = ""
    told: Optional[_Sent] = None
    # It ended inside a main turn that answered, which may have read it.
    maybe_read: bool = False
    # The last main turn its child was reopened inside after this cut, and
    # whether that turn answered: the main thread has dealt with the cut.
    reopened_in: Optional[int] = None
    settled: bool = False

    @property
    def written_off(self) -> bool:
        return self.cut and not self.status

    @property
    def text(self) -> str:
        partial = self.cut or self.status in ("failed", "interrupted")
        return self.said.answer or (self.said.commentary if partial else "")

    @property
    def end_told(self) -> bool:
        return self.told is not None and self.told.cut == self.cut

    @property
    def text_told(self) -> bool:
        text = self.text.strip()
        return not text or (self.told is not None and self.told.text == text)

    @property
    def owed(self) -> bool:
        """No main turn that answered accounts for it, or for all of it. One
        that ended inside such a turn is quoted to the caller instead
        (`SubAgentTracker.fates`), not sent back."""
        if self.maybe_read or (self.cut and self.settled):
            return False
        return not (self.end_told and self.text_told)


@dataclass(frozen=True)
class Prompt:
    """A turn to send the main thread; `finished` and `cut` are the paths of
    the children whose results its text delivers."""
    kind: str
    text: str
    finished: list[str]
    cut: list[str]


def full_text_command(agent: str, path: str) -> str:
    """The command that prints a child's messages whole (`cli.cmd_logs
    --child`): where a capped quote sends its reader, spelled the way the
    host runs the bridge (`paths.bridge_command`)."""
    return f"`{bridge_command()} logs {agent} --child {path}`"


def _capped(text: str, limit: int, agent: str, path: str) -> str:
    text = text.strip()
    # Loop runs have no named-worker transcript store. Keep their text whole.
    if agent is None or len(text) <= limit:
        return text
    return (text[:limit] + f"\n[... {len(text) - limit} more characters: "
            f"{full_text_command(agent, path)} prints them]")


def _verdict(child) -> str:
    """How a child's last turn ended, for a heading: "" when it completed."""
    if child.status in ("", "completed"):
        return ""
    return f" ({child.status}" + (f": {child.error}" if child.error else "") + ")"


class SubAgentTracker:
    """Every thread but the main one, keyed by thread id — grandchildren
    included, since a grandchild's spawn and turns are announced on the same
    connection, on its own and its parent's threads.

    What the main thread is owed is kept per RESULT (`_Result`), not per child:
    a result stays owed until a main turn that answered had it in its prompt
    (`main_answered`), saw it end, or restarted the cut child."""

    def __init__(self) -> None:
        self._children: dict[str, _Child] = {}
        # What the prompt sent last says, until its turn has answered.
        self._carried: dict[_Result, _Sent] = {}
        self.main_running = False
        self._main_turns = 0
        self._ends = 0
        # When the window of the attempt in progress ends, None until a main
        # turn of it ends with children running (`open_window`).
        self.window: Optional[float] = None
        # (window end, `_Child.late_since`) -> when the children interrupted at
        # that end are written off (`interrupt_overdue`).
        self._drains: dict[tuple[float, Optional[int]], float] = {}

    def _child(self, thread: str) -> _Child:
        return self._children.setdefault(thread, _Child(thread))

    def _open(self, child: _Child, turn_id: str) -> None:
        # A new turn may supersede one that never completed. Learning the
        # id of a turn opened by a spawn record keeps its messages.
        superseded = (child.running and turn_id and child.turn_id
                      and turn_id != child.turn_id)
        if superseded and child.cut_by is not None:
            self._end(child)  # the interrupt was the old turn's, not this one's
        if not child.running:
            last = child.last
            if last is not None and last.written_off and not last.turn_id:
                # Written off before its first turn was announced: this is that
                # turn, not a restart.
                child.results.pop()
            else:
                child.said = _Messages()
                child.restarted |= last is not None and last.cut
                if self.main_running:
                    for result in child.results:
                        if result.cut:
                            result.reopened_in = self._main_turns
            child.late_since = None if self.main_running else self._main_turns
            child.deadline = None if self.main_running else self.window
            child.cut_by = None
        elif superseded:
            child.said = _Messages()
        child.running = True
        child.turn_id = turn_id

    def _end(self, child: _Child) -> _Result:
        """The child's current turn is over: a cut if it was interrupted, until
        a verdict says that it completed."""
        child.running = False
        self._ends += 1
        child.results.append(_Result(
            child, child.turn_id, child.said, cut=child.cut_by is not None,
            late=child.late_since is not None, main_turn=self._main_turn(),
            order=self._ends))
        return child.results[-1]

    def _main_turn(self) -> Optional[int]:
        return self._main_turns if self.main_running else None

    def _written_off(self, child: _Child, turn_id: str) -> Optional[_Result]:
        """The cut without a verdict that an event of turn `turn_id` is about;
        an event or a cut that names no turn is of the child's last one."""
        return next((result for result in child.results if result.written_off
                     and (result.turn_id == turn_id or result is child.last
                          and not (turn_id and result.turn_id))), None)

    # --- events

    def on_record(self, item: dict) -> None:
        """A parent's `subAgentActivity` record (on the parent's thread).

        `started` opens the child: its `turn/started` may not have arrived
        yet. The other kinds close nothing: `interrupted` is an interrupt
        SUBMITTED, not one carried out, and `completed` (id
        `subagent-completed-<turnId>`) duplicates the child's own
        `turn/completed`, the one signal sent whatever the turn's status."""
        if item.get("type") != "subAgentActivity" or item.get("kind") != "started":
            return
        thread = str(item.get("agentThreadId") or "")
        if not thread:
            return
        child = self._child(thread)
        child.path = str(item.get("agentPath") or "?")
        if not (child.running or child.results or child.ended):
            self._open(child, "")
            child.early = []

    def on_turn_started(self, thread: str, turn_id: str) -> None:
        child = self._child(thread)
        if turn_id and (turn_id in child.ended or any(
                result.turn_id == turn_id for result in child.results)):
            return
        self._open(child, turn_id)
        for tag, item in child.early or ():
            if tag == turn_id:
                child.said.observe(item)
        child.early = None

    def on_turn_completed(self, thread: str, turn: dict) -> None:
        """The verdict of the child's CURRENT turn, or of one written off
        before it came (`_Result`). An older turn's completion (or a repeat)
        closes nothing and its payload is ignored."""
        child = self._child(thread)
        turn_id = str(turn.get("id") or "")
        if turn_id and turn_id in child.ended:
            return
        if turn_id:
            child.ended.add(turn_id)
        if child.running and child.turn_id in ("", turn_id):
            child.turn_id, child.early = turn_id, None
            result = self._end(child)
        else:
            result = self._written_off(child, turn_id)
            if result is None:
                return
            result.turn_id = turn_id or result.turn_id
            result.main_turn = self._main_turn()
        error = turn.get("error")
        result.said.replay(turn.get("items") or [])
        result.status = str(turn.get("status") or "completed")
        result.cut = result.cut and result.status != "completed"
        result.error = str((error.get("message") if isinstance(error, dict)
                            else error) or "")
        result.error_kind = error_kind(error)

    def on_item(self, thread: str, turn_id: str, item: dict) -> None:
        """A completed item on a child's own thread (`turn_id` as the event
        declares it, "" when it does not): a message is its current turn's
        answer or that of one written off (`_Result`); every edit counts."""
        child = self._child(thread)
        if (child.running and not child.turn_id and turn_id
                and turn_id not in child.ended and item.get("type") == "agentMessage"):
            child.turn_id = turn_id
        written_off = self._written_off(child, turn_id)
        if child.running and (not turn_id or not child.turn_id
                              or turn_id == child.turn_id):
            child.said.observe(item)
        elif written_off is not None:
            written_off.said.observe(item)
        elif (child.early is not None and turn_id not in child.ended
              and item.get("type") == "agentMessage"):
            child.early.append((turn_id, item))
        if item.get("type") == "fileChange":
            child.files += (changed_paths(item)
                            or ["(an edit the server named no file for)"])

    def main_started(self) -> None:
        """A main turn starts; again for the same turn, it changes nothing."""
        self._main_turns += not self.main_running
        self.main_running = True

    def main_completed(self) -> None:
        """The main turn in progress ended, whatever its verdict. Again for the
        same turn, it changes nothing."""
        self.main_running = False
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
        for result, sent in self._carried.items():
            result.told = sent
        self._carried = {}
        for child in self._children.values():
            for result in child.results:
                if result.cut:
                    result.settled |= result.reopened_in == self._main_turns
                elif result.owed:
                    result.maybe_read = result.main_turn == self._main_turns

    def open_window(self, end: float) -> None:
        """The attempt starts waiting: `end` is the deadline of every late child
        that has none yet, now or later. Only the first call counts."""
        if self.window is None:
            self.window = end
        self._stamp()

    def _stamp(self) -> None:
        for child in self._children.values():
            if (child.running and child.late_since is not None
                    and child.deadline is None):
                child.deadline = self.window

    # --- deadlines

    def interrupt_overdue(self, now: float, cut_by: float) -> dict[str, str]:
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
                child.cut_by = self._drains.setdefault(
                    (child.deadline, child.late_since), cut_by)
                overdue[thread] = child.turn_id
        return overdue

    def interrupt_open(self, cut_by: float) -> dict[str, str]:
        """`interrupt_overdue` for every open child, deadline or not."""
        threads = {thread: child.turn_id for thread, child in self._children.items()
                   if child.running and child.cut_by is None}
        for thread in threads:
            self._children[thread].cut_by = cut_by
        return threads

    def being_cut(self) -> bool:
        return any(child.running and child.cut_by is not None
                   for child in self._children.values())

    def write_off(self, now: float) -> None:
        """Cut the interrupted children whose time to answer has passed."""
        for child in self._children.values():
            if child.running and child.cut_by is not None and now >= child.cut_by:
                self._end(child)

    def next_due(self) -> Optional[float]:
        """When the next child has to be interrupted or written off; None when
        no open child has a deadline."""
        return min((child.deadline if child.cut_by is None else child.cut_by
                    for child in self._children.values()
                    if child.running
                    and (child.cut_by is not None or child.deadline is not None)),
                   default=None)

    def time_left(self, thread: str, now: float) -> float:
        deadline = self._child(thread).deadline
        return max(0.0, deadline - now) if deadline is not None else 0.0

    # --- questions

    def open_threads(self, *, late_only: bool = False) -> dict[str, str]:
        """thread -> open turn id ("" before its `turn/started`)."""
        return {thread: child.turn_id for thread, child in self._children.items()
                if child.running and (child.late_since is not None
                                      or not late_only)}

    def path(self, thread: str) -> str:
        child = self._children.get(thread)
        return child.path if child is not None else "?"

    def _owed(self) -> list[_Result]:
        """What the main thread is owed, cut ones first, each kind in the order
        it ended."""
        return sorted((result for child in self._children.values()
                       for result in child.results if result.owed),
                      key=lambda result: (not result.cut, result.order))

    def turn_prompt(self, report_clause: str, agent: str) -> Optional[Prompt]:
        """The one turn to send the main thread about its children, or None
        when it is owed nothing. It asks for a restart only when it is the
        first to tell of a cut."""
        owed = self._owed()
        if not owed:
            return None
        cut = any(result.cut and not result.end_told for result in owed)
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
        return Prompt(kind, text, *(
            [result.child.path for result in self._carried if result.cut is cut]
            for cut in (False, True)))

    def _quoted(self, results: list[_Result], agent: str) -> str:
        """Each result's verdict, the child's files and its message, capped, for
        the next prompt. What it delivers becomes `_carried`: a message left
        out for want of room is not delivered by the command that prints it,
        though the news of a cut is."""
        self._carried = {}
        parts, room = [], PROMPT_CHARS
        for result in results:
            child = result.child
            files = ", ".join(child.files) if child.files else "none"
            verdict = "" if result.cut else _verdict(result)
            since = "" if result is child.last else " (it was given another turn since)"
            if result.cut and result.end_told:
                since += " (you were told of this; its message is what you were not sent)"
            message = result.text.strip()
            quote = _capped(message, ANSWER_CHARS, agent, child.path) or "(no message)"
            fits = agent is None or len(quote) <= room
            if fits:
                room -= len(quote)
            else:
                quote = (f"(omitted: one prompt quotes at most {PROMPT_CHARS} "
                         f"characters of messages; "
                         f"{full_text_command(agent, child.path)} prints it)")
            if fits or result.cut:
                self._carried[result] = _Sent(
                    result.cut, message if fits else None,
                    whole=quote in (message, "(no message)"))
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
        return [SubAgentFate(path=child.path, thread_id=child.thread,
                             state="cut" if result.cut else "finished",
                             files=list(child.files), told=result.end_told,
                             told_part=result.end_told and not (
                                 result.told.whole and result.text_told),
                             late=result.late, maybe_read=result.maybe_read,
                             answer="" if result.end_told and result.text_told
                             else result.text,
                             status=result.status, error=result.error,
                             error_kind=result.error_kind,
                             restarted=child.restarted and result is child.last)
                for child in self._children.values()
                for result in child.results
                if result.owed or (result is child.last and (
                    result.late or result.cut or child.restarted
                    or child.thread in named))]


def render_block(fates: list[SubAgentFate], note: str, agent: str, *,
                 verdicts: Optional[list[SubAgentFate]] = None) -> str:
    """The account put under the answer (`SubAgentAccount.under_answer`), with the
    note of a turn about them that failed — `result` must say it too.
    Collect only printed verdicts for advice, never quoted child answers."""
    lines = [BLOCK_HEADING]
    for fate in fates:
        touched = (f"; touched {', '.join(fate.files)}" if fate.files
                   else "; touched no files")
        again = " after its restart" if fate.restarted else ""
        if fate.state == "cut" and fate.told:
            lines.append(f"- {fate.path}: CUT{again} — interrupted while still "
                         f"running; the main thread was asked to restart it "
                         f"or finish its work{touched}.")
            if fate.answer.strip():
                lines.append("  Its last message (PARTIAL), which the main "
                             "thread was not sent:")
        elif fate.state == "cut":
            lines.append(f"- {fate.path}: CUT{again} — interrupted while "
                         f"still running{touched}. Its edits are in the tree, "
                         f"and no answer of the main thread accounts for "
                         f"them.")
            if fate.answer.strip():
                lines.append("  Its last message (PARTIAL):")
        elif fate.told:
            passed = (f"the first {ANSWER_CHARS} characters of its result were "
                      f"passed to the main thread "
                      f"({full_text_command(agent, fate.path)} prints it whole)"
                      if fate.told_part else
                      "its result was passed to the main thread")
            ended = ("finished after a main turn had ended" if fate.late
                     else "ended inside an earlier main turn")
            lines.append(f"- {fate.path}: {ended}; {passed}{touched}.")
        else:
            how = (("restarted by the main thread after its cut, "
                    if fate.restarted else "")
                   + ("ended inside a later main turn, which may have read its "
                      "result" if fate.maybe_read else
                      ("finished after a main turn had ended" if fate.late else
                       "ended inside an earlier main turn")
                      + ", UNREAD by the main thread"))
            verdict = _verdict(fate)
            if verdict and verdicts is not None:
                verdicts.append(fate)
            lines.append(f"- {fate.path}: {how}{verdict}{touched}."
                         + (" Its answer" + (" (PARTIAL)" if verdict else "")
                            + ":" if fate.answer.strip()
                            else " It left no message."))
        if fate.answer.strip():
            lines += ["  > " + line for line in
                      _capped(fate.answer, ANSWER_CHARS, agent,
                              fate.path).splitlines()]
    if note:
        lines.append(f"Note: {note}")
    return "\n".join(lines) + "\n"
