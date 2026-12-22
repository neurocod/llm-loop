"""Sub-agents of a turn's main thread: which still run, what they touched,
what the main thread has been told about them.

Bookkeeping only, fed event by event by `turn.TurnRunner`, and the account of
them an outcome carries (`SubAgentAccount`); waiting for them, interrupting
them and the turns sent about them are `subagent_wait`'s, which reads the
bounds below at call time — tests shorten them by patching this module.
"""

from __future__ import annotations

import dataclasses
import enum
from dataclasses import dataclass, field
from typing import Optional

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
    "The sub-agents below finished only after your final answer, so you have "
    "not used their results yet; they are quoted here. Take them into account "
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
BLOCK_HEADING = "### Sub-agents still running when the main turn ended"


@dataclass
class SubAgentFate:
    """A sub-agent still running when a main turn ended: what became of it."""
    path: str
    thread_id: str
    # "finished" (its turn ended while the wrapper waited, on its own) or
    # "cut" (interrupted: the wait ran out, or the main turn ended otherwise).
    state: str = "finished"
    files: list[str] = field(default_factory=list)
    # Whether a turn the wrapper sent the main thread — one that COMPLETED —
    # carried it: its result, or the news of its cut. Its last message,
    # quoted to the caller when nothing did.
    told: bool = False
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
    # Sub-agents still running when a main turn ended, each with its fate
    # (`SubAgentTracker.fates`).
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


class _Phase(enum.Enum):
    """Where a child's current generation stands."""
    NEW = "new"  # no turn opened yet
    RUNNING = "running"
    # Its turn ended inside the main turn in progress, whose own ending says
    # which of the next two it becomes (`SubAgentTracker.main_completed`).
    ENDED = "ended"
    # ... that main turn completed, and may have read its result.
    SEEN = "seen"
    # No completed main turn can have read its result: its turn ended while
    # the main thread was idle, or inside a main turn that failed. The next
    # prompt owes it to the main thread (`SubAgentTracker.news`).
    OWED = "owed"
    # Interrupted, and did not complete by itself first.
    CUT = "cut"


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
class _Child:
    path: str = "?"
    # The open turn's id; "" while the child is known only from its parent's
    # `subAgentActivity started` record, which can precede its `turn/started`
    # by long enough for the main turn to complete in between (rev-a: lines
    # 52 and 57, 36 ms).
    turn_id: str = ""
    # Between spawn and turn/started the first tagged message supplies a
    # provisional interrupt target. Keep other candidates until confirmation.
    early: Optional[list[tuple[str, dict]]] = None
    phase: _Phase = _Phase.NEW
    # Turn ids that reached `turn/completed`: a late completion of an older
    # turn closes nothing and says nothing, and a `turn/started` replayed for
    # one opens nothing.
    ended: set[str] = field(default_factory=set)
    files: list[str] = field(default_factory=list)
    # Of the current turn only: reset when the child opens again.
    answer: str = ""
    finals: tuple[str, ...] = ()
    commentary: str = ""
    status: str = ""
    error: str = ""
    error_kind: str = ""
    # The current generation — set when the child (re)opens. `late`: it runs
    # on a deadline — open when a main turn ended, or opened while the main
    # thread was idle (a grandchild spawned during the wait). A child opened
    # inside a main turn belongs to that turn instead: the restart turn
    # resuming a cut child must not see it interrupted at once against the
    # deadline that cut it. `deadline`: the end of the window that was open
    # when it became late, its own from then on. `cut_by`: it was interrupted,
    # and is written off then. `told`: a COMPLETED turn the wrapper sent
    # carried it.
    late: bool = False
    deadline: Optional[float] = None
    cut_by: Optional[float] = None
    told: bool = False
    # Across generations: it was cut and then reopened.
    restarted: bool = False

    def observe_message(self, item: dict) -> None:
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
                self.observe_message(item)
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

    def report_text(self) -> str:
        if self.phase is _Phase.CUT or self.status in ("failed", "interrupted"):
            return self.answer or self.commentary
        return self.answer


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
    connection, on its own and its parent's threads."""

    def __init__(self) -> None:
        self._children: dict[str, _Child] = {}
        self.main_running = False
        # When the window of the attempt in progress ends, None until a main
        # turn of it ends with children running (`open_window`).
        self.window: Optional[float] = None
        # The threads whose fate the resend now running carries
        # (`retry_prompt`): told once it completes (`tell_carried`).
        self._carried: list[str] = []

    def _child(self, thread: str) -> _Child:
        return self._children.setdefault(thread, _Child())

    def _open(self, child: _Child, turn_id: str) -> None:
        running = child.phase is _Phase.RUNNING
        if not running:
            child.late = not self.main_running
            child.deadline = self.window if child.late else None
            child.cut_by = None
            child.told = False
            if child.phase is _Phase.CUT:
                child.restarted = True
        # A new turn may supersede one that never completed. Learning the
        # id of a turn opened by a spawn record keeps its messages.
        if not running or (turn_id and child.turn_id and turn_id != child.turn_id):
            child.finals = ()
            child.commentary = ""
            child.answer = child.status = child.error = child.error_kind = ""
        child.phase = _Phase.RUNNING
        child.turn_id = turn_id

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
        if (child.phase not in (_Phase.RUNNING, _Phase.CUT)
                and not child.ended):
            self._open(child, "")
            child.early = []

    def on_turn_started(self, thread: str, turn_id: str) -> None:
        child = self._child(thread)
        if turn_id and turn_id in child.ended:
            return
        self._open(child, turn_id)
        for tag, item in child.early or ():
            if tag == turn_id:
                child.observe_message(item)
        child.early = None

    def on_turn_completed(self, thread: str, turn: dict) -> None:
        """Only the child's CURRENT turn speaks: an older turn's completion
        (or a repeat) closes nothing and its payload is ignored."""
        child = self._child(thread)
        turn_id = str(turn.get("id") or "")
        if turn_id and turn_id in child.ended:
            return
        if turn_id:
            child.ended.add(turn_id)
        running = child.phase is _Phase.RUNNING
        if not (turn_id == child.turn_id or (running and not child.turn_id)):
            return
        child.early = None
        child.replay(turn.get("items") or [])
        child.status = str(turn.get("status") or "completed")
        error = turn.get("error")
        child.error_kind = error_kind(error)
        child.error = str((error.get("message") if isinstance(error, dict)
                           else error) or "")
        if running and child.cut_by is not None and child.status != "completed":
            child.phase = _Phase.CUT
        elif running:
            child.phase = _Phase.ENDED if self.main_running else _Phase.OWED

    def on_item(self, thread: str, turn_id: str, item: dict) -> None:
        """A completed item on a child's own thread (`turn_id` as the event
        declares it, "" when it does not): only its current turn's message
        is its answer; every edit counts."""
        child = self._child(thread)
        if (child.phase is _Phase.RUNNING and not child.turn_id and turn_id
                and turn_id not in child.ended and item.get("type") == "agentMessage"):
            child.turn_id = turn_id
        if not turn_id or not child.turn_id or turn_id == child.turn_id:
            child.observe_message(item)
        elif (child.early is not None and turn_id not in child.ended
              and item.get("type") == "agentMessage"):
            child.early.append((turn_id, item))
        if item.get("type") == "fileChange":
            child.files += (changed_paths(item)
                            or ["(an edit the server named no file for)"])

    def main_started(self) -> None:
        self.main_running = True

    def main_completed(self, ok: bool = True) -> None:
        """The main turn in progress ended; `ok`: with an answer, not failed,
        dropped or given up on. Again for the same turn, it changes nothing."""
        self.main_running = False
        for child in self._children.values():
            if child.phase is _Phase.RUNNING:
                child.late = True
            elif child.phase is _Phase.ENDED:
                child.phase = _Phase.SEEN if ok else _Phase.OWED
        self._stamp()

    def open_window(self, end: float) -> None:
        """The attempt starts waiting: `end` is the deadline of every late child
        that has none yet, now or later. Only the first call counts."""
        if self.window is None:
            self.window = end
        self._stamp()

    def _stamp(self) -> None:
        for child in self._children.values():
            if (child.phase is _Phase.RUNNING and child.late
                    and child.deadline is None):
                child.deadline = self.window

    # --- deadlines

    def overdue(self, now: float) -> dict[str, str]:
        """The open children past their deadline and not interrupted yet."""
        return {thread: child.turn_id for thread, child in self._children.items()
                if child.phase is _Phase.RUNNING and child.cut_by is None
                and child.deadline is not None and now >= child.deadline}

    def interrupted(self, threads, cut_by: float) -> None:
        """`turn/interrupt` was sent to `threads`: each is cut when its turn
        ends other than `completed` (`on_turn_completed`; one that completed
        meanwhile finished by itself), or at `cut_by`, answered or not."""
        for thread in threads:
            self._child(thread).cut_by = cut_by

    def being_cut(self) -> dict[str, str]:
        return {thread: child.turn_id for thread, child in self._children.items()
                if child.phase is _Phase.RUNNING and child.cut_by is not None}

    def write_off(self, now: float) -> None:
        for child in self._children.values():
            if (child.phase is _Phase.RUNNING and child.cut_by is not None
                    and now >= child.cut_by):
                child.phase = _Phase.CUT

    def next_due(self) -> Optional[float]:
        """When the next child has to be interrupted or written off; None when
        no open child has a deadline."""
        return min((child.deadline if child.cut_by is None else child.cut_by
                    for child in self._children.values()
                    if child.phase is _Phase.RUNNING
                    and (child.cut_by is not None or child.deadline is not None)),
                   default=None)

    def time_left(self, thread: str, now: float) -> float:
        deadline = self._child(thread).deadline
        return max(0.0, deadline - now) if deadline is not None else 0.0

    # --- questions

    def open_threads(self, *, late_only: bool = False) -> dict[str, str]:
        """thread -> open turn id ("" before its `turn/started`)."""
        return {thread: child.turn_id for thread, child in self._children.items()
                if child.phase is _Phase.RUNNING
                and (child.late or not late_only)}

    def path(self, thread: str) -> str:
        child = self._children.get(thread)
        return child.path if child is not None else "?"

    def news(self) -> tuple[list[str], list[str]]:
        """(finished, cut) threads whose fate no completed main turn accounts
        for yet (`_Phase.OWED`, `_Phase.CUT`). One that ended inside a main
        turn that completed is quoted to the caller instead (`fates`), not
        sent back."""
        def untold(phase: _Phase) -> list[str]:
            return [thread for thread, child in self._children.items()
                    if child.phase is phase and not child.told]

        return untold(_Phase.OWED), untold(_Phase.CUT)

    def turn_prompt(self, report_clause: str, agent: str
                    ) -> Optional[tuple[str, str, list[str], list[str]]]:
        """The one turn to send the main thread about its children: (kind,
        text, finished threads, cut threads), or None when there is no news.
        Marks nothing: `tell` does, once the turn has completed."""
        finished, cut = self.news()
        if not finished and not cut:
            return None
        kind = RESTART_TURN if cut else DONE_TURN
        template = RESTART_PROMPT if kind == RESTART_TURN else DONE_PROMPT
        return (kind, template.format(report=report_clause,
                                      children=self._quoted(finished, cut, agent)),
                finished, cut)

    def retry_prompt(self, prompt: str, agent: str, now: float) -> str:
        """`prompt`, the resend of a turn the service dropped, with the news
        (`news`) and the children still running. The news is told only if that
        turn completes (`tell_carried`); dropped again, it goes into the next
        resend too."""
        finished, cut = self.news()
        self._carried = finished + cut
        if self._carried:
            prompt += RETRY_NEWS_PROMPT.format(
                children=self._quoted(finished, cut, agent))
        running = [f"{self.path(thread)} (about "
                   f"{self.time_left(thread, now):.0f} s left)"
                   for thread in self.open_threads()]
        if running:
            prompt += RETRY_OPEN_PROMPT.format(running=", ".join(running))
        return prompt

    def tell_carried(self) -> None:
        """A main turn completed: what its resend's text carried is told."""
        self.tell(self._carried)
        self._carried = []

    def _quoted(self, finished: list[str], cut: list[str], agent: str) -> str:
        """Each thread's verdict, files and last message, capped, for a prompt."""
        parts, room = [], PROMPT_CHARS
        for state, threads in (("Interrupted", cut), ("Finished", finished)):
            for thread in threads:
                child = self._children[thread]
                files = ", ".join(child.files) if child.files else "none"
                verdict = "" if child.phase is _Phase.CUT else _verdict(child)
                head = (f"### {state}{verdict}: {child.path}\n"
                        f"Files it changed: {files}\n")
                message = child.report_text()
                if not message.strip():
                    answer = "(no message)"
                elif room <= 0 and agent is not None:
                    answer = (f"(omitted: the quoted messages reached "
                              f"{PROMPT_CHARS} characters; "
                              f"{full_text_command(agent, child.path)} "
                              f"prints it)")
                else:
                    answer = _capped(message, min(ANSWER_CHARS, room),
                                     agent, child.path)
                    room -= len(answer)
                label = ("Its last message:" if child.status == "completed"
                         else "Its last message (PARTIAL — its turn did not "
                              "complete):")
                parts.append(f"{head}{label}\n{answer}\n")
        return "\n".join(parts)

    def tell(self, threads) -> None:
        """The turn that carried `threads` completed. A child the main thread
        reopened during it (a restart) is a new generation, not the one told
        about."""
        for thread in threads:
            child = self._child(thread)
            if child.phase in (_Phase.CUT, _Phase.OWED):
                child.told = True

    def fates(self) -> list[SubAgentFate]:
        """Every child that outlived a main turn, was cut, or was restarted
        after a cut, in spawn order; one that ran and ended inside one main
        turn is not news."""
        return [SubAgentFate(path=child.path, thread_id=thread,
                             state=("cut" if child.phase is _Phase.CUT
                                    else "finished"),
                             files=list(child.files), told=child.told,
                             maybe_read=(child.phase is _Phase.SEEN
                                         and not child.told),
                             answer="" if child.told else child.report_text(),
                             status=child.status, error=child.error,
                             error_kind=child.error_kind,
                             restarted=child.restarted)
                for thread, child in self._children.items()
                if child.late or child.phase is _Phase.CUT or child.restarted]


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
        elif fate.state == "cut":
            lines.append(f"- {fate.path}: CUT{again} — interrupted while "
                         f"still running{touched}. Its edits are in the tree, "
                         f"and no answer of the main thread accounts for "
                         f"them.")
            if fate.answer.strip():
                lines.append("  Its last message (PARTIAL):")
        elif fate.told:
            lines.append(f"- {fate.path}: finished after a main turn had ended; "
                         f"its result was passed to the main thread{touched}.")
        else:
            how = (("restarted by the main thread after its cut, "
                    if fate.restarted else "")
                   + ("ended inside a later main turn, which may have read its "
                      "result" if fate.maybe_read else
                      "finished after a main turn had ended, UNREAD by the main "
                      "thread"))
            verdict = _verdict(fate)
            if verdict and verdicts is not None:
                verdicts.append(fate)
            lines.append(f"- {fate.path}: {how}{verdict}{touched}."
                         + (" Its answer" + (" (PARTIAL)" if verdict else "")
                            + ":" if fate.answer.strip()
                            else " It left no message."))
        if not fate.told and fate.answer.strip():
            lines += ["  > " + line for line in
                      _capped(fate.answer, ANSWER_CHARS, agent,
                              fate.path).splitlines()]
    if note:
        lines.append(f"Note: {note}")
    return "\n".join(lines) + "\n"
