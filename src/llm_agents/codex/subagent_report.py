"""Sub-agent outcomes and their presentation under answers and in logs."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Iterator, Optional

from ..answer_contract import LIMIT_ADVICE
from .paths import bridge_command
from .service import usage_limited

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


class _Case(Enum):
    CUT_TOLD = auto()
    CUT_UNTOLD = auto()
    PASSED = auto()
    PASSED_PART = auto()
    MAYBE_READ = auto()
    UNREAD = auto()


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

    def to_log(self) -> dict:
        """The enclosing list supplies state. Messages and errors stay out of the log."""
        return {key: getattr(self, name) for key, name in _LOG_FIELDS.items()}

    @classmethod
    def from_log(cls, state: str, child: dict) -> SubAgentFate:
        """Read an end record, including those predating delivery flags."""
        values = {name: child[key] for key, name in _LOG_FIELDS.items() if key in child}
        values.setdefault("path", "?")
        values.setdefault("thread_id", "")
        return cls(state=state, **values)

    def case(self, *, log: bool = False) -> _Case:
        # Preserve the log reader's precedence for conflicting flags.
        if log and self.maybe_read:
            return _Case.MAYBE_READ
        if self.state == "cut":
            return _Case.CUT_TOLD if self.told else _Case.CUT_UNTOLD
        if self.told:
            return _Case.PASSED_PART if self.told_part else _Case.PASSED
        return _Case.MAYBE_READ if self.maybe_read else _Case.UNREAD

    def ended(self) -> str:
        return ("finished after a main turn had ended" if self.late
                else "ended inside an earlier main turn")


_LOG_FIELDS = {
    "path": "path", "thread": "thread_id", "files": "files", "told": "told",
    "told_part": "told_part", "late": "late", "maybe_read": "maybe_read",
    "status": "status", "restarted": "restarted",
}
assert set(_LOG_FIELDS.values()) | {"state", "answer", "error", "error_kind"} == {
    item.name for item in dataclasses.fields(SubAgentFate)
}


def logged_fates(message: dict) -> Iterator[SubAgentFate]:
    """Read finished results before cuts, so a cut on the same thread wins."""
    for state in ("finished", "cut"):
        for child in message.get(state) or []:
            yield SubAgentFate.from_log(state, child)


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
                                f"in subagent_report._FOLD")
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


def full_text_command(agent: str, path: str) -> str:
    """The command that prints a child's messages whole (`cli.cmd_logs
    --child`): where a capped quote sends its reader, spelled the way the
    host runs the bridge (`paths.bridge_command`)."""
    return f"`{bridge_command()} logs {agent} --child {path}`"


def full_text_hint(agent: str, path: str, what: str) -> str:
    if not path or path == "?":
        return "see the raw event log (unknown child path)"
    return f"{full_text_command(agent, path)} prints {what}"


def _capped(text: str, limit: int, agent: str, path: str) -> str:
    text = text.strip()
    # Loop runs have no named-worker transcript store. Keep their text whole.
    if agent is None or len(text) <= limit:
        return text
    return (text[:limit] + f"\n[... {len(text) - limit} more characters: "
            f"{full_text_hint(agent, path, 'them')}]")


def _verdict(child) -> str:
    """How a child's last turn ended, for a heading: "" when it completed."""
    if child.status in ("", "completed"):
        return ""
    return f" ({child.status}" + (f": {child.error}" if child.error else "") + ")"


_MAYBE_READ = "ended inside a later main turn, which may have read its result"


def render_log_line(fate: SubAgentFate) -> str:
    case = fate.case(log=True)
    if case == _Case.MAYBE_READ:
        what = _MAYBE_READ + " (quoted under the answer)"
    elif case == _Case.CUT_TOLD:
        what = "CUT: interrupted; the main thread was asked to restart it"
    elif case == _Case.CUT_UNTOLD:
        what = "CUT: interrupted, still running"
    elif case == _Case.UNREAD:
        what = fate.ended() + "; UNREAD by the main thread (quoted under the answer)"
    else:
        result = "the start of its result" if case == _Case.PASSED_PART else "result"
        what = f"{fate.ended()}; {result} passed to the main thread"
    restarted = " (restarted after a cut)" if fate.restarted else ""
    verdict = (f" [{fate.status}]" if fate.state == "finished"
               and fate.status not in (None, "", "completed") else "")
    touched = f"; touched {', '.join(fate.files)}" if fate.files else ""
    return f"--- sub-agent {fate.path}{restarted} {what}{verdict}{touched}"


def render_block(fates: list[SubAgentFate], note: str, agent: str, *,
                 verdicts: Optional[list[SubAgentFate]] = None) -> str:
    """The account put under the answer (`SubAgentAccount.under_answer`), with the
    note of a turn about them that failed — `result` must say it too.
    Only undelivered verdicts count for advice. A delivered result already
    reached a main turn that completed despite the child's failure."""
    lines = [BLOCK_HEADING]
    for fate in fates:
        touched = (f"; touched {', '.join(fate.files)}" if fate.files
                   else "; touched no files")
        again = " after its restart" if fate.restarted else ""
        case = fate.case()
        if case == _Case.CUT_TOLD:
            lines.append(f"- {fate.path}: CUT{again} — interrupted while still "
                         f"running; the main thread was asked to restart it "
                         f"or finish its work{touched}.")
            if fate.answer.strip():
                lines.append("  Its last message (PARTIAL), which the main "
                             "thread was not sent:")
        elif case == _Case.CUT_UNTOLD:
            lines.append(f"- {fate.path}: CUT{again} — interrupted while "
                         f"still running{touched}. Its edits are in the tree, "
                         f"and no answer of the main thread accounts for "
                         f"them.")
            if fate.answer.strip():
                lines.append("  Its last message (PARTIAL):")
        else:
            how = fate.ended()
            if case == _Case.PASSED_PART:
                how += (f"; the first {ANSWER_CHARS} characters of its result were "
                        f"passed to the main thread "
                        f"({full_text_hint(agent, fate.path, 'it whole')})")
            elif case == _Case.PASSED:
                how += "; its result was passed to the main thread"
            elif case == _Case.MAYBE_READ:
                how = _MAYBE_READ
            else:
                how += ", UNREAD by the main thread"
            if fate.restarted:
                how = "restarted by the main thread after its cut, " + how
            verdict = _verdict(fate)
            line = f"- {fate.path}: {how}{verdict}{touched}."
            if case in (_Case.UNREAD, _Case.MAYBE_READ):
                if verdict and verdicts is not None:
                    verdicts.append(fate)
                line += (" Its answer" + (" (PARTIAL)" if verdict else "")
                         + ":" if fate.answer.strip() else " It left no message.")
            lines.append(line)
        if fate.answer.strip():
            lines += ["  > " + line for line in
                      _capped(fate.answer, ANSWER_CHARS, agent,
                              fate.path).splitlines()]
    if note:
        lines.append(f"Note: {note}")
    return "\n".join(lines) + "\n"
