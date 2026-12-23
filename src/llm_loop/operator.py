"""operator.py - notes typed by the human at the console, on their way to the agent.

The loop is autonomous, not unattended: someone watches it work, and what they
see often deserves a sentence ("that folder already has a research.md", "use the
kit's lathe instead of rolling your own"). Without a way in, that sentence costs
a stop, an edit and a relaunch - so it usually goes unsaid.

This module is the mailbox between the console and the run: the status line puts
text IN (from its key-reader thread) and the runners take it OUT (on the main
thread), which is what keeps the UI and the transport from having to know about
each other. The TRANSPORT knows nothing about terminals or providers — a note is
a string here, framed but never rendered — and the one exception is deliberate
and one-directional: `report_undelivered_notes` at the bottom is the closing
word about a mailbox that ends a run still holding notes, so it prints, through
`console` like everything else with something to say. It carries no knowledge
back the other way; nothing above it may.

Two deliveries, and the difference is only WHEN the agent sees the note:

  * live - an iteration is in flight and its provider process accepts more user
    messages on stdin (`AgentChannel`). The note reaches the model at its next
    turn boundary, mid-iteration. Measured against `claude` 2.1.238: a note sent
    while a tool call was running was picked up ~1.8 s later, after that call
    finished, and the turn continued rather than restarting. One that arrives
    as the turn ends may instead be answered as a continuation of the same
    session.
  * queued - no such channel right now (between iterations, a provider without
    the transport, `--no-live-messages`). The note waits and is appended to the
    NEXT iteration's prompt by `append_notes`.

Both are framed before the agent sees them (`frame_live` / `append_notes`) and
the framing is load-bearing, not decoration. A bare imperative arriving mid-turn
reads exactly like a prompt injection - in a probe of the raw transport, a note
that landed without context was refused as one - so the frame says who is
speaking and how much authority the sentence carries.
"""

import json
import threading
import uuid
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, NamedTuple, Optional, Set, Tuple

from . import wire
from .console import print_error

__all__ = [
    "AgentChannel",
    "ChannelError",
    "Delivery",
    "Mailbox",
    "MailboxSet",
    "NullChannel",
    "append_notes",
    "claim_notes",
    "frame_live",
    "report_undelivered_notes",
    "user_message_line",
]


# How many notes a turn has taken are remembered for the replay echo (see
# Mailbox.claim_echo). A bound, because a provider that never replays would
# otherwise grow the list for the length of an eight-hour run. A note still
# being sent, or queued after its delivery failed, is outside it.
MAX_AWAITING_ECHO = 20


# The frame around a note delivered INTO a running turn. It answers the three
# questions the model would otherwise have to guess at: where the text came
# from (a human, not the task file), what weight it carries (guidance), and
# whether the current task is cancelled by it (no, unless the note says so).
# The last clause is not politeness: in the probe behind this module a note
# reading "stop reading files" was obeyed to the letter and the rest of the
# iteration's plan was abandoned, which is right when meant and expensive when
# not.
LIVE_NOTE_HEADER = (
    "[Operator note - typed at the console by the human running this loop while "
    "you work. It is guidance about the task you are already on: carry on with "
    "it unless the note itself says otherwise.]")

# The same thing for notes that missed their turn and ride the next prompt.
# Placed at the END of that prompt: it is an addendum to the task above it, and
# a reader (human or model) meets it after the task it qualifies.
QUEUED_NOTES_HEADER = (
    "Operator notes\n"
    "The human running this loop typed the following at the console before this "
    "iteration started. Treat them as guidance on top of the task above; they do "
    "not replace it unless they say so.")


def frame_live(text: str) -> str:
    """One note as the running agent should see it."""
    return f"{LIVE_NOTE_HEADER}\n\n{text}"


def append_notes(prompt: str, notes: List[str]) -> str:
    """`prompt` with the queued notes appended as a closing section.

    Returns the prompt unchanged when there is nothing to append, so callers can
    apply it unconditionally.
    """
    if not notes:
        return prompt
    body = "\n".join(f"- {note}" for note in notes)
    return f"{prompt.rstrip()}\n\n{QUEUED_NOTES_HEADER}\n\n{body}\n"


def user_message_line(text: str, message_id: str = "") -> str:
    """One `--input-format stream-json` user message, newline-terminated.

    The wire format the provider CLI reads: one JSON object per line, shaped
    like an API message. `ensure_ascii` is left on so the line survives a stdin
    pipe with any encoding.

    The SHAPE is `wire.user_message`, not spelled here: the CLI replays this note
    back on the stream the renderers read, where `Mailbox.claim_echo` has to
    recognise it again — one fact with two ends, so one home.
    """
    return json.dumps(wire.user_message(text, message_id)) + "\n"


def claim_notes(ev: dict, provider: str, mailbox: Optional["Mailbox"]) -> List[str]:
    """The operator notes whose receipt the event `ev` is, claimed from
    `mailbox`: one reading of the replay for both renderers."""
    if mailbox is None:
        return []
    kind = wire.event_type(ev)
    if provider == "codex":
        item = wire.codex_item(ev)
        if (kind != wire.ITEM_COMPLETED
                or wire.codex_item_type(item) != wire.USER_MESSAGE):
            return []
        echo_id = wire.codex_user_message_id(item)
        texts = [wire.codex_user_message_text(item)]
    else:
        if kind != wire.USER:
            return []
        echo_id = wire.user_message_id(ev)
        texts = [wire.block_text(block) for block in wire.message_blocks(ev)
                 if wire.block_type(block) == wire.BLOCK_TEXT]
    claimed = [mailbox.claim_echo(text, echo_id) for text in texts]
    return [note for note in claimed if note is not None]


class ChannelError(RuntimeError):
    """The live channel could not take the note (closed, or the pipe broke)."""


class AgentChannel:
    """The stdin half of a provider process that reads user messages while it works.

    Thread-safe by construction: the console thread writes to it, the main
    thread closes it when the turn's `result` event arrives, and a note that
    loses that race is refused rather than written into a pipe nobody is
    reading any more.

    A `mailbox` is attached on construction and detached on close, because
    those two are one pair: a mailbox still holding a closed channel would keep
    offering the console a pipe nobody reads. Left None, the channel exists only
    to be closed — which every process of a streaming-input CLI needs, whether
    or not anybody is listening (see `providers.note_channel`).

    `_lock` guards the state alone, never a delivery: `close` runs on the
    thread that reads the provider's output, and with it the acknowledgement a
    delivery may be waiting for.

    Refusing notes and closing the stream are two states: a failed delivery
    ends the first alone, and the stream is still `close`'s to close.
    """

    def __init__(self, stream, mailbox: Optional["Mailbox"] = None):
        self._stream = stream
        self._lock = threading.Lock()
        self._refusing = False       # no further note is taken
        self._close_asked = False    # `close` came: the stream is closed, or will be
        self._write_order = threading.Lock()  # one line at a time on a plain pipe
        self._writing = False
        self._mailbox = mailbox
        if mailbox is not None:
            mailbox.attach(self)

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._refusing

    def send(self, text: str, message_id: str = "") -> None:
        """Write one user message, which its replay names by `message_id`.
        Raises ChannelError if it did not go out."""
        if self.closed:
            raise ChannelError("the turn is over")
        deliver = getattr(self._stream, "send_user_message", self._write)
        try:
            deliver(text, message_id)
        except (OSError, ValueError) as exc:
            # ValueError: the file object was closed under us. Both mean the
            # same thing to the caller - the note did not reach the agent.
            with self._lock:
                self._refusing = True
            raise ChannelError(str(exc)) from exc

    def _write(self, text: str, message_id: str) -> None:
        """Write one message to a plain pipe, and close the pipe after it when
        `close` came meanwhile."""
        with self._write_order:
            with self._lock:
                if self._refusing:
                    raise OSError("the turn is over")
                self._writing = True
            try:
                self._stream.write(user_message_line(text, message_id))
                self._stream.flush()
            finally:
                with self._lock:
                    self._writing = False
                    close_asked = self._close_asked
                if close_asked:
                    self._close_stream()

    def close(self) -> None:
        """Close the pipe: for a streaming-input CLI this is what ends the session.

        Safe to call twice; never raises, because it runs on the way out of a
        run that may already be failing for another reason. Detaches first, so
        the window in which the console can still reach a closing pipe is as
        small as it can be — and a note that lands inside it is refused and
        queued rather than lost.

        Waits for no note. One still being written to a plain pipe has the
        pipe closed behind it by its own thread (`_write`): closed from here,
        the file object would make this thread wait for that write.
        """
        mailbox, self._mailbox = self._mailbox, None
        if mailbox is not None:
            mailbox.detach()
        with self._lock:
            if self._close_asked:
                return
            self._refusing = self._close_asked = True
            if self._writing:
                return
        self._close_stream()

    def _close_stream(self) -> None:
        try:
            self._stream.close()
        except (OSError, ValueError):
            pass


class NullChannel:
    """No pipe to talk through, and closing it is a no-op.

    Exists so a runner can hold "the channel for this process" unconditionally:
    the alternative is an `if channel is None` before every use, which is
    exactly the guard that once tied closing the pipe to whether anyone wanted
    to write to it.
    """

    closed = True

    def send(self, text: str, message_id: str = "") -> None:
        raise ChannelError("this run has no live channel")

    def close(self) -> None:
        return None


class Delivery(NamedTuple):
    """What became of one submitted note - the status line shows `message`."""

    live: bool          # went straight into the turn in flight
    queued: int         # notes now waiting for the next iteration
    error: str = ""     # why the live attempt failed, when it did
    reported: bool = False  # shutdown already preserved the note's text

    @property
    def message(self) -> str:
        if self.live:
            return "note sent to the agent"
        if self.reported:
            return (f"live delivery stopped ({self.error}) - the closing report "
                    f"preserved the note")
        if self.error:
            return (f"live delivery failed ({self.error}) - queued for the next "
                    f"iteration ({self.queued} waiting)")
        return f"queued for the next iteration ({self.queued} waiting)"


@dataclass(eq=False)
class _Note:
    """One submitted note: two with the same text are two notes."""
    text: str                       # what the human typed
    channel: object = None          # the turn it was sent into, None for none
    framed: str = ""                # what was written there
    id: str = field(default_factory=lambda: str(uuid.uuid4()))


class Mailbox:
    """Where a note waits: in the running turn if there is one, else in the queue.

    One per sequential run or parallel worker. Every method is safe to call from
    any thread; `submit` is the console's, while `attach`/`detach`/`take_queued`/
    `claim_echo` are the runner's.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._queued: List[_Note] = []
        self._channel: Optional[AgentChannel] = None
        # The channel attached last: replays come from its turn alone, also
        # after it was detached.
        self._replaying: Optional[AgentChannel] = None
        # Written notes whose replay echo has not come back yet - see
        # claim_echo. One whose delivery failed is here and in `_queued` both,
        # for as long as it is queued: the agent may have it.
        self._awaiting: List[_Note] = []
        # Registered at the first locked step of a live submit, before framing,
        # so the closing report cannot pass through a pre-write gap and miss it.
        # The replay echo takes the note out: a submit that finds its own gone
        # was received, whatever became of its acknowledgement.
        self._sending: List[_Note] = []
        # Notes captured by the closing report while their write was blocked.
        # A later ChannelError must not queue the same already-reported note.
        self._reported_sends: Set[_Note] = set()
        # Receipt matching remains bounded; the closing report makes any
        # evictions observable instead of pretending its snapshot was complete.
        self._forgotten_receipts = 0
        # Every id given out, with what was written under it: an echo of both
        # is no other note's receipt.
        self._ids: Dict[str, str] = {}

    # --- the runner's side -------------------------------------------------

    def attach(self, channel: AgentChannel) -> None:
        """A turn is in flight and takes live notes."""
        with self._lock:
            self._channel = self._replaying = channel

    def detach(self) -> None:
        """The turn is over; further notes go to the queue."""
        with self._lock:
            self._channel = None

    def take_queued(self) -> List[str]:
        """Drain the queue - the caller is about to put these into a prompt."""
        with self._lock:
            return self._drain_queue()

    def _drain_queue(self) -> List[str]:
        """The queued texts, no longer awaited as echoes either: the turn that
        could have echoed them is over (called under `_lock`)."""
        queued, self._queued = self._queued, []
        self._awaiting = [note for note in self._awaiting if note not in queued]
        return [note.text for note in queued]

    def splice(self, prompt: str) -> Tuple[str, List[str]]:
        """(`prompt` with the queued notes in it, the notes that went in).

        Both runners do this at the same moment - after the driver names the
        next command and BEFORE the status line records its prompt, so the
        prompt shown is the prompt sent. That ordering is policy, and policy
        that lives at two call sites is policy only one of them will follow the
        next time it changes; what legitimately differs between them - how a
        note is announced - stays with the caller.
        """
        notes = self.take_queued()
        return append_notes(prompt, notes), notes

    def claim_echo(self, replayed: str, echo_id: str = "") -> Optional[str]:
        """The human's text for a replayed user message, or None if it is not ours.

        `--replay-user-messages` sends every message we write back on the event
        stream, including the iteration's own prompt. Matching against what this
        mailbox actually sent is what separates "the note landed" from "the task
        prompt is being echoed back", without the renderer having to know the
        difference.

        The echo is the proof of receipt, however late: a note queued because
        its acknowledgement did not come in time leaves the queue here.

        `echo_id` says which note it is, for a provider that hands our id back
        (both do). For one that does not, the text decides, among the notes of
        the turn that replays. Two of them with one text cannot be told apart;
        the echo then goes to one the turn has taken, else to one still being
        sent, and last to a queued one: what may be undelivered stays to be
        sent, so the agent may hear a note twice, but none is lost.
        """
        with self._lock:
            named = [note for note in self._awaiting if note.id == echo_id]
            alike = [note for note in self._awaiting if note.framed == replayed
                     and note.channel is self._replaying]
            found = (named if self._ids.get(echo_id) == replayed
                     else alike or named)
            if not found:
                return None
            note = min(found, key=lambda one: (one in self._queued, one in self._sending))
            for held in (self._awaiting, self._sending, self._queued):
                if note in held:
                    held.remove(note)
            return note.text

    # --- the console's side ------------------------------------------------

    @property
    def queued_count(self) -> int:
        with self._lock:
            return len(self._queued)

    def submit(self, text: str) -> Optional[Delivery]:
        """Deliver a note now if a turn is in flight, else queue it.

        None for an empty note, so the caller can hand raw input straight in.
        """
        text = (text or "").strip()
        if not text:
            return None
        note = _Note(text)
        with self._lock:
            channel = self._channel
            if channel is None:
                self._queued.append(note)
                return Delivery(live=False, queued=len(self._queued))
            self._sending.append(note)
        try:
            framed = frame_live(text)
        except BaseException:
            with self._lock:
                self._sending.remove(note)
            raise
        with self._lock:
            if note in self._reported_sends:
                self._reported_sends.discard(note)
                self._sending.remove(note)
                return Delivery(live=False, queued=0,
                                error="run ended before the write",
                                reported=True)
            # Recorded BEFORE the write. The replay comes back on the RUNNER's
            # thread, which can be inside claim_echo while this one is still
            # between two statements: an echo that arrives before its entry
            # exists matches nothing and is dropped, so the note lands and the
            # log never says so.
            note.framed, note.channel = framed, channel
            self._ids[note.id] = framed
            self._awaiting.append(note)
        try:
            channel.send(framed, note.id)
        except ChannelError as exc:
            with self._lock:
                if note not in self._sending:
                    # The turn ended between the echo and the acknowledgement:
                    # queued, the note would reach the agent a second time.
                    return Delivery(live=True, queued=0)
                self._sending.remove(note)
                reported = note in self._reported_sends
                self._reported_sends.discard(note)
                if not reported:
                    # Its entry in `_awaiting` stays: the failure may be only a
                    # late acknowledgement (see claim_echo).
                    self._queued.append(note)
                queued = len(self._queued)
            return Delivery(live=False, queued=queued, error=str(exc),
                            reported=reported)
        with self._lock:
            if note in self._sending:
                self._sending.remove(note)
            self._reported_sends.discard(note)
            self._forget_oldest()
        return Delivery(live=True, queued=0)

    def _forget_oldest(self) -> None:
        """Keep the newest receipts awaited (called under `_lock`): a mailbox
        this far behind is one whose replays are not coming back at all. What
        ages out is counted, so shutdown states that its bounded receipt window
        is incomplete."""
        taken = [note for note in self._awaiting
                 if note not in self._queued and note not in self._sending]
        for note in taken[:-MAX_AWAITING_ECHO]:
            self._awaiting.remove(note)
            self._forgotten_receipts += 1

    def take_pending(self) -> Tuple[List[str], List[str], int]:
        """Drain queued/unconfirmed notes and the aged-out receipt count.

        Used only when the run is ending. A live write can still be blocked on a
        provider pipe after the status input and workers reached their bounded
        shutdown waits. Snapshotting `_sending` and `_awaiting` under the same
        lock as `_queued` makes such a note visible as unconfirmed from the first
        step of submission, and `_reported_sends` keeps a later ChannelError from
        queuing it after the only closing report has passed.
        """
        with self._lock:
            queued = self._drain_queue()
            unconfirmed = [note.text for note in self._awaiting]
            unconfirmed.extend(note.text for note in self._sending
                               if note not in self._awaiting)
            self._reported_sends.update(self._sending)
            self._awaiting = []
            forgotten, self._forgotten_receipts = self._forgotten_receipts, 0
            return queued, unconfirmed, forgotten


class MailboxSet:
    """One independently queued mailbox for every addressable parallel job.

    Worker identity is stable for the lifetime of a parallel run, while the item
    in a worker's row changes after every turn. Routing by job id therefore keeps
    a note attached to the recipient the operator selected even when it lands
    between turns and has to wait for that worker's next prompt.
    """

    def __init__(self, job_ids: Iterable[int]):
        ids = tuple(dict.fromkeys(job_ids))
        if not ids:
            raise ValueError("a mailbox set needs at least one job")
        self._lock = threading.Lock()
        self._mailboxes: Dict[int, Mailbox] = {
            job_id: Mailbox() for job_id in ids
        }
        self._active = set(ids)

    @property
    def target_ids(self) -> Tuple[int, ...]:
        with self._lock:
            return tuple(job_id for job_id in self._mailboxes
                         if job_id in self._active)

    @property
    def queued_count(self) -> int:
        with self._lock:
            mailboxes = tuple(self._mailboxes.values())
        return sum(mailbox.queued_count for mailbox in mailboxes)

    def add(self, job_id: int) -> Mailbox:
        """Add one worker address and return its mailbox.

        Parallel runs can grow while the terminal input thread is active. The
        mapping therefore changes while workers and the closing report may read
        it, so the mutation and every snapshot of the mapping share one lock.
        """
        with self._lock:
            if job_id in self._mailboxes:
                raise ValueError(f"job {job_id} already has a mailbox")
            mailbox = Mailbox()
            self._mailboxes[job_id] = mailbox
            self._active.add(job_id)
            return mailbox

    def activate(self, job_id: int) -> Mailbox:
        """Make an existing retired worker addressable again."""
        with self._lock:
            mailbox = self._mailboxes[job_id]
            self._active.add(job_id)
            return mailbox

    def deactivate(self, job_id: int) -> None:
        """Hide a retiring worker without discarding its queued notes."""
        with self._lock:
            self._active.discard(job_id)

    def mailbox(self, job_id: int) -> Mailbox:
        """The mailbox owned by `job_id`; unknown ids are programmer errors."""
        with self._lock:
            return self._mailboxes[job_id]

    def items(self) -> Iterable[Tuple[int, Mailbox]]:
        """Stable job/mailbox pairs for end-of-run reporting."""
        with self._lock:
            return tuple(self._mailboxes.items())


def report_undelivered_notes(mailbox) -> None:
    """Report notes still queued or lacking a live-delivery receipt at shutdown.

    A queued note promises "the next iteration" — and there is not always a next
    one (the list drained, --max-runs, a stop request, a quota pause that
    outlasts the run). Whoever typed it during the last iteration would
    otherwise have no way to learn it was never delivered, and the text itself
    is printed so it can be pasted into the next run rather than retyped.

    `_awaiting` is included because bounded Ctrl+C shutdown can outlast a write
    blocked in the status-input thread. The provider may eventually accept that
    write, but without its replay receipt the only honest verdict is unconfirmed;
    printing the text is what keeps that uncertainty from becoming silent loss.

    Both runners end with this call and neither owns it, so it is here — with
    the mailbox it is about — rather than in whichever loop happened to grow it
    first. Same shape as `gitpush.git_push`, and it stayed behind for the same
    reason that one did: it had to print, and printing used to live in the
    sequential runner too.
    """
    if mailbox is None:
        return
    targets = (mailbox.items() if isinstance(mailbox, MailboxSet)
               else [(None, mailbox)])
    queued = []
    unconfirmed = []
    forgotten = []
    for job_id, target in targets:
        target_queued, target_unconfirmed, target_forgotten = (
            target.take_pending())
        queued.extend((job_id, note) for note in target_queued)
        unconfirmed.extend((job_id, note) for note in target_unconfirmed)
        if target_forgotten:
            forgotten.append((job_id, target_forgotten))

    if queued:
        print_error(f"\n  ⚠ the run ended holding {len(queued)} undelivered "
                    f"operator note(s) — there was no next iteration to carry "
                    f"them:")
    for job_id, note in queued:
        target = f"job {job_id}: " if job_id is not None else ""
        print_error(f"      {target}{note}")
    if unconfirmed:
        print_error(f"\n  ⚠ the run ended with {len(unconfirmed)} operator "
                    f"note(s) whose live delivery was not confirmed:")
    for job_id, note in unconfirmed:
        target = f"job {job_id}: " if job_id is not None else ""
        print_error(f"      {target}{note}")
    forgotten_total = sum(count for _job_id, count in forgotten)
    if forgotten_total:
        print_error(f"\n  ⚠ replay-receipt tracking for {forgotten_total} "
                    f"earlier live operator note(s) aged out of its bounded "
                    f"window before shutdown:")
    for job_id, count in forgotten:
        target = f"job {job_id}: " if job_id is not None else ""
        print_error(f"      {target}{count} receipt(s) no longer tracked")
