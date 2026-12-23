"""Notes typed at the console while the loop runs.

Two deliveries and one hazard, and every test here is about one of the three:

  * live - the note goes into the turn already running, over the provider's
    stdin. What makes that possible is a transport change (the prompt moves out
    of argv into a stdin that stays open), and what makes it SAFE is closing that
    stdin when the turn reports its result: a streaming-input CLI keeps its
    session alive until stdin reaches EOF, so a channel left open is a run that
    never returns. That is the hazard, and it is pinned from both sides.
  * queued - no turn in flight, so the note rides the next iteration's prompt.
  * the console - a Mode that consumes every key while a sentence is being
    typed, because `s` is the stop key one layer down.
"""

import json
import queue
import threading
import uuid

import pytest

from llm_loop import (appserver, cyclecore, operator, parallel, providers, runlifecycle,
                      streamrender, textwidth, wire)
from llm_loop import statusline as sl
from llm_loop import termio as tio
from llm_loop.agentwork import AgentCommand, Driver
from llm_loop.providers import build_agent_argv, start_agent_process

from _runfixtures import MemListDriver, isolated_run, par_args, seq_args


@pytest.fixture(autouse=True)
def _isolated_run(tmp_path, monkeypatch):
    with isolated_run(monkeypatch, tmp_path):
        yield


@pytest.fixture(autouse=True)
def _live_messages_on(_isolated_run):
    """The default transport, whatever the environment of the test machine says.

    Through the setter, not the private global: it is what a runner flips.
    `isolated_run` puts the transport back, which is why it is requested first.
    """
    providers.set_live_messages(True)


# --- the transport ------------------------------------------------------------


def test_claude_argv_moves_the_prompt_onto_the_stream():
    """`--input-format stream-json` ignores an argv prompt, so it must not be there."""
    argv = build_agent_argv(AgentCommand("work", "opus"), "claude", "/repo")

    assert "work" not in argv
    assert argv[argv.index("--input-format") + 1] == "stream-json"
    assert "--replay-user-messages" in argv          # the delivery receipt
    assert argv[argv.index("--output-format") + 1] == "stream-json"


def test_codex_live_transport_uses_app_server():
    argv = build_agent_argv(AgentCommand("work", "gpt-test"), "codex", "/repo")

    assert argv == ["codex", "app-server", "--stdio"]
    assert providers.live_messages_enabled("codex")


def _capture_status_app(monkeypatch):
    """Make both runners build a headless StatusApp, and report what it was given.

    Returns a dict that gains `messages` — the mailbox the runner handed to the
    console — once the runner has built its status line. Both the sequential and
    the parallel test need exactly this, and they are asserting the same thing
    about two runners, so they share the patch rather than each carrying a copy.
    """
    seen = {}
    real_app_class = sl.StatusApp

    def _build(**kwargs):
        seen["messages"] = kwargs.get("messages")
        return real_app_class(terminal=tio.NullTerminal(),
                              input_source=tio.NullInputSource(), refresh=60,
                              **{k: v for k, v in kwargs.items()
                                 if k != "enabled"})

    monkeypatch.setattr(sl, "StatusApp", _build)
    return seen


class _Sink:
    """A stdin pipe that records what was written and whether it was closed."""

    def __init__(self):
        self.text = ""
        self.closed = False

    def write(self, value):
        if self.closed:
            raise ValueError("I/O operation on closed file")
        self.text += value
        return len(value)

    def flush(self):
        pass

    def close(self):
        self.closed = True

    def messages(self):
        """The user messages written so far, decoded."""
        return [json.loads(line)["message"]["content"][0]["text"]
                for line in self.text.splitlines() if line.strip()]


class _ClosableLines:
    """A line source that can also be closed, as a real `Popen.stdout` can.

    A bare iterator was enough while nothing but the render loop touched the
    stream; both runners now close it on the way out
    (`providers.reap_agent_process`), so a fake without `close` fails where a
    real process would not.
    """

    def __init__(self, lines):
        self._lines = iter(lines)
        self.closed = False

    def __iter__(self):
        return self._lines

    def close(self):
        self.closed = True


class _FakeProc:
    def __init__(self, stdout=(), stdin=None, returncode=0):
        self.stdin = stdin
        self.stdout = _ClosableLines(stdout)
        self._returncode = returncode

    def wait(self):
        return self._returncode

    def poll(self):
        # Always "already exited": stdout here is a finite iterable, so this
        # fake models a process whose stream has ended, never one still running.
        # Both runners ask before reaping (see `providers.reap_agent_process`),
        # and a fake that answered None would have the reaper signalling a pid
        # nobody owns.
        return self._returncode

    def terminate(self):
        pass


class _AppServerLines:
    """A blocking app-server stdout fed by the fake stdin below."""

    _END = object()

    def __init__(self):
        self.lines = queue.Queue()
        self.closed = False

    def __iter__(self):
        while True:
            line = self.lines.get(timeout=2)
            if line is self._END:
                return
            yield json.dumps(line) + "\n"

    def put(self, message):
        self.lines.put(message)

    def finish(self):
        self.lines.put(self._END)

    def close(self):
        self.closed = True


class _SteeringAppServerInput(_Sink):
    def __init__(self, output):
        super().__init__()
        self.output = output

    def write(self, value):
        written = super().write(value)
        request = json.loads(value)
        if request.get("method") == "turn/steer":
            text = request["params"]["input"][0]["text"]
            self.output.put({"id": request["id"],
                             "result": {"turnId": "turn-1"}})
            self.output.put({
                "method": "item/completed",
                "params": {"item": {"id": "note-1", "type": "userMessage",
                                    "clientId": request["params"]["clientUserMessageId"],
                                    "content": [{"type": "text", "text": text}]},
                           "threadId": "thread-1", "turnId": "turn-1",
                           "completedAtMs": 1},
            })
            self.output.put({
                "method": "turn/completed",
                "params": {"threadId": "thread-1",
                           "turn": {"id": "turn-1", "items": [],
                                    "status": "completed"}},
            })
            self.output.finish()
        return written


class _RawAppServer:
    def __init__(self):
        self.stdout = _AppServerLines()
        self.stdin = _SteeringAppServerInput(self.stdout)
        self.returncode = 0

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        return self.returncode

    def terminate(self):
        self.returncode = -15

    def kill(self):
        self.returncode = -9


def test_a_codex_note_uses_turn_steer_and_its_replay_is_logged(capsys):
    raw = _RawAppServer()
    proc = providers._CodexAppProcess(
        appserver.Connection(raw), [], thread_id="thread-1", turn_id="turn-1")
    mailbox = operator.Mailbox()
    delivered = []

    with providers.note_channel(proc, "codex", mailbox) as channel:
        sender = threading.Thread(
            target=lambda: delivered.append(mailbox.submit("check the hinges")))
        sender.start()
        for event in proc.stdout:
            if wire.event_type(event) == wire.TURN_COMPLETED:
                channel.close()
            streamrender._render_codex_event(event, mailbox)
        sender.join(timeout=2)

    request = next(json.loads(line) for line in raw.stdin.text.splitlines()
                   if json.loads(line).get("method") == "turn/steer")
    assert request["params"]["threadId"] == "thread-1"
    assert request["params"]["expectedTurnId"] == "turn-1"
    assert operator.LIVE_NOTE_HEADER in request["params"]["input"][0]["text"]
    assert delivered and delivered[0].live
    assert "operator note: check the hinges" in capsys.readouterr().out
    assert raw.stdin.closed


def test_the_prompt_is_written_as_a_user_message_and_the_pipe_stays_open(monkeypatch):
    sink = _Sink()
    monkeypatch.setattr(providers.subprocess, "Popen",
                        lambda argv, **kwargs: _FakeProc(stdin=sink))

    proc = start_agent_process(["claude", "-p"], "claude", "do the thing", "/repo")

    assert proc.stdin is sink
    assert sink.messages() == ["do the thing"]
    assert not sink.closed, "the console needs this pipe for the whole turn"


# --- the mailbox --------------------------------------------------------------


def test_a_note_with_no_turn_in_flight_waits_for_the_next_prompt():
    mailbox = operator.Mailbox()

    first = mailbox.submit("check the kit README")
    second = mailbox.submit("  and the export contract  ")

    assert (first.live, first.queued) == (False, 1)
    assert second.queued == 2
    assert mailbox.queued_count == 2
    assert mailbox.take_queued() == ["check the kit README",
                                     "and the export contract"]
    assert mailbox.queued_count == 0, "take_queued drains"


def test_an_empty_note_is_not_a_note():
    mailbox = operator.Mailbox()

    assert mailbox.submit("   ") is None
    assert mailbox.queued_count == 0


def test_a_live_note_is_framed_before_the_agent_sees_it():
    """A bare imperative arriving mid-turn reads like a prompt injection."""
    sink = _Sink()
    mailbox = operator.Mailbox()
    operator.AgentChannel(sink, mailbox)      # attaches itself

    delivery = mailbox.submit("use the kit's lathe")

    assert delivery.live
    written = sink.messages()[0]
    assert written.endswith("use the kit's lathe")
    assert operator.LIVE_NOTE_HEADER in written


def test_a_closed_channel_takes_the_mailbox_with_it():
    """Closing detaches, so a note typed afterwards is simply a queued note."""
    sink = _Sink()
    mailbox = operator.Mailbox()
    operator.AgentChannel(sink, mailbox).close()   # the result event won

    delivery = mailbox.submit("too late")

    assert not delivery.live and delivery.queued == 1
    assert delivery.error == "", "there was no live attempt to report"
    assert mailbox.take_queued() == ["too late"], "a lost note is never dropped"


def test_a_note_that_loses_the_race_with_the_pipe_is_queued():
    """The window the detach cannot close: the channel is still attached and
    the pipe under it is already gone."""
    sink = _Sink()
    mailbox = operator.Mailbox()
    operator.AgentChannel(sink, mailbox)
    sink.close()                    # the process died mid-turn

    delivery = mailbox.submit("too late")

    assert not delivery.live and delivery.queued == 1
    assert delivery.error, "a failed live attempt has to say so"
    assert mailbox.take_queued() == ["too late"]


def test_a_turn_ends_while_its_last_note_waits_for_an_answer(monkeypatch):
    """`close` runs on the thread that reads the answers: waiting there for the
    note's own is waiting for nobody."""
    monkeypatch.setattr(providers, "APP_SERVER_RESPONSE_TIMEOUT", 30.0)
    steered = threading.Event()

    class Mute(_Sink):
        def write(self, value):
            super().write(value)
            steered.set()

    raw = _RawAppServer()
    raw.stdin = Mute()
    raw.stdout.finish()
    proc = providers._CodexAppProcess(
        appserver.Connection(raw), [], thread_id="thread-1", turn_id="turn-1")
    mailbox = operator.Mailbox()
    channel = operator.AgentChannel(proc.stdin, mailbox)
    delivered = []
    sender = threading.Thread(
        target=lambda: delivered.append(mailbox.submit("one more thing")), daemon=True)
    sender.start()
    assert steered.wait(10)
    closer = threading.Thread(target=channel.close, daemon=True)
    closer.start()
    closer.join(10)
    assert not closer.is_alive() and channel.closed
    sender.join(10)
    assert delivered == [operator.Delivery(live=False, queued=1, error="the turn is over")]
    assert mailbox.take_queued() == ["one more thing"]
    assert raw.stdin.closed


def test_a_note_the_agent_echoed_is_not_queued_when_its_turn_ends_first():
    """Echo, completion, and the acknowledgement last: the turn's end fails the
    request, but the agent has the note, and queued it would come twice."""
    steered = threading.Event()
    requests = []

    class Mute(_Sink):
        def write(self, value):
            super().write(value)
            requests.append(json.loads(value))
            steered.set()

    raw = _RawAppServer()
    raw.stdin = Mute()
    proc = providers._CodexAppProcess(
        appserver.Connection(raw), [], thread_id="thread-1", turn_id="turn-1")
    mailbox = operator.Mailbox()
    delivered = []
    with providers.note_channel(proc, "codex", mailbox) as channel:
        sender = threading.Thread(
            target=lambda: delivered.append(mailbox.submit("one more thing")), daemon=True)
        sender.start()
        assert steered.wait(10)
        request, = requests
        raw.stdout.put({"method": "item/completed", "params": {
            "item": {"id": "note-1", "type": "userMessage",
                     "content": request["params"]["input"]},
            "threadId": "thread-1", "turnId": "turn-1", "completedAtMs": 1}})
        raw.stdout.put({"method": "turn/completed", "params": {
            "threadId": "thread-1",
            "turn": {"id": "turn-1", "items": [], "status": "completed"}}})
        for event in proc.stdout:
            if wire.event_type(event) == wire.TURN_COMPLETED:
                channel.close()
                sender.join(10)
                raw.stdout.put({"id": request["id"], "result": {"turnId": "turn-1"}})
                raw.stdout.finish()
            streamrender._render_codex_event(event, mailbox)
    assert delivered == [operator.Delivery(live=True, queued=0)]
    assert mailbox.take_pending() == ([], [], 0)


@pytest.mark.parametrize("raw", [False, True])
def test_a_note_echoed_after_its_acknowledgement_timed_out_leaves_the_queue(
        monkeypatch, raw, capsys):
    """The server took the note and was only slow to say so: the turn goes on,
    and the echo proves the receipt, shown (`raw`) or rendered."""
    monkeypatch.setattr(providers, "APP_SERVER_RESPONSE_TIMEOUT", 0.0)
    requests, mailbox, delivered = [], operator.Mailbox(), []

    class Mute(_Sink):
        def write(self, value):
            super().write(value)
            requests.append(json.loads(value))

    server = _RawAppServer()
    server.stdin = Mute()
    proc = providers._CodexAppProcess(
        appserver.Connection(server), [], thread_id="thread-1", turn_id="turn-1")

    class Stdout:
        # Typed while the turn runs, on this thread: the order is the test's.
        def __iter__(self):
            delivered.append(mailbox.submit("one more thing"))
            queued.append(mailbox.queued_count)
            request, = requests
            server.stdout.put({"id": request["id"], "result": {"turnId": "turn-1"}})
            server.stdout.put({"method": "item/completed", "params": {
                "item": {"id": "note-1", "type": "userMessage",
                         "content": request["params"]["input"]},
                "threadId": "thread-1", "turnId": "turn-1", "completedAtMs": 1}})
            server.stdout.put({"method": "turn/completed", "params": {
                "threadId": "thread-1",
                "turn": {"id": "turn-1", "items": [], "status": "completed"}}})
            server.stdout.finish()
            return iter(stream)

        def __getattr__(self, name):
            return getattr(stream, name)

    stream, queued = proc.stdout, []
    proc.stdout = Stdout()
    monkeypatch.setattr(streamrender, "start_agent_process", lambda *args: proc)
    assert streamrender.run_agent_streaming(
        ["codex"], "codex", raw, prompt="task", mailbox=mailbox) == 0
    assert not delivered[0].live and queued == [1], "nothing timed out: nothing staged"
    assert mailbox.take_pending() == ([], [], 0)
    assert ("operator note: one more thing" in capsys.readouterr().out) == (not raw)


def test_a_note_whose_delivery_failed_is_reported_once():
    """It waits both in the queue and for a late echo; once it has gone into a
    prompt, or into the closing report, nothing of it is left."""
    def failed_note():
        mailbox, sink = operator.Mailbox(), _Sink()
        operator.AgentChannel(sink, mailbox)
        sink.close()
        assert not mailbox.submit("too late").live
        return mailbox

    assert failed_note().take_pending() == (["too late"], [], 0)
    mailbox = failed_note()
    assert mailbox.take_queued() == ["too late"]
    assert mailbox.take_pending() == ([], [], 0)


@pytest.mark.parametrize("raw", [False, True])
def test_a_raw_run_counts_the_receipt_of_a_note_too(monkeypatch, raw):
    """Uncounted, the note is reported as unconfirmed at the end of the run,
    or goes to the agent again when its acknowledgement fails."""
    sink, mailbox = _Sink(), operator.Mailbox()

    def stream():
        assert mailbox.submit("skip the fasteners").live
        yield json.dumps({"type": "user", "message": {"role": "user", "content": [
            {"type": "text", "text": sink.messages()[-1]}]}})
        yield json.dumps(_RESULT)

    monkeypatch.setattr(streamrender, "start_agent_process",
                        lambda *args: _FakeProc(stdout=stream(), stdin=sink))
    streamrender.run_agent_streaming(["claude", "-p"], "claude", raw,
                                     prompt="task", mailbox=mailbox)
    assert mailbox.take_pending() == ([], [], 0)


class _Turn:
    """A turn whose acknowledgements are the test's: `lost` ones fail the
    delivery though the provider may have read the note."""

    def __init__(self, mailbox, lost=False):
        self.mailbox, self.lost, self.sent = mailbox, lost, []
        mailbox.attach(self)

    def send(self, text, message_id):
        self.sent.append((text, message_id))
        if self.lost:
            raise operator.ChannelError("not acknowledged")

    def echo(self, index, provider="claude", with_id=True):
        """The replay of note `index`, as `provider` writes it."""
        text, message_id = self.sent[index]
        content = [{"type": "text", "text": text}]
        if provider == "claude":
            event = {"type": "user", "message": {"role": "user", "content": content},
                     "uuid": message_id if with_id else "of-its-own"}
        else:
            event = wire.codex_app_event({"method": "item/completed", "params": {"item": {
                "type": "userMessage", "id": "item-1", "content": content,
                "clientId": message_id if with_id else None}}})
        return operator.claim_notes(event, provider, self.mailbox)


@pytest.mark.parametrize("provider", ["claude", "codex"])
@pytest.mark.parametrize("failed_first", [True, False])
def test_the_echo_of_one_note_is_not_the_receipt_of_its_twin(provider, failed_first):
    """Typed twice, delivered once: by text alone the echo of the note that
    arrived took the other one out of the queue."""
    mailbox = operator.Mailbox()
    turn = _Turn(mailbox, lost=failed_first)
    mailbox.submit("again")
    turn.lost = not failed_first
    mailbox.submit("again")
    arrived, lost = (1, 0) if failed_first else (0, 1)
    assert turn.echo(arrived, provider) == ["again"]
    assert turn.echo(arrived, provider) == [], "one receipt, however often it is replayed"
    assert mailbox.queued_count == 1
    assert turn.echo(lost, provider) == ["again"]
    assert mailbox.take_pending() == ([], [], 0)


@pytest.mark.parametrize("failed_first", [True, False])
def test_an_echo_without_our_id_leaves_the_queued_twin(failed_first):
    """Nothing tells whose it is: the queued note may go twice, never not at all."""
    mailbox = operator.Mailbox()
    turn = _Turn(mailbox, lost=failed_first)
    mailbox.submit("again")
    turn.lost = not failed_first
    mailbox.submit("again")
    assert turn.echo(0, with_id=False) == ["again"]
    assert mailbox.queued_count == 1
    assert turn.echo(1, with_id=False) == ["again"]
    assert mailbox.take_pending() == ([], [], 0)


def test_an_echo_without_our_id_does_not_vouch_for_a_write_that_fails():
    """The twin typed later is taken and echoed while the first is still being
    written: were the echo the first one's, its failure would lose it."""
    mailbox, echoed = operator.Mailbox(), []

    class Overtaken(_Turn):
        def send(self, text, message_id):
            super().send(text, message_id)
            if len(self.sent) == 1:
                assert self.mailbox.submit("again").live
                echoed.append(self.echo(1, with_id=False))
                raise operator.ChannelError("broken")

    Overtaken(mailbox)
    assert not mailbox.submit("again").live
    assert echoed == [["again"]]
    assert mailbox.take_pending() == (["again"], [], 0)


@pytest.mark.parametrize("with_id", [True, False])
def test_a_note_of_an_earlier_turn_does_not_take_a_later_one_s_receipt(with_id):
    """The first turn ended without replaying its note; the second one's echo
    is of the note typed in it, which must not go out again."""
    mailbox = operator.Mailbox()
    _Turn(mailbox)
    assert mailbox.submit("again").live
    mailbox.detach()
    turn = _Turn(mailbox, lost=True)
    assert not mailbox.submit("again").live
    mailbox.detach()        # a raw stream's echo may come after the result
    assert turn.echo(0, with_id=with_id) == ["again"]
    assert mailbox.take_pending() == ([], ["again"], 0)


@pytest.mark.parametrize("provider", ["claude", "codex"])
@pytest.mark.parametrize("with_id", [True, False])
def test_a_multi_line_note_is_receipted(provider, with_id):
    text = "first line\n\n  - indented\nlast"
    mailbox = operator.Mailbox()
    turn = _Turn(mailbox, lost=True)
    mailbox.submit(text)
    assert turn.echo(0, provider, with_id) == [text]
    assert mailbox.take_pending() == ([], [], 0)


def test_two_notes_in_one_replayed_message_are_both_receipted():
    mailbox = operator.Mailbox()
    turn = _Turn(mailbox, lost=True)
    mailbox.submit("one")
    mailbox.submit("two")
    event = {"type": "user", "uuid": turn.sent[1][1], "message": {"role": "user", "content": [
        {"type": "text", "text": text} for text, _id in turn.sent]}}
    assert operator.claim_notes(event, "claude", mailbox) == ["one", "two"]
    assert mailbox.take_pending() == ([], [], 0)


def test_a_queued_note_is_receipted_however_many_followed_it():
    """The receipt window dropped its record while its copy stayed queued, and
    the late echo then left it there to go out again."""
    count = operator.MAX_AWAITING_ECHO + 5
    mailbox = operator.Mailbox()
    turn = _Turn(mailbox, lost=True)
    for index in range(count):
        mailbox.submit(f"failed {index}")
    turn.lost = False
    for index in range(count):
        mailbox.submit(f"taken {index}")
    assert mailbox.queued_count == count
    assert [turn.echo(index) for index in range(count)] == [
        [f"failed {index}"] for index in range(count)]
    queued, unconfirmed, forgotten = mailbox.take_pending()
    assert (queued, len(unconfirmed), forgotten) == ([], operator.MAX_AWAITING_ECHO, 5)


def test_a_note_s_id_goes_out_as_the_uuid_its_replay_hands_back():
    sink, mailbox = _Sink(), operator.Mailbox()
    operator.AgentChannel(sink, mailbox)
    mailbox.submit("mind the bevels")
    sent = json.loads(sink.text)
    assert str(uuid.UUID(sent["uuid"])) == sent["uuid"]
    assert operator.claim_notes(sent, "claude", mailbox) == ["mind the bevels"]


def test_a_failed_write_leaves_the_pipe_for_close_to_close():
    """The failure refuses further notes; a CLI that is still alive ends only
    once its stdin is closed."""
    class Failing(_Sink):
        def write(self, value):
            raise OSError("no")

    sink, mailbox = Failing(), operator.Mailbox()
    channel = operator.AgentChannel(sink, mailbox)
    assert not mailbox.submit("one").live
    assert channel.closed and not sink.closed
    channel.close()
    assert sink.closed


def test_closing_a_plain_pipe_leaves_a_note_in_the_middle_of_its_write_whole():
    """The close does not wait for the write, nor cut it; the note behind it is
    refused, not written into its middle."""
    writing, release, second = threading.Event(), threading.Event(), threading.Event()

    class Slow(_Sink):
        def write(self, value):
            if writing.is_set():
                second.set()
            writing.set()
            assert release.wait(30)
            return super().write(value)

    sink, mailbox = Slow(), operator.Mailbox()
    channel = operator.AgentChannel(sink, mailbox)
    delivered = {}

    def submit(text):
        sender = threading.Thread(
            target=lambda: delivered.update({text: mailbox.submit(text)}), daemon=True)
        sender.start()
        return sender

    senders = [submit("first")]
    try:
        assert writing.wait(10)
        senders.append(submit("second"))
        assert not second.wait(0.5)     # only a missing order can end this early
        closer = threading.Thread(target=channel.close, daemon=True)
        closer.start()
        closer.join(10)
        assert not closer.is_alive() and not sink.closed
    finally:
        release.set()
    for sender in senders:
        sender.join(10)
    assert delivered["first"].live and not delivered["second"].live
    assert len(sink.messages()) == 1 and sink.closed
    assert mailbox.take_queued() == ["second"]


def test_only_this_mailboxs_own_notes_are_claimed_from_the_replay():
    """--replay-user-messages echoes the ITERATION PROMPT back too."""
    sink = _Sink()
    mailbox = operator.Mailbox()
    operator.AgentChannel(sink, mailbox)      # attaches itself
    mailbox.submit("mind the bevels")
    framed = sink.messages()[0]

    assert mailbox.claim_echo("Generate Blender build scripts for …") is None
    assert mailbox.claim_echo(framed) == "mind the bevels"
    assert mailbox.claim_echo(framed) is None, "a receipt is claimed once"


def test_the_note_goes_out_in_the_shape_the_renderers_read_back():
    """The write half of the round trip, pinned against the read half.

    A note leaves as a `user` event on stdin and comes back on the stream, where
    both renderers pick it apart with `wire.message_blocks` / `block_type` /
    `block_text` and hand the text to `claim_echo`. `wire.user_message` is the one
    place that shape is written, and its docstring calls the two halves one fact —
    but nothing checked it: measured 2026-08-24 by mutation, spelling the role
    `assistant` left the whole suite green, and the CLI would have rejected every
    note at runtime. So the pin reads the written line back THROUGH the renderer's
    own accessors rather than comparing it to a second copy of the literal.
    """
    line = operator.user_message_line("mind the bevels")
    event = json.loads(line)

    assert line.endswith("\n")
    assert wire.event_type(event) == wire.USER
    assert event["message"]["role"] == "user"
    block, = wire.message_blocks(event)
    assert wire.block_type(block) == wire.BLOCK_TEXT
    assert wire.block_text(block) == "mind the bevels"


def test_queued_notes_are_appended_to_the_prompt_as_a_named_section():
    prompt = operator.append_notes("Do the task.\n", ["one", "two"])

    assert prompt.startswith("Do the task.")
    assert operator.QUEUED_NOTES_HEADER in prompt
    assert prompt.rstrip().endswith("- two")
    assert operator.append_notes("Do the task.", []) == "Do the task."


# --- the runner: the channel's lifetime ----------------------------------------


def _events(*events):
    return [json.dumps(ev) for ev in events]


_RESULT = {"type": "result", "subtype": "success", "total_cost_usd": 0.1}


def _run_streaming(monkeypatch, lines, sink, mailbox):
    monkeypatch.setattr(
        streamrender, "start_agent_process",
        lambda *args: _FakeProc(stdout=lines, stdin=sink))
    return streamrender.run_agent_streaming(["claude", "-p"], "claude", False,
                                            prompt="task", mailbox=mailbox)


def test_the_result_event_closes_stdin_before_the_stream_ends(monkeypatch):
    """Closing stdin is how a streaming-input session ends — nothing else does.

    Observed from INSIDE the stream: the close after the loop would satisfy a
    test that only looks at the sink afterwards, so this one submits a note
    between the result event and the last line and requires it to be refused.
    """
    sink, mailbox = _Sink(), operator.Mailbox()
    afterwards = []

    def stream():
        yield json.dumps(_RESULT)
        afterwards.append(mailbox.submit("a moment too late"))
        yield json.dumps({"type": "system", "subtype": "anything"})

    assert _run_streaming(monkeypatch, stream(), sink, mailbox) == 0
    assert sink.closed
    assert not afterwards[0].live and afterwards[0].queued == 1, \
        "the turn had reported, so the note belongs to the next iteration"


def test_stdin_is_closed_even_when_no_result_ever_arrives(monkeypatch):
    """A crash that swallows `result` must not be able to hang the loop."""
    sink, mailbox = _Sink(), operator.Mailbox()

    _run_streaming(monkeypatch, _events({"type": "system", "subtype": "init"}),
                   sink, mailbox)

    assert sink.closed


def test_stdin_is_closed_when_the_render_loop_raises(monkeypatch):
    """The `finally`: an exception is the one path neither other close covers."""
    sink, mailbox = _Sink(), operator.Mailbox()

    def stream():
        yield json.dumps({"type": "system", "subtype": "init"})
        raise RuntimeError("the renderer blew up")

    with pytest.raises(RuntimeError):
        _run_streaming(monkeypatch, stream(), sink, mailbox)

    assert sink.closed


@pytest.mark.parametrize("runner", ["sequential", "parallel"])
def test_the_pipe_is_closed_even_with_nobody_listening(monkeypatch, runner):
    """A transport with no mailbox must still not leave the CLI alive.

    Measured before the fix: the turn's result came back in 2.7 s and the call
    returned only when the process was killed at 90 s, because the close was
    wired to the mailbox rather than to the transport.
    """
    sink = _Sink()
    proc = _FakeProc(stdout=_events(_RESULT), stdin=sink)

    if runner == "sequential":
        monkeypatch.setattr(streamrender, "start_agent_process",
                            lambda *args: proc)
        streamrender.run_agent_streaming(["claude", "-p"], "claude", False,
                                         prompt="task", mailbox=None)
    else:
        monkeypatch.setattr(parallel, "start_agent_process",
                            lambda *args: proc)
        parallel.run_job(1, AgentCommand("task", "opus", "item", "claude"))

    assert sink.closed


def test_a_note_typed_during_the_turn_reaches_the_agents_stdin(monkeypatch, capsys):
    """The whole point: advice about the task that is running, not the next one."""
    sink, mailbox = _Sink(), operator.Mailbox()
    delivered = []

    def stream():
        yield json.dumps({"type": "system", "subtype": "init", "model": "opus"})
        # Typed at the console while the turn is in flight. Called from here
        # rather than from a second thread so the ordering is a fact of the
        # test, not a race it has to win.
        delivered.append(mailbox.submit("skip the fasteners"))
        yield json.dumps({"type": "user", "message": {"role": "user", "content": [
            {"type": "text", "text": sink.messages()[-1]}]}})   # the CLI's replay
        yield json.dumps(_RESULT)

    _run_streaming(monkeypatch, stream(), sink, mailbox)

    assert delivered[0].live
    # start_agent_process is stubbed here, so the pipe holds the note alone;
    # that the PROMPT goes through the same pipe is pinned above.
    assert sink.messages() == [operator.frame_live("skip the fasteners")]
    # The replay is what puts the note in the console log, at the point in the
    # stream where the agent actually got it.
    assert "operator note: skip the fasteners" in capsys.readouterr().out


def test_the_replay_may_carry_its_text_as_a_bare_string(monkeypatch, capsys):
    """The CLI does not always echo the block LIST it was given.

    Measured 2026-09-02 from a live run: the replayed `user` event came back as
    `{"message": {"content": "…"}}`, the text itself where a list of blocks was
    sent. Both renderers iterate `wire.message_blocks`, so they walked the string
    character by character and the run died on `'str' object has no attribute
    'get'` — inside the note path, which is the one thing a note is for. A
    string content is the one text block it means, so the note is still claimed.
    """
    sink, mailbox = _Sink(), operator.Mailbox()

    def stream():
        mailbox.submit("skip the fasteners")
        yield json.dumps({"type": "user",
                          "message": {"role": "user",
                                      "content": sink.messages()[-1]}})
        yield json.dumps(_RESULT)

    _run_streaming(monkeypatch, stream(), sink, mailbox)

    assert "operator note: skip the fasteners" in capsys.readouterr().out


def test_the_replayed_iteration_prompt_is_not_printed_as_a_note(monkeypatch, capsys):
    sink, mailbox = _Sink(), operator.Mailbox()
    replayed_prompt = {"type": "user", "message": {"role": "user", "content": [
        {"type": "text", "text": "task"}]}}

    _run_streaming(monkeypatch, _events(replayed_prompt, _RESULT), sink, mailbox)

    assert "operator note" not in capsys.readouterr().out


# --- the runner: a queued note reaches the next prompt --------------------------


class _TwoIterationDriver(Driver):
    def __init__(self):
        self.served = 0

    def next_command(self):
        if self.served >= 2:
            return None
        self.served += 1
        return AgentCommand("Do the task.", "", f"item-{self.served}")


def _seq_args(project_dir, **fields):
    # A bounded run: the loop then skips the usage machinery entirely, which is
    # what keeps this test off the network and away from the quota policy.
    return seq_args(project_dir, max=3, no_statusline=True, **fields)


def test_a_queued_note_rides_the_next_iterations_prompt(tmp_path, monkeypatch):
    prompts = []
    mailboxes = []
    real_mailbox = operator.Mailbox

    def _mailbox():
        box = real_mailbox()
        mailboxes.append(box)
        return box

    monkeypatch.setattr(operator, "Mailbox", _mailbox)

    def fake_run(cmd, raw, partial, prompt="", mailbox=None):
        prompts.append(prompt)
        if len(prompts) == 1:
            mailbox.submit("prefer the kit's lathe")   # typed between iterations
        return 0

    monkeypatch.setattr(cyclecore, "run_claude_streaming", fake_run)
    # Bounded runs skip the quota GATE but still bookend themselves with a usage
    # snapshot; a unit test has no business on the network for either.
    monkeypatch.setattr(runlifecycle, "usage_source_for", lambda provider: None)

    cyclecore.run_loop(_TwoIterationDriver(), _seq_args(tmp_path),
                       app_name="pytest-operator", setup_logging=False,
                       wait_on_start=False)

    assert prompts[0] == "Do the task."
    assert operator.QUEUED_NOTES_HEADER in prompts[1]
    assert prompts[1].rstrip().endswith("- prefer the kit's lathe")
    assert mailboxes[0].queued_count == 0


def test_no_live_messages_puts_the_prompt_back_in_argv(tmp_path, monkeypatch):
    """The rescue hatch, driven the way a user reaches it: through the runner."""
    seen = {}

    def fake_run(cmd, raw, partial, prompt="", mailbox=None):
        seen["argv"] = cmd
        seen["mailbox"] = mailbox
        return 0

    monkeypatch.setattr(cyclecore, "run_claude_streaming", fake_run)
    monkeypatch.setattr(runlifecycle, "usage_source_for", lambda provider: None)
    args = _seq_args(tmp_path, no_live_messages=True)

    cyclecore.run_loop(_TwoIterationDriver(), args, app_name="pytest-operator",
                       setup_logging=False, wait_on_start=False)

    assert "Do the task." in seen["argv"], "the prompt has nowhere else to go"
    assert "--input-format" not in seen["argv"]
    assert "--replay-user-messages" not in seen["argv"]
    # The key still works; only the delivery is different, so the mailbox stays.
    assert seen["mailbox"] is not None


def test_a_note_the_run_never_delivered_is_reported(tmp_path, monkeypatch,
                                                    capsys):
    """A queued note promises "the next iteration" — there is not always one."""
    monkeypatch.setattr(runlifecycle, "usage_source_for", lambda provider: None)

    def fake_run(cmd, raw, partial, prompt="", mailbox=None):
        mailbox.submit("typed while the last item was running")
        return 0

    monkeypatch.setattr(cyclecore, "run_claude_streaming", fake_run)

    class _OneItem(_TwoIterationDriver):
        def next_command(self):
            return super().next_command() if self.served < 1 else None

    cyclecore.run_loop(_OneItem(), _seq_args(tmp_path),
                       app_name="pytest-operator", setup_logging=False,
                       wait_on_start=False)

    out = capsys.readouterr().out
    assert "1 undelivered operator note" in out
    assert "typed while the last item was running" in out


def test_the_sequential_status_line_is_given_the_runs_mailbox(tmp_path,
                                                              monkeypatch):
    """The console's end of the wire: without this the `m` key is not offered."""
    seen = _capture_status_app(monkeypatch)
    monkeypatch.setattr(cyclecore, "run_claude_streaming",
                        lambda cmd, raw, partial, prompt="", mailbox=None: 0)
    monkeypatch.setattr(runlifecycle, "usage_source_for", lambda provider: None)

    cyclecore.run_loop(_TwoIterationDriver(), _seq_args(tmp_path),
                       app_name="pytest-operator", setup_logging=False,
                       wait_on_start=False)

    assert isinstance(seen["messages"], operator.Mailbox)


# --- the console --------------------------------------------------------------


def _app(mailbox=None, stop_file=None):
    return sl.StatusApp(messages=mailbox, terminal=tio.NullTerminal(),
                        input_source=tio.NullInputSource(), refresh=60,
                        stop_file=stop_file)


def _type(app, text):
    for char in text:
        app.handle_event(tio.Key(char))


def test_the_message_key_is_absent_when_there_is_nobody_to_address():
    """A dry run hands out no mailbox, so there is no recipient."""
    keys = dict(_app().legend_entries())

    assert "m" not in keys
    assert "s" in keys, "the other keys are unaffected"


def test_typing_a_note_and_sending_it(tmp_path):
    mailbox = operator.Mailbox()
    app = _app(mailbox, stop_file=str(tmp_path / "stop"))

    app.handle_event(tio.Key("m"))
    _type(app, "use the studs")
    app.handle_event(tio.Key("\r"))

    assert mailbox.take_queued() == ["use the studs"]
    assert "queued for the next iteration" in app.snapshot().note
    assert app.mode.name == "message" and app.mode.buffer == "", \
        "Enter sends and stays: leaving here would hand the rest of a paste " \
        "to the normal keys"


def test_a_pasted_newline_cannot_reach_the_stop_key(tmp_path):
    """One burst, keys delivered one by one — the tail of a paste is still text."""
    mailbox = operator.Mailbox()
    stop = tmp_path / "stop"
    app = _app(mailbox, stop_file=str(stop))

    app.handle_event(tio.Key("m"))
    _type(app, "check the sizes\r")
    _type(app, "stop after this one")

    assert not stop.exists(), "a pasted note requested a stop"
    assert mailbox.take_queued() == ["check the sizes"]
    assert app.mode.buffer == "stop after this one"


def test_escape_clears_before_it_leaves(tmp_path):
    """Alt+key arrives as ESC + key, so a one-step Esc would leak that key."""
    app = _app(operator.Mailbox(), stop_file=str(tmp_path / "stop"))
    app.handle_event(tio.Key("m"))
    _type(app, "half a thought")

    app.handle_event(tio.Key("\x1b"))
    assert app.mode.name == "message" and app.mode.buffer == ""

    app.handle_event(tio.Key("\x1b"))
    assert app.mode.name == "normal"


def test_the_legend_stops_offering_keys_the_editor_has_taken(tmp_path):
    app = _app(operator.Mailbox(), stop_file=str(tmp_path / "stop"))
    assert "s" in dict(app.legend_entries())

    app.handle_event(tio.Key("m"))

    keys = dict(app.legend_entries())
    assert "s" not in keys, "`s` is a letter in here — the legend must not lie"
    assert keys == {"Enter": "send", "Esc": "clear / leave",
                    "←/→": "move", "^W/^U/^K": "erase"}


def test_the_stop_key_inside_a_note_is_a_letter_not_a_stop(tmp_path):
    """The reason this is a Mode: `s` one layer down halts the run."""
    stop = tmp_path / "stop"
    app = _app(operator.Mailbox(), stop_file=str(stop))

    app.handle_event(tio.Key("m"))
    _type(app, "stop after this one")

    assert not stop.exists()
    assert app.mode.buffer == "stop after this one"


def test_backspace_in_both_spellings(tmp_path):
    mailbox = operator.Mailbox()
    app = _app(mailbox, stop_file=str(tmp_path / "stop"))

    app.handle_event(tio.Key("m"))
    _type(app, "abc")
    app.handle_event(tio.Key("\x08"))      # msvcrt spelling
    app.handle_event(tio.Key("\x7f"))      # POSIX spelling

    assert app.mode.buffer == "a"
    assert mailbox.queued_count == 0, "nothing is sent until Enter"


def test_the_prompt_row_shows_the_end_of_a_long_line(tmp_path):
    """Measured in COLUMNS: a note in a double-width script is the normal case
    for this project, and a row counted in code points would wrap — which pushes
    the reserved region up a line and desynchronises every later repaint."""
    app = _app(operator.Mailbox(), stop_file=str(tmp_path / "stop"))
    app.handle_event(tio.Key("m"))
    _type(app, "码" * 100)

    row = app.render(width=40)[-1]

    assert textwidth.cell_width(row) <= 40
    assert row.startswith(" ✉ …")
    assert row.endswith("码" + sl.MessagePromptRow.caret)


def test_an_unbound_key_is_swallowed_rather_than_dispatched(tmp_path):
    """Whatever the terminal sends, nothing may fall through to the normal keys.

    Discriminating on the NOTE: a key reaching NormalMode is answered with
    "unknown key", so the hint being replaced is the visible symptom of a key
    that fell through.
    """
    app = _app(operator.Mailbox(), stop_file=str(tmp_path / "stop"))
    app.handle_event(tio.Key("m"))
    hint = app.snapshot().note

    app.handle_event(tio.Key("pgup"))
    app.handle_event(tio.Key("\x00"))

    assert app.mode.name == "message" and app.mode.buffer == ""
    assert app.snapshot().note == hint


# --- editing the line ----------------------------------------------------------


def test_the_cursor_moves_and_typing_lands_where_it_points(tmp_path):
    """The report this fixes: the line was append-only, so a typo three words
    back could only be reached by erasing everything after it."""
    app = _app(operator.Mailbox(), stop_file=str(tmp_path / "stop"))
    app.handle_event(tio.Key("m"))
    _type(app, "use the studs")

    for _ in range(len("studs")):
        app.handle_event(tio.Key("left"))
    _type(app, "big ")

    assert app.mode.buffer == "use the big studs"

    app.handle_event(tio.Key("home"))
    _type(app, "please ")
    app.handle_event(tio.Key("end"))
    _type(app, "!")

    assert app.mode.buffer == "please use the big studs!"


def test_backspace_and_delete_work_off_the_cursor(tmp_path):
    app = _app(operator.Mailbox(), stop_file=str(tmp_path / "stop"))
    app.handle_event(tio.Key("m"))
    _type(app, "abXcd")
    for _ in range(3):
        app.handle_event(tio.Key("left"))

    app.handle_event(tio.Key("delete"))          # forward: eats the X
    assert app.mode.buffer == "abcd"

    app.handle_event(tio.Key("\x7f"))            # backward: eats the b
    assert app.mode.buffer == "acd"


def test_word_moves_and_word_erase(tmp_path):
    app = _app(operator.Mailbox(), stop_file=str(tmp_path / "stop"))
    app.handle_event(tio.Key("m"))
    _type(app, "measure the second shelf")

    app.handle_event(tio.Key("wordleft"))        # Ctrl+Left, both platforms
    app.handle_event(tio.Key("\x17"))            # Ctrl+W: erase "second "
    assert app.mode.buffer == "measure the shelf"

    app.handle_event(tio.Key("wordright"))       # to the end of "shelf"
    _type(app, "!")
    assert app.mode.buffer == "measure the shelf!"


def test_the_kill_keys_cut_from_the_cursor(tmp_path):
    app = _app(operator.Mailbox(), stop_file=str(tmp_path / "stop"))
    app.handle_event(tio.Key("m"))
    _type(app, "keep this drop that")
    for _ in range(len("drop that")):
        app.handle_event(tio.Key("left"))

    app.handle_event(tio.Key("\x0b"))            # Ctrl+K
    assert app.mode.buffer == "keep this "

    app.handle_event(tio.Key("\x15"))            # Ctrl+U
    assert app.mode.buffer == ""


def test_the_cursor_stays_visible_in_a_line_wider_than_the_row(tmp_path):
    """A window that only ever showed the tail would scroll the caret off the
    moment the typist went back to fix something."""
    app = _app(operator.Mailbox(), stop_file=str(tmp_path / "stop"))
    app.handle_event(tio.Key("m"))
    _type(app, "码" * 100)
    for _ in range(60):
        app.handle_event(tio.Key("left"))

    row = app.render(width=40)[-1]

    assert textwidth.cell_width(row) <= 40
    assert sl.MessagePromptRow.caret in row
    assert row.startswith(" ✉ …") and row.endswith("…")


def test_sending_resets_the_cursor_with_the_buffer(tmp_path):
    """A cursor left behind would put the next note's first character in the
    middle of nothing."""
    mailbox = operator.Mailbox()
    app = _app(mailbox, stop_file=str(tmp_path / "stop"))
    app.handle_event(tio.Key("m"))
    _type(app, "first note")
    app.handle_event(tio.Key("home"))
    app.handle_event(tio.Key("\r"))

    _type(app, "second")

    assert app.mode.editor.cursor == len("second")
    assert app.mode.buffer == "second"


def test_a_pasted_line_lands_intact_at_the_cursor(tmp_path):
    """Ctrl+V is the terminal's own key: the clipboard arrives as an ordinary
    burst of characters, so paste is insertion — including into the middle."""
    app = _app(operator.Mailbox(), stop_file=str(tmp_path / "stop"))
    app.handle_event(tio.Key("m"))
    _type(app, "измерь полку")
    for _ in range(len("полку")):
        app.handle_event(tio.Key("left"))

    _type(app, "вторую\tсправа ")        # a tab inside the pasted fragment

    assert app.mode.buffer == "измерь вторую справа полку", \
        "a tab dropped outright would join the two words it separated"


def test_the_editor_refuses_what_it_does_not_own():
    """MessageMode gives Enter and Esc their own meaning, so the editor must not
    quietly consume them — nor any other key a later Mode may want."""
    editor = sl.LineEditor("ab")

    assert editor.handle("pgup") is False
    assert editor.handle("\r") is False
    assert editor.handle("\x1b") is False
    assert editor.buffer == "ab"


def test_the_legend_counts_what_is_still_waiting(tmp_path):
    mailbox = operator.Mailbox()
    app = _app(mailbox, stop_file=str(tmp_path / "stop"))
    mailbox.submit("one")
    mailbox.submit("two")

    assert dict(app.legend_entries())["m"] == "message (2 queued)"


def test_a_fleet_note_is_routed_to_the_selected_job(tmp_path):
    mailboxes = operator.MailboxSet([1, 2, 10])
    app = _app(mailboxes, stop_file=str(tmp_path / "stop"))

    app.handle_event(tio.Key("m"))
    assert app.mode.name == "message-target"
    _type(app, "10")
    app.handle_event(tio.Key("\r"))

    assert app.mode.name == "message"
    assert app.render(width=80)[-1].startswith(" ✉ job 10 ")
    _type(app, "check the long rails")
    app.handle_event(tio.Key("\r"))

    assert mailboxes.mailbox(1).queued_count == 0
    assert mailboxes.mailbox(2).queued_count == 0
    assert mailboxes.mailbox(10).take_queued() == ["check the long rails"]


def test_a_retired_mailbox_can_be_hidden_and_reactivated_without_losing_notes():
    mailboxes = operator.MailboxSet([1, 2])
    mailbox = mailboxes.mailbox(2)
    mailbox.submit("keep this for worker 2")

    mailboxes.deactivate(2)
    assert mailboxes.target_ids == (1,)
    assert mailboxes.queued_count == 1

    assert mailboxes.activate(2) is mailbox
    assert mailboxes.target_ids == (1, 2)
    assert mailbox.take_queued() == ["keep this for worker 2"]


def test_an_unknown_fleet_job_does_not_steal_the_note(tmp_path):
    mailboxes = operator.MailboxSet([1, 3])
    app = _app(mailboxes, stop_file=str(tmp_path / "stop"))
    app.handle_event(tio.Key("m"))
    _type(app, "2")

    app.handle_event(tio.Key("\r"))

    assert app.mode.name == "message-target"
    assert "job 2 is not available" in app.snapshot().note
    assert mailboxes.queued_count == 0


def test_fleet_undelivered_report_names_the_job(capsys):
    mailboxes = operator.MailboxSet([1, 2])
    mailboxes.mailbox(2).submit("finish the current drawing")

    operator.report_undelivered_notes(mailboxes)

    out = capsys.readouterr().out
    assert "1 undelivered operator note" in out
    assert "job 2: finish the current drawing" in out


def test_fleet_report_keeps_a_live_send_blocked_during_shutdown(capsys):
    started = threading.Event()
    release = threading.Event()

    class _BlockingBrokenPipe:
        def write(self, _text):
            started.set()
            assert release.wait(timeout=5)
            raise OSError("broken during shutdown")

        def flush(self):
            return None

        def close(self):
            return None

    mailboxes = operator.MailboxSet([1, 2])
    mailbox = mailboxes.mailbox(2)
    operator.AgentChannel(_BlockingBrokenPipe(), mailbox)
    deliveries = []
    sender = threading.Thread(
        target=lambda: deliveries.append(mailbox.submit("must survive Ctrl+C")))
    sender.start()
    try:
        assert started.wait(timeout=2)
        operator.report_undelivered_notes(mailboxes)
        out = capsys.readouterr().out
    finally:
        release.set()
        sender.join(timeout=2)

    assert not sender.is_alive()
    assert "1 operator note(s) whose live delivery was not" in out
    assert "confirmed:" in out
    assert "job 2: must survive Ctrl+C" in out
    assert deliveries and deliveries[0].reported
    assert mailboxes.queued_count == 0, \
        "a note already preserved by the report must not be queued afterward"


def test_fleet_report_catches_a_submit_before_live_framing(monkeypatch, capsys):
    started = threading.Event()
    release = threading.Event()
    real_frame_live = operator.frame_live

    def blocked_frame(text):
        started.set()
        assert release.wait(timeout=5)
        return real_frame_live(text)

    class _BrokenPipe:
        def write(self, _text):
            raise OSError("the write should be skipped after shutdown")

        def flush(self):
            return None

        def close(self):
            return None

    monkeypatch.setattr(operator, "frame_live", blocked_frame)
    mailboxes = operator.MailboxSet([1, 2])
    mailbox = mailboxes.mailbox(2)
    operator.AgentChannel(_BrokenPipe(), mailbox)
    deliveries = []
    sender = threading.Thread(
        target=lambda: deliveries.append(mailbox.submit("registered at entry")))
    sender.start()
    try:
        assert started.wait(timeout=2)
        operator.report_undelivered_notes(mailboxes)
        out = capsys.readouterr().out
    finally:
        release.set()
        sender.join(timeout=2)

    assert not sender.is_alive()
    assert "job 2: registered at entry" in out
    assert deliveries and deliveries[0].reported
    assert mailboxes.queued_count == 0


def test_fleet_report_discloses_receipts_aged_out_of_its_bound(capsys):
    mailbox = operator.Mailbox()
    operator.AgentChannel(_Sink(), mailbox)

    for index in range(operator.MAX_AWAITING_ECHO + 3):
        assert mailbox.submit(f"note {index}").live

    operator.report_undelivered_notes(mailbox)
    out = capsys.readouterr().out

    assert "tracking for 3 earlier live operator note(s)" in out
    assert "3 receipt(s) no longer tracked" in out


def test_concurrent_inflight_eviction_is_not_double_reported(capsys):
    count = operator.MAX_AWAITING_ECHO + 1
    entered = 0
    entered_lock = threading.Lock()
    all_entered = threading.Event()
    release = threading.Event()

    class _BlockingChannel:
        def send(self, _text, _message_id):
            nonlocal entered
            with entered_lock:
                entered += 1
                if entered == count:
                    all_entered.set()
            assert release.wait(timeout=5)
            raise operator.ChannelError("broken during shutdown")

    mailbox = operator.Mailbox()
    mailbox.attach(_BlockingChannel())
    deliveries = []
    senders = [
        threading.Thread(
            target=lambda index=index: deliveries.append(
                mailbox.submit(f"concurrent note {index}")))
        for index in range(count)
    ]
    for sender in senders:
        sender.start()
    try:
        assert all_entered.wait(timeout=2)
        operator.report_undelivered_notes(mailbox)
        out = capsys.readouterr().out
    finally:
        release.set()
        for sender in senders:
            sender.join(timeout=2)

    assert all(not sender.is_alive() for sender in senders)
    assert "aged out" not in out
    assert all(f"concurrent note {index}" in out for index in range(count))
    assert len(deliveries) == count and all(d.reported for d in deliveries)
    assert mailbox.queued_count == 0


# --- the parallel runner: one mailbox per worker -------------------------------


@pytest.mark.parametrize("jobs", [1, 2])
def test_every_parallel_worker_run_is_addressable(tmp_path, monkeypatch, jobs):
    seen = _capture_status_app(monkeypatch)
    monkeypatch.setattr(parallel, "run_job",
                        lambda job_id, cmd, mailbox=None: (0, 0.0, 0.01))

    parallel.run_parallel(MemListDriver(["a.md", "b.md"]),
                          par_args(tmp_path, jobs=jobs, no_statusline=True),
                          app_name="pytest-operator-parallel")

    messages = seen["messages"]
    assert isinstance(messages, operator.MailboxSet)
    assert messages.target_ids == tuple(range(1, jobs + 1))


def test_a_queued_fleet_note_rides_only_its_workers_prompt(tmp_path, monkeypatch):
    real_app_class = sl.StatusApp
    prompts = {}
    both_workers = threading.Barrier(2)

    def _build(**kwargs):
        messages = kwargs["messages"]
        messages.mailbox(2).submit("use the second fixture")
        return real_app_class(terminal=tio.NullTerminal(),
                              input_source=tio.NullInputSource(), refresh=60,
                              **{k: v for k, v in kwargs.items()
                                 if k != "enabled"})

    monkeypatch.setattr(sl, "StatusApp", _build)

    def record(job_id, command, mailbox=None):
        prompts[job_id] = command.prompt
        both_workers.wait(timeout=5)
        return 0, 0.0, 0.01

    monkeypatch.setattr(parallel, "run_job", record)
    parallel.run_parallel(MemListDriver(["a.md", "b.md"]),
                          par_args(tmp_path, jobs=2, no_statusline=True),
                          app_name="pytest-operator-parallel-routing")

    assert operator.QUEUED_NOTES_HEADER not in prompts[1]
    assert prompts[2].rstrip().endswith("- use the second fixture")
