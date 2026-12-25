"""`llm_loop.appserver`: the JSON-RPC transport both Codex app-server clients
stand on — the loop's provider process (`providers`) and the named worker
(`llm_agents.codex.protocol`).

The wire tests drive BOTH clients against the same stand-in server
(`llm_agents.codex.testing`), started as a real child, so a fix to the
transport is pinned once for the two of them.
"""

import subprocess
import os
import sys
import threading
import time
from types import SimpleNamespace

import pytest
from _fakeproc import JsonLinesProcess

from llm_loop import appserver, codex_usage, procend, providers
from llm_loop.agentwork import AgentCommand
from llm_agents.codex import protocol
from llm_agents.git.live_workers import WorkerJob
from llm_agents.codex.testing import wire as fake
from llm_agents.codex.testing.fixtures import no_badge  # noqa: F401


class _Lines(JsonLinesProcess):
    """A stand-in process that has already exited: the transport reads its
    stdout to the end."""

    returncode = 0

    def poll(self):
        return self.returncode


# --- the transport on its own ------------------------------------------------


def test_a_server_request_carrying_the_awaited_id_is_not_the_reply():
    """The server numbers its own requests: one with the client's id is a
    question routed onwards, and the reply is the message WITHOUT a method."""
    question = {"jsonrpc": "2.0", "id": 0, "method": "item/tool/requestUserInput",
                "params": {}}
    connection = appserver.Connection(_Lines(
        question, {"id": 0, "result": {"answer": 42}}))
    seen = []

    result = connection.request(appserver.message("initialize"), 5.0,
                                on_other=seen.append)

    assert result == {"answer": 42}
    assert seen == [question]


def test_a_reply_settles_only_its_own_request():
    """Ids count from `first_id`; a reply to an id nobody awaits is stale."""
    connection = appserver.Connection(_Lines(
        {"id": 6, "result": {"stale": True}}, {"id": 7, "result": {"mine": True}}),
        first_id=7)
    seen = []

    assert connection.request(appserver.message("thread/start"), 5.0,
                              on_other=seen.append) == {"mine": True}
    assert seen == [{"id": 6, "result": {"stale": True}}]
    assert connection.proc.sent()[0]["id"] == 7


def test_an_error_reply_names_the_request_and_the_server_s_words():
    connection = appserver.Connection(_Lines(
        {"id": 0, "error": {"code": -32600, "message": "input too large"}}))

    with pytest.raises(appserver.RpcError, match="^turn/start failed: input too large$"):
        connection.request(appserver.message("turn/start"), 5.0)


def test_lines_that_are_not_json_objects_arrive_as_written():
    connection = appserver.Connection(_Lines(
        "npm warn deprecated\n", "[1]\n", "\n", {"method": "x"}))

    items = [connection.take(time.monotonic() + 5, "test") for _ in range(4)]

    assert items == ["npm warn deprecated\n", "[1]\n", "\n", {"method": "x"}]


def test_the_end_of_the_stream_is_seen_by_every_later_wait():
    connection = appserver.Connection(_Lines())

    for _ in range(2):
        with pytest.raises(appserver.Closed, match="during turn"):
            connection.take(time.monotonic() + 5, "turn")
    assert connection.finished


def test_a_write_after_the_input_closed_is_refused():
    connection = appserver.Connection(_Lines())
    connection.close_input()
    connection.close_input()  # idempotent

    with pytest.raises(appserver.InputClosed):
        connection.start_request(appserver.message("turn/steer"))
    assert connection.proc.stdin.was_closed


def test_a_silent_server_times_out_and_its_death_carries_its_stderr(tmp_path):
    """A real child: the wait is bounded, and once the child dies its last
    stderr lines name the cause."""
    script = ("import sys, time\n"
              "sys.stdin.readline()\n"
              "print('auth expired', file=sys.stderr, flush=True)\n"
              "time.sleep(1)\n")
    connection = appserver.Connection(appserver.spawn([sys.executable, "-c", script]))
    try:
        with pytest.raises(TimeoutError, match="did not answer initialize in time"):
            connection.request(appserver.message("initialize"), 0.3)
        with pytest.raises(appserver.Closed, match=r"\(stderr: auth expired\)"):
            # 1 s sleep + interpreter exit; 15 s bounds a loaded machine.
            connection.take(time.monotonic() + 15, "turn")
    finally:
        connection.close()


# Past any pipe's buffer (64 KB on Linux and macOS), so its write blocks until
# the child reads.
_LONG = {"method": "turn/start", "params": {"text": "x" * 1_000_000}}

# Alive for longer than any bound below, and reads nothing.
_DEAF = "import time; time.sleep(60)"

# On Windows allow twice the 2 s stdin close plus 12 s job exit
# (windows_reap_budget), still half the stand-in's lifetime.
_ENDING_S = 30.0 if os.name == "nt" else 15.0


@pytest.mark.usefixtures("windows_reap_budget")
def test_a_server_that_stops_reading_is_ended_and_the_write_given_up(monkeypatch):
    """The write into a full pipe had no bound: the sender hung for as long as
    the server lived."""
    monkeypatch.setattr(appserver, "WRITE_TIMEOUT_S", 0.5)
    connection = appserver.connect([sys.executable, "-c", _DEAF], owned=True)
    try:
        began = time.monotonic()
        with pytest.raises(appserver.InputStalled, match="stopped reading its input"):
            connection.send(_LONG)
        assert connection.proc.poll() is not None
        with pytest.raises(appserver.InputStalled):
            connection.send({"method": "turn/interrupt"})
        with pytest.raises(appserver.Closed, match="stopped reading its input"):
            connection.take(time.monotonic() + _ENDING_S, "turn")
        connection.close()
        assert time.monotonic() - began < 0.5 + _ENDING_S
        # Freed by the ending, and not left on a dead server's pipe.
        connection._writer.join(_ENDING_S)
        assert not connection._writer.is_alive()
    finally:
        connection.close()


@pytest.mark.usefixtures("windows_reap_budget")
def test_a_write_its_sender_gave_up_on_is_still_timed(monkeypatch):
    """Only a waiting sender looked at the clock: a note given up on by its own
    deadline left a write that nobody would ever end."""
    monkeypatch.setattr(appserver, "WRITE_TIMEOUT_S", 2.0)
    connection = appserver.connect([sys.executable, "-c", _DEAF], owned=True)
    try:
        with pytest.raises(TimeoutError, match="did not answer turn/start in time"):
            connection.request(_LONG, 0.0)
        with pytest.raises(appserver.Closed, match="stopped reading its input"):
            connection.take(time.monotonic() + 2.0 + _ENDING_S, "turn")
        # EOF can precede the end of the watchdog's wait for the process.
        assert connection._stall_over.wait(_ENDING_S)
        assert connection.proc.poll() is not None
        connection._writer.join(_ENDING_S)
        assert not connection._writer.is_alive()
    finally:
        connection.close()


@pytest.fixture
def staged_connection(monkeypatch):
    """A connection to a stand-in, and the list of what its watchdog ended."""
    ended = []
    monkeypatch.setattr(appserver, "end_unless_exited", ended.append)
    connection = appserver.Connection(_Lines())
    yield connection, ended
    connection.close_input()


def test_a_write_that_was_taken_is_timed_no_longer(monkeypatch, staged_connection):
    """The write ends first, its bound passes next, and only then does the
    watchdog look: the clock is the test's, and the watchdog is seen to look."""
    connection, ended = staged_connection
    now, idle = [0.0], threading.Event()
    monkeypatch.setattr(appserver, "time", SimpleNamespace(monotonic=lambda: now[0]))
    condition = connection._write_state
    real_wait = condition.wait

    def wait(timeout=None):
        if timeout is None:
            idle.set()  # the watchdog has no write to time
        return real_wait(timeout)

    monkeypatch.setattr(condition, "wait", wait)
    connection.send({"method": "first"})
    with condition:
        idle.clear()
        now[0] += 10 * appserver.WRITE_TIMEOUT_S
        condition.notify_all()
    assert idle.wait(30), "the watchdog still times the write"
    assert not connection.stalled and ended == []
    connection.send({"method": "second"})
    assert [body["method"] for body in connection.proc.sent()] == ["first", "second"]


def test_a_write_that_ends_after_the_verdict_is_still_a_stall(
        monkeypatch, staged_connection):
    """The other order: the server takes the message once it was found hung.
    It is being ended, so the sender must not count the message as sent."""
    connection, ended = staged_connection
    monkeypatch.setattr(appserver, "WRITE_TIMEOUT_S", 0.05)

    def flush():
        deadline = time.monotonic() + 30
        while not connection.stalled and time.monotonic() < deadline:
            time.sleep(0.005)

    monkeypatch.setattr(connection.proc.stdin, "flush", flush)
    with pytest.raises(appserver.InputStalled):
        connection.send({"method": "first"})
    assert connection._stall_over.wait(30) and ended == [connection.proc]


def test_a_callers_deadline_passing_in_a_write_does_not_cost_the_server(tmp_path):
    """The caller has little time left; the server is only slow to read. The
    request times out, and its message arrives whole all the same. The server
    reads nothing until the request is over, so a write that held its sender
    would last until the server gives up."""
    go = tmp_path / "go"
    script = ("import os, sys, time\n"
              "end = time.monotonic() + 20\n"
              "while not os.path.exists(sys.argv[1]):\n"
              "    if time.monotonic() > end: sys.exit(1)\n"
              "    time.sleep(0.02)\n"
              "for line in sys.stdin: print(len(line), flush=True)\n")
    connection = appserver.connect([sys.executable, "-c", script, str(go)], owned=True)
    try:
        with pytest.raises(TimeoutError, match="did not answer turn/start in time"):
            connection.request(_LONG, 0.2)
        assert connection.proc.poll() is None and not connection.stalled
        go.touch()
        connection.send({"method": "late"})
        sizes = [connection.take(time.monotonic() + 30, "echo") for _ in range(2)]
        assert sizes == [
            f"{len(appserver.encode(body))}\n"
            for body in ({**_LONG, "id": 0}, {"method": "late"})]
    finally:
        connection.close()


@pytest.mark.usefixtures("windows_reap_budget")
def test_closing_does_not_wait_for_a_write_the_server_does_not_take():
    """The close wanted the lock the blocked write held."""
    connection = appserver.connect([sys.executable, "-c", _DEAF], owned=True)
    failed = []

    def send():
        try:
            connection.send(_LONG)
        except OSError as exc:
            failed.append(exc)

    sender = threading.Thread(target=send, daemon=True)
    sender.start()
    try:
        deadline = time.monotonic() + 30
        while connection._writing_since is None:
            assert time.monotonic() < deadline, "the write never began"
            time.sleep(0.01)
        began = time.monotonic()
        connection.close()
        assert time.monotonic() - began < _ENDING_S
        sender.join(_ENDING_S)
        assert len(failed) == 1 and connection.proc.poll() is not None
    finally:
        connection.close()


# --- ending the child (`procend.end_unless_exited`, `Connection.close`) -------


class _Dead:
    """A handle whose every OS call fails: the process is long gone and the
    OS has reclaimed it (Windows raises OSError from `wait` then). `pid` -1
    names no process, so `taskkill` fails and the escalation reaches the
    handle."""

    pid = -1

    def __init__(self, exited=None, poll_fails=False):
        self.exited = exited
        self.poll_fails = poll_fails
        self.calls = []

    def poll(self):
        self.calls.append("poll")
        if self.poll_fails:
            raise OSError("gone")
        return self.exited

    def terminate(self):
        self.calls.append("terminate")
        raise OSError("gone")

    def kill(self):
        self.calls.append("kill")
        raise OSError("gone")

    def wait(self, timeout=None):
        self.calls.append("wait")
        raise OSError("gone")


def test_close_ends_a_live_child_through_procend(monkeypatch):
    ended = []
    real = procend.end_process_tree
    monkeypatch.setattr(procend, "end_process_tree",
                        lambda proc: (ended.append(proc), real(proc)))
    child = appserver.spawn([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        appserver.Connection(child).close()
        # Bounded by procend: ask + wait + kill + wait, REAP_GRACE_S each.
        assert child.wait(timeout=4 * procend.REAP_GRACE_S + 5) is not None
        assert ended == [child]
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()


@pytest.mark.usefixtures("windows_reap_budget")
@pytest.mark.parametrize("job", [None, WorkerJob.create, WorkerJob],
                         ids=["no job", "platform job", "no job object"])
@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt])
def test_a_connection_that_cannot_be_made_ends_its_process(
        monkeypatch, tmp_path, job, failure):
    """The process was started, and nobody was handed it: it ran on until the
    worker's job closed, or for good where there was none. The judge's own
    cleanup was lost with it. `WorkerJob()` is what `create` gives off
    Windows."""
    started, closed = [], []
    real = appserver.spawn

    def spawn(*args, **kwargs):
        started.append(real(*args, **kwargs))
        return started[-1]

    def refuse(connection, proc, **kwargs):
        raise failure("can't start new thread")

    def judge(params):
        return False

    judge.close = lambda: closed.append(True)
    monkeypatch.setattr(protocol, "_server_argv", lambda: [
        sys.executable, "-c", "import time; time.sleep(60)"])
    monkeypatch.setattr(appserver, "spawn", spawn)
    monkeypatch.setattr(appserver.Connection, "__init__", refuse)
    owner = job() if job is not None else None
    try:
        with pytest.raises(failure):
            protocol.AppServer(tmp_path, approve=judge, job=owner)
        assert len(started) == 1 and started[0].poll() is not None
        assert closed == [True]
    finally:
        if owner is not None:
            owner.close()
        for child in started:
            if child.poll() is None:
                child.kill()
                child.wait()


# A server that outlives its stdin, with a grandchild that ignores SIGTERM and
# holds the server's stdout.
_STUBBORN_SERVER = (
    "import subprocess, sys, time\n"
    "subprocess.Popen([sys.executable, '-c', 'import signal, time;"
    " signal.signal(signal.SIGTERM, signal.SIG_IGN); print(1, flush=True);"
    " time.sleep(60)'])\n"
    "time.sleep(60)\n")


def test_closing_a_server_ends_a_grandchild_that_ignores_termination(
        monkeypatch, tmp_path):
    """On POSIX the server was a plain child: only it was ended, and what it
    had started ran on. On Windows its tree was `taskkill`'s, which on a loaded
    machine ran out of its bound and left the grandchild too. The proof is the
    end of the pipe the grandchild holds."""
    def slow(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, kwargs.get("timeout"))

    monkeypatch.setattr(procend.subprocess, "run", slow)
    monkeypatch.setattr(protocol, "_server_argv",
                        lambda: [sys.executable, "-c", _STUBBORN_SERVER])
    owner = WorkerJob.create()
    server = protocol.AppServer(tmp_path, job=owner)
    try:
        # The grandchild's start under load, and then its end once killed: the
        # bounds of test_procend_group.py (`START_S`, `TREE_END_S`).
        assert server._connection.take(time.monotonic() + 30, "start") == "1\n"
        server.close()
        with pytest.raises(appserver.Closed):
            server._connection.take(time.monotonic() + 10, "end")
    finally:
        server.close()
        owner.close()


def test_an_owned_server_that_cannot_be_owned_is_not_started(monkeypatch):
    """`owned` fell back to a plain process, on Python 3.9 and 3.10 off
    Windows always."""
    def refused(*args, **kwargs):
        raise OSError("ownership unavailable")

    if sys.platform == "win32":
        monkeypatch.setattr(procend.win_job, "create", refused)
    else:
        monkeypatch.setattr(procend, "_Popen", refused)
    monkeypatch.setattr(procend.subprocess, "Popen",
                        lambda *a, **k: pytest.fail("unowned launch"))
    with pytest.raises(OSError, match="ownership unavailable"):
        appserver.connect([sys.executable, "-c", _DEAF], owned=True)


@pytest.mark.parametrize("path", ["bin", "no-such-folder" + os.pathsep],
                         ids=["relative entry", "empty entry"])
def test_a_program_is_looked_for_from_the_child_s_directory(
        monkeypatch, tmp_path, path):
    """The launcher of an owned process on Python 3.9 and 3.10 off Windows
    searches after the change to `cwd`; the check in front of it searched from
    the caller's directory. The real launch: test_procend_group.py."""
    here, there = tmp_path / "here", tmp_path / "there"
    for name, folder in (("mine", here), ("child-s", there)):
        (folder / "bin").mkdir(parents=True)
        (folder / name).touch()
        (folder / "bin" / name).touch()
    monkeypatch.chdir(here)
    options = {"cwd": there, "env": {"PATH": path}}
    procend._require_executable(["child-s"], options)
    procend._require_executable([os.path.join("bin", "child-s")], options)
    for name in ("mine", os.path.join("bin", "mine")):
        with pytest.raises(FileNotFoundError, match="mine"):
            procend._require_executable([name], options)


@pytest.fixture
def interrupted_connect(monkeypatch, windows_reap_budget):
    """A Ctrl+C on the way out of `appserver.connect`: the server runs, its
    readers hold it, and the caller has no connection. Yields the connections;
    each process must have been ended by then."""
    made, real = [], appserver.connect

    def connect(*args, **kwargs):
        made.append(real(*args, **kwargs))
        raise KeyboardInterrupt

    monkeypatch.setattr(appserver, "connect", connect)
    yield made
    try:
        assert len(made) == 1 and made[0].proc.poll() is not None
    finally:
        for connection in made:
            connection.close()


def test_an_interrupt_before_the_loop_holds_its_server_ends_it(
        interrupted_connect, monkeypatch, tmp_path):
    monkeypatch.setattr(providers, "runtime_argv",
                        lambda *_: [sys.executable, "-c", _DEAF])
    with pytest.raises(KeyboardInterrupt):
        providers.start_agent_process(["codex"], "codex", "p", str(tmp_path))


def test_an_interrupt_before_the_quota_source_holds_its_server_ends_it(
        interrupted_connect):
    source = codex_usage.CodexUsageSource(argv=lambda: [sys.executable, "-c", _DEAF])
    try:
        with pytest.raises(KeyboardInterrupt):
            source.get_usage()
        assert source._server is None
    finally:
        source.close()


def test_an_interrupt_before_a_client_without_a_job_holds_its_server_ends_it(
        interrupted_connect, monkeypatch, tmp_path):
    monkeypatch.setattr(protocol, "_server_argv", lambda: [sys.executable, "-c", _DEAF])
    with pytest.raises(KeyboardInterrupt):
        protocol.AppServer(tmp_path)


def test_an_exited_child_is_left_alone(monkeypatch):
    ended = []
    monkeypatch.setattr(procend, "end_process_tree", ended.append)
    done = _Dead(exited=0)
    procend.end_unless_exited(done)
    assert ended == [] and done.calls == ["poll"]


@pytest.mark.parametrize("poll_fails", [False, True])
def test_ending_never_raises_on_a_handle_the_os_took_back(poll_fails):
    dead = _Dead(poll_fails=poll_fails)
    procend.end_unless_exited(dead)  # every call raises OSError; none escapes
    if poll_fails:
        assert dead.calls == ["poll"]
    else:
        assert dead.calls[:2] == ["poll", "terminate"]
        assert "wait" in dead.calls


# --- both clients against the stand-in server --------------------------------


@pytest.fixture
def loop_server(monkeypatch, tmp_path):
    """Start the loop's live-message Codex process against the stand-in."""
    monkeypatch.setattr(providers, "_LIVE_MESSAGES", True)

    def start(scenario):
        argv = fake.fake_server_argv(tmp_path, scenario)
        monkeypatch.setattr(providers, "runtime_argv", lambda *_: argv)
        command = AgentCommand("do the thing", "gpt-test")
        return providers.start_agent_process(
            providers.build_agent_argv(command, "codex", str(tmp_path)),
            "codex", "do the thing", str(tmp_path))
    return start


def _drain(proc):
    """The turn's events, its input closed at the completion as the runners
    do (`providers.note_channel`): the server then exits and the stream ends."""
    events = []
    try:
        for event in proc.stdout:
            events.append(event)
            if event.get("type") == "turn.completed":
                proc.stdin.close()
        return events
    finally:
        proc.stdin.close()
        providers.reap_agent_process(proc)


@pytest.mark.parametrize("scenario", ["loop-turn", "id-clash"])
def test_the_loop_opens_its_turn_and_streams_it(loop_server, tmp_path, scenario):
    """"id-clash": the server asks a question carrying the id of the pending
    `thread/start`; taken for the reply, it opened no thread."""
    events = _drain(loop_server(scenario))

    assert [event["type"] for event in events] == [
        "thread.started", "item.completed", "turn.completed"]
    assert events[1]["item"]["text"] == "fake answer"
    assert [message.get("method") for message in fake.received(tmp_path)] == [
        "initialize", "initialized", "thread/start", "turn/start"]


@pytest.mark.usefixtures("windows_reap_budget")
@pytest.mark.parametrize("scenario,reads", [("die", True), ("loop-turn", False)],
                         ids=["the server exits", "the reader gives up"])
def test_a_turn_cut_short_without_live_notes_lets_its_writer_go(
        loop_server, monkeypatch, scenario, reads):
    """No note channel closes the input then, and the writer waited for the
    next message for good, holding the connection and the process."""
    monkeypatch.setattr(providers, "_LIVE_MESSAGES", False)
    proc = loop_server(scenario)
    try:
        if reads:
            assert [event["type"] for event in proc.stdout] == ["thread.started"]
            assert proc.input_closed
    finally:
        providers.reap_agent_process(proc)
    writer = proc.connection._writer
    writer.join(_ENDING_S)
    assert not writer.is_alive() and proc.poll() is not None


def test_the_loop_s_startup_is_bounded(loop_server, monkeypatch):
    """A CLI that never answers `initialize` used to hang the run for good."""
    monkeypatch.setattr(appserver, "STARTUP_TIMEOUT_S", 0.5)
    started = time.monotonic()

    with pytest.raises(TimeoutError, match="did not answer initialize"):
        loop_server("mute-initialize")
    # 0.5 s wait + procend's bounded ending (3 * REAP_GRACE_S at worst); 40 s
    # is the repo's fallback max(T + 10 s, 2T) over the former unmeasured 20 s.
    assert time.monotonic() - started < 40


@pytest.mark.parametrize("scenario", ["plain", "id-clash"])
def test_the_worker_runs_a_turn_on_the_same_transport(tmp_path, monkeypatch,
                                                      scenario):
    """"id-clash" as for the loop: taken for the reply, the server's question
    opened no thread."""
    outcome = fake.run_fake_turn(tmp_path, monkeypatch, scenario)

    assert outcome.status == "completed"
    assert outcome.text == "fake answer"
    requests = [message for message in fake.received(tmp_path)
                if "method" in message]
    assert [message["method"] for message in requests][:4] == [
        "initialize", "initialized", "thread/start", "thread/name/set"]
    assert [message.get("id") for message in requests][:4] == [1, None, 2, 3]


def test_the_worker_starts_the_codex_cli_s_app_server(monkeypatch):
    monkeypatch.setattr(protocol, "_codex_executable", lambda: "codex.cmd")
    assert protocol._server_argv() == ["codex.cmd", "app-server", "--stdio"]
