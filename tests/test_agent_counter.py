"""The badge client (`llm_agents.agent_counter`) with no counter built.

Every test here replaces the pipe, so none needs the optional
`extras/agent-counter` executable or Qt; the round trips against a built exe
belong to whoever builds it. The text cross-checks against the C++ half read
its sources only, so this suite guards both halves of the wire.
"""

import json
import os
import re
import subprocess
import threading
import time
import uuid
from pathlib import Path

import pytest

from llm_agents import agent_counter, host_policy
from llm_agents.claude import follow_up, worker
from llm_agents.claude.state import Store
from llm_agents.host_policy import HostPolicy

REGISTRY_CPP = Path(__file__).resolve().parents[1] / "extras" / "agent-counter" / "Registry.cpp"


def test_the_pipe_prefix_is_spelled_the_same_in_both_halves():
    """A disagreement is invisible at runtime: the client finds no server,
    starts one, and still cannot reach it, so nothing is ever counted."""
    assert f'"{agent_counter.PIPE_PREFIX}"' in REGISTRY_CPP.read_text(encoding="utf-8")


def test_the_week_left_field_is_spelled_the_same_in_both_halves():
    source = REGISTRY_CPP.read_text(encoding="utf-8")
    assert f'QStringLiteral("{agent_counter.WEEK_LEFT_FIELD}")' in source


def test_provider_vocabulary_matches_native_normalization():
    source = REGISTRY_CPP.read_text(encoding="utf-8")
    normalizer = re.search(r"QString normalizedAgentType\([^)]*\) \{(.*?)\n\}", source, re.S)
    assert normalizer is not None
    native_types = set(re.findall(r'QLatin1String\("([^"]+)"\)', normalizer.group(1)))
    assert native_types == set(agent_counter.KNOWN_AGENT_TYPES)

# `announce` is a no-op off Windows (the counter speaks a Windows named pipe),
# so a test that reads what it wrote has nothing to read there.
windows_only = pytest.mark.skipif(os.name != "nt", reason="announce is a no-op off Windows")


class _Recorder:
    """A counter handle that keeps every line written to it."""

    def __init__(self, messages):
        self.messages = messages

    def write(self, data):
        self.messages.append(json.loads(data))

    def close(self):
        pass


def test_beacon_period_matches_the_native_retirement_window():
    header = REGISTRY_CPP.with_suffix(".h").read_text(encoding="utf-8").replace("'", "")
    assert f"kHelloPeriodMs = {agent_counter.HELLO_PERIOD_S * 1000};" in header


def test_broken_pipe_reannounces_on_the_replacement(monkeypatch):
    hello = {"op": "hello", "label": "quiet worker", "agent_type": "codex"}
    messages = []
    closed = []

    class Broken(_Recorder):
        def write(self, data):
            if self.messages:
                raise BrokenPipeError()
            super().write(data)

        def close(self):
            closed.append(True)

    reannounced = threading.Event()

    class Replacement(_Recorder):
        def write(self, data):
            super().write(data)
            reannounced.set()

    def never_start(*args, **kwargs):
        raise AssertionError("a reconnect must not start a counter")

    # The long period proves the re-announcement is not a periodic hello; the
    # reconnect only connects (`--quit` stays quit while agents run).
    monkeypatch.setattr(agent_counter, "HELLO_PERIOD_S", 3600)
    monkeypatch.setattr(agent_counter, "_open_or_start", never_start)
    monkeypatch.setattr(agent_counter, "_spawn", never_start)
    monkeypatch.setattr(agent_counter, "_connect", lambda: Replacement(messages))
    first = []
    beacon = agent_counter.Beacon(Broken(first), hello.copy())
    try:
        assert _wait_for(lambda: first == [hello])
        beacon.report_week_used(24.0)
        assert reannounced.wait(agent_counter.SPAWN_WAIT_S)
        assert closed == [True]
        assert messages == [dict(hello, week_left=76)]
    finally:
        beacon.close()


def _wait_for(condition, timeout=agent_counter.SPAWN_WAIT_S):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.005)
    return True


@pytest.mark.skipif(os.name != "nt", reason="a Windows named pipe")
def test_close_returns_while_the_counter_does_not_read(monkeypatch):
    """A suspended counter fills the pipe and blocks the write; the end of a
    turn must still come within a bound, and the blocked write must end."""
    import _winapi

    name = rf"\\.\pipe\llm-agents-test-{uuid.uuid4().hex}"
    server = _winapi.CreateNamedPipe(
        name, _winapi.PIPE_ACCESS_DUPLEX, _winapi.PIPE_WAIT,  # byte mode
        1, 0, 0, 0, _winapi.NULL)
    client = open(name, "r+b", buffering=0)
    try:
        hello = {"op": "hello", "label": "x" * 200_000, "agent_type": "unknown"}
        monkeypatch.setattr(agent_counter, "HELLO_PERIOD_S", 3600)
        beacon = agent_counter.Beacon(client, hello)
        assert _wait_for(lambda: beacon._writing)
        started = time.monotonic()
        beacon.close()
        took = time.monotonic() - started
        # CLOSE_FLUSH_S plus scheduling headroom on a loaded machine.
        assert took < agent_counter.CLOSE_FLUSH_S + 2.0, took
        beacon._heartbeat.join(5.0)
        assert not beacon._heartbeat.is_alive(), "the blocked write was not cancelled"
        assert client.closed
    finally:
        _winapi.CloseHandle(server)


@pytest.mark.skipif(os.name != "nt", reason="a Windows named pipe")
def test_close_in_the_gap_before_the_write_still_cancels_it(monkeypatch):
    """`close` lands after the heartbeat flagged its write but before the
    write reached the pipe: its first cancel finds nothing to cancel, and the
    write that follows must still be failed, not left blocked for good."""
    import _winapi

    name = rf"\\.\pipe\llm-agents-test-{uuid.uuid4().hex}"
    server = _winapi.CreateNamedPipe(
        name, _winapi.PIPE_ACCESS_DUPLEX, _winapi.PIPE_WAIT, 1, 0, 0, 0, _winapi.NULL)
    client = open(name, "r+b", buffering=0)
    in_gap = threading.Event()
    first_cancel = threading.Event()
    cancel = agent_counter._cancel_pending_io

    def counted_cancel(handle):
        cancel(handle)
        first_cancel.set()

    class Gap:
        """The pipe, with the write held in the gap until close's first cancel."""

        def write(self, data):
            in_gap.set()
            first_cancel.wait(5.0)
            return client.write(data)

        def fileno(self):
            return client.fileno()

        def close(self):
            client.close()

    try:
        monkeypatch.setattr(agent_counter, "HELLO_PERIOD_S", 3600)
        monkeypatch.setattr(agent_counter, "_cancel_pending_io", counted_cancel)
        # Far over the pipe's buffer: the write blocks on a counter that never reads.
        beacon = agent_counter.Beacon(Gap(), {"op": "hello", "label": "x" * 200_000})
        assert in_gap.wait(5.0)
        beacon.close()
        assert first_cancel.is_set()
        beacon._heartbeat.join(5.0)
        assert not beacon._heartbeat.is_alive(), "the write after the gap was not cancelled"
        assert client.closed
    finally:
        _winapi.CloseHandle(server)


def test_quiet_turn_sends_periodic_hellos(monkeypatch):
    ready = threading.Event()
    messages = []

    class Receiver(_Recorder):
        def write(self, data):
            super().write(data)
            if len(messages) >= 2:
                ready.set()

    monkeypatch.setattr(agent_counter, "HELLO_PERIOD_S", 0.01)
    hello = {"op": "hello", "label": "quiet worker", "agent_type": "unknown"}
    beacon = agent_counter.Beacon(Receiver(messages), hello)
    try:
        assert ready.wait(agent_counter.SPAWN_WAIT_S)
    finally:
        beacon.close()
    assert messages == [hello] * len(messages)


@pytest.fixture
def recorded(monkeypatch):
    messages = []
    # These tests check delivery. Give a descheduled writer time to finish.
    flush = agent_counter.CLOSE_FLUSH_S
    monkeypatch.setattr(agent_counter, "CLOSE_FLUSH_S", max(flush + 10, flush * 2))
    monkeypatch.setenv(agent_counter.DISABLE_ENV, "1")
    monkeypatch.setenv("CLAUDE_AGENTS_COUNTER", "1")
    monkeypatch.setattr(agent_counter, "_open_or_start", lambda: _Recorder(messages))
    monkeypatch.setattr(agent_counter, "_week_complained", set())
    return messages


@windows_only
@pytest.mark.parametrize("agent_type, expected", [
    ("claude", "claude"), ("codex", "codex"), ("unknown", "unknown"), ("other", "unknown"),
])
def test_shared_client_transmits_type_independently_of_label(recorded, agent_type, expected):
    with agent_counter.announce("claude:misleading-label", agent_type=agent_type):
        pass
    assert recorded == [{"op": "hello", "label": "claude:misleading-label", "agent_type": expected}]


@windows_only
def test_a_worker_turn_feeds_its_streams_weekly_figure_to_its_counter(recorded, tmp_path, monkeypatch):
    """The PLACE of the wiring: worker -> answer_turn -> run_turn's callback."""
    name = f"week-{uuid.uuid4().hex}"
    store = Store(tmp_path / "state")
    store.create(name, tmp_path, {}, "No model runs in this test")

    def fake_turn(*args, on_week_used=None, **kwargs):
        on_week_used(40.0, "")
        return {"status": "completed", "answer": "Offline weekly-figure probe"}

    def unexpected_launch(*args, **kwargs):
        raise AssertionError("An offline counter test must never launch a provider worker")

    monkeypatch.setattr(follow_up, "run_turn", fake_turn)
    monkeypatch.setattr(worker, "launch", unexpected_launch)
    worker.work(store, name)
    assert store.get(name)["status"] == "completed", store.get(name)
    # The first hello carries the figure when it was reported before the
    # heartbeat's first write.
    assert [(m["agent_type"], m.get("week_left")) for m in recorded] in (
        [("claude", None), ("claude", 60)], [("claude", 60)])


@windows_only
def test_the_weekly_remainder_rides_on_a_repeated_hello(recorded, monkeypatch):
    """Used in, left out; floored after float noise; clamped; and only a
    CHANGED remainder is written (Codex repeats its report every 10-20 s)."""
    written = threading.Event()

    class SignallingRecorder(_Recorder):
        def write(self, data):
            super().write(data)
            written.set()

    monkeypatch.setattr(agent_counter, "HELLO_PERIOD_S", 3600)
    monkeypatch.setattr(agent_counter, "_open_or_start", lambda: SignallingRecorder(recorded))
    hello = {"op": "hello", "label": "claude:w", "agent_type": "claude"}
    with agent_counter.announce("claude:w", agent_type="claude") as beacon:
        assert written.wait(agent_counter.SPAWN_WAIT_S)
        # Each report waits for its write: figures reported faster than the
        # heartbeat writes collapse into the latest, by design.
        for used in (18.0, 0.55 * 100, 150.0, -5.0, 18.5):
            written.clear()
            beacon.report_week_used(used)
            assert written.wait(agent_counter.SPAWN_WAIT_S)
        # Close flushes pending writes. A later change could hide a duplicate.
        beacon.report_week_used(18.5)
        beacon.report_week_used(18.6)  # Same displayed remainder.
    assert recorded == [hello] + [dict(hello, week_left=left) for left in (82, 45, 0, 100, 81)]


@windows_only
def test_no_weekly_figure_sends_nothing_and_says_so_once(recorded, capsys):
    for _ in range(2):
        recorded.clear()
        with agent_counter.announce("claude:w", agent_type="claude") as beacon:
            beacon.report_week_used(None, "the event had no window")
        assert recorded and recorded[0]["op"] == "hello"
        assert all("week_left" not in message for message in recorded)
    lines = [line for line in capsys.readouterr().err.splitlines() if "weekly-limit" in line]
    assert lines == ["agent_counter: no weekly-limit figure for claude "
                     "(the event had no window); the badge shows the count alone"]


@windows_only
def test_a_shown_figure_survives_a_later_report_without_one(recorded, capsys):
    with agent_counter.announce("codex:w", agent_type="codex") as beacon:
        beacon.report_week_used(12.0)
        beacon.report_week_used(None, "no long window")
    assert [message.get("week_left") for message in recorded] in ([None, 88], [88])
    assert "weekly-limit" not in capsys.readouterr().err


def test_a_disabled_counter_takes_reports_without_touching_the_wire(monkeypatch, capsys):
    monkeypatch.setenv(agent_counter.DISABLE_ENV, "0")

    def explode():
        raise AssertionError("a disabled counter opened the pipe")

    monkeypatch.setattr(agent_counter, "_open_or_start", explode)
    with agent_counter.announce("claude:w", agent_type="claude") as beacon:
        beacon.report_week_used(10.0)
    assert "weekly-limit" not in capsys.readouterr().err


def test_an_unbuilt_counter_is_said_once_and_never_started(tmp_path, monkeypatch, capsys):
    """The badge is optional: a host that names an exe it never built gets no
    badge, no exception and no spawn — and ONE line saying why, however many
    turns the process runs. Called at `_open_or_start`, the step `announce`
    takes on Windows, so the pin holds on every OS."""
    monkeypatch.delenv(agent_counter.EXE_ENV, raising=False)
    monkeypatch.setattr(agent_counter, "_complained", False)
    monkeypatch.setattr(agent_counter, "_connect", lambda: None)
    spawned = []
    monkeypatch.setattr(agent_counter, "_spawn", spawned.append)
    with host_policy.installed(HostPolicy(counter_exes=("bin/counter.exe",)), tmp_path):
        assert [agent_counter._open_or_start() for _ in range(3)] == [None] * 3
    assert spawned == []
    lines = [line for line in capsys.readouterr().err.splitlines() if line.startswith("agent_counter:")]
    assert lines == ["agent_counter: agent counter unavailable (counter.exe is not built)"]


def _unavailable_lines(capsys):
    return [line for line in capsys.readouterr().err.splitlines()
            if line.startswith("agent_counter: agent counter unavailable")]


def test_the_once_holds_across_threads(monkeypatch, capsys):
    """`_complain` runs on a provider stream's thread as well as the turn's."""
    monkeypatch.setattr(agent_counter, "_complained", False)
    start = threading.Barrier(8)

    def complain():
        start.wait()
        agent_counter._complain("broken pipe")

    threads = [threading.Thread(target=complain) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert _unavailable_lines(capsys) == ["agent_counter: agent counter unavailable (broken pipe)"]


def test_a_missing_override_is_named_not_the_policys_exe(tmp_path, monkeypatch, capsys):
    missing = tmp_path / "nowhere" / "Counter.exe"
    monkeypatch.setenv(agent_counter.EXE_ENV, str(missing))
    monkeypatch.setattr(agent_counter, "_complained", False)
    monkeypatch.setattr(agent_counter, "_connect", lambda: None)
    with host_policy.installed(HostPolicy(counter_exes=("bin/counter.exe",)), tmp_path):
        assert agent_counter._open_or_start() is None
    assert _unavailable_lines(capsys) == [
        f"agent_counter: agent counter unavailable ({agent_counter.EXE_ENV}={missing} is not a file)"]


@pytest.mark.parametrize("prefix, spawns", [(agent_counter.PIPE_PREFIX, 1), ("old-name.v1.", 0)])
def test_an_exe_listening_elsewhere_is_never_started(tmp_path, monkeypatch, capsys, prefix, spawns):
    """A stale build would cost every turn `SPAWN_WAIT_S` of waiting in vain;
    it is asked its pipe name once per process and skipped with one line."""
    exe = tmp_path / "Counter.exe"
    exe.write_bytes(b"")
    monkeypatch.setenv(agent_counter.EXE_ENV, str(exe))
    monkeypatch.setattr(agent_counter, "_complained", False)
    monkeypatch.setattr(agent_counter, "_exe_pipe_names", {})
    monkeypatch.setattr(agent_counter, "_connect", lambda: None)
    monkeypatch.setattr(agent_counter, "SPAWN_WAIT_S", 0.0)
    asked, spawned = [], []
    user = agent_counter.pipe_path().rsplit(agent_counter.PIPE_PREFIX, 1)[1]

    def run(argv, **kwargs):
        asked.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout=f"{prefix}{user}\n", stderr="")

    monkeypatch.setattr(agent_counter.subprocess, "run", run)
    monkeypatch.setattr(agent_counter, "_spawn", spawned.append)
    for _ in range(3):
        assert agent_counter._open_or_start() is None
    assert asked == [[str(exe), "--pipe-name"]]
    assert len(spawned) == 3 * spawns
    lines = _unavailable_lines(capsys)
    assert len(lines) == 1 and ("old-name.v1." in lines[0]) == (spawns == 0), lines


@pytest.mark.parametrize("prefixes, spawned_index", [
    (("old-name.v1.", agent_counter.PIPE_PREFIX), 1),
    (("old-name.v1.", "old-name.v1."), None),
], ids=["stale then current", "all stale"])
def test_a_stale_first_candidate_does_not_hide_a_current_one(tmp_path, monkeypatch, capsys,
                                                             prefixes, spawned_index):
    """A host naming several builds (a main tree's and a worktree's): the
    first that listens on this client's pipe is started; only when every one
    is stale is that the one complaint, naming each."""
    tmp_path = tmp_path.resolve()  # what `counter_paths` joins the policy's parts to
    exes = [tmp_path / "a" / "Counter.exe", tmp_path / "b" / "Counter.exe"]
    for exe in exes:
        exe.parent.mkdir()
        exe.write_bytes(b"")
    monkeypatch.delenv(agent_counter.EXE_ENV, raising=False)
    monkeypatch.setattr(agent_counter, "_complained", False)
    monkeypatch.setattr(agent_counter, "_exe_pipe_names", {})
    monkeypatch.setattr(agent_counter, "_connect", lambda: None)
    monkeypatch.setattr(agent_counter, "SPAWN_WAIT_S", 0.0)
    user = agent_counter.pipe_path().rsplit(agent_counter.PIPE_PREFIX, 1)[1]
    answer = {str(exe): prefix for exe, prefix in zip(exes, prefixes)}
    monkeypatch.setattr(agent_counter.subprocess, "run", lambda argv, **kwargs: subprocess.CompletedProcess(
        argv, 0, stdout=f"{answer[argv[0]]}{user}\n", stderr=""))
    spawned = []
    monkeypatch.setattr(agent_counter, "_spawn", spawned.append)
    with host_policy.installed(HostPolicy(counter_exes=("a/Counter.exe", "b/Counter.exe")), tmp_path):
        assert agent_counter._open_or_start() is None
    lines = _unavailable_lines(capsys)
    if spawned_index is None:
        assert spawned == []
        assert len(lines) == 1 and all(str(exe) in lines[0] for exe in exes), lines
    else:
        assert spawned == [exes[spawned_index]]
        assert len(lines) == 1 and "started Counter.exe but could not reach it" in lines[0], lines


def _two_candidates(tmp_path, monkeypatch, answers):
    """Two built candidates `a`, `b` whose `--pipe-name` answers `answers`
    (a prefix, or None for no answer); `_connect` reaches nobody."""
    tmp_path = tmp_path.resolve()
    exes = [tmp_path / "a" / "Counter.exe", tmp_path / "b" / "Counter.exe"]
    for exe in exes:
        exe.parent.mkdir()
        exe.write_bytes(b"")
    monkeypatch.delenv(agent_counter.EXE_ENV, raising=False)
    monkeypatch.setattr(agent_counter, "_complained", False)
    monkeypatch.setattr(agent_counter, "_exe_pipe_names", {})
    monkeypatch.setattr(agent_counter, "SPAWN_WAIT_S", 0.0)
    user = agent_counter.pipe_path().rsplit(agent_counter.PIPE_PREFIX, 1)[1]
    answer = {str(exe): prefix for exe, prefix in zip(exes, answers)}

    def run(argv, **kwargs):
        prefix = answer[argv[0]]
        return subprocess.CompletedProcess(argv, 0 if prefix else 1,
                                           stdout=f"{prefix}{user}\n" if prefix else "", stderr="")

    monkeypatch.setattr(agent_counter.subprocess, "run", run)
    return exes, HostPolicy(counter_exes=("a/Counter.exe", "b/Counter.exe"))


def test_a_confirmed_build_is_tried_before_one_that_gives_no_answer(tmp_path, monkeypatch, capsys):
    """`a` answers nothing (an exe older than `--pipe-name`), `b` confirms this
    pipe: `b` goes first, and when it cannot be reached `a` is still tried --
    one line naming both attempts."""
    exes, policy = _two_candidates(tmp_path, monkeypatch, (None, agent_counter.PIPE_PREFIX))
    monkeypatch.setattr(agent_counter, "_connect", lambda: None)
    spawned = []
    monkeypatch.setattr(agent_counter, "_spawn", spawned.append)
    with host_policy.installed(policy, tmp_path.resolve()):
        assert agent_counter._open_or_start() is None
    assert spawned == [exes[1], exes[0]]
    lines = _unavailable_lines(capsys)
    assert len(lines) == 1 and lines[0].count("started Counter.exe but could not reach it") == 2, lines


def test_a_failed_start_moves_on_to_the_next_candidate(tmp_path, monkeypatch, capsys):
    """The first candidate cannot be started at all; the second is, and is
    reached: its handle is the answer and nothing is complained."""
    exes, policy = _two_candidates(tmp_path, monkeypatch,
                                   (agent_counter.PIPE_PREFIX, agent_counter.PIPE_PREFIX))
    spawned = []
    handle = object()

    def spawn(exe):
        if exe == exes[0]:
            raise OSError("access denied")
        spawned.append(exe)

    monkeypatch.setattr(agent_counter, "_spawn", spawn)
    monkeypatch.setattr(agent_counter, "SPAWN_WAIT_S", 5.0)
    monkeypatch.setattr(agent_counter, "_connect", lambda: handle if spawned else None)
    with host_policy.installed(policy, tmp_path.resolve()):
        assert agent_counter._open_or_start() is handle
    assert spawned == [exes[1]]
    assert _unavailable_lines(capsys) == []


def test_a_rebuilt_exe_is_asked_its_pipe_name_again(tmp_path, monkeypatch):
    """The answer is cached per process, so a long-lived host would refuse a
    stale exe for ever after it was rebuilt; the exe's mtime is in the key."""
    exe = tmp_path / "Counter.exe"
    exe.write_bytes(b"")
    monkeypatch.setattr(agent_counter, "_exe_pipe_names", {})
    user = agent_counter.pipe_path().rsplit(agent_counter.PIPE_PREFIX, 1)[1]
    answers = iter([f"old-name.v1.{user}\n", f"{agent_counter.PIPE_PREFIX}{user}\n"])
    asked = []

    def run(argv, **kwargs):
        asked.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout=next(answers), stderr="")

    monkeypatch.setattr(agent_counter.subprocess, "run", run)
    assert agent_counter._listens_elsewhere(exe) == f"old-name.v1.{user}"
    assert agent_counter._listens_elsewhere(exe) == f"old-name.v1.{user}"
    stamp = exe.stat().st_mtime_ns + 1_000_000_000
    os.utime(exe, ns=(stamp, stamp))
    assert agent_counter._listens_elsewhere(exe) is None
    assert len(asked) == 2


@pytest.mark.skipif(os.name != "nt", reason="job objects are Windows'")
def test_the_counter_is_spawned_out_of_a_leased_runs_job(monkeypatch, tmp_path):
    """Started from inside `cores run` (a kill-on-close job), the counter must
    break away, or it dies with that run; a job forbidding that still starts it."""
    flags = []

    def popen(argv, creationflags=0, **kwargs):
        flags.append(creationflags)
        if creationflags & agent_counter.CREATE_BREAKAWAY_FROM_JOB and len(flags) == 1:
            raise PermissionError("breakaway refused")

    monkeypatch.setattr(agent_counter.subprocess, "Popen", popen)
    agent_counter._spawn(tmp_path / "Counter.exe")
    assert flags[0] & agent_counter.CREATE_BREAKAWAY_FROM_JOB
    assert len(flags) == 2 and not flags[1] & agent_counter.CREATE_BREAKAWAY_FROM_JOB
