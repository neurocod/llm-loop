"""Run a wedged suite in a disposable interpreter under the actual plugin."""

import json
import os
import re
import sys
import threading
import time
from types import SimpleNamespace
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path

import pytest

from _process_probe import run_probe


@pytest.mark.parametrize("owner", ["CI", "outer", "pytest-timeout", "faulthandler",
                                   "usepdb", "trace", "worker", "dist", "numprocesses"])
def test_no_second_monitor(monkeypatch, owner):
    import _pytest_watchdog

    class Config:
        _env_timeout = 10 if owner == "pytest-timeout" else 0
        if owner == "worker":
            workerinput = {}

        def getoption(self, name, default):
            return True if owner == name else default

        def getini(self, name):
            return owner == "faulthandler"

    monkeypatch.setenv("CI", "true" if owner == "CI" else "")
    monkeypatch.setattr(_pytest_watchdog, "_running", owner == "outer")
    with ExitStack() as cleanup:
        config = Config()
        config.add_cleanup = cleanup.callback
        _pytest_watchdog.pytest_configure(config)
        assert _pytest_watchdog._running
        # No options, worker state or timeout owner on the nested config.
        _pytest_watchdog.pytest_configure(object())
    assert _pytest_watchdog._running == (owner == "outer")


def test_coverage_trace_keeps_deadlines(monkeypatch):
    import _pytest_watchdog

    class Config:
        def getoption(self, name, default):
            return default

        def getini(self, name):
            return False

    class MonitorEnabled(Exception):
        pass

    def enabled(*args):
        raise MonitorEnabled

    monkeypatch.delenv("CI", raising=False)
    monkeypatch.setattr(sys, "gettrace", lambda: lambda frame, event, arg: None)
    monkeypatch.setattr(_pytest_watchdog, "_running", False)
    monkeypatch.setattr(_pytest_watchdog.win_job, "create", enabled)
    with ExitStack() as cleanup:
        config = Config()
        config.add_cleanup = cleanup.callback
        config.pluginmanager = type("Manager", (), {"hasplugin": enabled})()
        with pytest.raises(MonitorEnabled):
            _pytest_watchdog.pytest_configure(config)


def test_debugger_excludes_only_interactive_time(monkeypatch):
    import _pytest_watchdog

    pipe = BytesIO()
    watch = _pytest_watchdog._Stages(pipe, None)
    monkeypatch.setattr(_pytest_watchdog, "monotonic", iter([10, 14, 1014]).__next__)
    watch.begin("call", 12)
    watch.pytest_enter_pdb()
    watch.pytest_leave_pdb()
    assert list(map(json.loads, pipe.getvalue().splitlines())) == [
        [10, 12, "call", 0], [], [1010, 12, "call", 1000]]


@pytest.mark.parametrize("quit_pdb", [False, True])
def test_debugger_stage_change_and_quit(monkeypatch, quit_pdb):
    import _pytest_watchdog

    pipe = BytesIO()
    watch = _pytest_watchdog._Stages(pipe, None)
    monkeypatch.setattr(_pytest_watchdog, "monotonic", iter([10, 14, 30, 40, 41]).__next__)
    watch.begin("call", 12)
    watch.pytest_enter_pdb()
    watch.begin("dispatch", 12)
    if quit_pdb:
        watch.pytest_sessionfinish()
        expected = [41, _pytest_watchdog._STAGE_S, "session finish and cleanup", 26]
    else:
        watch.pytest_leave_pdb()
        expected = [40, 12, "dispatch", 26]
    assert json.loads(pipe.getvalue().splitlines()[-1]) == expected


def test_session_clock_resumes_after_debugger(monkeypatch):
    import _watch_pytest

    class Events:
        updates = iter([[10, 100, "startup", 0], [], [1010, 100, "call", 1000], None])

        def get(self, timeout=None):
            waits.append(timeout)
            return next(self.updates)

    waits = []
    monkeypatch.setattr(_watch_pytest, "monotonic", iter([10, 1014]).__next__)
    _watch_pytest._watch(Events(), None, None, None, None, 20)
    assert waits == [None, 20, None, 16]


def test_stalled_log_does_not_hide_console_or_block_enforcement(monkeypatch, capsys):
    import _watch_pytest

    release = threading.Event()
    stalled = threading.Event()

    def write(log, message):
        # Rescue a regression even if this suite has no watchdog (CI).
        if not release.wait(10):  # 1 s writer grace measured 2026-12-26
            stalled.set()

    monkeypatch.setattr(_watch_pytest, "_write_log", write)
    try:
        _watch_pytest._diagnose(None, "timeout message")
        assert not stalled.is_set()
        assert "timeout message" in capsys.readouterr().err
    finally:
        release.set()


def test_slow_writers_get_bounded_retry_after_stop(monkeypatch):
    import _watch_pytest
    import queue

    events = queue.Queue()
    events.put([0, 1, "call", 0])
    actions = []

    class Writer:
        def __init__(self, **kwargs):
            pass

        def start(self):
            pass

        def join(self, timeout):
            actions.append(timeout)

    monkeypatch.setattr(_watch_pytest, "threading", SimpleNamespace(Thread=Writer))
    monkeypatch.setattr(_watch_pytest, "monotonic", lambda: 5)
    monkeypatch.setattr(_watch_pytest, "_stop", lambda *args: actions.append("stop"))
    monkeypatch.setattr(_watch_pytest, "os", SimpleNamespace(_exit=sys.exit))
    with pytest.raises(SystemExit) as exc:
        _watch_pytest._watch(events, 123, None, None, None, 20)
    assert exc.value.code == 124
    assert actions == [1, 1, "stop", 10, 10]


@pytest.mark.parametrize("pidfd", [True, False])
@pytest.mark.parametrize("reparented", [True, False])
def test_stop_targets_only_verified_parent(monkeypatch, pidfd, reparented):
    import _watch_pytest

    calls = []
    parents = iter([42, 1 if reparented else 42])
    fake = SimpleNamespace(name="posix", getppid=parents.__next__,
                           kill=lambda pid, sig: calls.append(("kill", pid, sig)),
                           close=lambda fd: calls.append(("close", fd)))
    if pidfd:
        fake.pidfd_open = lambda pid: 100 + pid
    monkeypatch.setattr(_watch_pytest, "os", fake)
    monkeypatch.setattr(_watch_pytest, "signal", SimpleNamespace(
        SIGKILL=9, pidfd_send_signal=lambda fd, sig: calls.append(("send", fd, sig))))
    _watch_pytest._stop(42, None, None)
    if pidfd:
        assert calls == ([("close", 142)] if reparented else [("send", 142, 9), ("close", 142)])
    else:
        assert calls == ([] if reparented else [("kill", 42, 9)])


def test_guard_only_signals_its_private_group_on_eof(monkeypatch):
    import _process_probe

    calls = []
    stream = SimpleNamespace(read=lambda: calls.append("EOF"))
    fake = SimpleNamespace(getsid=lambda pid: 12, getpgrp=lambda: 12,
                           killpg=lambda group, sig: calls.append((group, sig)))
    monkeypatch.setattr(_process_probe, "os", fake)
    monkeypatch.setattr(_process_probe, "signal", SimpleNamespace(SIGKILL=9))
    with pytest.raises(RuntimeError):
        _process_probe._guard_group(stream, 11)
    assert not calls
    _process_probe._guard_group(stream, 12)
    assert calls == ["EOF", (0, 9)]


@pytest.mark.skipif(os.name == "nt", reason="POSIX session ownership")
def test_owned_session_stops_and_detached_service_survives(tmp_path):
    import fcntl

    probe = Path(__file__).with_name("_watchdog_probe.py")
    # Windows startup probe took 3.37 s including the 2 s deadline, 2026-12-26.
    done = run_probe([sys.executable, str(probe), str(tmp_path), "owned"], timeout=15)
    assert done.returncode == -9, done
    assert "owned probe took" in done.stderr
    assert (tmp_path / "survived").exists()
    with (tmp_path / "owned").open("r+") as stream:
        deadline = time.monotonic() + 15
        while True:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                assert time.monotonic() < deadline, "owned probe survived pytest"
                time.sleep(.01)


@pytest.mark.parametrize("phase", ["collection", "call", "setup", "teardown",
                                   "startup", "session", "blocked", "finish",
                                   pytest.param("waiting", marks=pytest.mark.skipif(
                                       os.name != "nt", reason="Windows broker"))])
def test_timeout_survives_fd_capture_and_stops_children(tmp_path, phase):
    probe = Path(__file__).with_name("_watchdog_probe.py")
    (tmp_path / "test_delay.py").write_text(f"""
import os, pytest, subprocess, sys, time
phase = {phase!r}

def delay():
    if os.name == "posix" and phase != "teardown":
        # A separate session escapes outer group cleanup. Like the lock
        # holders, keep stdin open until pytest dies. Bound a broken EOF
        # path independently (5.03 s longest probe on Windows, 2026-12-26).
        child = subprocess.Popen([sys.executable, "-c", '''
import signal, sys
signal.alarm(30)
eof = sys.stdin.readline()
if eof != "":
    sys.exit("expected EOF on the owner pipe")
print("owner pipe closed", flush=True)
'''], stdin=subprocess.PIPE, start_new_session=True,
            stdout=int(os.environ["ORIGINAL_OUT"]))
    elif phase != "teardown":
        subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                         stdout=int(os.environ["ORIGINAL_OUT"]))
    time.sleep(60)

@pytest.fixture
def resource():
    if phase == "setup":
        assert os.environ["LLM_CORES"] == "3"
        delay()
    yield
    if phase == "teardown":
        delay()

def test_delay(resource):
    if phase in ("call", "blocked"):
        delay()

if phase == "collection":
    delay()
""", encoding="utf-8")
    # Leave stderr undrained until enforcement, then let communicate()
    # wait for the monitor's EOF even if the log completes after pytest.
    # 3.52 s blocked and 5.01 s with a delayed grant on Windows, 2026-12-26.
    done = run_probe([sys.executable, str(probe), str(tmp_path), phase], timeout=15,
                     before_wait=(lambda proc: proc.wait(timeout=15)) if phase == "blocked" else None)
    assert done.returncode == (124 if os.name == "nt" else -9), done
    if os.name == "posix" and phase in ("collection", "setup", "call", "blocked"):
        assert "owner pipe closed" in done.stdout
    log = "custom.log" if phase == "finish" else ".pytest_cache/timeouts.log"
    message = (tmp_path / log).read_text(encoding="utf-8").strip()
    if os.name == "nt":
        assert (tmp_path / "connected").exists() == (phase != "setup")
        if phase != "collection":
            assert (tmp_path / "released").exists(), done
            assert (tmp_path / "granted").exists() == (phase != "waiting"), done
            job = (tmp_path / "acquired").read_text()
            assert (job == "None") == (phase in ("setup", "teardown"))
    assert done.stderr.count("pytest timeout (pid") == 1
    assert message in done.stderr
    expected = {"collection": "collection", "startup": "session startup and core lease",
                "waiting": "session startup and core lease",
                "finish": "session finish and cleanup",
                "session": "session during session startup and core lease",
                "blocked": "xxx"}.get(
                    phase, f"test_delay.py::test_delay ({phase})")
    assert f"{expected} took " in message
    assert float(re.search(r" took (\d+\.\d+) s", message)[1]) >= 2
    assert " s (limit 2 s). Check OS resources" in message
