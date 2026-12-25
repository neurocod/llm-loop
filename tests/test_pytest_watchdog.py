"""Run a wedged suite in a disposable interpreter under the actual plugin."""

import json
import os
import re
import sys
import threading
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path

import pytest

from _process_probe import run_probe


@pytest.mark.parametrize("owner", ["CI", "outer", "pytest-timeout", "faulthandler",
                                   "usepdb", "trace", "worker", "dist", "numprocesses", "ide"])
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
    monkeypatch.setattr(sys, "gettrace", lambda: True if owner == "ide" else None)
    monkeypatch.setattr(_pytest_watchdog, "_running", owner == "outer")
    with ExitStack() as cleanup:
        config = Config()
        config.add_cleanup = cleanup.callback
        _pytest_watchdog.pytest_configure(config)
        assert _pytest_watchdog._running
        # No options, worker state or timeout owner on the nested config.
        _pytest_watchdog.pytest_configure(object())
    assert _pytest_watchdog._running == (owner == "outer")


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


@pytest.mark.parametrize("phase", ["collection", "call", "setup", "teardown",
                                   "startup", "session", "blocked", "finish"])
def test_timeout_survives_fd_capture_and_stops_children(tmp_path, phase):
    probe = Path(__file__).with_name("_watchdog_probe.py")
    (tmp_path / "test_delay.py").write_text(f"""
import os, pytest, subprocess, sys, time
phase = {phase!r}

def delay():
    if phase != "teardown":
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
    # 3.37 s including the blocked stderr case on Windows, 2026-12-26.
    done = run_probe([sys.executable, str(probe), str(tmp_path), phase], timeout=15)
    assert done.returncode == (124 if os.name == "nt" else -9), done
    log = "custom.log" if phase == "finish" else ".pytest_cache/timeouts.log"
    message = (tmp_path / log).read_text(encoding="utf-8").strip()
    if os.name == "nt":
        assert (tmp_path / "connected").exists() == (phase != "setup")
        if phase != "collection":
            assert (tmp_path / "released").exists(), done
            job = (tmp_path / "acquired").read_text()
            assert (job == "None") == (phase in ("setup", "teardown"))
    if phase != "blocked":
        assert done.stderr.count("pytest timeout (pid") == 1
        assert message in done.stderr
    expected = {"collection": "collection", "startup": "session startup and core lease",
                "finish": "session finish and cleanup",
                "session": "session during session startup and core lease",
                "blocked": "xxx"}.get(
                    phase, f"test_delay.py::test_delay ({phase})")
    assert f"{expected} took " in message
    assert float(re.search(r" took (\d+\.\d+) s", message)[1]) >= 2
    assert " s (limit 2 s). Check OS resources" in message
