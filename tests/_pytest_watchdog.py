"""Local deadlines for the outer serial pytest session."""

import json
import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

import pytest

import _pytest_lease
from llm_agents import cores

# Full Windows run took 954.1 s (2026-12-26).
_SESSION_S = 2400
# Allow two broker waits (a queued predecessor can extend ours).
_START_S = 2 * cores.DEFAULT_WAIT_S + 60
# Slowest phases 6.43 s (Git) and 7.70 s (other tests), 2026-12-26. Allow
# setup and teardown on the same clock and for process tests' own waits.
_STAGE_S = 120
_running = False


def _other_deadline(config):
    # pytest-timeout resolves command line, environment and ini in configure.
    if (getattr(config, "_env_timeout", 0) or getattr(config, "_env_session_timeout", 0)
            or config.getoption("session_timeout", 0)):
        return True
    try:
        # A stack dump alone still needs a watchdog.
        return (config.getini("faulthandler_exit_on_timeout")
                and float(config.getini("faulthandler_timeout")) > 0)
    except ValueError:  # older pytest or -p no:faulthandler
        return False


@pytest.hookimpl(trylast=True)
def pytest_configure(config):
    if (_running or os.environ.get("CI") or hasattr(config, "workerinput")
            or config.getoption("usepdb", False) or config.getoption("trace", False)
            or _other_deadline(config)):
        return

    stack = ExitStack()
    config.add_cleanup(stack.close)
    patch = stack.enter_context(pytest.MonkeyPatch.context())
    patch.setattr(sys.modules[__name__], "_running", True)
    job = _pytest_lease.session_job(config) if os.name == "nt" else None
    log = config.getoption("log_file", None)
    if not log and config.pluginmanager.hasplugin("logging"):
        log = config.getini("log_file")
    path = Path(log).absolute() if log else config.rootpath / ".pytest_cache" / "timeouts.log"
    capture = config.pluginmanager.getplugin("capturemanager")
    # Give the monitor the original stderr even during collection and capfd.
    with ExitStack() as streams:
        if capture:
            streams.enter_context(capture.global_and_fixture_disabled())
        child = subprocess.Popen(
            [sys.executable, "-I", "-S", str(Path(__file__).with_name("_watch_pytest.py")),
             str(os.getpid()), job or "", str(path), str(_SESSION_S)],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=sys.stderr,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
            start_new_session=os.name != "nt")
    stack.enter_context(child)
    # A fork may have inherited the writer. Do not wait for EOF from it.
    stack.callback(child.stdin.write, b"\n")
    watch = _Stages(child.stdin)
    watch.begin("session startup and core lease", _START_S)
    config.pluginmanager.register(watch)


class _Stages:
    def __init__(self, pipe):
        self.pipe = pipe

    def begin(self, name, limit=None):
        self.started = monotonic()
        self.limit = limit or _STAGE_S
        self.report(name)

    def report(self, name):
        self.pipe.write((json.dumps([self.started, self.limit, name]) + "\n").encode())
        self.pipe.flush()

    @pytest.hookimpl(tryfirst=True)
    def pytest_collection(self):
        self.begin("collection")

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtestloop(self):
        self.begin("test dispatch")

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_protocol(self, item):
        self.begin(f"{item.nodeid} (setup)")
        try:
            return (yield)
        finally:
            self.begin("test dispatch")

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_call(self, item):
        self.report(f"{item.nodeid} (call)")
        return (yield)

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_runtest_teardown(self, item):
        self.report(f"{item.nodeid} (teardown)")
        return (yield)

    @pytest.hookimpl(tryfirst=True)
    def pytest_sessionfinish(self):
        self.begin("session finish and cleanup")
