"""Local deadlines for the outer serial pytest session."""

import json
import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

import pytest

from llm_agents import cores
from llm_loop import win_job

# Full Windows run took 954.1 s (2026-12-26).
_SESSION_S = 2400
# Allow discovery and answer slack beyond the bounded broker queue.
_START_S = cores.DEFAULT_WAIT_S + 60
# Slowest phases 6.43 s (Git) and 7.70 s (other tests), 2026-12-26. Allow
# two 120 s barriers and two 180 s joins in test_git_worktree_exclusion
# plus setup and teardown on the same clock.
_STAGE_S = 660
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
    if _running:
        return

    stack = ExitStack()
    config.add_cleanup(stack.close)
    patch = stack.enter_context(pytest.MonkeyPatch.context())
    patch.setattr(sys.modules[__name__], "_running", True)
    # An in-process pytester run must respect even an outer opt-out.
    # Trace functions also collect coverage. IDEs can opt out explicitly
    # with -p no:_pytest_watchdog, pytest's PDB hooks pause both clocks.
    if (os.environ.get("CI") or hasattr(config, "workerinput")
            or config.getoption("dist", "no") != "no" or config.getoption("numprocesses", 0)
            or config.getoption("usepdb", False) or config.getoption("trace", False)
            or _other_deadline(config)):
        return
    job = None
    if os.name == "nt":
        try:
            job = win_job.create(None, win_job.BREAKAWAY_OK)
            stack.callback(win_job.kernel32().CloseHandle, job)
        except OSError as exc:
            cores._say(f"pytest timeout will stop only pytest ({exc})")
    log = config.getoption("log_file", None)
    if not log and config.pluginmanager.hasplugin("logging"):
        log = config.getini("log_file")
    path = Path(log).absolute() if log else config.rootpath / ".pytest_cache" / "timeouts.log"
    capture = config.pluginmanager.getplugin("capturemanager")
    # Give the monitor the original stderr even during collection and capfd.
    with ExitStack() as streams:
        if capture:
            streams.enter_context(capture.global_and_fixture_disabled())
        executable = sys.executable
        startup = None
        process = group = 0
        if os.name == "nt":
            import _winapi

            # Bypass venv launchers that need not relay arbitrary handles.
            executable = sys._base_executable
            current = _winapi.GetCurrentProcess()
            handles = []

            def inherit(handle, access):
                copy = _winapi.DuplicateHandle(current, handle, current, access, True, 0)
                streams.callback(_winapi.CloseHandle, copy)
                handles.append(copy)
                return copy

            process = inherit(current, 0x0001)  # PROCESS_TERMINATE
            if job:
                group = inherit(job, 0x0008)  # JOB_OBJECT_TERMINATE
            startup = subprocess.STARTUPINFO(lpAttributeList={"handle_list": handles})
        child = subprocess.Popen(
            [executable, "-I", "-S", str(Path(__file__).with_name("_watch_pytest.py")),
             str(os.getpid()), str(process), str(group), str(path), str(_SESSION_S)],
            startupinfo=startup,
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=sys.stderr,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
            start_new_session=os.name != "nt")
    stack.enter_context(child)
    # A fork may have inherited the writer. Do not wait for EOF from it.
    stack.callback(child.stdin.write, b"\n")
    watch = _Stages(child.stdin, job)
    watch.begin("session startup and core lease", _START_S)
    config.pluginmanager.register(watch)


class _Stages:
    def __init__(self, pipe, job):
        self.pipe = pipe
        self.job = job
        self.paused = None
        self.pause_total = 0

    @pytest.hookimpl(trylast=True)
    def pytest_sessionstart(self):
        # Discovery may have started a shared counter even if breakaway
        # failed. Only contain work launched AFTER lease acquisition.
        if self.job:
            try:
                win_job.assign_current(self.job)
            except OSError as exc:
                cores._say(f"pytest timeout will stop only pytest ({exc})")

    def begin(self, name, limit=None):
        self.started = monotonic()
        if self.paused is not None:
            self.pause_total += self.started - self.paused
            self.paused = self.started
        self.limit = limit or _STAGE_S
        self.report(name)

    def report(self, name):
        self.name = name
        event = [self.started, self.limit, name, self.pause_total] if self.paused is None else []
        self.pipe.write((json.dumps(event) + "\n").encode())
        self.pipe.flush()

    @pytest.hookimpl(optionalhook=True)
    def pytest_enter_pdb(self):
        if self.paused is None:
            self.paused = monotonic()
            self.report(self.name)

    @pytest.hookimpl(optionalhook=True)
    def pytest_leave_pdb(self):
        if self.paused is not None:
            elapsed = monotonic() - self.paused
            self.pause_total += elapsed
            self.started += elapsed
            self.paused = None
            self.report(self.name)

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
        # PDB quit can skip pytest_leave_pdb.
        if self.paused is not None:
            self.pause_total += monotonic() - self.paused
            self.paused = None
        self.begin("session finish and cleanup")
