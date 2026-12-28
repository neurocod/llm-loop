"""`win_job`'s suspended start, through each kill-on-close job: a grandchild
the child spawns in its very first statement is still inside the job, so
closing the job ends it too.

The window is made wide on purpose: the stand-in `popen` sleeps after
creating the process, as a loaded machine may between `Popen` and the
assignment. A child running in that window (not started suspended) spawns
its grandchild outside the job, and the grandchild survives the close.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from _job_wait import observe_abort_waits
from llm_agents import cores
from llm_agents.child_job import ChildJob
from llm_agents.git import live_workers
from llm_loop import win_job

pytestmark = pytest.mark.skipif(os.name != "nt", reason="job objects are Windows'")


def test_an_interrupt_while_a_job_is_made_leaves_no_handle(monkeypatch):
    """The name is free again: nothing holds the job."""
    def interrupted(handle, flags):
        raise KeyboardInterrupt

    name = f"Local\\llm-loop-test-{os.getpid()}-interrupted"
    monkeypatch.setattr(win_job, "set_limits", interrupted)
    with pytest.raises(KeyboardInterrupt):
        win_job.create(name, win_job.KILL_ON_JOB_CLOSE)
    assert not win_job.kernel32().OpenJobObjectW(0x0004, False, name)  # JOB_OBJECT_QUERY


def test_assign_current_and_verify_membership():
    # A process cannot leave the job afterwards, so use a disposable one.
    script = """
import sys
sys.path.insert(0, sys.argv[1])
from llm_loop import win_job
kernel = win_job.kernel32()
process = kernel.GetCurrentProcess()
job = win_job.create(None, 0)
try:
    assert not win_job.in_job(process, job)
    win_job.assign_current(job)
    assert win_job.in_job(process, job)
    assert not win_job.in_job(process, 0)
    assert not win_job.in_job(0, job)
finally:
    kernel.CloseHandle(job)
"""
    # Keep the script's assertions enabled even under PYTHONOPTIMIZE.
    subprocess.run([sys.executable, "-E", "-c", script, str(Path(win_job.__file__).parents[1])],
                   check=True)


def test_pytest_measurement_includes_children_and_survives_cleanup(tmp_path):
    # Membership is permanent. Run pytest in a disposable interpreter with
    # only the broker replaced, keeping the child alive across pytest.main.
    script = r"""
import os, subprocess, sys
from contextlib import contextmanager
import pytest
sys.path[:0] = sys.argv[1:]
import _pytest_lease
from llm_agents import cores, agent_counter
from llm_loop import win_job

os.environ.pop(cores.LEASE_ENV, None)
os.environ[agent_counter.DISABLE_ENV] = "1"

@contextmanager
def lease(want, *, job, **kwargs):
    global child
    kernel = win_job.kernel32()
    handle = kernel.OpenJobObjectW(0x0004, False, job)  # JOB_OBJECT_QUERY
    if not handle:
        raise AssertionError("cannot open the advertised job")
    try:
        if not win_job.in_job(kernel.GetCurrentProcess(), handle):
            raise AssertionError("pytest is outside its measurement job")
        child = subprocess.Popen([sys.executable, "-c", "print(input())"],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        if not win_job.in_job(int(child._handle), handle):
            raise AssertionError("child is outside the pytest job")
    finally:
        kernel.CloseHandle(handle)
    yield 1

cores.lease = lease
if pytest.main(["-q", "test_sample.py"], plugins=[_pytest_lease]) != 0:
    raise AssertionError("nested pytest failed")
reply, _ = child.communicate("alive\n")
if child.returncode != 0 or reply.strip() != "alive":
    raise AssertionError("child did not survive pytest cleanup")
print("survived")
"""
    (tmp_path / "test_sample.py").write_text("def test_sample(): pass", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-c", script, str(Path(win_job.__file__).parents[1]),
         str(Path(__file__).resolve().parent)], cwd=tmp_path, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        env=dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTEST_ADDOPTS=""))
    assert result.returncode == 0 and result.stdout.strip().endswith("survived"), result.stdout


def test_assign_current_reports_failure():
    with pytest.raises(OSError, match="AssignProcessToJobObject"):
        win_job.assign_current(0)


_CHILD = """
import subprocess, sys, time
grandchild = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
open(sys.argv[1], "w").write(str(grandchild.pid))
time.sleep(60)
"""

# Python's start-up alone is ~30 ms; 1.5 s is far past it, so an unsuspended
# child has certainly spawned its grandchild before the assignment.
_WINDOW_S = 1.5
# A kill-on-close exit measured 0.0053 s (test_claude_agent_protocol.py,
# 2026-09-08); 10 s. A child start under load: 30 s.
_EXIT_TIMEOUT_MS = 10_000
_START_TIMEOUT_S = 30.0


def test_observation_close_leaves_worker_running():
    job = win_job.ObservingJob()
    try:
        assert job.empty()
        with job.start([sys.executable, "-c", "print(input())"], stdin=subprocess.PIPE,
                       stdout=subprocess.PIPE, text=True) as child:
            try:
                assert not job.empty()
                job.close()
                output, _ = child.communicate("still here\n", timeout=_START_TIMEOUT_S)
                assert child.returncode == 0 and output == "still here\n"
            except BaseException:
                # Popen.__exit__ can block forever if the child never resumed.
                child.kill()
                child.wait(timeout=_EXIT_TIMEOUT_MS / 1000)
                raise
    finally:
        job.close()


def test_refused_observation_closes_once(monkeypatch):
    from unittest.mock import Mock

    kernel = Mock()
    create = Mock(return_value=123)
    refusal = OSError()
    refusal.job_refused = True
    monkeypatch.setattr(win_job, "kernel32", lambda: kernel)
    monkeypatch.setattr(win_job, "create", create)
    monkeypatch.setattr(win_job, "start", Mock(side_effect=refusal))
    job = win_job.ObservingJob()
    create.assert_called_once_with(None, win_job.BREAKAWAY_OK)
    with pytest.raises(OSError) as caught:
        job.start(["unused"])
    assert caught.value is refusal
    job.close()
    job.close()
    kernel.CloseHandle.assert_called_once_with(123)
    kernel.TerminateJobObject.assert_not_called()
    with pytest.raises(ValueError):
        job.empty()
    with pytest.raises(ValueError):
        job.start(["unused"])


def _slow_popen(argv, **options):
    child = subprocess.Popen(argv, **options)
    time.sleep(_WINDOW_S)
    return child


def _child_job(argv):
    job = ChildJob()
    return job, job.start(argv, _slow_popen), job.close


def _cores_job(argv):
    job = cores.Job.create()
    return job, job.start(argv, dict(os.environ), _slow_popen), job.close


def _worker_job(argv):
    job = live_workers.WorkerJob.create()
    child = _slow_popen(argv, creationflags=job.creationflags)
    job.adopt(child)
    return job, child, job.close


def _open(pid):
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x100000 | 0x0001, False, pid)  # SYNCHRONIZE | TERMINATE
    assert handle, ctypes.WinError(ctypes.get_last_error())
    return kernel, handle


def test_a_child_that_cannot_join_the_job_is_killed_never_run():
    started = []

    def popen(argv, **options):
        started.append(subprocess.Popen(argv, **options))
        return started[-1]

    with pytest.raises(OSError):
        win_job.start(0, [sys.executable, "-c", "import time; time.sleep(60)"], popen)
    assert started[0].poll() is not None, "a child outside the job was left running"


@pytest.mark.parametrize("fault, preassigned", [
    (None, False), ("AssignProcessToJobObject", False), ("ResumeThread", False),
    (None, True), ("ResumeThread", True), ("kernel", False),
])
def test_raw_handles_are_borrowed_and_failures_reaped(monkeypatch, fault, preassigned):
    import _winapi
    import ctypes

    job = win_job.create(None, win_job.KILL_ON_JOB_CLOSE)
    try:
        argv = [sys.executable, "-c", "import sys; sys.exit(7)"]
        process, thread, _, _ = _winapi.CreateProcess(
            None, subprocess.list2cmdline(argv), None, None, False,
            win_job.CREATE_SUSPENDED, None, None, subprocess.STARTUPINFO())
        try:
            if preassigned:
                assert win_job.kernel32().AssignProcessToJobObject(job, process)
            if fault == "kernel":
                def interrupt():
                    raise KeyboardInterrupt

                monkeypatch.setattr(win_job, "kernel32", interrupt)

            def begin():
                # A second assignment must fail even if the OS permits nesting.
                target = 0 if preassigned or fault == "AssignProcessToJobObject" else job
                win_job.assign_and_resume(target, process, 0 if fault == "ResumeThread" else thread,
                                          already_assigned=preassigned, failure_code=83)

            if fault:
                reaped = observe_abort_waits(monkeypatch)
                if fault == "kernel":
                    with pytest.raises(KeyboardInterrupt):
                        begin()
                else:
                    with pytest.raises(OSError, match=fault) as caught:
                        begin()
                    assert caught.value.winerror == 6
                    assert ctypes.FormatError(6).strip() in str(caught.value)
                assert _winapi.WaitForSingleObject(process, 0) == 0
                assert _winapi.GetExitCodeProcess(process) == 83
                assert process in reaped
            else:
                begin()
                assert _winapi.WaitForSingleObject(process, _EXIT_TIMEOUT_MS) == 0
                assert _winapi.GetExitCodeProcess(process) == 7
        finally:
            if _winapi.WaitForSingleObject(process, 0) == 258:
                _winapi.TerminateProcess(process, 1)
            _winapi.CloseHandle(thread)
            _winapi.CloseHandle(process)
    finally:
        _winapi.CloseHandle(job)


@pytest.mark.parametrize("exited", [False, True])
def test_synchronize_only_handle_never_blocks_failed_start(monkeypatch, exited):
    import _winapi

    wait = _winapi.WaitForSingleObject
    with subprocess.Popen([sys.executable, "-c", "pass"], creationflags=win_job.CREATE_SUSPENDED) as child:
        try:
            if exited:
                child.kill()
                child.wait()
            owner = _winapi.GetCurrentProcess()
            handle = _winapi.DuplicateHandle(owner, int(child._handle), owner, 0x100000, False, 0)
            try:
                def poll(process, timeout):
                    assert timeout == 0
                    return wait(process, timeout)

                with monkeypatch.context() as patch:
                    patch.setattr(_winapi, "WaitForSingleObject", poll)
                    with pytest.raises(OSError) as caught:
                        win_job.assign_and_resume(0, handle, 0, already_assigned=True)
                error = caught.value
                if exited:
                    assert not isinstance(error, win_job.StartCleanupError)
                else:
                    assert isinstance(error, win_job.StartCleanupError)
                    assert "TerminateProcess" in str(error) and error.winerror == 5
                    assert error.cleanup_error.winerror == 5
                    assert str(error.cleanup_error) == str(error)
                    error = error.start_error
                assert "ResumeThread" in str(error) and error.winerror == 6
            finally:
                _winapi.CloseHandle(handle)
        finally:
            if child.poll() is None:
                child.kill()


def test_failed_cleanup_preserves_start_interrupt(monkeypatch):
    def interrupt():
        raise KeyboardInterrupt

    def fail_cleanup(process, code):
        raise OSError("cleanup failed")

    monkeypatch.setattr(win_job, "kernel32", interrupt)
    monkeypatch.setattr(win_job, "abort_start", fail_cleanup)
    with pytest.raises(KeyboardInterrupt) as caught:
        win_job.assign_and_resume(0, 0, 0)
    assert str(caught.value.__cause__) == "cleanup failed"


def _interrupted_child_job(argv, popen):
    job = ChildJob()
    return job.close, lambda: job.start(argv, popen)


def _interrupted_worker_job(argv, popen):
    job = live_workers.WorkerJob.create()
    return job.close, lambda: job.adopt(popen(argv, creationflags=job.creationflags))


@pytest.mark.parametrize("make", [_interrupted_child_job, _interrupted_worker_job],
                         ids=["ChildJob.start", "WorkerJob.adopt"])
def test_a_ctrl_c_before_the_assignment_kills_the_suspended_child(monkeypatch, make):
    """The caller holds no Popen yet: a suspended child left behind here
    outlives everyone (a server in its own process group never sees the
    Ctrl+C at all)."""
    started = []

    def popen(argv, **options):
        started.append(subprocess.Popen(argv, **options))
        return started[-1]

    class Interrupting:
        def AssignProcessToJobObject(self, job, process):
            raise KeyboardInterrupt

    close, begin = make([sys.executable, "-c", "import time; time.sleep(60)"], popen)
    monkeypatch.setattr(win_job, "kernel32", Interrupting)
    try:
        with pytest.raises(KeyboardInterrupt):
            begin()
        assert started[0].poll() is not None, "the interrupted start left its child behind"
    finally:
        monkeypatch.undo()
        close()
        for child in started:
            if child.poll() is None:
                child.kill()
                child.wait()


@pytest.mark.parametrize("make", [_child_job, _cores_job, _worker_job],
                         ids=["ChildJob", "cores.Job", "WorkerJob"])
def test_an_instantly_spawned_grandchild_dies_with_the_job(tmp_path, make):
    script = tmp_path / "child.py"
    script.write_text(_CHILD, encoding="utf-8")
    pid_file = tmp_path / "grandchild.pid"
    job, child, close = make([sys.executable, str(script), str(pid_file)])
    grandchild = None
    try:
        deadline = time.monotonic() + _START_TIMEOUT_S
        while not (pid_file.exists() and pid_file.read_text()) and time.monotonic() < deadline:
            time.sleep(0.02)
        grandchild = _open(int(pid_file.read_text()))
        close()
        kernel, handle = grandchild
        assert kernel.WaitForSingleObject(handle, _EXIT_TIMEOUT_MS) == 0, \
            "the grandchild outlived the job: it was spawned before the child was in it"
        assert child.wait(timeout=_EXIT_TIMEOUT_MS / 1000) is not None
    finally:
        close()
        if child.poll() is None:
            child.kill()
        child.wait()
        if grandchild is not None:
            kernel, handle = grandchild
            if kernel.WaitForSingleObject(handle, 0) == 258:  # WAIT_TIMEOUT: still alive
                kernel.TerminateProcess(handle, 1)
            kernel.CloseHandle(handle)
