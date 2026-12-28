"""Real Windows job launches. No provider CLI required."""
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from _job_wait import observe_abort_waits
from _runfixtures import DIRECT_PYTHON, renamed_text
from llm_agents.child_job import ChildJob
from llm_loop import win_job

pytestmark = pytest.mark.skipif(
    os.name != "nt" or sys.getwindowsversion().major < 10, reason="Windows JOB_LIST")

# Same bounds as test_win_job (Python startup ~30 ms, job exit 5.3 ms).
_START = 30
_EXIT = 10

_OWNER = """
import ctypes, msvcrt, os, pathlib, subprocess, sys, time
from llm_loop._job_popen import JobPopen
from llm_loop import win_job
from llm_agents.child_job import ChildJob

def before_resume(frame, event, arg):
    global reader
    if event == 'call' and frame.f_code is JobPopen._execute_child.__code__:
        reader = msvcrt.get_osfhandle(frame.f_locals['self'].stdout.fileno())
    if event == 'call' and frame.f_code is win_job.assign_and_resume.__code__:
        process = frame.f_locals['process_handle']
        pid = ctypes.windll.kernel32.GetProcessId(ctypes.c_void_p(process))
        path = pathlib.Path('writing')
        path.write_text(f'{pid} {reader}')
        path.rename('ready')
        time.sleep(60)
        raise TimeoutError('test did not stop owner')

if sys.argv[1] == 'codex':
    from llm_agents.codex import protocol
    from llm_agents.git.live_workers import WorkerJob
    cwd = pathlib.Path.cwd()
    shim = cwd / 'codex.cmd'
    shim.write_text('@exit /b 0')
    os.environ.update(PATH=str(cwd), PATHEXT='.CMD')
    server = pathlib.Path(protocol._server_argv()[0])
    if not server.samefile(shim):
        raise AssertionError(f'expected {shim}, got {server}')
    sys.setprofile(before_resume)
    protocol.AppServer(cwd, job=WorkerJob.create())
    raise AssertionError('server returned before owner death')
elif sys.argv[1] == 'tree':
    from llm_loop import procend
    start = procend.start_tree
elif sys.argv[1] == 'worker':
    from llm_agents.git.live_workers import WorkerJob
    start = WorkerJob.create().start
else:
    start = ChildJob().start
sys.setprofile(before_resume)
start([sys.executable, '-c', 'pass'], stdout=subprocess.PIPE)
"""


def test_a_renamed_file_is_read_once_the_rename_lets_go_of_it(tmp_path):
    import _winapi

    path = tmp_path / "ready"
    path.write_text("1 2")
    # What a rename holds: DELETE access, everything shared, OPEN_EXISTING.
    held = [_winapi.CreateFile(str(path), 0x10000, 7, 0, 3, 0, 0)]
    try:
        with pytest.raises(PermissionError):
            path.read_text()
        assert renamed_text(path, lambda: _winapi.CloseHandle(held.pop())) == "1 2"
    finally:
        for handle in held:
            _winapi.CloseHandle(handle)


@pytest.mark.parametrize("route", ["child", "tree", "worker", "codex"])
def test_owner_death_before_resume_closes_child_and_pipe(tmp_path, route):
    import _winapi

    source = str(Path(win_job.__file__).parents[1])
    owner = subprocess.Popen([DIRECT_PYTHON, "-c", _OWNER, route], cwd=tmp_path,
                             env=dict(os.environ, PYTHONPATH=source))
    process = reader = None
    try:
        deadline = time.monotonic() + _START

        def still_starting():
            assert owner.poll() is None and time.monotonic() < deadline

        pid, remote = map(int, renamed_text(tmp_path / "ready", still_starting).split())
        process = _winapi.OpenProcess(0x100000 | 1, False, pid)  # SYNCHRONIZE | PROCESS_TERMINATE
        reader = _winapi.DuplicateHandle(int(owner._handle), remote, _winapi.GetCurrentProcess(),
                                         0, False, _winapi.DUPLICATE_SAME_ACCESS)
        _winapi.PeekNamedPipe(reader, 0)  # still connected
        assert _winapi.WaitForSingleObject(process, 0) == _winapi.WAIT_TIMEOUT
        owner.kill()
        owner.wait(timeout=_EXIT)
        assert _winapi.WaitForSingleObject(process, _EXIT * 1000) == _winapi.WAIT_OBJECT_0
        # A blocking read or communicate could hang on a leaked writer.
        with pytest.raises(BrokenPipeError):
            _winapi.PeekNamedPipe(reader, 0)
    finally:
        owner.kill()
        owner.wait(timeout=_EXIT)
        if reader is not None:
            _winapi.CloseHandle(reader)
        if process is not None:
            try:
                if _winapi.WaitForSingleObject(process, 0) == _winapi.WAIT_TIMEOUT:
                    _winapi.TerminateProcess(process, 1)
                    _winapi.WaitForSingleObject(process, _EXIT * 1000)
            finally:
                _winapi.CloseHandle(process)


def test_pipes_environment_and_handle_isolation(tmp_path):
    import _winapi

    import msvcrt
    from contextlib import ExitStack

    with ExitStack() as stack:
        job = ChildJob()
        stack.callback(job.close)
        reader, writer = os.pipe()
        private, excluded = os.pipe()
        for fd in (reader, writer, private):
            stack.callback(os.close, fd)
        with os.fdopen(excluded, "wb") as private_writer:
            os.set_inheritable(writer, True)
            os.set_inheritable(private_writer.fileno(), True)
            handle = msvcrt.get_osfhandle(writer)
            startup = subprocess.STARTUPINFO(lpAttributeList={"handle_list": [handle]})
            code = """
import os, sys, msvcrt
print(os.getcwd(), os.getenv('MIX'), os.getenv('UNICODE'), input())
os.write(msvcrt.open_osfhandle(int(sys.argv[1]), os.O_WRONLY), b'x')
print('error stream', file=sys.stderr)
"""
            argv = [DIRECT_PYTHON, "-X", "utf8", "-c", code, str(handle)]
            options = dict(stdin=-1, stdout=-1, stderr=-1, text=True, encoding="utf8",
                           env=dict(os.environ, Mix="one", MIX="two", UNICODE="🌐"),
                           startupinfo=startup, cwd=tmp_path, creationflags=subprocess.CREATE_NO_WINDOW)
            with subprocess.Popen(argv, **options) as plain:
                expected = plain.communicate("hello\n", timeout=_START)
                assert plain.returncode == 0
            child = job.start(argv, **options)
        # The child is waiting on stdin. An inherited private writer would
        # keep this pipe open regardless of its numeric handle in the child.
        with pytest.raises(BrokenPipeError):
            _winapi.PeekNamedPipe(msvcrt.get_osfhandle(private), 0)
        assert child.communicate("hello\n", timeout=_START) == expected
        assert child.returncode == 0
        assert _winapi.PeekNamedPipe(msvcrt.get_osfhandle(reader), 2)[0] == b"xx"


def test_successful_launch_transfers_process_handle_ownership(monkeypatch):
    import ctypes
    import gc
    import _winapi
    from llm_loop import _job_popen

    create = _job_popen._kernel.CreateProcessW
    threads, closes = [], []

    def capture(*args):
        result = create(*args)
        threads.append(args[-1]._obj.thread)
        return result

    def count_close(handle):
        closes.append(handle)
        assert closes.count(handle) == 1
        _winapi.CloseHandle(handle)

    monkeypatch.setattr(_job_popen._kernel, "CreateProcessW", capture)
    monkeypatch.setattr(_job_popen, "_close_handle", count_close)

    same = ctypes.WinDLL("kernelbase").CompareObjectHandles
    same.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    job = ChildJob()
    copy = None
    unowned = False
    try:
        child = job.start([DIRECT_PYTHON, "-c", "pass"])
        assert len(threads) == 1
        assert closes == threads
        raw = int(child._handle)
        current = _winapi.GetCurrentProcess()
        copy = _winapi.DuplicateHandle(current, raw, current, 0, False,
                                       _winapi.DUPLICATE_SAME_ACCESS)
        assert child.wait(timeout=_START) == 0
        assert same(raw, copy)
        unowned = child._handle.closed
        del child
        gc.collect()
        assert not same(raw, copy)
    finally:
        job.close()
        if copy is not None:
            if unowned and same(raw, copy):
                _winapi.CloseHandle(raw)
            _winapi.CloseHandle(copy)


@pytest.mark.parametrize("stage", ["attributes", "resume", "handoff", "before_close", "after_close"])
def test_interrupted_start_reaps_before_job_close(monkeypatch, stage):
    import ctypes
    import _winapi
    from llm_loop import _job_popen

    job = ChildJob()
    originals, copies, closes = [], [], []
    reaped = observe_abort_waits(monkeypatch)
    same = ctypes.WinDLL("kernelbase").CompareObjectHandles
    same.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    original = _job_popen._kernel.CreateProcessW

    def capture(*args):
        result = original(*args)
        info = args[-1]._obj
        current = _winapi.GetCurrentProcess()
        for handle in (info.process, info.thread):
            originals.append(handle)
            copies.append(_winapi.DuplicateHandle(current, handle, current, 0, False,
                                                  _winapi.DUPLICATE_SAME_ACCESS))
        return result

    delete = _job_popen._kernel.DeleteProcThreadAttributeList
    pending = _job_popen._PendingHandle

    def count_close(handle):
        closes.append(handle)
        assert closes.count(handle) == 1
        _winapi.CloseHandle(handle)
        if stage == "after_close" and handle == originals[1]:
            raise KeyboardInterrupt

    monkeypatch.setattr(_job_popen, "_close_handle", count_close)

    def interrupt(*args, **kwargs):
        if stage == "attributes":
            delete(*args)
        elif stage == "handoff":
            # Drop the temporary wrapper before Popen can store it.
            pending(*args)
        raise KeyboardInterrupt

    monkeypatch.setattr(_job_popen._kernel, "CreateProcessW", capture)
    if stage == "attributes":
        monkeypatch.setattr(_job_popen._kernel, "DeleteProcThreadAttributeList", interrupt)
    elif stage == "resume":
        monkeypatch.setattr(win_job, "assign_and_resume", interrupt)
    elif stage == "handoff":
        monkeypatch.setattr(_job_popen, "_PendingHandle", interrupt)
    elif stage == "before_close":
        monkeypatch.setattr(_job_popen._JobAPI, "close_thread", interrupt)
    try:
        with pytest.raises(KeyboardInterrupt):
            job.start([DIRECT_PYTHON, "-c", "import time; time.sleep(60)"])
        assert len(copies) == 2
        process, thread = copies
        # Cleanup must already have reaped the child. Windows can signal
        # the primary thread slightly later, so wait only for that signal.
        assert _winapi.WaitForSingleObject(process, 0) == _winapi.WAIT_OBJECT_0
        assert _winapi.GetExitCodeProcess(process) == 1
        assert originals[0] in reaped
        assert _winapi.WaitForSingleObject(thread, _EXIT * 1000) == _winapi.WAIT_OBJECT_0
        for raw, handle in zip(originals, copies):
            assert not same(raw, handle)
        assert sorted(closes) == sorted(originals)
    finally:
        job.close()
        for handle in copies:
            _winapi.CloseHandle(handle)


@pytest.mark.parametrize("interrupted", [False, True])
def test_persistent_cleanup_failure_preserves_launch_error(monkeypatch, capsys, interrupted):
    import ctypes
    import _winapi
    from llm_loop import _job_popen

    job = ChildJob()
    kernel = win_job.kernel32()
    attempts, closed, threads = [], [], []
    interrupt = KeyboardInterrupt()

    def refuse_resume(thread):
        threads.append(thread)
        if interrupted:
            raise interrupt
        ctypes.set_last_error(6)
        return 0xFFFFFFFF

    def refuse_cleanup(process, code):
        error = ctypes.WinError(5, f"TerminateProcess failed on attempt {len(attempts) + 1}")
        attempts.append((process, error))
        raise error

    def close(handle):
        _winapi.CloseHandle(handle)
        closed.append(handle)

    monkeypatch.setattr(kernel, "ResumeThread", refuse_resume)
    monkeypatch.setattr(win_job, "kernel32", lambda: kernel)
    monkeypatch.setattr(win_job, "abort_start", refuse_cleanup)
    monkeypatch.setattr(_job_popen, "_close_handle", close)
    try:
        with pytest.raises(KeyboardInterrupt if interrupted else win_job.StartCleanupError) as caught:
            job.start([DIRECT_PYTHON, "-c", "pass"])
        process, first = attempts[0]
        assert [handle for handle, _ in attempts] == [process, process]
        assert sorted(closed) == sorted([process, *threads])
        retry = attempts[1][1]
        if sys.version_info >= (3, 11):
            assert any(str(retry) in note for note in caught.value.__notes__)
        else:
            assert str(retry) in capsys.readouterr().err
        if interrupted:
            assert caught.value is interrupt
            assert caught.value.__cause__ is first
        else:
            assert caught.value.cleanup_error is first
            assert caught.value.start_error.winerror == 6
            assert "ResumeThread" in str(caught.value.start_error)
    finally:
        job.close()  # KILL_ON_JOB_CLOSE ends the suspended child.


@pytest.mark.skipif(sys.version_info < (3, 11), reason="exception notes require Python 3.11")
def test_cleanup_report_tolerates_malformed_notes():
    from llm_loop import _job_popen

    original = KeyboardInterrupt()
    original.__notes__ = "invalid"
    _job_popen._report_cleanup_failure(original, OSError("cleanup failed"))


def test_cleanup_report_tolerates_broken_stderr(monkeypatch):
    from types import SimpleNamespace
    from llm_loop import _job_popen

    def write(text):
        raise RuntimeError("writer failed")

    legacy = SimpleNamespace(version_info=(3, 10), stderr=SimpleNamespace(write=write))
    monkeypatch.setattr(_job_popen, "sys", legacy)
    _job_popen._report_cleanup_failure(KeyboardInterrupt(), OSError("cleanup failed"))


def test_cleanup_report_ignores_format_errors_but_propagates_interrupts():
    from llm_loop import _job_popen

    class BrokenError(OSError):
        def __str__(self):
            raise self.args[0]

    original = RuntimeError("launch failed")
    _job_popen._report_cleanup_failure(original, BrokenError(ValueError()))
    with pytest.raises(KeyboardInterrupt):
        _job_popen._report_cleanup_failure(original, BrokenError(KeyboardInterrupt()))


@pytest.mark.parametrize("failure", [OSError, RuntimeError, KeyboardInterrupt])
def test_first_cleanup_failure_before_assignment(monkeypatch, capsys, failure):
    import ctypes
    import _winapi
    from llm_loop import _job_popen

    job = ChildJob()
    create = _job_popen._kernel.CreateProcessW
    original = failure("process handoff failed")
    cause = ValueError("handoff cause")
    cleanup = ctypes.WinError(5, "TerminateProcess failed")
    handles, closed = [], []

    def fail_after_creation(*args):
        assert create(*args)
        info = args[-1]._obj
        handles.extend([info.process, info.thread])
        raise original from cause

    def refuse_cleanup(process, code):
        assert process == handles[0]
        raise cleanup

    def close(handle):
        _winapi.CloseHandle(handle)
        closed.append(handle)

    monkeypatch.setattr(_job_popen._kernel, "CreateProcessW", fail_after_creation)
    monkeypatch.setattr(win_job, "abort_start", refuse_cleanup)
    monkeypatch.setattr(_job_popen, "_close_handle", close)
    try:
        with pytest.raises(win_job.StartCleanupError if failure is OSError else failure) as caught:
            job.start([DIRECT_PYTHON, "-c", "pass"])
        assert closed == handles
        assert original.__cause__ is cause
        if failure is OSError:
            assert caught.value.start_error is original
            assert caught.value.cleanup_error is cleanup
        else:
            assert caught.value is original
            if sys.version_info >= (3, 11):
                assert any(str(cleanup) in note for note in original.__notes__)
            else:
                assert str(cleanup) in capsys.readouterr().err
    finally:
        job.close()


@pytest.mark.parametrize("code", [5, 50, 87])
@pytest.mark.parametrize("stage", ["job", "handles", "create"])
@pytest.mark.parametrize("required", [True, False])
def test_tree_retries_only_a_job_refusal(monkeypatch, stage, code, required):
    import ctypes
    from llm_loop import _job_popen, procend

    kernel = _job_popen._kernel
    update = kernel.UpdateProcThreadAttribute
    refusals = []

    def refused(*args):
        refusals.append(stage)
        ctypes.set_last_error(code)
        return False

    def attribute(*args):
        if args[2] == (_job_popen._JOB_LIST if stage == "job" else _job_popen._HANDLE_LIST):
            return refused()
        return update(*args)

    if stage == "create":
        monkeypatch.setattr(kernel, "CreateProcessW", refused)
    else:
        monkeypatch.setattr(kernel, "UpdateProcThreadAttribute", attribute)
    # Iterating argv counts both job and plain Popen attempts.
    attempts = []

    class Command:
        def __iter__(self):
            attempts.append(1)
            return iter([DIRECT_PYTHON, "-c", "print('started')"])

    if stage == "job" and code in (5, 50) and not required:
        proc = procend.start_tree(Command(), stdout=subprocess.PIPE)
        assert not procend.owns(proc)
        assert proc.communicate(timeout=_START)[0].strip() == b"started"
        assert len(attempts) == 2
    else:
        with pytest.raises(OSError) as error:
            procend.start_tree(Command(), stdout=subprocess.PIPE, require_owned=required)
        assert error.value.winerror == code
        assert len(attempts) == 1
    assert refusals == [stage]


def test_shell_and_launch_errors():
    job = ChildJob()
    try:
        child = job.start("echo ok", shell=True, stdout=-1)
        assert child.communicate(timeout=_START)[0].strip() == b"ok"
        with pytest.raises(FileNotFoundError) as error:
            job.start(["missing-job-test-file.exe"])
        assert error.value.winerror == 2
        for env in ({"a=b": ""}, {"a": "x\0y"}, {"": ""}):
            with pytest.raises(ValueError):
                job.start([DIRECT_PYTHON, "-V"], env=env)
        with pytest.raises(TypeError):
            job.start([DIRECT_PYTHON, "-V"], env={"a": 1})
    finally:
        job.close()
