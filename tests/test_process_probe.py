"""Process-probe ownership, watchdog and descendant cleanup contracts."""
import os
import subprocess
import sys
import threading
import time

import pytest

from _process_probe import run_probe

# The bound on a short child Python: interpreter start plus the package
# import, 0.27 / 0.25 / 0.28 s measured 2026-10-03; a hung child never ends,
# so the bound only has to be far above that.
CHILD_TIMEOUT_S = 30


@pytest.mark.parametrize('expires', [False, True])
def test_job_close_waits_for_active_members_before_releasing_handle(expires):
    from _process_job import Job
    from types import SimpleNamespace
    events = []
    active = iter([1, 0])
    def terminate(handle, code):
        events.append('terminate')
        return True
    def query(handle, kind, buffer, size, returned):
        buffer._obj.active = next(active)
        events.append('query')
        return True
    job = Job.__new__(Job)
    job._lock = threading.Lock()
    job.handle = 77
    job.api = SimpleNamespace(TerminateJobObject=terminate,
                              QueryInformationJobObject=query,
                              CloseHandle=lambda handle: events.append(f'close {handle}'))
    if expires:
        with pytest.raises(TimeoutError):
            job.close(time.monotonic())
        assert events == ['terminate', 'query', 'close 77']
    else:
        job.close(time.monotonic() + CHILD_TIMEOUT_S)
        assert events == ['terminate', 'query', 'query', 'close 77']


def test_concurrent_job_close_releases_handle_once():
    from _process_job import Job
    from types import SimpleNamespace
    entered, release = threading.Event(), threading.Event()
    closed = []
    def close_handle(handle):
        closed.append(handle)
        entered.set()
        assert release.wait(CHILD_TIMEOUT_S)
    job = Job.__new__(Job)
    job._lock = threading.Lock()
    job.handle = 77
    job.api = SimpleNamespace(CloseHandle=close_handle)
    job._end_members = lambda handle, deadline: None
    first = threading.Thread(target=job.close, args=(time.monotonic() + CHILD_TIMEOUT_S,))
    second = threading.Thread(target=job.close, args=(time.monotonic() + CHILD_TIMEOUT_S,))
    first.start()
    try:
        assert entered.wait(CHILD_TIMEOUT_S)
        second.start()
        second.join(CHILD_TIMEOUT_S)
        assert not second.is_alive()
        assert closed == [77]
        assert job.handle is None
    finally:
        release.set()
        first.join(CHILD_TIMEOUT_S)
        if second.ident is not None:
            second.join(CHILD_TIMEOUT_S)


@pytest.mark.parametrize('missing', [False, True])
def test_supervisor_waits_and_reports_before_group_cleanup(monkeypatch, capsys, missing):
    from types import SimpleNamespace
    import _process_probe

    events = []
    def call(argv):
        events.append(argv)
        if missing:
            raise FileNotFoundError('no executable')
        return -15
    monkeypatch.setattr(_process_probe, 'subprocess', SimpleNamespace(call=call))
    monkeypatch.setattr(_process_probe, 'signal', SimpleNamespace(SIGKILL=9))
    monkeypatch.setattr(_process_probe, 'os', SimpleNamespace(
        write=lambda fd, data: events.append((fd, data)),
        killpg=lambda group, sig: events.append((group, sig))))
    _process_probe._supervise(['probe'], 7)
    assert events == [['probe'], (7, b'127' if missing else b'-15'), (0, 9)]
    if missing:
        assert 'Cannot launch probe: no executable' in capsys.readouterr().err


@pytest.mark.parametrize('running,session,group,expected', [
    (True, 42, 42, [(42, 9)]), (False, 42, 42, []),
    (True, 11, 42, []), (True, 42, 11, []),
])
def test_emergency_stop_only_while_owning_session(monkeypatch, running, session, group, expected):
    from types import SimpleNamespace
    import _process_probe

    calls = []
    monkeypatch.setattr(_process_probe, 'signal', SimpleNamespace(
        SIGKILL=9, SIGCHLD=17, SIG_DFL=0, getsignal=lambda sig: 0))
    monkeypatch.setattr(_process_probe, 'os', SimpleNamespace(
        getsid=lambda pid: session, getpgid=lambda pid: group,
        killpg=lambda pid, sig: calls.append((pid, sig))))
    _process_probe._stop_supervisor(SimpleNamespace(
        pid=42, poll=lambda: None if running else 0, kill=lambda: calls.append('leader only')))
    assert calls == expected
    _process_probe.signal.getsignal = lambda sig: 1  # SIG_IGN permits automatic reaping.
    _process_probe._stop_supervisor(SimpleNamespace(pid=42, poll=lambda: None))
    assert calls == expected


@pytest.mark.parametrize('handler', [1, lambda *args: None])
def test_nondefault_sigchld_refused_before_spawn(monkeypatch, handler):
    from types import SimpleNamespace
    import _process_probe

    monkeypatch.setattr(_process_probe, 'os', SimpleNamespace(name='posix'))
    monkeypatch.setattr(_process_probe, 'signal', SimpleNamespace(
        SIGCHLD=17, SIG_DFL=0, getsignal=lambda sig: handler))
    monkeypatch.setattr(_process_probe, '_run', lambda *args: pytest.fail('unsafe launch'))
    with pytest.raises(RuntimeError, match='SIGCHLD'):
        run_probe(['probe'], timeout=CHILD_TIMEOUT_S)


def test_emergency_stop_tolerates_permission_error(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    import _process_probe

    kill = Mock(side_effect=PermissionError)
    monkeypatch.setattr(_process_probe, 'signal', SimpleNamespace(
        SIGKILL=9, SIGCHLD=17, SIG_DFL=0, getsignal=lambda sig: 0))
    monkeypatch.setattr(_process_probe, 'os', SimpleNamespace(
        getsid=lambda pid: pid, getpgid=lambda pid: pid, killpg=kill))
    _process_probe._stop_supervisor(SimpleNamespace(pid=42, poll=lambda: None))
    kill.assert_called_once_with(42, 9)


@pytest.mark.skipif(os.name == 'nt', reason='POSIX supervisor')
def test_timeout_ends_stopped_group(tmp_path):
    import fcntl
    import signal

    supervisors = []
    lock = tmp_path / 'command.lock'
    rescue = tmp_path / 'rescue'
    rescue_deadline = time.monotonic() + CHILD_TIMEOUT_S
    # Allow ample startup time (0.28 s measured above).
    try:
        with pytest.raises(subprocess.TimeoutExpired) as expired:
            run_probe([sys.executable, '-c', """
import fcntl, os, signal, sys, time
leader = os.getsid(0)
if not (leader == os.getpgrp() == os.getppid() > 1):
    sys.exit('expected private supervisor session')
# Keep the session ID reserved even if only the supervisor dies. The
# rescuer moves outside the stopped group before the command takes its lock.
command = os.getpid()
helper = os.fork()
if not helper:
    deadline = time.monotonic() + float(sys.argv[3])
    while os.getppid() == command:
        if os.path.exists(sys.argv[2]) or time.monotonic() >= deadline:
            if os.getsid(0) == leader:
                os.killpg(leader, signal.SIGKILL)
            break
        time.sleep(.01)
    os._exit(0)
os.setpgid(helper, helper)
lock = open(sys.argv[1], 'w')
fcntl.flock(lock, fcntl.LOCK_EX)
print('stopping', flush=True)
os.killpg(0, signal.SIGSTOP)
""", str(lock), str(rescue), str(CHILD_TIMEOUT_S)], timeout=5, before_wait=supervisors.append)
        assert b'stopping' in expired.value.stdout
        assert supervisors[0].returncode == -signal.SIGKILL
        # Reuse the startup allowance for asynchronous lock release.
        deadline = time.monotonic() + 5
        with lock.open('r+') as stream:
            while True:
                try:
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    assert time.monotonic() < deadline, 'stopped command survived'
                    time.sleep(.01)
        assert time.monotonic() < rescue_deadline, 'command needed independent rescue'
    finally:
        rescue.touch()
        for proc in supervisors:
            if proc.poll() is None:
                proc.wait(timeout=CHILD_TIMEOUT_S)


@pytest.mark.skipif(os.name == 'nt', reason='POSIX supervisor')
def test_missing_command_reports_launch_failure(tmp_path):
    missing = str(tmp_path / 'missing-command')
    done = run_probe([missing], timeout=CHILD_TIMEOUT_S)
    assert done.returncode == 127
    assert missing in done.stderr


@pytest.mark.skipif(os.name == 'nt', reason='POSIX supervisor')
def test_repeated_success_reaps_supervisor():
    for _ in range(5):
        supervisors = []
        done = run_probe([sys.executable, '-c', 'import os; print(os.getppid())'],
                         timeout=CHILD_TIMEOUT_S, before_wait=supervisors.append)
        assert done.returncode == 0, done
        supervisor, = supervisors
        assert int(done.stdout) == supervisor.pid
        assert supervisor.returncode is not None


@pytest.mark.skipif(os.name == 'nt', reason='POSIX supervisor')
def test_early_exit_closes_descendant_pipes_and_preserves_status():
    done = run_probe([sys.executable, '-c', """
import subprocess, sys
subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
sys.exit(17)
"""], timeout=CHILD_TIMEOUT_S)
    assert done.returncode == 17, done


def test_watchdog_can_end_probe_without_main_timeout():
    done = run_probe([sys.executable, '-c',
                      'import time; time.sleep(30); print("finished")'],
                     timeout=CHILD_TIMEOUT_S, watchdog=1)
    # Kill-on-close can report exit code zero on Windows. Finishing the body
    # (or reaching the main timeout) would mean the watchdog failed to act.
    assert 'finished' not in done.stdout


@pytest.mark.skipif(os.name != 'nt', reason='Windows job bootstrap')
@pytest.mark.parametrize('token', ['', 'y'], ids=['eof', 'wrong-byte'])
def test_bootstrap_requires_authorization_before_job_assignment(monkeypatch, tmp_path, token):
    from _process_job import Job

    marker = tmp_path / 'launched'

    def interrupt_assignment(self, proc):
        # Close the owner's pipe before the bootstrap belongs to the job.
        _, stderr = proc.communicate(input=token, timeout=CHILD_TIMEOUT_S)
        assert not marker.exists()
        assert proc.returncode != 0
        assert 'probe launch not authorized' in stderr
        raise OSError('assignment interrupted')

    monkeypatch.setattr(Job, 'assign', interrupt_assignment)
    with pytest.raises(OSError, match='assignment interrupted'):
        run_probe([sys.executable, '-c', 'import pathlib, sys; pathlib.Path(sys.argv[1]).touch()',
                   str(marker)], timeout=CHILD_TIMEOUT_S)


@pytest.mark.skipif(os.name != 'nt', reason='Windows process-tree timeout cleanup')
@pytest.mark.parametrize('parent_exits', [False, True])
def test_probe_timeout_reaps_provider_child(tmp_path, parent_exits):
    import ctypes
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    kernel.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    # One overall deadline includes readiness, watchdog joining, job polling,
    # and the test-owned process wait. 60 s also doubles the existing 30 s
    # startup watchdog bound; completed cases measured 5.060 / 5.073 s.
    overall_deadline = time.monotonic() + 60
    def remaining_ms():
        return max(0, int((overall_deadline - time.monotonic()) * 1000))
    handles = []
    def release_handle():
        for handle in handles:
            kernel.TerminateProcess(handle, 1)
            kernel.WaitForSingleObject(handle, remaining_ms())
            kernel.CloseHandle(handle)
    # Retain identity before cleanup; reopening a PID afterwards can inspect
    # (and terminate) an unrelated process if Windows has reused that PID.
    pid_file = tmp_path / 'pid'
    script = ("import subprocess, sys, time; "
              "child = subprocess.Popen([sys.executable, '-c', "
              "'import os,sys,time; from pathlib import Path; "
              "Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(30)', sys.argv[1]], "
              "stdout=None, stderr=None); "
              "time.sleep(30)")
    if parent_exits:
        script = script.rsplit('; time.sleep(30)', 1)[0]
    # Interpreter + child startup measured below 0.8 s, 2026-11-09.
    measured = []
    def ready(proc):
        deadline = min(overall_deadline, time.monotonic() + CHILD_TIMEOUT_S)
        while not pid_file.exists():
            assert time.monotonic() < deadline, 'child never became ready'
            time.sleep(0.01)
        while not pid_file.read_text():
            assert time.monotonic() < deadline
            time.sleep(0.01)
        handle = kernel.OpenProcess(0x100001, False, int(pid_file.read_text()))
        assert handle, ctypes.get_last_error()
        handles.append(handle)
        if parent_exits:
            assert proc.wait(timeout=max(0, overall_deadline - time.monotonic())) == 0
            assert proc.poll() is not None
        measured.append(time.monotonic())
    # The watchdog fires before the overall deadline, leaving time to join it.
    # No cleanup operation starts a fresh timeout budget.
    try:
        with pytest.raises(subprocess.TimeoutExpired):
            run_probe([sys.executable, '-c', script, str(pid_file)], timeout=5,
                      before_wait=ready, watchdog=30, deadline=overall_deadline)
        # Zero job membership was observed before a process handle signaled
        # in the previous regression. Job accounting is not a process join:
        # measured lag 0.046056 / 0.045247 s (live/exited parent), Windows
        # 2026-11-09. Cover it with the SAME overall deadline, not a new budget.
        wait_started = time.monotonic()
        assert kernel.WaitForSingleObject(handles[0], remaining_ms()) == 0, 'provider survived probe timeout'
        print(f'handle wait after zero membership: {time.monotonic() - wait_started:.6f} s')
    finally:
        release_handle()
    # Timeout plus cleanup after readiness: 5.060 s (live parent), 5.073 s
    # (exited parent), Windows 2026-11-09. 15 s exceeds twice both measurements.
    elapsed = time.monotonic() - measured[0]
    print(f'orphan cleanup after readiness: {elapsed:.3f} s')
    assert elapsed < 15, 'orphan kept captured pipes open'


