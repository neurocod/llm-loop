"""Process ownership and cancellation in the standalone parity runner."""

import contextlib
import errno
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

CPP = Path(__file__).resolve().parents[1] / "claude-plugin" / "ask-user-gate" / "cpp"
spec = importlib.util.spec_from_file_location("parity_processes", CPP / "parity_processes.py")
processes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(processes)

# Slowest launch in concurrent parity runs: 15 s measured 2026-09-29.
SHORT_TIMEOUT = 60

# A child that never answers and never reads stdin. 30 s and not forever: a
# regression that loses the timeout is a red after 30 s, not a stalled suite.
SLEEPER = [sys.executable, "-c", "import time; time.sleep(30)"]


def _relay_command(marker, ready, release, *, early_exit):
    child = """
import os, sys, time
with open(sys.argv[1], 'w+b') as stream:
    if os.name == 'nt':
        import msvcrt
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(stream, fcntl.LOCK_EX)
    stream.write(b'ready')
    stream.flush()
    print('child out', flush=True)
    print('child err', file=sys.stderr, flush=True)
    open(sys.argv[3], 'w').close()
    end = time.monotonic() + float(sys.argv[4])
    while time.monotonic() < end and not os.path.exists(sys.argv[2]):
        time.sleep(0.05)
"""
    # Outlive even a slow successful relay so natural exit cannot release the lock.
    command = [sys.executable, "-c", child, str(marker), str(release), str(ready),
               str(2 * SHORT_TIMEOUT)]
    body = (f"import subprocess, os, sys, time; p = subprocess.Popen({command!r}, "
            "stdout=sys.stdout, stderr=sys.stderr)")
    if early_exit:
        body += f"\nwhile not os.path.exists({str(ready)!r}): time.sleep(0.01)\nprint('done')"
    else:
        body += "; p.wait()"
    return [sys.executable, "-c", body]


def _assert_lock_released(marker, kind):
    with marker.open("r+b") as stream:
        # The grandchild can finish releasing its lock after its parent.
        deadline = time.monotonic() + processes.REAP_TIMEOUT
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    pytest.fail(f"{kind}: grandchild still holds {marker} after cleanup")
                time.sleep(0.05)
        assert stream.read() == b"ready"


@pytest.mark.parametrize("kind", ["argv", "hook", "early_exit", "abort"])
def test_timeout_releases_inherited_handles(kind, monkeypatch, tmp_path):
    # The grandchild holds a lock as well as both output handles. A prompt
    # verdict alone would miss a change that left that process running.
    marker = tmp_path / "locked"
    ready = tmp_path / "ready"
    release = tmp_path / "release"
    relay = _relay_command(marker, ready, release, early_exit=kind == "early_exit")
    wait = processes._wait
    start = None
    waiting = threading.Event()

    def wait_until_ready(process):
        nonlocal start
        deadline = time.monotonic() + SHORT_TIMEOUT
        while not ready.exists():
            assert time.monotonic() < deadline, f"no grandchild ready after {SHORT_TIMEOUT}s"
            time.sleep(0.01)
        start = time.monotonic()
        waiting.set()
        return wait(process)

    monkeypatch.setattr(processes, "_wait", wait_until_ready)
    monkeypatch.setattr(processes, "LAUNCH_TIMEOUT",
                        SHORT_TIMEOUT if kind in ("early_exit", "abort") else 2)
    try:
        if kind == "early_exit":
            result = processes.launch(relay)
            assert result is not None and result.returncode == 0, result
            assert result.stdout.splitlines() == [b"child out", b"done"], result
            assert result.stderr.splitlines() == [b"child err"], result
        elif kind == "abort":
            with pytest.raises(KeyboardInterrupt):
                with processes.launch_pool(1) as pool:
                    run = pool.submit(processes.launch, relay)
                    assert waiting.wait(SHORT_TIMEOUT), "relay never became ready"
                    raise KeyboardInterrupt
            assert run.done()
            assert run.result().returncode != 0
        else:
            payload = b"x" * (1 << 20) if kind == "hook" else None
            assert processes.launch(relay, payload) is None
        assert start is not None, "never waited for the relay"
        elapsed = time.monotonic() - start
        assert elapsed < 20, f"{kind} waited {elapsed:.3f}s for the grandchild"
        assert not processes._LAUNCHES._live
        _assert_lock_released(marker, kind)
    finally:
        release.touch()  # also stop a survivor when testing a regression


def test_abort_during_spawn_reaps_before_registration_returns(monkeypatch):
    launches = processes._Launches()
    name = "_windows_child" if os.name == "nt" else "_posix_child"
    spawn = getattr(processes, name)
    children = []

    @contextlib.contextmanager
    def abort_before_registration(*args, **kwargs):
        with spawn(*args, **kwargs) as child:
            children.append(child)
            launches.abort()
            yield child

    monkeypatch.setattr(processes, name, abort_before_registration)
    with pytest.raises(RuntimeError, match="aborted"):
        with launches.start(SLEEPER):
            pytest.fail("a late child reached the worker after cancellation")
    assert not launches._live
    child, = children
    assert child.returncode is not None and child.returncode != 0


def _use_popen(monkeypatch, popen):
    # Only intercept this runner's children, even if pytest starts other processes.
    local = SimpleNamespace(**vars(subprocess))
    local.Popen = popen
    monkeypatch.setattr(processes, "subprocess", local)


@pytest.mark.skipif(os.name != "nt", reason="Windows job termination")
def test_job_termination_needs_no_second_kill(monkeypatch):
    def denied(process):
        pytest.fail(f"duplicate kill for pid={process.pid} after TerminateJobObject")

    class Child(subprocess.Popen):
        kill = denied

    _use_popen(monkeypatch, Child)
    monkeypatch.setattr(processes, "LAUNCH_TIMEOUT", 0)
    assert processes.launch(SLEEPER) is None


def test_abort_continues_after_a_denied_kill(monkeypatch, capsys):
    launches = processes._Launches()
    launches._live.update([1, 2])
    seen = []

    def denied(process):
        seen.append(process)
        if len(seen) == 1:
            raise PermissionError("already exiting")

    monkeypatch.setattr(processes, "_stop", denied)
    launches.abort()
    assert len(seen) == 2
    assert "already exiting" in capsys.readouterr().err


@pytest.mark.parametrize("event", ["exit", "gone", "lost", "reaped"])
def test_posix_group_signal_precedes_reap(monkeypatch, event):
    calls = []
    process = SimpleNamespace(pid=42, returncode=None)

    def waitid(kind, pid, flags):
        assert (kind, pid, flags) == (0, 42, 7), "exit observation must include WNOWAIT"
        calls.append("observe")
        if event == "lost":
            raise ChildProcessError
        return SimpleNamespace(si_pid=pid)

    def killpg(pid, sig):
        assert process.returncode is None, "PID could have been reused"
        calls.append("group")
        if event == "gone":
            raise ProcessLookupError

    def reap(timeout=None):
        calls.append("reap")
        process.returncode = 0
        return 0

    process.poll = process.wait = reap
    monkeypatch.setattr(processes, "os", SimpleNamespace(
        name="posix", waitid=waitid, P_PID=0, WEXITED=1, WNOHANG=2, WNOWAIT=4, killpg=killpg))
    monkeypatch.setattr(processes, "signal", SimpleNamespace(
        SIGKILL=9, SIGCHLD=17, SIG_IGN=1, getsignal=lambda sig: 0))
    _use_popen(monkeypatch, lambda *args, **kwargs: process)
    with pytest.raises(ChildProcessError) if event == "lost" else contextlib.nullcontext():
        with processes._posix_child(["relay"]) as child:
            processes._wait(child)
            if event == "reaped":
                child.wait()
    if event in ("lost", "reaped"):
        assert calls == ["observe", "reap"]
    else:
        assert calls == ["observe", "group", "reap"]


@pytest.mark.skipif(sys.platform != "darwin", reason="native libproc process group query")
def test_darwin_group_empty():
    # Popen.__exit__ would wait indefinitely after a timeout. Close only
    # stdin to request a normal exit and bound the fallback reap too.
    child = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.buffer.read()"],
                             stdin=subprocess.PIPE, start_new_session=True)
    try:
        with child.stdin:
            assert not processes._darwin_group_empty(child.pid)
        assert child.wait(timeout=SHORT_TIMEOUT) == 0
        assert processes._darwin_group_empty(child.pid)
    except BaseException:
        # Exit can race kill(). Still reap after a denial and keep the
        # original query failure or timeout as the test failure.
        try:
            if child.poll() is None:
                child.kill()
        except Exception as error:
            print(f"Darwin test kill pid={child.pid}: {error}", file=sys.stderr)
        finally:
            try:
                child.wait(timeout=SHORT_TIMEOUT)
            except Exception as error:
                print(f"Darwin test reap pid={child.pid}: {error}", file=sys.stderr)
        raise


@pytest.mark.parametrize("case", [
    "delayed", "descendant", "unavailable", "query_error", "pending",
    "wait_error", "reap_error", "other_os", "access", "interrupt",
    "timeout_delayed", "timeout_descendant", "timeout_unavailable", "timeout_query_error",
    "timeout_pending", "timeout_reap_error",
])
def test_denied_group_signal(monkeypatch, capsys, case):
    import ctypes

    timed_out = case.startswith("timeout_")
    case = case.removeprefix("timeout_")
    calls = []
    denied = PermissionError(errno.EACCES if case == "access" else errno.EPERM, "denied")
    primary = OSError(errno.ENOMEM, "wait failed")

    class Child:
        pid = 42
        returncode = None
        args = ["relay"]

        def wait(self, timeout):
            assert timeout == processes.REAP_TIMEOUT
            calls.append("reap")
            if case == "pending":
                raise subprocess.TimeoutExpired(self.args, timeout)
            if case == "reap_error":
                raise OSError("reap failed")
            self.returncode = 7
            return 7

    child = Child()

    def observe(process):
        calls.append("observe")
        if case == "wait_error":
            raise primary
        if timed_out:
            raise subprocess.TimeoutExpired(process.args, processes.LAUNCH_TIMEOUT)

    def killpg(pid, sig):
        assert (pid, sig, child.returncode) == (42, 9, None)
        calls.append("group")
        if case == "interrupt":
            raise KeyboardInterrupt
        raise denied

    def listpids(kind, pgid, members, size):
        assert (kind, pgid, child.returncode) == (2, 42, 7)
        assert size == ctypes.sizeof(members) and ctypes.get_errno() == 0
        calls.append("query")
        if case == "query_error":
            raise OSError("query failed")
        if case == "unavailable":
            ctypes.set_errno(errno.EPERM)
        if case == "descendant":
            members[0] = 43
            return ctypes.sizeof(ctypes.c_int)
        return 0

    def load_libproc(path, *, use_errno):
        assert use_errno is True
        return SimpleNamespace(proc_listpids=listpids)

    monkeypatch.setattr(ctypes, "CDLL", load_libproc)
    monkeypatch.setattr(processes, "sys", SimpleNamespace(
        platform="linux" if case == "other_os" else "darwin", stderr=sys.stderr))
    monkeypatch.setattr(processes, "os", SimpleNamespace(name="posix", killpg=killpg))
    monkeypatch.setattr(processes, "signal", SimpleNamespace(
        SIGKILL=9, SIGCHLD=17, SIG_IGN=1, getsignal=lambda sig: 0))
    monkeypatch.setattr(processes, "_wait_kqueue", observe)
    _use_popen(monkeypatch, lambda *args, **kwargs: child)
    if case == "delayed" and timed_out:
        assert processes.launch(child.args) is None
    elif case == "delayed":
        assert processes.launch(child.args).returncode == 7
    elif case == "interrupt":
        with pytest.raises(KeyboardInterrupt):
            processes.launch(child.args)
    else:
        with pytest.raises(OSError) as caught:
            processes.launch(child.args)
        assert caught.value is (primary if case == "wait_error" else denied)
    queried = case in ("delayed", "descendant", "unavailable", "query_error")
    assert calls == ["observe", "group", "reap"] + (["query"] if queried else [])
    diagnostic = capsys.readouterr().err
    if case == "wait_error":
        assert "denied" in diagnostic
    if timed_out:
        assert "parity timeout pid=42" in diagnostic
        assert "argv=['relay']" in diagnostic
        assert f"exit={child.returncode}" in diagnostic
    if case == "pending":
        assert "still pending" in diagnostic
    if case == "unavailable":
        assert "proc_listpids failed for pgid=42" in diagnostic
    if case in ("reap_error", "query_error"):
        assert case.split("_")[0] + " failed" in diagnostic


@pytest.mark.parametrize(("outcome", "code"), [
    ("exit", None), ("timeout", None),
    ("exception", errno.ESRCH), ("exception", errno.EPERM), ("exception", errno.ENOMEM),
    ("error_event", errno.ESRCH), ("error_event", errno.EPERM), ("error_event", errno.ENOMEM),
])
def test_kqueue_without_waitid(monkeypatch, outcome, code):
    import select

    calls = []

    def control(events, count, timeout):
        calls.append("control")
        assert events == [(42, 1, 2, 4)]
        assert count == 1 and timeout == processes.LAUNCH_TIMEOUT
        if outcome == "exception":
            raise OSError(code, os.strerror(code))
        if outcome == "error_event":
            return [SimpleNamespace(flags=select.KQ_EV_ERROR, data=code)]
        return [SimpleNamespace(flags=0, data=0)] if outcome == "exit" else []

    # Like macOS Python 3.10, expose close() without a context manager.
    queue = SimpleNamespace(control=control, close=lambda: calls.append("close"))
    monkeypatch.setattr(processes, "os", SimpleNamespace(name="posix", strerror=os.strerror))
    for key, value in dict(kqueue=lambda: queue,
                           kevent=lambda pid, filter, flags, fflags: (pid, filter, flags, fflags),
                           KQ_FILTER_PROC=1, KQ_EV_ADD=2, KQ_NOTE_EXIT=4, KQ_EV_ERROR=8).items():
        monkeypatch.setattr(select, key, value, raising=False)
    process = SimpleNamespace(pid=42, args=["relay"])
    if outcome in ("exception", "error_event") and code != errno.ESRCH:
        with pytest.raises(OSError) as error:
            processes._wait(process)
        assert error.value.errno == code
    elif outcome == "timeout":
        with pytest.raises(subprocess.TimeoutExpired):
            processes._wait(process)
    else:
        processes._wait(process)
    assert calls == ["control", "close"]


def test_slow_reap_keeps_timeout_diagnostic(monkeypatch, capsys):
    wait = subprocess.Popen.wait
    pending = []

    def slow(process, timeout=None):
        if timeout == processes.REAP_TIMEOUT:
            pending.append(process)
            raise subprocess.TimeoutExpired(process.args, timeout)
        return wait(process, timeout)

    class Child(subprocess.Popen):
        wait = slow

    _use_popen(monkeypatch, Child)
    monkeypatch.setattr(processes, "LAUNCH_TIMEOUT", 0)
    try:
        assert processes.launch(SLEEPER) is None
        diagnostic = capsys.readouterr().err
        assert "still pending" in diagnostic and "parity timeout pid=" in diagnostic, diagnostic
        assert "exit=None" in diagnostic, diagnostic
    finally:
        for process in pending:
            wait(process, SHORT_TIMEOUT)


def test_parallel_launches_keep_both_binary_streams():
    with processes.launch_pool(4) as pool:
        runs = []
        for i in range(8):
            payload = b"\x00\xff\r\n" * 50000 if i % 2 else None
            command = [sys.executable, "-c",
                       "import sys; data = sys.stdin.buffer.read(); "
                       f"sys.stdout.buffer.write(data + bytes([{i}])*200000); "
                       f"sys.stderr.buffer.write(bytes([{255-i}])*200000); sys.exit(7)"]
            runs.append((pool.submit(processes.launch, command, payload), payload))
        for i, (run, payload) in enumerate(runs):
            result = run.result()
            assert result.returncode == 7
            assert result.stdout == (payload or b"") + bytes([i]) * 200000
            assert result.stderr == bytes([255-i]) * 200000
