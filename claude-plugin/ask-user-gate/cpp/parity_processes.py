"""Run parity children and cancel their trees. Ships with the standalone plugin."""

import concurrent.futures
import contextlib
import errno
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time

# Per launch, only to turn a hang into a failure that names its argv instead
# of an endless test. Slowest single launch, measured 2026-09-29: 6.6 s in one
# run's pool of 8 (3.3 s one at a time); with two runs of 8 at once -- what a
# second suite on the same machine looks like -- 7.0 s and 1.2 s in a fast
# phase, 12.1 s and 15.0 s in a slow one (those two runs took 120 s and 108 s).
LAUNCH_TIMEOUT = 120

# Reaping after termination took <1 ms on Windows 3.13.13 (2026-12-27).
# A failed kill must not buy another full launch timeout.
REAP_TIMEOUT = 2


@contextlib.contextmanager
def _windows_child(argv, **streams):
    """A private job per launch, including any interpreter redirector's child.

    The plugin ships without llm_loop.win_job. Start suspended so even a
    wrapper that immediately spawns the real gate cannot escape assignment.
    Popen closes the primary thread handle, hence NtResumeProcess.
    """
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    resume = ctypes.WinDLL("ntdll").NtResumeProcess
    resume.argtypes = [wintypes.HANDLE]
    job = kernel.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        process = subprocess.Popen(argv, creationflags=0x00000004, **streams)  # CREATE_SUSPENDED
        assigned = False
        try:
            assigned = kernel.AssignProcessToJobObject(job, int(process._handle))
            if not assigned:
                raise ctypes.WinError(ctypes.get_last_error())
            if resume(int(process._handle)):
                raise OSError("cannot resume the parity child")
            yield process
        finally:
            # Termination is asynchronous. A second kill can get access
            # denied while the process is still reporting STILL_ACTIVE.
            ended = assigned and kernel.TerminateJobObject(job, 1)
            error = ctypes.WinError(ctypes.get_last_error()) if assigned and not ended else None
            if not ended:
                with contextlib.suppress(PermissionError):
                    process.kill()
            _reap(process)
            if error:
                raise error
    finally:
        kernel.CloseHandle(job)


def _stop(process):
    # Wake the worker. Only its context manager ends the tree.
    if os.name == "nt":
        process.kill()
    else:
        # Popen.kill() polls and can reap. Keep the PID reserved until
        # the worker unregisters under the same lock and signals the group.
        with contextlib.suppress(ProcessLookupError):
            os.kill(process.pid, signal.SIGKILL)


def _reap(process):
    if process.returncode is None:
        try:
            process.wait(timeout=REAP_TIMEOUT)
        except subprocess.TimeoutExpired:
            print(f"parity cleanup: pid={process.pid} still pending after "
                  f"{REAP_TIMEOUT}s argv={ascii(process.args)}", file=sys.stderr)


def _darwin_group_empty(pgid):
    # Read only. After reap the number may already designate another group,
    # in which case we conservatively report the original denial.
    import ctypes

    listpids = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True).proc_listpids
    listpids.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_int]
    proc_pgrp_only = 2  # libproc.h, filter by process group
    members = (ctypes.c_int * 16)()
    # libproc returns bytes copied, or zero both on failure and for no matches.
    saved = ctypes.set_errno(0)
    try:
        size = listpids(proc_pgrp_only, pgid, members, ctypes.sizeof(members))
        error = ctypes.get_errno()
        if size == 0 and error:
            raise OSError(error, f"proc_listpids failed for pgid={pgid}")
        return size == 0
    finally:
        ctypes.set_errno(saved)


def _end_posix_group(process, *, check_empty):
    if process.returncode is not None:
        return
    # Signal exactly once while the unreaped leader still reserves its PID.
    # An early-exiting relay may have left writers in the group.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except BaseException as error:
        try:
            # Darwin can deny SIGKILL before waitpid can collect the status.
            # Exit can also race the launch timeout, without a NOTE_EXIT.
            # Require both a collected status and an empty group.
            _reap(process)
            if (check_empty and isinstance(error, PermissionError) and error.errno == errno.EPERM
                    and sys.platform == "darwin"
                    and process.returncode is not None and _darwin_group_empty(process.pid)):
                return
        except Exception as secondary:
            print(f"parity cleanup pid={process.pid}: {secondary}", file=sys.stderr)
        raise
    _reap(process)


@contextlib.contextmanager
def _posix_child(argv, **streams):
    if signal.getsignal(signal.SIGCHLD) == signal.SIG_IGN:
        raise RuntimeError("parity requires waitable children to reserve process group IDs")
    process = subprocess.Popen(argv, start_new_session=True, **streams)
    try:
        yield process
    except BaseException as primary:
        try:
            if isinstance(primary, ChildProcessError):
                # Another waiter consumed this PID. Never signal its number.
                _reap(process)
            else:
                # Keep the denial as a diagnostic alongside the primary error.
                _end_posix_group(process, check_empty=False)
        except Exception as secondary:
            print(f"parity cleanup pid={process.pid}: {secondary}", file=sys.stderr)
        raise
    else:
        _end_posix_group(process, check_empty=True)


def _wait(process):
    if os.name == "nt":
        process.wait(timeout=LAUNCH_TIMEOUT)
    elif hasattr(os, "waitid") and hasattr(os, "WNOWAIT"):
        _waitid(process)
    else:
        # Some macOS Python builds expose kqueue but not waitid.
        _wait_kqueue(process)


def _wait_kqueue(process):
    import select
    with contextlib.closing(select.kqueue()) as queue:
        event = select.kevent(process.pid, filter=select.KQ_FILTER_PROC,
                              flags=select.KQ_EV_ADD, fflags=select.KQ_NOTE_EXIT)
        try:
            events = queue.control([event], 1, LAUNCH_TIMEOUT)
        except ProcessLookupError:
            return  # already exited before registration
        if events:
            # kevent can deliver a registration failure in the result slot.
            result = events[0]
            if result.flags & select.KQ_EV_ERROR and result.data != errno.ESRCH:
                raise OSError(result.data, os.strerror(result.data))
            return
    raise subprocess.TimeoutExpired(process.args, LAUNCH_TIMEOUT)


def _waitid(process):
    deadline = time.monotonic() + LAUNCH_TIMEOUT
    delay = 0.001
    while True:
        status = os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        if status and status.si_pid:
            return
        left = deadline - time.monotonic()
        if left <= 0:
            break
        time.sleep(min(delay, left))
        delay = min(2 * delay, 0.01)
    raise subprocess.TimeoutExpired(process.args, LAUNCH_TIMEOUT)


class _Launches:
    """The children in flight, so that a run stopped early -- an exception in
    a worker, Ctrl+C -- kills them rather than waiting each one out, and starts
    no new one after abort()."""

    def __init__(self):
        self._lock = threading.Lock()
        self._live = set()
        self._aborted = False

    @contextlib.contextmanager
    def start(self, argv: "list[str]", **streams):
        if self._aborted:
            raise RuntimeError("the parity run was aborted")
        child = _windows_child if os.name == "nt" else _posix_child
        with child(argv, **streams) as process:
            with self._lock:
                self._live.add(process)
                aborted = self._aborted
            try:
                if aborted:  # leave the context to end this tree immediately
                    raise RuntimeError("the parity run was aborted")
                yield process
            finally:
                with self._lock:
                    self._live.discard(process)

    def abort(self) -> None:
        with self._lock:
            self._aborted = True
            for process in self._live:
                try:
                    _stop(process)
                except OSError as error:
                    print(f"parity abort: {error}", file=sys.stderr)

    def reopen(self) -> None:
        """Only once no worker is left: the next main() starts afresh."""
        with self._lock:
            self._aborted = False


_LAUNCHES = _Launches()


def launch(argv: "list[str]", payload: "bytes | None" = None
           ) -> "subprocess.CompletedProcess | None":
    """One run of either half, None when it outlived LAUNCH_TIMEOUT.

    stdin is the payload or closed, never inherited: an argv that one half
    reads as "no command" puts it in hook mode, and an inherited stdin (a
    console, or the pipe of whoever started this script) would keep it waiting
    for a payload that never comes.

    The payload goes in through a temporary FILE, not a pipe, so the timeout
    covers the whole launch. communicate(input=...) sets its deadline and then
    writes the input; on Windows through 3.13 (3.13.7 read 2026-09-29; 3.14
    moved it to a thread) that write blocks this thread, so a child that never
    reads a payload larger than the pipe buffer (HOOK_CASES has 200 KB ones)
    held the launch forever, timeout or not. The price: hook mode reads a file here and a pipe in a real
    session, which both halves' readers (json.load, fread) do not tell apart.

    Capture both outputs in private files too. A second communicate() after
    kill waits for EOF from every descendant that inherited a pipe. wait()
    only needs the direct child, even if another writer still has a handle.
    """
    started = time.monotonic()
    with contextlib.ExitStack() as files:
        stdin = subprocess.DEVNULL
        if payload is not None:
            stdin = files.enter_context(tempfile.TemporaryFile())
            stdin.write(payload)
            stdin.seek(0)
        stdout = files.enter_context(tempfile.TemporaryFile())
        stderr = files.enter_context(tempfile.TemporaryFile())
        expired = None
        try:
            with _LAUNCHES.start(argv, stdin=stdin, stdout=stdout, stderr=stderr) as process:
                waiting = time.monotonic()
                try:
                    _wait(process)
                except subprocess.TimeoutExpired:
                    expired = time.monotonic()
        finally:
            if expired is not None:
                print(f"parity timeout pid={process.pid} start={waiting-started:.3f}s "
                      f"wait={expired-waiting:.3f}s cleanup={time.monotonic()-expired:.3f}s "
                      f"exit={process.returncode} argv={ascii(argv)}", file=sys.stderr)
        if expired is not None:
            return None
        if process.returncode is None:
            raise subprocess.TimeoutExpired(argv, REAP_TIMEOUT)
        stdout.seek(0)
        stderr.seek(0)
        return subprocess.CompletedProcess(argv, process.returncode, stdout.read(), stderr.read())


@contextlib.contextmanager
def launch_pool(jobs: int):
    """A ThreadPoolExecutor that an exception LEAVES rather than drains.

    main() queues every launch up front, and a plain `with` executor waits for
    all of them on the way out: a decode error in the first case surfaced only
    after all ~630 launches had run, and Ctrl+C the same. Here any exception --
    from a worker, via result(), or KeyboardInterrupt -- cancels what is still
    queued, kills the children in flight and reaps them, then propagates. On
    Windows a console Ctrl+C reaches those children as well, but not the ones
    a worker starts after it; the kill covers both.
    """
    pool = concurrent.futures.ThreadPoolExecutor(jobs)
    try:
        yield pool
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        _LAUNCHES.abort()
        pool.shutdown(wait=True)
        _LAUNCHES.reopen()
        raise
    pool.shutdown(wait=True)
