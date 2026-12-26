"""Watch pytest from outside its GIL, patched modules and redirected streams."""

import json
import os
import queue
import signal
import subprocess
import sys
import threading
from pathlib import Path
from time import monotonic


def _stop(pid, process, job):
    if os.name == "nt":
        import _winapi

        # Both handles were duplicated by pytest itself. The job can be
        # empty during startup or after assignment failed. Never expand
        # the fallback to all descendants by PID.
        try:
            _winapi.TerminateProcess(process, 124)
        finally:
            if job:
                kernel.TerminateJobObject(job, 124)
        return

    # A non-interactive shell may share our parent's group. Never signal it.
    if os.getppid() != pid:
        return
    try:
        group = os.getpgid(pid)
        tree = subprocess.check_output(["ps", "-A", "-o", "pid=,ppid="], text=True,
                                       timeout=5, stderr=subprocess.DEVNULL)
        children = {}
        for line in tree.splitlines():
            child, parent = map(int, line.split())
            if child != os.getpid():
                children.setdefault(parent, []).append(child)
        victims = [pid]
        for parent in victims:
            victims.extend(children.get(parent, ()))
        for child in reversed(victims[1:]):
            try:
                # Exclude detached services and abandon stale snapshots.
                if os.getppid() == pid and os.getpgid(child) == group:
                    os.kill(child, signal.SIGKILL)
            except ProcessLookupError:
                pass
    finally:
        if os.getppid() == pid:
            os.kill(pid, signal.SIGKILL)


def _write_log(log, message):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as stream:
        print(message, file=stream)


def _diagnose(log, message):
    # Neither a blocked pipe nor a stalled filesystem may starve the other
    # destination or veto termination.
    writers = [
        threading.Thread(target=_write_log, args=(log, message), daemon=True),
        threading.Thread(target=print, args=("\n" + message,),
                         kwargs=dict(file=sys.stderr, flush=True), daemon=True),
    ]
    # Windows probe including a 2 s stall took 2.34 s with both outputs
    # and 3.37 s with an undrained pipe (2026-12-26).
    deadline = monotonic() + 1
    for writer in writers:
        writer.start()
    _join(writers, deadline)
    return writers


def _join(writers, deadline):
    for writer in writers:
        writer.join(max(0, deadline - monotonic()))


def _watch(events, pid, process, job, log, session_limit):
    event = events.get()
    if event is None:
        return
    session_start = event[0]
    while event is not None:
        if not event:  # Interactive debugger. EOF still disarms us.
            event = events.get()
            continue
        start, limit, name, paused = event
        if session_start + paused + session_limit <= start + limit:
            start, limit, name = session_start + paused, session_limit, f"session during {name}"
        try:
            event = events.get(timeout=max(0, start + limit - monotonic()))
        except queue.Empty:
            message = (f"pytest timeout (pid {pid}): {name} took {monotonic() - start:.2f} s "
                       f"(limit {limit:g} s). Check OS resources (CPU, memory and disk) "
                       f"for possible slowdowns. Log: {log}")
            writers = ()
            try:
                try:
                    writers = _diagnose(log, message)
                finally:
                    _stop(pid, process, job)
            finally:
                try:
                    # After enforcement allow another 10 s for both writers.
                    # Windows blocked output took 1 s of grace (2026-12-26).
                    _join(writers, monotonic() + 10)
                finally:
                    # Finalization could wait forever on a writer's stream lock.
                    os._exit(124)


if __name__ == "__main__":
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32")
        kernel.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    updates = queue.Queue()
    timer = threading.Thread(target=_watch, args=(
        updates, int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]),
        Path(sys.argv[4]), float(sys.argv[5])))
    timer.start()
    try:
        for line in sys.stdin.buffer:
            if line == b"\n":
                break
            updates.put(json.loads(line))
    finally:
        updates.put(None)
