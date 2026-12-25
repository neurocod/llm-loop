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


def _stop(pid, job):
    if os.name == "nt":
        if job:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
            from llm_loop import win_job

            kernel = win_job.kernel32()
            handle = kernel.OpenJobObjectW(0x0008 | 0x0004, False, job)
            # Both pytest and this monitor belong to the measurement job.
            # A venv launcher may sit between their PIDs.
            if (win_job.in_job(kernel.GetCurrentProcess(), handle)
                    and kernel.TerminateJobObject(handle, 124)):
                return
        if os.getppid() == pid:
            # taskkill itself is in the tree and complains it cannot kill
            # itself even after successfully ending pytest and its children.
            subprocess.Popen(["taskkill", "/F", "/T", "/PID", str(pid)],
                             stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return

    # A non-interactive shell may share our parent's group. Never signal it.
    if os.getppid() != pid:
        return
    try:
        tree = subprocess.check_output(["ps", "-A", "-o", "pid=,ppid="], text=True)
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
                os.kill(child, signal.SIGKILL)
            except ProcessLookupError:
                pass
    finally:
        if os.getppid() == pid:
            os.kill(pid, signal.SIGKILL)


def _watch(events, pid, job, log, session_limit):
    event = events.get()
    if event is None:
        return
    session_start = event[0]
    while event is not None:
        start, limit, name = event
        if session_start + session_limit <= start + limit:
            start, limit, name = session_start, session_limit, f"session during {name}"
        try:
            event = events.get(timeout=max(0, start + limit - monotonic()))
        except queue.Empty:
            message = (f"pytest timeout (pid {pid}): {name} took {monotonic() - start:.2f} s "
                       f"(limit {limit:g} s). Check OS resources (CPU, memory and disk) "
                       f"for possible slowdowns. Log: {log}")
            try:
                log.parent.mkdir(parents=True, exist_ok=True)
                with log.open("a", encoding="utf-8") as stream:
                    print(message, file=stream)
            except OSError as exc:
                message += f" (cannot write log: {exc})"
            try:
                print("\n" + message, file=sys.stderr, flush=True)
            finally:
                _stop(pid, job)
            return


if __name__ == "__main__":
    updates = queue.Queue()
    timer = threading.Thread(target=_watch, args=(
        updates, int(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), float(sys.argv[4])))
    timer.start()
    try:
        for line in sys.stdin.buffer:
            if line == b"\n":
                break
            updates.put(json.loads(line))
    finally:
        updates.put(None)
