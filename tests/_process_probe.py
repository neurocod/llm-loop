"""Bounded launch and cleanup of isolated test process trees."""
import os
import signal
import subprocess
import sys
import threading
import time
from contextlib import ExitStack


def _guard_group(stream, leader):
    # Only the probe owner has the write end. Even SIGKILL of pytest or
    # an early exit of the probe leader leaves this group member alive.
    # Target our own group, never a saved PID or another detached service.
    if leader <= 1 or os.getsid(0) != leader or os.getpgrp() != leader:
        raise RuntimeError('probe guard outside its private session')
    stream.read()
    os.killpg(0, signal.SIGKILL)


if __name__ == '__main__':
    leader = os.getpid()
    if len(sys.argv) < 3 or os.getsid(0) != leader:
        raise SystemExit('expected an isolated probe session')
    # Fork only in this single-threaded -I -S bootstrap. Install the guard
    # before exec, preserving the probe PID and its exit status. The guard
    # must never keep communicate() waiting for EOF on the output pipes.
    fd = int(sys.argv[1])
    if os.fork() == 0:
        for std in (0, 1, 2):
            if std != fd:
                try:
                    os.close(std)
                except OSError:
                    pass
        _guard_group(os.fdopen(fd, 'rb'), leader)
        os._exit(1)
    os.close(fd)
    os.execvp(sys.argv[2], sys.argv[2:])


def run_probe(argv, timeout, *, before_wait=None, watchdog=None, deadline=None):
    """Run argv as an owned process tree; the timeout ends every descendant."""
    with ExitStack() as owner:
        return _run(owner, argv, timeout, before_wait, watchdog, deadline)


def _run(owner, argv, timeout, before_wait, watchdog, deadline):
    # Completed timeout + cleanup measured 5.060 / 5.073 s on Windows,
    # 2026-11-09. The 15 s allowance exceeds twice either complete interval.
    # Callers may supply one absolute deadline shared with their own waits.
    if deadline is None:
        deadline = time.monotonic() + max(timeout, watchdog or 0) + 15
    def remaining():
        return max(0, deadline - time.monotonic())
    job = None
    launch = argv
    if os.name == 'nt':
        from _process_job import Job
        job = Job()
        # No descendants can start before assignment: bootstrap waits for a
        # byte on stdin. The job handle is not inherited by the child.
        launch = [sys.executable, '-c',
                  'import subprocess,sys; sys.stdin.buffer.read(1); '
                  'sys.exit(subprocess.call(sys.argv[1:]))', *argv]
    try:
        with ExitStack() as startup:
            pass_fds = ()
            if not job:
                reader, writer = os.pipe()
                owner.callback(os.close, writer)
                startup.callback(os.close, reader)
                pass_fds = (reader,)
                launch = [sys.executable, '-I', '-S', __file__, str(reader), *argv]
            proc = subprocess.Popen(launch, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    stdin=subprocess.PIPE if job else None, pass_fds=pass_fds,
                                    text=True, start_new_session=os.name != 'nt')
    except BaseException:
        if job:
            job.close(deadline)
        raise
    def stop_tree():
        if job:
            job.close(deadline)
        else:
            os.killpg(proc.pid, signal.SIGKILL)
        if proc.poll() is None:
            proc.kill()  # Also covers failure to assign the bootstrap.

    rescue_errors = []
    def rescue():
        try:
            stop_tree()
        except Exception as exc:
            rescue_errors.append(exc)
    timer = threading.Timer(watchdog, rescue) if watchdog is not None else None
    def finish_watchdog():
        if timer:
            timer.cancel()
            timer.join(remaining())
            if timer.is_alive():
                raise TimeoutError('probe watchdog did not stop before deadline')
            if rescue_errors:
                raise rescue_errors[0]
    if timer:
        timer.start()
    try:
        try:
            try:
                if job:
                    job.assign(proc)
                    proc.stdin.write('x')
                    proc.stdin.close()
                    proc.stdin = None
                if before_wait is not None:
                    before_wait(proc)
                stdout, stderr = proc.communicate(timeout=min(timeout, remaining()))
            finally:
                # Join the watchdog before the main thread takes cleanup
                # ownership. If the join times out, both may run stop_tree;
                # Job.close swaps the handle under its lock, so that is safe.
                finish_watchdog()
        except BaseException:
            stop_tree()
            proc.wait(timeout=remaining())
            raise
        else:
            # A successful bootstrap may still have descendants in its job.
            if job:
                job.close(deadline)
            return subprocess.CompletedProcess(argv, proc.returncode, stdout, stderr)
    finally:
        if proc.stdin:
            proc.stdin.close()
        # Windows communicate readers may still own the stream locks after a
        # deadline failure. Do not turn bounded cleanup into an unbounded close.
        for name in ('stdout', 'stderr'):
            reader = getattr(proc, name + '_thread', None)
            if reader is None or not reader.is_alive():
                getattr(proc, name).close()


