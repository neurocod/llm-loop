"""Bounded launch and cleanup of isolated test process trees."""
import os
import signal
import subprocess
import sys
import threading
import time
from contextlib import ExitStack


def _guard_group(stream, leader):
    # Only the probe owner has the write end. EOF also covers owner death.
    # Target our own group, never a saved PID or another detached service.
    if leader <= 1 or os.getsid(0) != leader or os.getpgrp() != leader:
        raise RuntimeError('probe guard outside its private session')
    stream.read()
    os.killpg(0, signal.SIGKILL)


def _supervise(argv, status):
    # The owner reaps this supervisor via communicate(). Reap the command
    # here and return its signed status before killing any remaining members
    # of our private group, including ourselves. Neither pipe goes to argv.
    try:
        try:
            code = subprocess.call(argv)
        except OSError as exc:
            print(f'Cannot launch {argv[0]}: {exc}', file=sys.stderr, flush=True)
            code = 127
        os.write(status, str(code).encode())
    finally:
        os.killpg(0, signal.SIGKILL)


def _stop_supervisor(proc):
    # Only the owner thread waits for this direct child. Until it reaps
    # the session leader the group ID cannot be recycled. A stopped group
    # cannot process control EOF, even in the supervisor's guard thread.
    if signal.getsignal(signal.SIGCHLD) != signal.SIG_DFL:
        return  # An external reaper could release the PID.
    if proc.pid > 1 and proc.poll() is None:
        try:
            if os.getsid(proc.pid) == os.getpgid(proc.pid) == proc.pid:
                os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            # The EOF guard may have killed the group. The bounded wait
            # still reports a supervisor that actually survived.
            pass


if __name__ == '__main__':
    leader = os.getpid()
    if len(sys.argv) < 4 or os.getsid(0) != leader or os.getpgrp() != leader:
        raise SystemExit('expected an isolated probe session')
    control = os.fdopen(int(sys.argv[1]), 'rb')
    threading.Thread(target=_guard_group, args=(control, leader), daemon=True).start()
    _supervise(sys.argv[3:], int(sys.argv[2]))


def run_probe(argv, timeout, *, before_wait=None, watchdog=None, deadline=None):
    """Run argv in a private POSIX group or Windows job.

    POSIX callers must keep SIGCHLD at its default and leave reaping to us.
    """
    if os.name != 'nt' and signal.getsignal(signal.SIGCHLD) != signal.SIG_DFL:
        raise RuntimeError('managed probes require default SIGCHLD for safe group cleanup')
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
                  'import subprocess,sys\n'
                  'if sys.stdin.buffer.read(1) != b"x": sys.exit("probe launch not authorized")\n'
                  'sys.exit(subprocess.call(sys.argv[1:]))', *argv]
    try:
        with ExitStack() as startup:
            pass_fds = ()
            if not job:
                reader, writer = os.pipe()
                control = owner.enter_context(os.fdopen(writer, 'wb'))
                startup.callback(os.close, reader)
                status, sender = os.pipe()
                owner.callback(os.close, status)
                startup.callback(os.close, sender)
                pass_fds = (reader, sender)
                launch = [sys.executable, '-I', '-S', __file__, str(reader), str(sender), *argv]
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
            control.close()
            return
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
            if not job:
                _stop_supervisor(proc)
            proc.wait(timeout=remaining())
            raise
        else:
            code = proc.returncode
            if job:
                job.close(deadline)
            else:
                # A watchdog kill before command exit leaves the pipe empty.
                code = int(os.read(status, 32) or code)
            return subprocess.CompletedProcess(argv, code, stdout, stderr)
    finally:
        if proc.stdin:
            proc.stdin.close()
        # Windows communicate readers may still own the stream locks after a
        # deadline failure. Do not turn bounded cleanup into an unbounded close.
        for name in ('stdout', 'stderr'):
            reader = getattr(proc, name + '_thread', None)
            if reader is None or not reader.is_alive():
                getattr(proc, name).close()


