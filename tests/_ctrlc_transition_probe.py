"""Isolate real signal transition tests from pytest's own signal state."""
import logging
import signal
import socket
import sys
import threading
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from llm_loop import ctrlc


def check_equal(actual, expected):
    # This script runs outside pytest, possibly with PYTHONOPTIMIZE set.
    if actual != expected:
        raise AssertionError(f'expected {expected!r}, got {actual!r}')


def main(case):
    before = signal.getsignal(signal.SIGINT)
    old_fd = signal.set_wakeup_fd(-1)
    sockets = []
    pair = socket.socketpair

    def tracked_pair():
        result = pair()
        sockets.extend(result)
        return result

    def capture():
        try:
            with ctrlc.captured() as interrupt:
                yield interrupt
        except SystemExit as exc:
            check_equal(exc.code, 130)

    import contextlib
    capture = contextlib.contextmanager(capture)
    try:
        with patch.object(socket, 'socketpair', tracked_pair):
            if case == 'activation':
                start = threading.Thread.start
                def injected_start(thread):
                    if thread.name == 'ctrlc-wakeup':
                        signal.raise_signal(signal.SIGINT)
                    return start(thread)
                with patch.object(threading.Thread, 'start', injected_start):
                    with capture() as interrupt:
                        check_equal(interrupt.presses, 1)
                check_equal(interrupt.presses, 1)
            elif case in ('shutdown_signals', 'interrupted_join'):
                close = ctrlc._SignalWakeup.close
                join = threading.Thread.join
                injected = []
                interruption = KeyboardInterrupt('injected join interruption')
                joined = False
                def injected_close(wakeup):
                    result = close(wakeup)
                    if case == 'shutdown_signals':
                        # Also cover close returning with both sockets closed,
                        # while captured still has its SIGINT callback installed.
                        signal.raise_signal(signal.SIGINT)
                    return result
                def injected_join(thread, *args, **kwargs):
                    nonlocal joined
                    if thread.name == 'ctrlc-wakeup' and not injected:
                        injected.append(True)
                        if case == 'interrupted_join':
                            raise interruption
                        signal.raise_signal(signal.SIGINT)
                    result = join(thread, *args, **kwargs)
                    if thread.name == 'ctrlc-wakeup':
                        joined = True
                    return result
                with patch.object(ctrlc._SignalWakeup, 'close', injected_close), \
                        patch.object(threading.Thread, 'join', injected_join):
                    try:
                        with capture() as interrupt:
                            pass
                    except KeyboardInterrupt as exc:
                        if exc is not interruption:
                            raise
                        if not joined:
                            raise AssertionError('interrupt propagated before join completed')
                    else:
                        if case == 'interrupted_join':
                            if not injected:
                                raise AssertionError('wakeup join was never interrupted')
                            raise AssertionError('wakeup close swallowed the join interrupt')
                if case == 'shutdown_signals':
                    check_equal(interrupt.presses, 2)
            elif case in ('foreign_owner', 'replacement'):
                reader, writer = pair()
                reader.settimeout(1)  # A ready signal byte; no asynchronous wait.
                writer.setblocking(False)
                try:
                    if case == 'foreign_owner':
                        signal.set_wakeup_fd(writer.fileno())
                    with ctrlc.captured():
                        if case == 'replacement':
                            signal.set_wakeup_fd(writer.fileno())
                        else:
                            previous_break = signal.signal(signal.SIGBREAK, lambda *_: None)
                            try:
                                signal.raise_signal(signal.SIGBREAK)
                                check_equal(reader.recv(1), bytes([signal.SIGBREAK]))
                            finally:
                                signal.signal(signal.SIGBREAK, previous_break)
                    check_equal(signal.set_wakeup_fd(-1), writer.fileno())
                finally:
                    signal.set_wakeup_fd(-1)
                    reader.close()
                    writer.close()
            elif case in ('socket_failure', 'fd_failure'):
                target = (patch.object(socket, 'socketpair', side_effect=OSError('no sockets'))
                          if case == 'socket_failure' else
                          patch.object(signal, 'set_wakeup_fd', side_effect=ValueError('no fd')))
                with target, patch.object(logging.Logger, 'warning') as warning:
                    with capture() as interrupt:
                        signal.raise_signal(signal.SIGINT)
                        check_equal(interrupt.presses, 1)
                    check_equal(warning.call_count, 1)
            else:
                raise AssertionError(case)
        if ctrlc._active is not None:
            raise AssertionError('capture leaked its active Interrupt')
        if signal.getsignal(signal.SIGINT) is not before:
            raise AssertionError('capture did not restore the SIGINT handler')
        if signal.set_wakeup_fd(-1) != -1:
            raise AssertionError('capture leaked its wakeup fd')
        if any(sock.fileno() != -1 for sock in sockets):
            raise AssertionError('capture leaked sockets')
        if any(thread.name == 'ctrlc-wakeup' for thread in threading.enumerate()):
            raise AssertionError('capture leaked its wakeup thread')
    finally:
        signal.signal(signal.SIGINT, before)
        signal.set_wakeup_fd(old_fd)


if __name__ == '__main__':
    main(sys.argv[1])
