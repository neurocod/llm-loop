"""Isolated real-transport SIGINT measurement, invoked by test_ctrlc."""
import errno
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from llm_loop import ctrlc, providers, streamrender


def main():
    provider = sys.argv[1]
    bound = float(sys.argv[2])
    stalled = len(sys.argv) > 3 and sys.argv[3] == 'stall'
    child = """
import json, sys, time
if sys.argv[2] == 'stall':
    print('startup-stalled', flush=True)
    time.sleep(30)
if sys.argv[1] == 'codex':
    for line in sys.stdin:
        request = json.loads(line)
        method = request['method']
        if 'id' not in request:
            continue
        result = {'thread': {'id': 'thread'}} if method == 'thread/start' else {'turn': {'id': 'turn'}} if method == 'turn/start' else {}
        print(json.dumps({'id': request['id'], 'result': result}), flush=True)
        if method == 'turn/start':
            break
print('silent-child-ready', flush=True)
time.sleep(30)
"""
    providers.runtime_argv = lambda argv, name: [sys.executable, '-u', '-c', child, name,
                                                'stall' if stalled else 'turn']
    stamps = {}
    processes = []
    threads = []
    spawn_lock = threading.Lock()
    expired = False
    start = providers.start_tree

    def rescue_child(proc):
        if proc.poll() is None:
            proc.kill()
            stamps['rescued'] = True

    def spawn(argv, **kwargs):
        proc = start(argv, **kwargs)
        if argv[0] != sys.executable:
            return proc
        with spawn_lock:
            processes.append(proc)
            if expired:
                rescue_child(proc)
        def watch():
            proc.wait()
            stamps['ended'] = time.monotonic()
        thread = threading.Thread(target=watch)
        threads.append(thread)
        thread.start()
        return proc

    # Observe the child after ownership is established. A backstop that
    # expires inside Popen must not kill a suspended Windows child before
    # AssignProcessToJobObject, or the assignment itself fails (WinError 5).
    providers.appserver.start_tree = providers.start_tree = spawn
    send = providers.appserver.Connection.send

    def send_during_stall(connection, body, *args, **kwargs):
        try:
            return send(connection, body, *args, **kwargs)
        except OSError as exc:
            # Rescue can break the initial write before we see EOF. As in
            # subprocess.Popen._stdin_write, Windows also reports EINVAL.
            if body.get('method') != 'initialize' or not (
                    isinstance(exc, BrokenPipeError)
                    or (os.name == 'nt' and exc.errno == errno.EINVAL)):
                raise
            raise providers.appserver.Closed('initialize pipe closed') from exc

    if stalled:
        providers.appserver.Connection.send = send_during_stall

    original_print = print

    def output(*args, **kwargs):
        original_print(*args, **kwargs)
        if args and str(args[0]).strip() == 'silent-child-ready':
            def press():
                stamps['press'] = time.monotonic()
                if os.name == 'nt':
                    signal.raise_signal(signal.SIGINT)
                else:
                    # POSIX raise_signal targets the timer thread; a console
                    # signal targets the process and interrupts its pipe read.
                    os.kill(os.getpid(), signal.SIGINT)
            timer = threading.Timer(0.2, press)
            threads.append(timer)
            timer.start()

    streamrender.print = output
    def rescue():
        nonlocal expired
        with spawn_lock:
            expired = True
            for proc in processes:
                rescue_child(proc)
    backstop = threading.Timer(bound, rescue)
    backstop.start()
    if bound == 0:
        backstop.join()  # Deterministically exercise expiry before launch.
    try:
        with ctrlc.captured() as interrupt:
            code = streamrender.run_agent_streaming(['fake'], provider, raw=True, prompt='test')
            if code != ctrlc.EXIT_CODE:
                raise AssertionError(f'unexpected streaming return code: {code!r}')
            if interrupt.presses != 1:
                raise AssertionError(f'expected one interrupt, got {interrupt.presses}')
    except SystemExit as exc:
        if exc.code != ctrlc.EXIT_CODE:
            raise AssertionError(f'unexpected exit code: {exc.code!r}') from exc
    except providers.appserver.Closed:
        with spawn_lock:
            if not (stalled and stamps.get('rescued')):
                raise
    finally:
        stamps['exit'] = time.monotonic()
        backstop.cancel()
        backstop.join()
        for proc in processes:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
        for thread in threads:
            thread.join()
    if stalled:
        original_print(json.dumps({'rescued': stamps.get('rescued', False),
                                  'returncodes': [proc.returncode for proc in processes]}))
        return
    original_print(json.dumps({'provider': provider,
        'child_delay': stamps['ended'] - stamps['press'],
        'exit_delay': stamps['exit'] - stamps['press'],
        'rescued': stamps.get('rescued', False)}))


if __name__ == '__main__':
    main()
