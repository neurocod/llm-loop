"""Disposable pytest process for test_pytest_watchdog. Run only via run_probe."""

import functools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

if __name__ != "__main__":
    raise RuntimeError("run only as a subprocess")

os.chdir(sys.argv[1])
phase = sys.argv[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.update(AGENT_COUNTER_ENABLED="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
                  PYTEST_ADDOPTS="")
os.environ.pop("CI", None)
if phase != "setup" or os.name != "nt":
    os.environ.pop("LLM_CORES", None)
import pytest
import _pytest_watchdog, _pytest_lease
from llm_agents import cores, agent_counter

# Never discover or contact a real broker. The disposable server inherits
# the probe's output so communicate waits for its EOF acknowledgement.
_pytest_lease._host = lambda: (None, (), None)
agent_counter._open_or_start = lambda complain: sys.exit("unexpected broker discovery")
broker = '''
import json, sys
from pathlib import Path
request = json.loads(sys.stdin.readline())
if request["op"] != "lease":
    sys.exit("expected a lease request")
if sys.argv[1] in ("startup", "session", "waiting"):
    # Deliberately outlast the short test deadline before granting.
    import time
    time.sleep(2.5)
Path("acquired").write_text(str(request.get("job")))
if sys.argv[1] == "waiting":
    print("acquired", flush=True)
else:
    print(json.dumps(dict(op="grant", cores=request["want"])), flush=True)
if sys.stdin.read() != "":
    sys.exit("unexpected data after lease request")
Path("released").touch()
'''
original = os.dup(1)
log = "custom.log" if phase == "finish" else ".pytest_cache/timeouts.log"


class Counter:
    def __init__(self, handle):
        self.proc = subprocess.Popen(
            [sys.executable, "-c", broker, phase], text=True,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=original)

    def send(self, message):
        print(json.dumps(message), file=self.proc.stdin, flush=True)

    def poll(self):
        if phase == "waiting":
            ack = self.proc.stdout.readline()
            if ack.strip() != "acquired":
                raise RuntimeError(f"expected acquisition acknowledgement, got {ack!r}")
            arm_pending()
        grant = json.loads(self.proc.stdout.readline())
        Path("granted").touch()
        return grant

    def close(self):
        self.proc.stdin.close()


def connect(complain):
    Path("connected").touch()
    if phase == "collection":
        return None
    return object()


cores.lease = functools.partial(cores.lease, connect=connect, transport_of=Counter)
if phase == "setup" and os.name == "nt" and len(sys.argv) == 3:
    # Only the owner can release this connection. Keep it through the
    # monitored child's death and check that the broker is still there.
    outer = Counter(None)
    outer.send({"op": "lease", "want": 3})
    os.environ["LLM_CORES"] = str(outer.poll()["cores"])
    status = subprocess.call([sys.executable, *sys.argv, "inherited"])
    if outer.proc.poll() is not None:
        sys.exit("broker exited before the owner closed its connection")
    outer.close()
    if outer.proc.wait() != 0:
        sys.exit("broker failed on release")
    sys.exit(status)
if phase == "setup" and os.name != "nt":
    os.environ["LLM_CORES"] = "3"
if phase == "teardown":
    def denied(job):
        raise OSError("assignment denied")
    _pytest_lease.win_job.assign_current = denied
pending = []
if phase == "session":
    _pytest_watchdog._SESSION_S = 2
if phase in ("startup", "waiting"):
    _pytest_watchdog._START_S = 2

target = "call" if phase == "blocked" else phase
if phase == "finish":
    target = "session finish and cleanup"
report = _pytest_watchdog._Stages.report


def arm_pending(name=None, limit=None):
    (watch, stage), = pending
    if limit is not None:
        watch.limit = limit
    watch.started = time.monotonic()
    report(watch, stage if name is None else name)


def targeted(self, name):
    if phase in ("session", "startup", "owned", "waiting"):
        # Arm only after the probe reaches the intended blocking point.
        # The outer run_probe bounds startup including broker discovery.
        pending.append((self, name))
        return
    if name == target or name.endswith("(" + target + ")"):
        self.limit = 2
        self.started = time.monotonic()
        if phase == "blocked":
            # Exceed the capacity of an undrained stderr pipe.
            name += "x" * 2000000
    report(self, name)


_pytest_watchdog._Stages.report = targeted


class Stall:
    def pytest_sessionstart(self):
        if phase == "owned":
            from _process_probe import run_probe

            # A detached sibling keeps original output open until it has
            # observed pytest exit. The probe holds a lock across its sleep.
            subprocess.Popen([sys.executable, "-c", """
import os, sys, time
from pathlib import Path
while os.getppid() == int(sys.argv[1]):
    time.sleep(.01)
Path("survived").touch()
""", str(os.getpid())], start_new_session=True, stdout=original)

            def ready(proc):
                if proc.stdout.readline().strip() != "ready":
                    raise RuntimeError("owned probe did not confirm its lock")
                arm_pending("owned probe", limit=2)

            run_probe([sys.executable, "-c", """
import fcntl, os, time
if not os.getsid(0) == os.getpgrp() == os.getppid():
    raise RuntimeError("expected the parent's private process group and session")
lock = open("owned", "w")
fcntl.flock(lock, fcntl.LOCK_EX)
print("ready", flush=True)
time.sleep(60)
"""], timeout=60, before_wait=ready)
        if phase in ("startup", "session"):
            if os.name == "nt":
                if not Path("granted").exists():
                    raise RuntimeError("missing core grant before session start")
            arm_pending()
            time.sleep(60)

    def pytest_sessionfinish(self):
        if phase == "finish":
            time.sleep(60)


os.environ["ORIGINAL_OUT"] = str(original)
args = ["-q", "--capture=fd", "--basetemp=tmp", "test_delay.py"]
if phase == "finish":
    args.append("--log-file=" + log)
sys.exit(pytest.main(args, plugins=[_pytest_watchdog, _pytest_lease, Stall()]))
