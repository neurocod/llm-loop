"""The core lease client (`llm_agents.cores`) against a fake counter.

The wire is replaced (`connect`/`transport_of`), so nothing here needs the
optional `extras/agent-counter` executable; the round trips against a built
one belong to whoever builds it, and to `AgentCounter.exe --selftest`.
"""

import io
import os
import signal
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

from llm_agents import agent_counter, cores, host_policy

REGISTRY_CPP = Path(__file__).resolve().parents[1] / "extras" / "agent-counter" / "Registry.cpp"

windows_only = pytest.mark.skipif(os.name != "nt", reason="the broker speaks a Windows named pipe")


def test_the_default_wait_is_the_same_figure_in_both_halves():
    assert f"kDefaultWaitS = {cores.DEFAULT_WAIT_S}" in REGISTRY_CPP.read_text(encoding="utf-8")


class FakeCounter:
    """A transport playing the counter: `answers` are handed out one poll at a
    time (None = nothing arrived yet), `cores.Closed` ends the stream."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.sent = []
        self.closed = False

    def send(self, message):
        self.sent.append(message)

    def poll(self):
        if not self.answers:
            return None
        answer = self.answers.pop(0)
        if answer is cores.Closed:
            raise cores.Closed("end of stream")
        return answer

    def close(self):
        self.closed = True


@pytest.fixture
def wire(monkeypatch):
    """`lease`/`run` options routing to one FakeCounter; lines said are kept."""
    monkeypatch.delenv(cores.LEASE_ENV, raising=False)
    for name in (cores.SLOT_ENV, cores.RUN_ENV, cores.RUN_STARTED_ENV, cores.RUN_PID_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(agent_counter.DISABLE_ENV, "1")
    state = {"lines": []}

    def options(counter, handle=object()):
        state["counter"] = counter
        return {"connect": lambda complain: handle, "transport_of": lambda _: counter,
                "say": state["lines"].append}

    state["options"] = options
    return state


def _grant(cores_, total=16, **extra):
    return dict({"op": "grant", "cores": cores_, "total": total, "free": cores_,
                 "foreign": 0.0, "forced": False, "waited_s": 0.0}, **extra)


@windows_only
def test_phase_owner_keeps_one_lease(wire):
    counter = FakeCounter(_grant(8, shrink=True, grow=True),
                          {"op": "grow", "added": 0}, {"op": "grow", "added": 4})
    phase = cores.PhaseGrant()
    with cores.lease(16, phase=phase, **wire["options"](counter)) as initial:
        assert initial == 8 and phase.available
        assert phase.resize(2) == 2
        assert phase.resize(16) == 2
        assert phase.resize(16) == 6
        assert not counter.closed
    assert counter.closed and not phase.available and phase.resize(8) is None
    assert counter.sent[1:] == [{"op": "shrink", "cores": 2},
                                {"op": "grow", "cores": 16}, {"op": "grow", "cores": 16}]


@windows_only
@pytest.mark.parametrize("reply", [cores.Closed, {"op": "grow", "added": 7},
                                   {"op": "grow", "added": True}, {"op": "grant", "added": 1}])
def test_phase_bad_reply_disables_further_requests(wire, reply):
    counter = FakeCounter(_grant(2, shrink=True, grow=True), reply, {"op": "grow", "added": 1})
    phase = cores.PhaseGrant()
    with cores.lease(8, phase=phase, **wire["options"](counter)):
        assert phase.resize(8) == 2 and not phase.available
        assert phase.resize(8) == 2 and not counter.closed
    assert counter.sent[1:] == [{"op": "grow", "cores": 8}, {"op": "shrink", "cores": 2}]


@windows_only
@pytest.mark.parametrize("interrupt", [False, True])
def test_phase_late_growth_is_undone_and_never_reused(wire, monkeypatch, interrupt):
    counter = FakeCounter(_grant(2, shrink=True, grow=True), {"op": "grow", "added": 6})
    phase = cores.PhaseGrant()

    def stalled(transport, request, *, timeout):
        assert timeout == 0.3
        transport.send(request)
        if interrupt:
            raise KeyboardInterrupt
        return None

    with cores.lease(8, phase=phase, **wire["options"](counter)):
        with monkeypatch.context() as patch:
            patch.setattr(cores, "_ask", stalled)
            if interrupt:
                with pytest.raises(KeyboardInterrupt):
                    phase.resize(8)
            else:
                assert phase.resize(8) == 2
        assert not phase.available and not counter.closed
        assert phase.resize(1) == phase.resize(8) == 2
        assert counter.answers == [{"op": "grow", "added": 6}]
        assert counter.sent[1:] == [{"op": "grow", "cores": 8}, {"op": "shrink", "cores": 2}]


@windows_only
def test_phase_failed_grant_is_unavailable(wire):
    counter = FakeCounter(_grant(4, shrink=True, grow=True))
    phase = cores.PhaseGrant()
    options = wire["options"](counter)

    def fail_once(line):
        if not counter.closed:
            raise BrokenPipeError

    options["say"] = fail_once
    with cores.lease(8, phase=phase, **options) as held:
        assert held is None and not phase.available and phase.resize(8) is None
    assert counter.closed and len(counter.sent) == 1


@windows_only
def test_phase_legacy_and_inherited(wire, monkeypatch):
    counter = FakeCounter(_grant(4, shrink=True))
    phase = cores.PhaseGrant()
    for outer in (False, True):
        if outer:
            monkeypatch.setenv(cores.LEASE_ENV, "3")
        with cores.lease(8, phase=phase, **wire["options"](counter)) as held:
            assert held == phase.resize(8) == (3 if outer else 4) and not phase.available
        assert phase.resize(8) is None
    assert len(counter.sent) == 1


@windows_only
@pytest.mark.parametrize("mode", ["failed", "legacy", "inherited", "unleased"])
def test_phase_reuse_requires_lease_exit(wire, monkeypatch, mode):
    phase = cores.PhaseGrant()
    if mode == "inherited":
        monkeypatch.setenv(cores.LEASE_ENV, "4")
    counter = FakeCounter(_grant(4, shrink=True, grow=mode == "failed"), cores.Closed)
    second = FakeCounter(_grant(3, shrink=True, grow=True))
    options = wire["options"](counter, handle=None if mode == "unleased" else object())
    expected = None if mode == "unleased" else 4
    with cores.lease(8, phase=phase, **options):
        assert phase.resize(8) == expected and not phase.available
        with pytest.raises(ValueError, match="already in use"):
            with cores.lease(8, phase=phase, **wire["options"](second)):
                pytest.fail("reused an active phase")
        assert phase.held == expected and not second.sent
    monkeypatch.delenv(cores.LEASE_ENV, raising=False)
    with cores.lease(8, phase=phase, **wire["options"](second)):
        assert phase.held == 3 and phase.available
    assert phase.held is None and second.closed


@windows_only
@pytest.mark.parametrize("callback", ["say", "close"])
def test_phase_rejects_reentrant_lease_in_callback(wire, callback):
    phase = cores.PhaseGrant()
    counter = FakeCounter(_grant(4, shrink=True, grow=True))
    second = FakeCounter(_grant(3, shrink=True, grow=True))
    options = wire["options"](counter)
    attempts = []

    def reenter():
        with pytest.raises(ValueError, match="already in use"):
            with cores.lease(8, phase=phase, **wire["options"](second)):
                pytest.fail("reused the phase from " + callback)
        attempts.append(callback)

    if callback == "say":
        options["say"] = lambda line: reenter()
    else:
        close = counter.close

        def reentrant_close():
            reenter()
            close()

        counter.close = reentrant_close

    with cores.lease(8, phase=phase, **options) as held:
        assert attempts == (["say"] if callback == "say" else [])
        assert held == phase.held == 4 and phase.available
    assert attempts == [callback] and counter.closed and not second.sent
    with cores.lease(8, phase=phase, **wire["options"](second)) as held:
        assert held == phase.held == 3 and phase.available
    assert second.closed and phase.held is None


@windows_only
@pytest.mark.parametrize("during_entry", [True, False])
def test_phase_reusable_after_interrupt(wire, during_entry):
    phase = cores.PhaseGrant()
    counter = FakeCounter(_grant(4, shrink=True, grow=True))
    options = wire["options"](counter)

    def interrupt(line):
        raise KeyboardInterrupt

    if during_entry:
        options["say"] = interrupt
    with pytest.raises(KeyboardInterrupt):
        with cores.lease(8, phase=phase, **options):
            assert not during_entry and phase.available
            raise KeyboardInterrupt
    assert counter.closed and phase.held is None and not phase.available

    legacy = FakeCounter(_grant(3, shrink=True))
    with cores.lease(8, phase=phase, **wire["options"](legacy)):
        assert not phase.available and phase.resize(1) == 3


@windows_only
def test_phase_retries_within_production_write_budget(monkeypatch, tmp_path):
    import _winapi
    import json
    from types import SimpleNamespace

    now = 0.0
    chunks = []
    counts = iter([0, 5, 100])

    def write(handle, data):
        chunks.append(data[:next(counts)])
        return len(chunks[-1]), 0

    def resume(seconds):
        nonlocal now
        # The peer posts its first read 80 ms into the production window.
        now += 0.08 if not now else seconds

    monkeypatch.setattr(cores, "time", SimpleNamespace(monotonic=lambda: now, sleep=resume))
    monkeypatch.setattr(_winapi, "SetNamedPipeHandleState", lambda *args: None)
    monkeypatch.setattr(_winapi, "WriteFile", write)
    message = {"op": "grow", "cores": 8}
    with (tmp_path / "handle").open("w+b") as handle:
        cores.PipeTransport(handle).send(message)
    assert chunks[0] == b"" and len(chunks[1]) == 5
    assert b"".join(chunks) == json.dumps(message).encode() + b"\n"


@windows_only
def test_phase_retries_zero_and_partial_writes_on_a_delayed_reader(wire, monkeypatch):
    import _winapi
    import json
    import threading
    import uuid

    name = rf"\\.\pipe\phase-{uuid.uuid4().hex}"
    server = _winapi.CreateNamedPipe(name, _winapi.PIPE_ACCESS_DUPLEX, _winapi.PIPE_WAIT,
                                     1, 0, 0, 0, _winapi.NULL)
    pipe = cores.PipeTransport(open(name, "r+b", buffering=0))
    phase = cores.PhaseGrant()
    first_write = threading.Event()
    rescued = threading.Event()
    counts = []
    received = bytearray()
    write = _winapi.WriteFile

    def record(handle, data):
        result = write(handle, data)
        counts.append(result[0])
        first_write.set()
        return result

    def read_request():
        # Start only after the zero-byte write. A blocking regression
        # cannot set the event, so release its writer independently.
        if not first_write.wait(3):  # first write under 1 ms measured 2026-12-29
            rescued.set()
            _winapi.CloseHandle(server)
            return
        try:
            while not received.endswith(b"\n"):
                chunk, _ = _winapi.ReadFile(server, 5)
                if not chunk:
                    return
                received.extend(chunk)
            write(server, b'{"op":"grow","added":3}\n')
        except OSError:
            pass  # Client closed on failure. The assertions below diagnose it.

    class Delayed(FakeCounter):
        def send(self, message):
            if message["op"] != "lease":
                pipe.send(message)

        def poll(self):
            return super().poll() if self.answers else pipe.poll()

    monkeypatch.setattr(_winapi, "WriteFile", record)
    # Exercise fragmentation independently of scheduling and timer
    # resolution. The stalled-pipe cases use the production deadlines.
    # 0.08 s measured for the entire exchange on 2026-12-29.
    monkeypatch.setattr(cores, "RESIZE_WRITE_S", 2)
    monkeypatch.setattr(cores, "RESIZE_REPLY_S", 2)
    reader = threading.Thread(target=read_request, daemon=True)
    reader.start()
    try:
        counter = Delayed(_grant(2, shrink=True, grow=True))
        with cores.lease(8, phase=phase, **wire["options"](counter)):
            held = phase.resize(8)
            assert not rescued.is_set(), "first write blocked waiting for the reader"
            assert held == 5 and phase.available
        assert counts[0] == 0 and counts.count(5) >= 2
        assert json.loads(received) == {"op": "grow", "cores": 8}
    finally:
        first_write.set()
        pipe.close()
        reader.join(2)  # 0.03 s measured 2026-12-29 for a delayed, fragmented read.
        if not rescued.is_set():
            _winapi.CloseHandle(server)


@windows_only
@pytest.mark.parametrize("blocked", ["grow", "rollback", "shrink"])
def test_phase_writes_are_bounded_on_a_stalled_pipe(wire, blocked):
    import _winapi
    import threading
    import uuid

    name = rf"\\.\pipe\phase-{uuid.uuid4().hex}"
    server = _winapi.CreateNamedPipe(name, _winapi.PIPE_ACCESS_DUPLEX, _winapi.PIPE_WAIT,
                                     1, 0, 0, 0, _winapi.NULL)
    client = open(name, "r+b", buffering=0)
    pipe = cores.PipeTransport(client)
    phase = cores.PhaseGrant()

    class Stalled(FakeCounter):
        def send(self, message):
            super().send(message)
            if message["op"] == "lease" or (blocked == "rollback" and message["op"] == "grow"):
                return
            pipe.send(message)

    counter = Stalled(_grant(2, shrink=True, grow=True))
    # Rescue a blocking regression. A silent reply and a blocked rollback
    # took 0.41 s on 2026-12-29.
    def close_server():
        nonlocal server
        if server is not None:
            _winapi.CloseHandle(server)
            server = None

    rescue = threading.Timer(3, close_server)
    try:
        rescue.start()
        started = time.monotonic()
        with cores.lease(8, phase=phase, **wire["options"](counter)):
            assert phase.resize(1 if blocked == "shrink" else 8) == (1 if blocked == "shrink" else 2)
            assert not phase.available and counter.sent[-1]["op"] == "shrink"
        assert time.monotonic() - started < 2
    finally:
        rescue.cancel()
        rescue.join()
        client.close()
        close_server()


@windows_only
@pytest.mark.parametrize("outcome", ["pass", "fail", "interrupt", "unbuilt", "outer", "broken",
                                     "malformed", "unmeasured"])
def test_pytest_session_lease(pytester, monkeypatch, wire, outcome):
    from functools import partial
    from unittest.mock import Mock

    import _pytest_lease

    # Run a copy of the actual suite entry point. Neither attach this test
    # process permanently to a second job nor touch the user's pipe.
    pytester.makeconftest(Path(__file__).with_name("conftest.py").read_text(encoding="utf-8"))
    monkeypatch.setattr(_pytest_lease, "_active", False)
    measurement = Mock(return_value="suite-job")
    root = (pytester.path / "host").resolve()
    paths = (str(pytester.path / "main/counter.exe"), "bin/counter.exe")
    host = Mock(return_value=(root, paths, "sample"))
    if outcome == "broken":
        host.side_effect = ValueError("bad settings")
    if outcome == "unmeasured":
        job = Mock()
        job.assign_current.side_effect = OSError("assignment denied")
        monkeypatch.setattr(_pytest_lease, "win_job", job)
        measurement = job.create
    else:
        monkeypatch.setattr(_pytest_lease, "_measurement", measurement)
    monkeypatch.setattr(_pytest_lease, "_host", host)
    counter = FakeCounter(_grant(1))
    options = wire["options"](counter)
    discovered = []

    def connect(complain):
        discovered.append((host_policy.root(), host_policy.active().counter_exes,
                           host_policy.counter_paths()))
        return object()

    options["connect"] = connect
    inherited = {"outer": "3", "malformed": "²"}.get(outcome)
    if inherited is not None:
        monkeypatch.setenv(cores.LEASE_ENV, inherited)
    if outcome == "outer":
        options["connect"] = lambda complain: pytest.fail("a second lease")
    elif outcome == "unbuilt":
        monkeypatch.setattr(agent_counter, "_connect", lambda: None)
        monkeypatch.delenv(agent_counter.EXE_ENV, raising=False)
        options.pop("connect")

    def bounded_lease(*args, **kwargs):
        assert kwargs["extend_wait"] is False
        return real_lease(*args, **kwargs)

    real_lease = partial(cores.lease, **options)
    monkeypatch.setattr(cores, "lease", bounded_lease)
    expected = {"outer": "3", "unbuilt": None}.get(outcome, "1")
    body = {"fail": "raise AssertionError('deliberate failure')",
            "interrupt": "raise KeyboardInterrupt"}.get(outcome, "pass")
    pytester.makepyfile(f"""
        import os
        import subprocess
        import sys
        import pytest
        from llm_agents import host_policy

        assert os.environ.get("LLM_CORES") == {expected!r}
        assert host_policy.active() is host_policy.EMPTY

        def test_child():
            if {outcome in ("unbuilt", "unmeasured")}:
                status = pytest.main(["-q", "nested.py"])
                assert status == 0
            code = "import os; print(os.environ.get('LLM_CORES'))"
            assert subprocess.check_output([sys.executable, "-c", code], text=True).strip() == "{expected}"
            {body}
    """)
    pytester.makepyfile(nested="def test_nested(): pass")
    result = pytester.runpytest_inprocess("-q", no_reraise_ctrlc=True)
    assert result.ret == {"fail": 1, "interrupt": 2}.get(outcome, 0)
    assert not _pytest_lease._active
    assert host.call_count == measurement.call_count == int(outcome != "outer")
    if outcome == "fail":
        result.stdout.fnmatch_lines(["*AssertionError: deliberate failure*"])
    if outcome == "unbuilt":
        assert "counter.exe is not built" in wire["lines"][0]
    assert os.environ.get(cores.LEASE_ENV) == inherited
    if outcome in ("outer", "unbuilt"):
        assert not counter.sent
    else:
        if outcome == "broken":
            assert discovered == [(None, (), [])]
        else:
            assert discovered == [(root, paths, [Path(paths[0]), root / "bin/counter.exe"])]
        assert counter.closed
        message = dict(op="lease", want=1, min=1, wait_s=cores.DEFAULT_WAIT_S,
                       label="llm-loop pytest")
        if outcome == "unmeasured":
            job.assign_current.assert_called_once_with(job.create.return_value)
            job.kernel32.return_value.CloseHandle.assert_called_once_with(job.create.return_value)
        else:
            message["job"] = "suite-job"
        if outcome != "broken":
            message["slot"] = "sample"
        assert counter.sent == [message]


def test_pytest_host_only_runs_the_superproject_adapter(repos, monkeypatch):
    import _pytest_lease

    _, slot, _ = repos
    # Both a worktree and a submodule have a .git file.
    monkeypatch.setattr(_pytest_lease, "__file__", str(slot / "tests" / "_pytest_lease.py"))
    (slot.parent / "llm_loop_pytest.py").write_text("raise AssertionError", encoding="utf-8")
    assert _pytest_lease._host() == (None, (), None)

    monkeypatch.setattr(_pytest_lease, "__file__", str(slot / "sub/tests/_pytest_lease.py"))
    (slot / "llm_loop_pytest.py").write_text("""
import json, sys
from pathlib import Path
assert sys.flags.isolated
sys.path.insert(0, "host-only")
sys.modules["host_only"] = None
print(json.dumps({"root": str(Path(__file__).parent), "counter_exes": ["first", "second"],
                  "slot": "sample"}))
""", encoding="utf-8")
    before = sys.path.copy()
    assert _pytest_lease._host() == (slot.resolve(), ("first", "second"), "sample")
    assert sys.path == before
    assert "host_only" not in sys.modules


@windows_only
def test_a_grant_reaches_the_child_and_its_exit_code_comes_back(wire, tmp_path):
    counter = FakeCounter(None, _grant(6))
    seen = tmp_path / "seen"
    code = cores.run([sys.executable, "-c",
                      f"import os, sys; open({str(seen)!r}, 'w').write(os.environ['{cores.LEASE_ENV}']); "
                      f"sys.exit(7)"],
                     want=8, minimum=2, label="suite", wait_s=30, **wire["options"](counter))
    assert code == 7
    assert seen.read_text() == "6"
    job = counter.sent[0].pop("job")
    assert job.startswith("Local\\llm-cores-"), "the lease names the job the child runs in"
    assert counter.sent == [{"op": "lease", "want": 8, "min": 2, "label": "suite", "wait_s": 30}]
    assert counter.closed, "the lease is returned once the child is done"
    assert wire["lines"] == ["6 of 16 for suite (asked 8, min 2; free 6, foreign 0.0)"]


_IN_JOB = """
import sys
sys.path.insert(0, sys.argv[2])
from llm_loop import win_job
k32 = win_job.kernel32()
job = k32.OpenJobObjectW(0x0004, False, sys.argv[1])
try:
    sys.exit(0 if job and win_job.in_job(k32.GetCurrentProcess(), job) else 9)
finally:
    if job:
        k32.CloseHandle(job)
"""


@windows_only
def test_the_child_runs_inside_the_named_job(wire):
    """The job is what the broker measures and what kills the child with the
    wrapper; a child started outside it gets neither."""
    job = cores.Job.create()
    counter = FakeCounter(_grant(2))
    source = str(Path(cores.__file__).parents[1])
    code = cores.run([sys.executable, "-c", _IN_JOB, job.name, source], want=2, make_job=lambda say: job,
                     **wire["options"](counter))
    assert code == 0, "the child did not find itself in the job"
    assert counter.sent[0]["job"] == job.name


@windows_only
def test_ending_a_job_returns_once_its_whole_tree_has_exited(tmp_path):
    """`Job.end` is what a build's abort waits on before it hands the tree
    lock on: a True answer means no process of the job still runs."""
    import subprocess

    job = cores.Job.create()
    try:
        pid_file = tmp_path / "grandchild.pid"
        child = job.start([sys.executable, "-c", _LEAVES_A_GRANDCHILD
                           + "import time; time.sleep(60)", str(pid_file)],
                          dict(os.environ), subprocess.Popen)
        while not pid_file.exists() or not pid_file.read_text():
            assert child.poll() is None, "the child ended before naming its grandchild"
            time.sleep(0.02)
        grandchild = _grandchild(pid_file)
        try:
            assert job.end(_DIES_MS / 1000) is True
            assert grandchild[0].WaitForSingleObject(grandchild[1], 0) == 0, "the grandchild runs on"
            assert child.poll() is not None, "the child runs on"
        finally:
            _reap(grandchild)
        child.wait(timeout=_DIES_MS / 1000)
    finally:
        job.close()


_LEAVES_A_GRANDCHILD = """
import subprocess, sys
grandchild = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
open(sys.argv[1], "w").write(str(grandchild.pid))
"""

# A kill-on-close exit measured 0.0053 s (claude_agent/test_claude_agent_protocol.py,
# 2026-09-08): 10 s to die; a survivor is judged alive after 1 s.
_DIES_MS = 10_000
_SURVIVES_MS = 1_000
_WAIT_TIMEOUT = 258


def _grandchild(pid_file):
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x100000 | 0x0001, False, int(pid_file.read_text()))
    assert handle, (f"the grandchild is gone already "
                    f"({ctypes.WinError(ctypes.get_last_error())})")
    return kernel, handle


def _reap(grandchild):
    kernel, handle = grandchild
    if kernel.WaitForSingleObject(handle, 0) == _WAIT_TIMEOUT:
        kernel.TerminateProcess(handle, 1)
    kernel.CloseHandle(handle)


_ROOT_ENDS = {"exits 0": "", "fails": "sys.exit(3)",
              "is terminated": "import os; os.kill(os.getpid(), 9)"}


@windows_only
@pytest.mark.parametrize("keep", [False, True], ids=["default", "keep_descendants"])
@pytest.mark.parametrize("end", list(_ROOT_ENDS))
def test_what_a_root_leaves_running_is_kept_only_when_opted_in(wire, tmp_path, monkeypatch,
                                                               end, keep):
    """Default: a test runner's stray worker or a crashed root's descendants
    die with the job. Opted in (a build): MSBuild's reusable nodes and
    `mspdbsrv` outlive it, whatever its exit code (`run`'s docstring)."""
    pid_file = tmp_path / "grandchild.pid"
    opened = []
    real_wait = cores._wait

    def wait(child, job, say, drain):
        answer = real_wait(child, job, say, drain)
        opened.append(_grandchild(pid_file))  # held open: its pid cannot be reused
        return answer
    monkeypatch.setattr(cores, "_wait", wait)
    cores.run([sys.executable, "-c", _LEAVES_A_GRANDCHILD + _ROOT_ENDS[end], str(pid_file)],
              want=2, keep_descendants=keep, **wire["options"](FakeCounter(_grant(2))))
    kernel, handle = opened[0]
    try:
        waited = kernel.WaitForSingleObject(handle, _SURVIVES_MS if keep else _DIES_MS)
        if keep:
            assert waited == _WAIT_TIMEOUT, "an opted-in run killed what its root left running"
        else:
            assert waited == 0, "a default run left its root's descendants running"
    finally:
        _reap(opened[0])


@windows_only
def test_a_run_that_does_not_end_normally_ends_the_whole_tree(wire, tmp_path, monkeypatch):
    pid_file = tmp_path / "grandchild.pid"
    opened = []

    def failing_wait(child, job, say, drain):
        child.wait()
        opened.append(_grandchild(pid_file))  # held open: its pid cannot be reused
        raise RuntimeError("the wrapper failed while the tree ran")
    monkeypatch.setattr(cores, "_wait", failing_wait)
    with pytest.raises(RuntimeError):
        cores.run([sys.executable, "-c", _LEAVES_A_GRANDCHILD, str(pid_file)], want=2,
                  keep_descendants=True, **wire["options"](FakeCounter(_grant(2))))
    grandchild = opened[0]
    try:
        kernel, handle = grandchild
        assert kernel.WaitForSingleObject(handle, _DIES_MS) == 0, \
            "a run that failed left the child's tree running"
    finally:
        _reap(grandchild)


@windows_only
def test_the_command_line_opts_in_to_keeping_descendants(monkeypatch):
    seen = []
    monkeypatch.setattr(cores, "run", lambda *a, **k: seen.append(k["keep_descendants"]) or 0)
    cores.main(["run", "--want", "2", "--", "x"])
    cores.main(["run", "--want", "2", "--keep-descendants", "--", "x"])
    assert seen == [False, True]


@windows_only
@pytest.mark.parametrize("script, disarmed", [([3], ["disarm", "close"]),
                                              ([KeyboardInterrupt, KeyboardInterrupt, 1],
                                               ["terminate", "close"])],
                         ids=["normal exit", "ended by a second Ctrl+C"])
def test_only_a_child_that_exits_on_its_own_disarms_the_job(wire, script, disarmed):
    calls = []

    class FakeJob:
        name = "Local\\fake"

        def start(self, argv, env, popen):
            return _Child(script)

        def disarm(self):
            calls.append("disarm")

        def terminate(self):
            calls.append("terminate")

        def close(self):
            calls.append("close")

    cores.run(["x"], want=2, make_job=lambda say: FakeJob(), keep_descendants=True,
              **wire["options"](FakeCounter(_grant(2))))
    assert calls == disarmed


@windows_only
def test_a_job_the_counter_cannot_open_is_said(wire):
    counter = FakeCounter(_grant(2, measured=False))
    with cores.lease(2, 1, "blind", job="Local\\x", **wire["options"](counter)) as granted:
        assert granted == 2
    assert wire["lines"] == ["2 of 16 for blind (asked 2, min 1; free 2, foreign 0.0); its load is "
                             "not measured (the counter could not open its job)"]


@windows_only
def test_the_lease_is_held_for_the_childs_whole_life(wire):
    counter = FakeCounter(_grant(4))
    with cores.lease(4, 1, "held", **wire["options"](counter)) as granted:
        assert granted == 4 and not counter.closed
    assert counter.closed


@windows_only
def test_a_queued_lease_says_it_waits_then_takes_the_grant(wire):
    counter = FakeCounter({"op": "queued", "ahead": 1, "free": 1, "total": 16}, None, None,
                          _grant(3))
    with cores.lease(4, 3, "waiter", wait_s=60, **wire["options"](counter)) as granted:
        assert granted == 3
    assert wire["lines"][0] == "waiting for 3 core(s) for waiter (free 1 of 16, 1 ahead), up to 60 s"
    assert len(wire["lines"]) == 2


def test_bounded_waiter_does_not_inherit_the_fifo_heads_patience():
    counter = FakeCounter({"op": "queued", "ahead_ms": 1_800_000}, None)
    limit = cores.DEFAULT_WAIT_S + cores.ANSWER_SLACK_S
    ticks = iter([0, limit])
    result = cores.negotiate(counter, 1, 1, "pytest", cores.DEFAULT_WAIT_S,
                             extend_wait=False, clock=lambda: next(ticks))
    assert result == (None, f"no grant within {limit:.0f} s")


def test_gate_times_ordinary_grants_from_the_counter(monkeypatch, capsys):
    monkeypatch.setenv("LLM_GATE_TIMINGS", "1")
    lines = []
    counter = FakeCounter({"op": "queued"}, _grant(1, waited_s=1.25))
    granted, _ = cores.negotiate(counter, 2, 1, "tail", 30, say=lines.append, slot="", run="")
    assert granted == 1
    timing = capsys.readouterr().err.strip()
    assert timing.startswith("cores: gate wait cores 1.25 ending ") and timing.endswith(" queued 1")


def test_short_waiter_stays_connected_for_the_fifo_head():
    counter = FakeCounter({"op": "queued", "ahead": 1, "ahead_ms": 90_000}, None,
                          _grant(1, forced=True, waited_s=90))
    lines = []
    ticks = iter([0, 89])
    granted, line = cores.negotiate(counter, 2, 1, "tail", 30, say=lines.append,
                                    slot="", run="",
                                    clock=lambda: next(ticks), sleep=lambda s: None)
    assert granted == 1 and line.startswith("waited 90 s")
    assert counter.sent[0]["wait_s"] == 30
    assert lines[0].endswith("1 ahead), up to 90 s")


@pytest.mark.parametrize("ahead_ms, budget", [
    (90_000, 90), (10_000, 30), (None, 30), ("90000", 30), (True, 30),
    (-1, 30), (float("inf"), 30), (float("nan"), 30), (86_400_001, 30), (10 ** 400, 30),
])
def test_queue_notice_bounds_a_hung_counter_once(ahead_ms, budget):
    counter = FakeCounter({"op": "queued", "ahead": 1, "ahead_ms": ahead_ms},
                          None, {"op": "queued", "ahead": 1, "ahead_ms": 120_000})
    limit = budget + cores.ANSWER_SLACK_S
    ticks = iter([0, limit - 1, limit])
    lines = []
    result = cores.negotiate(counter, 2, 1, "tail", 30, say=lines.append,
                             slot="", run="",
                             clock=lambda: next(ticks), sleep=lambda s: None)
    assert result == (None, f"no grant within {limit:.0f} s")
    assert len(lines) == 1 and lines[0].endswith(f"up to {budget} s")


@windows_only
def test_a_forced_grant_says_it_runs_over_the_free_cores(wire):
    """Over the FREE cores, not "the machine": 2 forced beside 1 free on 8 is
    an over-commit of the budget, which another run's load may explain."""
    counter = FakeCounter(_grant(2, total=8, free=1, forced=True, waited_s=300.2))
    with cores.lease(8, 2, "late", **wire["options"](counter)) as granted:
        assert granted == 2
    assert wire["lines"] == ["waited 300 s; late runs with its min 2 anyway, over the 1 free of 8"]


@windows_only
def test_a_failed_negotiation_closes_the_pipe_before_the_child_runs(wire):
    """A request the counter still queues would otherwise be granted LATE,
    holding cores for a run already going on without them."""
    counter = FakeCounter({"op": "error", "error": "bad-lease"})
    closed_at_start = []

    def popen(argv, **kwargs):
        closed_at_start.append(counter.closed)
        return _Child([0])

    assert cores.run(["x"], want=2, popen=popen, make_job=lambda say: None,
                     **wire["options"](counter)) == 0
    assert closed_at_start == [True]


class _Child:
    """A child whose `wait` raises or returns from a script, one per call."""

    def __init__(self, script):
        self.script = list(script)
        self.killed = 0

    def wait(self):
        step = self.script.pop(0)
        if step is KeyboardInterrupt:
            raise KeyboardInterrupt
        return step

    def kill(self):
        self.killed += 1


@windows_only
@pytest.mark.parametrize("mode", ["legacy", "nested", "direct", "disconnect"])
def test_only_direct_supported_runs_can_return_cores_before_interrupt(wire, monkeypatch, mode):
    from unittest.mock import Mock

    counter = FakeCounter(_grant(7, shrink=mode != "legacy"))
    monkeypatch.setenv(cores.SHRINK_ENV, "outer")
    if mode == "nested":
        monkeypatch.setenv(cores.LEASE_ENV, "7")
    job = Mock(name="job")
    job.name = "job"
    job.start.return_value = child = Mock()
    updates = iter([b"3", b"3\n", b"0\n", b"4\n", b"3\n", b"1\n"])
    interrupts = iter([KeyboardInterrupt, KeyboardInterrupt, 5])

    def wait(timeout=None):
        assert not counter.closed
        env = job.start.call_args.args[1]
        if mode in ("legacy", "nested"):
            assert cores.SHRINK_ENV not in env
        elif timeout is not None and (raw := next(updates, None)) is not None:
            cores.write_shrink(Path(env[cores.SHRINK_ENV]), raw)
            if mode == "disconnect":
                counter.send = Mock(side_effect=BrokenPipeError)
            raise cores.subprocess.TimeoutExpired("x", timeout)
        step = next(interrupts)
        if step is KeyboardInterrupt:
            raise KeyboardInterrupt
        return step

    child.wait.side_effect = wait
    assert cores.run(["x"], 7, allow_shrink=True, keep_descendants=True,
                     make_job=lambda say: job, **wire["options"](counter)) == 5
    job.terminate.assert_called_once()
    job.disarm.assert_not_called()
    job.close.assert_called_once()
    assert counter.closed == (mode != "nested")
    if mode in ("direct", "disconnect"):
        path = Path(job.start.call_args.args[1][cores.SHRINK_ENV])
        assert not path.exists()
        with pytest.raises(FileNotFoundError):
            cores.write_shrink(path, b"1\n")
    assert counter.sent[1:] == ([{"op": "shrink", "cores": n} for n in (3, 1)]
                                if mode == "direct" else [])


@windows_only
def test_ctrl_c_while_queued_starts_nothing_and_holds_nothing(wire):
    class Interrupting(FakeCounter):
        def poll(self):
            raise KeyboardInterrupt

    counter = Interrupting()
    started = []
    code = cores.run(["x"], want=2, popen=lambda *a, **k: started.append(a),
                     make_job=lambda say: None, **wire["options"](counter))
    assert code == cores.INTERRUPTED_EXIT and not started and counter.closed
    assert wire["lines"][-1] == "interrupted while waiting for cores; x did not start"


@windows_only
@pytest.mark.parametrize("refused", [False, True])
def test_repeated_ctrl_c_ends_the_child_before_the_lease_goes(wire, refused):
    """The first Ctrl+C is the child's; the second ends it; the wait goes on
    through a third, and the lease is returned only once the child is reaped."""
    from unittest.mock import Mock

    job = Mock()
    job.name = "refused"
    job.start.side_effect = OSError("assignment denied")
    counter = FakeCounter(dict(_grant(2), shrink=True))
    child = _Child([KeyboardInterrupt, KeyboardInterrupt, KeyboardInterrupt, 1])
    open_while_waiting = []
    original_wait = child.wait

    def wait():
        open_while_waiting.append(not counter.closed)
        return original_wait()

    child.wait = wait
    plain = Mock(return_value=child)
    code = cores.run(["x"], want=2, popen=plain, make_job=lambda say: job if refused else None,
                     allow_shrink=True, **wire["options"](counter))
    assert cores.SHRINK_ENV not in plain.call_args.kwargs["env"]
    if refused:
        job.close.assert_called_once()
        job.terminate.assert_not_called()
    assert code == 1 and child.killed == 1
    assert open_while_waiting == [True] * 4 and counter.closed


@windows_only
@pytest.mark.parametrize("answers, reason", [
    (({"op": "error", "error": "unknown-op", "got": "lease"},),
     "the counter refused the lease (unknown-op, lease)"),
    ((cores.Closed,), "the counter closed the connection without a grant (a build without leases?)"),
    (({"op": "grant", "cores": 0},), "unexpected answer from the counter: {'op': 'grant', 'cores': 0}"),
])
def test_an_old_or_refusing_counter_is_no_broker_and_one_line(wire, tmp_path, answers, reason):
    """A counter without `lease` (refusing by name, or a pre-v2 build cutting
    the pipe) leaves the child its own defaults: LLM_CORES stays unset."""
    counter = FakeCounter(*answers)
    seen = tmp_path / "seen"
    code = cores.run([sys.executable, "-c",
                      f"import os; open({str(seen)!r}, 'w').write(os.environ.get('{cores.LEASE_ENV}', 'unset'))"],
                     want=4, label="old", **wire["options"](counter))
    assert code == 0 and seen.read_text() == "unset"
    assert wire["lines"] == [f"no core broker ({reason}); old runs with its own defaults "
                             f"({os.cpu_count()} cores on this machine)"]


@windows_only
def test_a_hung_counter_costs_its_deadline_then_falls_back(wire, monkeypatch):
    clock = iter(range(0, 1000, 10))
    counter = FakeCounter()
    options = wire["options"](counter)
    monkeypatch.setattr(cores, "negotiate", lambda *a, **k: _negotiate(*a, **k, clock=lambda: next(clock),
                                                                         sleep=lambda s: None))
    with cores.lease(4, 1, "hung", wait_s=20, **options) as granted:
        assert granted is None
    assert wire["lines"][0].startswith(f"no core broker (no grant within {20 + cores.ANSWER_SLACK_S:.0f} s)")


_negotiate = cores.negotiate


def test_without_a_counter_the_run_goes_on_with_one_line(wire, monkeypatch, tmp_path):
    """Not built: `_open_or_start` complains once through the lease's sink,
    and that reason is the lease's one line."""
    monkeypatch.setattr(agent_counter, "_connect", lambda: None)
    monkeypatch.setattr(agent_counter, "counter_exes", lambda: [])
    monkeypatch.delenv(agent_counter.EXE_ENV, raising=False)
    lines = []
    with cores.lease(4, 1, "unbuilt", say=lines.append) as granted:
        assert granted is None
    if os.name == "nt":
        assert lines == [f"no core broker (no counter executable (the host policy names none)); "
                         f"unbuilt runs with its own defaults ({os.cpu_count()} cores on this machine)"]
    else:
        assert len(lines) == 1 and "Windows named pipe" in lines[0]


def test_a_disabled_counter_never_touches_the_wire(monkeypatch):
    monkeypatch.delenv(cores.LEASE_ENV, raising=False)
    monkeypatch.setenv(agent_counter.DISABLE_ENV, "0")

    def explode(complain):
        raise AssertionError("a disabled broker opened the pipe")

    lines = []
    with cores.lease(4, 1, "off", say=lines.append, connect=explode) as granted:
        assert granted is None
    assert len(lines) == 1 and lines[0].startswith("no core broker (")


@pytest.mark.parametrize("raw", ["²", "0", "-1", "+3", "1_2"])
def test_invalid_inherited_limit_is_ignored(monkeypatch, raw):
    monkeypatch.setenv(cores.LEASE_ENV, raw)
    assert cores._inherited() is None


def test_inherited_limit_beyond_int_digit_cap(monkeypatch):
    if not hasattr(sys, "set_int_max_str_digits"):
        pytest.skip("integer string length limit unavailable")
    previous = sys.get_int_max_str_digits()
    # Keep the input small even when the host raises or disables the limit.
    cap = sys.int_info.str_digits_check_threshold
    try:
        sys.set_int_max_str_digits(cap)
        raw = "9" * (cap + 1)
        with pytest.raises(ValueError):
            int(raw)
        monkeypatch.setenv(cores.LEASE_ENV, raw)
        assert cores._inherited() is None
    finally:
        sys.set_int_max_str_digits(previous)


def test_a_nested_run_takes_the_outer_lease_without_a_new_one(monkeypatch):
    monkeypatch.setenv(cores.LEASE_ENV, "3")

    def explode(complain):
        raise AssertionError("a nested lease asked the broker again")

    lines = []
    with cores.lease(8, 1, "inner", say=lines.append, connect=explode) as granted:
        assert granted == 3
    assert lines == ["inside a lease of 3: inner takes 3 of it without a new one "
                     "(inner runs side by side share it)"]
    # Side by side, each inner run is offered the same outer K: sharing it is
    # the caller's division (module docstring), and the line says so.
    with cores.lease(2, 1, "small", say=lines.append, connect=explode) as granted:
        assert granted == 2


@windows_only
def test_the_child_exit_code_is_forwarded_without_a_broker(monkeypatch):
    monkeypatch.delenv(cores.LEASE_ENV, raising=False)
    monkeypatch.setenv(agent_counter.DISABLE_ENV, "0")
    assert cores.run([sys.executable, "-c", "raise SystemExit(5)"], want=2, say=lambda line: None) == 5


def test_a_body_exception_propagates_and_still_returns_the_lease(wire):
    if os.name != "nt":
        pytest.skip("the broker speaks a Windows named pipe")
    counter = FakeCounter(_grant(2))
    with pytest.raises(RuntimeError):
        with cores.lease(2, 1, "boom", **wire["options"](counter)):
            raise RuntimeError("the body failed")
    assert counter.closed


class _Stdin:
    """A parent's end of the pipe: `read` records what holds at that moment,
    then reports end of file (or raises `error`)."""

    def __init__(self, counter, error=None):
        self.counter = counter
        self.error = error
        self.seen = []

    def read(self):
        self.seen.append({"open": not self.counter.closed,
                          "sigint_ignored": signal.getsignal(signal.SIGINT) is signal.SIG_IGN})
        if self.error is not None:
            raise self.error
        return b""


@windows_only
@pytest.mark.parametrize("error", [None, OSError("the parent's end broke")], ids=["eof", "broken pipe"])
def test_hold_answers_the_grant_and_keeps_it_until_stdin_ends(wire, error):
    counter = FakeCounter(_grant(3))
    stdin, stdout = _Stdin(counter, error), io.StringIO()
    before = signal.getsignal(signal.SIGINT)
    assert cores.hold(3, 2, "probe x", 60, stdin=stdin, stdout=stdout, **wire["options"](counter)) == 0
    assert stdout.getvalue() == f"{cores.LEASE_ENV}=3\n"
    assert counter.sent == [{"op": "lease", "want": 3, "min": 2, "label": "probe x", "wait_s": 60}]
    # Held through the read with Ctrl+C ignored; returned once stdin ended.
    assert stdin.seen == [{"open": True, "sigint_ignored": True}]
    assert counter.closed
    assert signal.getsignal(signal.SIGINT) is before
    assert wire["lines"] == ["3 of 16 for probe x (asked 3, min 2; free 3, foreign 0.0)"]


@windows_only
def test_hold_without_a_grant_answers_empty_and_still_waits_for_the_parent(wire):
    counter = FakeCounter({"op": "error", "error": "bad-lease"})
    stdin, stdout = _Stdin(counter), io.StringIO()
    assert cores.hold(2, 1, "p", 0, stdin=stdin, stdout=stdout, **wire["options"](counter)) == 0
    assert stdout.getvalue() == f"{cores.LEASE_ENV}=\n"
    assert len(stdin.seen) == 1
    assert wire["lines"][0].startswith("no core broker (the counter refused the lease (bad-lease))")


def _refusing(asked, code=9):
    """A host policy whose `no_broker` refuses with `code`, recording each ask."""
    def rule(reason, label):
        asked.append((reason, label))
        return code, f"refused {label}: {reason}"
    return host_policy.HostPolicy(no_broker=rule)


def _unreachable(complain):
    complain("nobody listens")
    return None


def test_a_host_refusal_raises_before_the_block_with_the_hosts_line(monkeypatch):
    monkeypatch.delenv(cores.LEASE_ENV, raising=False)
    monkeypatch.setenv(agent_counter.DISABLE_ENV, "1")
    asked, lines = [], []
    with host_policy.installed(_refusing(asked)):
        with pytest.raises(cores.NoBroker) as refused:
            with cores.lease(4, 1, "build", say=lines.append, connect=_unreachable):
                pytest.fail("a refused lease ran its block")
    reason = "nobody listens" if os.name == "nt" else "the broker speaks a Windows named pipe"
    assert refused.value.code == 9 and asked == [(reason, "build")]
    assert lines == [f"refused build: {reason}"], "the host's line replaces the fallback line"


def test_a_host_rule_that_lets_the_run_go_on_keeps_the_fallback(monkeypatch):
    monkeypatch.delenv(cores.LEASE_ENV, raising=False)
    monkeypatch.setenv(agent_counter.DISABLE_ENV, "0")
    asked, lines = [], []
    policy = host_policy.HostPolicy(no_broker=lambda reason, label: asked.append(reason))
    with host_policy.installed(policy):
        with cores.lease(4, 1, "off", say=lines.append, connect=_unreachable) as granted:
            assert granted is None
    assert len(asked) == 1 and len(lines) == 1 and lines[0].startswith("no core broker (")


@windows_only
@pytest.mark.parametrize("answers", [(_grant(2),), (None, _grant(1, forced=True, waited_s=300.0),)],
                         ids=["grant", "forced"])
def test_a_grant_late_or_forced_is_never_put_to_the_host(wire, answers):
    asked = []
    counter = FakeCounter(*answers)
    with host_policy.installed(_refusing(asked)):
        with cores.lease(4, 1, "g", **wire["options"](counter)) as granted:
            assert granted is not None
    assert asked == []


def test_an_outer_lease_is_never_put_to_the_host(monkeypatch):
    monkeypatch.setenv(cores.LEASE_ENV, "2")
    asked = []
    with host_policy.installed(_refusing(asked)):
        with cores.lease(4, 1, "inner", say=lambda line: None, connect=_unreachable) as granted:
            assert granted == 2
    assert asked == []


@windows_only
@pytest.mark.parametrize("answers", [({"op": "error", "error": "bad-lease"},), (cores.Closed,)],
                         ids=["refused", "closed"])
def test_a_refused_run_starts_nothing_and_exits_with_the_hosts_code(wire, answers):
    counter = FakeCounter(*answers)
    started = []
    with host_policy.installed(_refusing([], code=2)):
        code = cores.run(["x"], want=2, popen=lambda *a, **k: started.append(a),
                         make_job=lambda say: None, **wire["options"](counter))
    assert code == 2 and started == [] and counter.closed
    assert wire["lines"][0].startswith("refused x: ")


@windows_only
def test_a_refused_hold_answers_no_line_and_waits_for_nothing(wire):
    counter = FakeCounter({"op": "error", "error": "bad-lease"})
    stdin, stdout = _Stdin(counter), io.StringIO()
    with host_policy.installed(_refusing([], code=2)):
        assert cores.hold(2, 1, "p", 0, stdin=stdin, stdout=stdout, **wire["options"](counter)) == 2
    assert stdout.getvalue() == "" and stdin.seen == []


def test_the_command_line_hands_hold_its_ask(monkeypatch):
    seen = []
    monkeypatch.setattr(cores, "hold", lambda *a, **k: seen.append((a, k)) or 0)
    assert cores.main(["hold", "--want", "3"]) == 0
    assert cores.main(["hold", "--want", "3", "--min", "2", "--wait", "50", "--label", "probe x"]) == 0
    assert cores.main(["hold", "--want", "4", "--reserve", "--try"]) == 0
    assert cores.main(["hold", "--want", "2", "--run", "probe y"]) == 0
    assert cores.main(["hold", "--want", "6", "--min", "6", "--label", "suite", "--now"]) == 0
    plain = {"reserve": False, "try_only": False, "now": False, "run": None}
    assert seen == [((3, 1, "hold", cores.DEFAULT_WAIT_S), plain), ((3, 2, "probe x", 50.0), plain),
                    ((4, 1, "hold", cores.DEFAULT_WAIT_S), dict(plain, reserve=True, try_only=True)),
                    ((2, 1, "hold", cores.DEFAULT_WAIT_S), dict(plain, run="probe y")),
                    ((6, 6, "suite", cores.DEFAULT_WAIT_S), dict(plain, now=True))]


@windows_only
@pytest.mark.parametrize("answer, expected", [
    (_grant(6, now=True, forced=True, free=0, **{"try": True}), 6),
    (_grant(6, **{"try": True}), 6),
    (_grant(0, why="queue", ahead=1, **{"try": True}), None),
    ({"op": "queued", "ahead": 1}, None),
    (_grant(6, forced=True), 6),
], ids=["forced", "older-try-granted", "older-try-denied", "pre-try-queued", "pre-try-granted"])
def test_immediate_hold_accounts_for_its_full_minimum_or_reports_old_counter_fallback(wire, answer, expected):
    counter = FakeCounter(answer)
    stdin, stdout = _Stdin(counter), io.StringIO()
    with host_policy.installed(_refusing([])):
        assert cores.hold(6, 6, "suite", 300, now=True, stdin=stdin, stdout=stdout,
                          **wire["options"](counter)) == 0
    assert counter.sent == [{"op": "lease", "want": 6, "min": 6, "label": "suite", "wait_s": 0.0,
                             "now": True, "try": True}]
    assert stdout.getvalue() == f"{cores.LEASE_ENV}={expected or ''}\n"
    assert stdin.seen == [{"open": expected is not None, "sigint_ignored": True}]
    assert counter.closed
    if expected is None:
        assert wire["lines"] == ["the running counter predates --now; suite runs unleased "
                                 "and its load shows as foreign: rebuild AgentCounter and "
                                 "`AgentCounter --quit` the old one"]


@windows_only
def test_a_try_reserve_hold_asks_both_and_holds_the_echoed_grant(wire):
    counter = FakeCounter(_grant(5, reserve=True, **{"try": True}))
    stdin, stdout = _Stdin(counter), io.StringIO()
    assert cores.hold(5, 1, "measure w", 0, reserve=True, try_only=True, stdin=stdin, stdout=stdout,
                      **wire["options"](counter)) == 0
    assert counter.sent == [{"op": "lease", "want": 5, "min": 1, "label": "measure w", "wait_s": 0.0,
                             "reserve": True, "try": True}]
    assert stdout.getvalue() == f"{cores.LEASE_ENV}=5\n"
    assert stdin.seen == [{"open": True, "sigint_ignored": True}], "held until the parent's end"
    assert wire["lines"] == ["5 of 16 for measure w (asked 5, min 1; free 5, foreign 0.0); "
                             "a reserve: what runs inside it counts as foreign load"]


@windows_only
def test_a_try_the_counter_cannot_serve_now_is_no_lease_and_not_a_host_refusal(wire):
    """The broker was there and said no: the host's `no_broker` rule is for a
    missing broker, and a try that gets nothing is the plan, not a fault."""
    asked = []
    counter = FakeCounter({"op": "grant", "cores": 0, "try": True, "reserve": True, "why": "queue",
                           "ahead": 1, "free": 3, "total": 16, "foreign": 0.5})
    stdin, stdout = _Stdin(counter), io.StringIO()
    with host_policy.installed(_refusing(asked, code=2)):
        assert cores.hold(4, 1, "w", 0, reserve=True, try_only=True, stdin=stdin, stdout=stdout,
                          **wire["options"](counter)) == 0
    assert asked == [] and counter.closed
    assert stdout.getvalue() == f"{cores.LEASE_ENV}=\n"
    assert wire["lines"] == ["no cores now for w (queue: free 3 of 16, 1 waiting); a try is never queued"]


@windows_only
@pytest.mark.parametrize("flags, answers, missing", [
    # An old counter ignores `try` and queues the request behind a waiting head.
    ({"try_only": True}, ({"op": "queued", "ahead": 1, "free": 2, "total": 16},), "try"),
    # ... or, with nobody ahead and `wait_s` 0, grants it at once — forced if it does not fit.
    ({"try_only": True, "reserve": True}, (_grant(1, forced=True),), "reserve/try"),
    ({"reserve": True}, (_grant(4),), "reserve"),
], ids=["try-queued", "try-reserve-forced", "reserve-granted"])
def test_a_counter_that_predates_try_or_reserve_is_named_and_left_at_once(wire, flags, answers, missing):
    asked = []
    counter = FakeCounter(*answers)
    with host_policy.installed(_refusing(asked)):
        with cores.lease(4, 1, "w", 60, **flags, **wire["options"](counter)) as granted:
            assert granted is None
            assert counter.closed, "an ordinary lease the old counter granted or queued is returned"
    assert asked == []
    # A try never asks for patience, so an old counter cannot park it for long either.
    assert counter.sent[0]["wait_s"] == (0.0 if flags.get("try_only") else 60)
    assert wire["lines"] == [f"the running counter predates {missing} leases, so w takes no cores: "
                             f"rebuild AgentCounter and `AgentCounter --quit` the old one"]


def _budget(counter, cores_, change=True, handle=object()):
    out, lines = io.StringIO(), []
    code = cores.budget(cores_, change=change, connect=lambda: handle,
                        transport_of=lambda _: counter, say=lines.append, out=out)
    return code, out.getvalue(), lines


def test_a_budget_is_sent_and_its_answer_printed():
    counter = FakeCounter(None, {"op": "budget", "budget": 2, "total": 2, "machine": 16, "leased": 0})
    code, out, lines = _budget(counter, 2)
    assert (code, counter.sent, lines) == (0, [{"op": "budget", "cores": 2}], [])
    assert out == "budget: 2; leases share 2 of 16 cores, 0 leased now\n"
    assert counter.closed


def test_off_lifts_the_budget_as_null_and_a_bare_budget_only_asks():
    lifted = FakeCounter({"op": "budget", "budget": None, "total": 16, "machine": 16, "leased": 3})
    code, out, _ = _budget(lifted, None)
    assert code == 0 and lifted.sent == [{"op": "budget", "cores": None}]
    assert out.startswith("budget: none; leases share 16 of 16")
    asked = FakeCounter({"op": "budget", "budget": None, "total": 16, "machine": 16, "leased": 0})
    assert _budget(asked, None, change=False)[0] == 0 and asked.sent == [{"op": "budget"}]


def test_lifting_without_a_counter_is_no_budget_not_a_failure():
    code, out, _ = _budget(FakeCounter(), None, handle=None)
    assert code == 0 and out == "budget: none (no counter is running)\n"


@pytest.mark.parametrize("answer, said", [
    ({"op": "error", "error": "unknown-op", "got": "budget"}, "predates budgets"),
    ({"op": "error", "error": "bad-budget", "detail": "x"}, "refused the budget (bad-budget"),
    (cores.Closed, "budget failed"),
])
def test_a_counter_that_refuses_the_budget_fails_with_one_line(answer, said):
    code, out, lines = _budget(FakeCounter(answer), 2)
    assert code == 1 and out == "" and len(lines) == 1 and said in lines[0], lines


def test_the_command_line_hands_budget_its_figure(monkeypatch):
    seen = []
    monkeypatch.setattr(cores, "budget", lambda cores_, change=True: seen.append((cores_, change)) or 0)
    assert cores.main(["budget", "2"]) == 0
    assert cores.main(["budget", "off"]) == 0
    assert cores.main(["budget"]) == 0
    assert seen == [(2, True), (None, True), (None, False)]


@pytest.mark.parametrize("argv", [
    ["budget", "0"],
    ["budget", "two"],
    ["run", "--want", "0", "--", "x"],
    ["run", "--want", "2", "--min", "3", "--", "x"],
    ["run", "--want", "2"],
    ["hold", "--want", "0"],
    ["hold", "--want", "2", "--min", "3"],
    ["hold", "--want", "2", "--wait", "-1"],
    ["hold", "--want", "2", "--now", "--try"],
    ["hold", "--want", "2", "--now", "--reserve"],
])
def test_the_command_line_refuses_an_impossible_lease(argv, capsys):
    with pytest.raises(SystemExit) as exit_:
        cores.main(argv)
    assert exit_.value.code == 2


# --- run labels: which slot, which run (cosmetic: allocation ignores them) ---

_STARTED = 1764590000.5


def _labelled_env(monkeypatch, slot="wt4", run="mutations core", started=str(_STARTED)):
    monkeypatch.setenv(cores.SLOT_ENV, slot)
    monkeypatch.setenv(cores.RUN_ENV, run)
    monkeypatch.setenv(cores.RUN_STARTED_ENV, started)


@windows_only
def test_a_lease_carries_the_environments_labels_and_an_echo_keeps_it_quiet(wire, monkeypatch):
    _labelled_env(monkeypatch)
    counter = FakeCounter(_grant(2, slot="wt4", run="mutations core"))
    with cores.lease(2, 1, "build", 60, **wire["options"](counter)) as granted:
        assert granted == 2
    assert counter.sent == [{"op": "lease", "want": 2, "min": 1, "label": "build", "wait_s": 60,
                             "slot": "wt4", "run": "mutations core", "run_started": _STARTED}]
    assert wire["lines"] == ["2 of 16 for build (asked 2, min 1; free 2, foreign 0.0)"]


@windows_only
@pytest.mark.parametrize("answers", [(_grant(3),),
                                     ({"op": "queued", "ahead": 0, "free": 1, "total": 16}, _grant(3))],
                         ids=["granted", "queued"])
def test_a_counter_that_drops_the_labels_is_named_once_and_the_lease_kept(wire, answers):
    counter = FakeCounter(*answers)
    with cores.lease(3, 1, "b", 60, slot="wt1", run="selftest", **wire["options"](counter)) as granted:
        assert granted == 3 and not counter.closed, "a missing label echo must not cost the lease"
    assert wire["lines"].count(cores.PREDATES_LABELS) == 1
    assert wire["lines"][-1].startswith("3 of 16 for b")
    assert {key: counter.sent[0].get(key) for key in ("slot", "run")} == {"slot": "wt1", "run": "selftest"}


@windows_only
def test_hold_and_run_hand_their_run_to_the_lease(wire):
    counter = FakeCounter(_grant(1, run="probe x"))
    stdin, stdout = _Stdin(counter), io.StringIO()
    assert cores.hold(1, 1, "p", 0, run="probe x", stdin=stdin, stdout=stdout,
                      **wire["options"](counter)) == 0
    assert counter.sent[0]["run"] == "probe x" and cores.PREDATES_LABELS not in wire["lines"]
    ran = FakeCounter(_grant(1, run="suite"))
    assert cores.run(["x"], want=1, run="suite", popen=lambda argv, env: _Child([0]),
                     make_job=lambda say: None, **wire["options"](ran)) == 0
    assert ran.sent[0]["run"] == "suite"


@windows_only
def test_run_hands_its_explicit_run_and_start_to_the_child(wire, monkeypatch):
    _labelled_env(monkeypatch, run="stale outer")
    monkeypatch.setenv(cores.RUN_PID_ENV, "4242")
    seen = []

    def popen(argv, env):
        seen.append(env)
        return _Child([0])

    counter = FakeCounter(_grant(1, run="suite"))
    assert cores.run(["x"], want=1, run="suite", popen=popen, make_job=lambda say: None,
                     **wire["options"](counter)) == 0
    started = counter.sent[0]["run_started"]
    assert started > _STARTED, "a new run starts now, not at the outer run's start"
    assert seen[0][cores.RUN_ENV] == "suite"
    assert float(seen[0][cores.RUN_STARTED_ENV]) == pytest.approx(started, abs=1e-3)
    assert seen[0][cores.RUN_PID_ENV] == str(os.getpid()), "a new run's owner is the wrapper"
    assert counter.sent[0]["run_pid"] == os.getpid(), "and the wrapper's own lease names it"
    # The environment's own run keeps its start and owner; an explicit "" names none.
    same = FakeCounter(_grant(1, run="stale outer"))
    assert cores.run(["x"], want=1, run="stale outer", popen=popen, make_job=lambda say: None,
                     **wire["options"](same)) == 0
    assert same.sent[0]["run_started"] == _STARTED and same.sent[0]["run_pid"] == 4242
    assert seen[1][cores.RUN_STARTED_ENV] == f"{_STARTED:.3f}"
    assert seen[1][cores.RUN_PID_ENV] == "4242"
    none = FakeCounter(_grant(1))
    assert cores.run(["x"], want=1, run="", popen=popen, make_job=lambda say: None,
                     **wire["options"](none)) == 0
    assert not {cores.RUN_ENV, cores.RUN_STARTED_ENV, cores.RUN_PID_ENV} & set(seen[2])


def test_labels_are_clipped_or_left_out_never_sent_bad():
    env = {cores.SLOT_ENV: "  ", cores.RUN_ENV: "r" * 200, cores.RUN_STARTED_ENV: "soon"}
    assert cores.run_labels(env=env) == {"run": "r" * cores.MAX_RUN_CHARS}
    env = {cores.SLOT_ENV: "wt2", cores.RUN_ENV: "outer", cores.RUN_STARTED_ENV: "12.5"}
    assert cores.run_labels(env=env) == {"slot": "wt2", "run": "outer", "run_started": 12.5}
    # Another run's start is not this run's; an explicit "" names none.
    assert cores.run_labels(run="other", env=env) == {"slot": "wt2", "run": "other"}
    assert cores.run_labels(slot="", run="", env=env) == {}
    assert cores.run_labels(run="x", run_started=float("nan"), env={}) == {"run": "x"}
    # The broker refuses (and the lease is lost) outside 0..MAX_EPOCH_S: never sent.
    for bad in (-1.0, cores.MAX_EPOCH_S * 10, float("inf"), 10 ** 400):
        assert cores.run_labels(run="x", run_started=bad, env={}) == {"run": "x"}
    assert cores.run_labels(run="x", run_started=cores.MAX_EPOCH_S, env={})["run_started"] == 1e11
    long_slot = cores.run_labels(slot="  " + "s" * 40 + "  ", env={})["slot"]
    assert long_slot == "s" * cores.MAX_SLOT_CHARS
    # The owner's pid, like the start, is the environment's run's only, and
    # one the broker would refuse (0, past 32 bits, not a number) is never sent.
    env = {cores.RUN_ENV: "outer", cores.RUN_PID_ENV: " 4242 "}
    assert cores.run_labels(env=env) == {"run": "outer", "run_pid": 4242}
    assert cores.run_labels(run="other", env=env) == {"run": "other"}
    for bad in ("0", "-3", str(cores.MAX_PID + 1), "x", "1.5"):
        assert cores.run_labels(env={cores.RUN_ENV: "r", cores.RUN_PID_ENV: bad}) == {"run": "r"}
    assert cores.run_labels(env={cores.RUN_ENV: "r", cores.RUN_PID_ENV: str(cores.MAX_PID)})[
        "run_pid"] == cores.MAX_PID
    assert cores.run_labels(run="other", run_pid=77, env=env)["run_pid"] == 77, "given, it is sent"


def test_the_outer_labelled_run_wins_and_each_block_restores():
    env = {cores.RUN_STARTED_ENV: "5"}  # a stale start without a run is restored, not trusted
    named = {cores.RUN_ENV: "mutations core", cores.RUN_STARTED_ENV: "100.000",
             cores.RUN_PID_ENV: str(os.getpid())}
    with cores.labelled_run("mutations core", env=env, clock=lambda: 100.0) as outer:
        assert outer == "mutations core"
        assert env == named, "the run, its start and its owner: this process"
        with cores.labelled_run("unit_tests", env=env, clock=lambda: 200.0) as inner:
            assert inner == "mutations core", "the outer run wins"
            assert env == named
        assert env[cores.RUN_ENV] == "mutations core"
    assert env == {cores.RUN_STARTED_ENV: "5"}
    with pytest.raises(RuntimeError):
        with cores.labelled_run("boom", env=env):
            raise RuntimeError
    assert env == {cores.RUN_STARTED_ENV: "5"}
    with cores.labelled_run("  ", env=env) as nothing:
        assert nothing is None and cores.RUN_ENV not in env


def test_labelled_run_defaults_to_this_process_environment(monkeypatch):
    monkeypatch.delenv(cores.RUN_ENV, raising=False)
    with cores.labelled_run("selftest physics"):
        assert os.environ[cores.RUN_ENV] == "selftest physics"
        assert cores.run_labels(slot="")["run_started"] > 0
    assert cores.RUN_ENV not in os.environ


# --- progress: one short report, never a failure of the run that sends it ---

def _progress(monkeypatch, counter, *args, handle=object(), **kwargs):
    monkeypatch.setattr(cores, "_progress_said", set())
    for name in (cores.SLOT_ENV, cores.RUN_ENV, cores.RUN_STARTED_ENV, cores.RUN_PID_ENV):
        monkeypatch.delenv(name, raising=False)
    lines, ticks = [], iter(range(1_000_000))
    code = cores.progress(*args, connect=lambda: handle, transport_of=lambda _: counter,
                          say=lines.append, clock=lambda: next(ticks) * 0.01, sleep=lambda s: None,
                          **kwargs)
    return code, lines


def test_a_progress_report_is_sent_and_answered(monkeypatch):
    counter = FakeCounter(None, {"op": "progress", "run": "mutations core", "slot": "wt4",
                                 "done": 37, "total": 148})
    code, lines = _progress(monkeypatch, counter, "mutations core", 37, 148, slot="wt4",
                            run_started=_STARTED)
    assert (code, lines) == (0, [])
    assert counter.sent == [{"op": "progress", "run": "mutations core", "slot": "wt4", "done": 37,
                             "total": 148, "run_started": _STARTED}]
    assert counter.closed


def test_a_counter_that_predates_progress_is_said_once_per_process(monkeypatch):
    monkeypatch.setattr(cores, "_progress_said", set())
    lines = []
    for _ in range(3):
        old = FakeCounter({"op": "error", "error": "unknown-op", "got": "progress"})
        assert cores.progress("r", 1, 2, connect=lambda: object(), transport_of=lambda _: old,
                              say=lines.append) == 1
    assert lines == [cores.PREDATES_PROGRESS]


@pytest.mark.parametrize("answers, said", [
    ((), "did not answer"),
    (({"op": "error", "error": "bad-progress", "detail": "done > total"},), "refused the progress"),
    ((cores.Closed,), "progress not reported (Closed"),
], ids=["silent", "refused", "closed"])
def test_a_progress_report_that_fails_returns_1_with_one_line_and_never_raises(monkeypatch, answers, said):
    code, lines = _progress(monkeypatch, FakeCounter(*answers), "r", 0, 1)
    assert code == 1 and len(lines) == 1 and said in lines[0], lines


def test_progress_without_a_counter_is_silent_and_never_starts_one(monkeypatch):
    code, lines = _progress(monkeypatch, FakeCounter(), "r", 1, 1, handle=None)
    assert (code, lines) == (1, [])

    def explode(*a, **k):
        raise AssertionError("progress started a counter")

    monkeypatch.setattr(agent_counter, "_open_or_start", explode)
    monkeypatch.setattr(agent_counter, "_connect", lambda: None)
    monkeypatch.setenv(agent_counter.DISABLE_ENV, "1")
    assert cores.progress("r", 1, 1, say=lines.append) == 1 and lines == []

    def broken():
        raise OSError("pipe broke")

    monkeypatch.setattr(agent_counter, "_connect", broken)
    assert cores.progress("r", 1, 1, say=lines.append, connect=broken) == 1
    assert len(lines) == 1 and "pipe broke" in lines[0]


@pytest.mark.parametrize("args", [(None, 1, 2), ("r", 3, 2), ("r", 0, 0), ("r", -1, 2), ("r", True, 2)])
def test_a_progress_report_without_a_run_or_with_bad_counts_is_not_sent(monkeypatch, args):
    counter = FakeCounter()
    code, lines = _progress(monkeypatch, counter, *args)
    assert code == 1 and counter.sent == [] and len(lines) == 1


def test_the_command_line_hands_progress_and_run_their_labels(monkeypatch):
    seen = []
    monkeypatch.setattr(cores, "progress", lambda *a, **k: seen.append((a, k)) or 0)
    monkeypatch.setattr(cores, "run", lambda *a, **k: seen.append(k["run"]) or 0)
    assert cores.main(["progress", "--run", "mutations core", "--done", "3", "--total", "9"]) == 0
    assert cores.main(["progress", "--done", "0", "--total", "1", "--slot", "wt2"]) == 0
    assert cores.main(["run", "--want", "1", "--run", "suite", "--", "x"]) == 0
    assert seen == [(("mutations core", 3, 9), {"slot": None}), ((None, 0, 1), {"slot": "wt2"}), "suite"]


# --- status --table: the badge popup's text, verbatim ---

def _status(counter, table, handle=object()):
    out, lines = io.StringIO(), []
    code = cores.status(table, connect=lambda: handle, transport_of=lambda _: counter,
                        say=lines.append, out=out)
    return code, out.getvalue(), lines


def test_status_table_prints_the_counters_table_verbatim():
    table = "slot  run             done\nwt4   mutations core  37/148\n"
    counter = FakeCounter({"op": "status", "cores": {"total": 16, "table": table}})
    assert _status(counter, True) == (0, table, [])
    assert counter.sent == [{"op": "status"}] and counter.closed
    code, out, _ = _status(FakeCounter({"op": "status", "cores": {"total": 16, "table": table}}), False)
    assert code == 0 and '"total": 16' in out


def test_status_table_from_a_counter_that_predates_it_is_one_line_and_exit_1():
    code, out, lines = _status(FakeCounter({"op": "status", "cores": {"total": 16}}), True)
    assert (code, out) == (1, "")
    assert lines == ["the running counter predates the table: rebuild AgentCounter"]
    assert _status(FakeCounter(), True, handle=None)[0] == 1


def test_the_command_line_asks_for_the_table(monkeypatch):
    seen = []
    monkeypatch.setattr(cores, "status", lambda table=False: seen.append(table) or 0)
    assert cores.main(["status"]) == 0 and cores.main(["status", "--table"]) == 0
    assert seen == [False, True]


# --- log --tail: the counter's event log, read back without a counter ---

EVENT_LOG_CPP = REGISTRY_CPP.with_name("EventLog.cpp")


def test_the_log_path_is_spelled_the_same_in_both_halves():
    """A disagreement is silent: `log` would report "no log yet" forever."""
    source = EVENT_LOG_CPP.read_text(encoding="utf-8")
    assert f'"/{cores.LOG_DIR_NAME}/{cores.LOG_FILE_NAME}"' in source
    assert f'QStringLiteral("{cores.LOG_BACKUP_SUFFIX}")' in source
    assert cores.log_path({"LOCALAPPDATA": r"C:\Users\x\AppData\Local"}) == Path(
        r"C:\Users\x\AppData\Local", "agent-counter", "agent-counter.log")
    assert cores.log_path({}) is None


def _log_tail(tail, path):
    out, lines = io.StringIO(), []
    code = cores.log_tail(tail, path=path, say=lines.append, out=out)
    return code, out.getvalue().splitlines(), lines


def test_the_log_tail_reads_into_the_backup_when_the_file_is_short(tmp_path):
    path = tmp_path / "agent-counter.log"
    path.with_name("agent-counter.log.1").write_text("".join(f"old {i}\n" for i in range(5)), encoding="utf-8")
    path.write_text("new 0\nnew 1\n", encoding="utf-8")
    assert _log_tail(3, path) == (0, ["old 4", "new 0", "new 1"], [])
    assert _log_tail(1, path) == (0, ["new 1"], [])
    assert _log_tail(0, path)[1] == [f"old {i}" for i in range(5)] + ["new 0", "new 1"]


def test_the_log_tail_of_a_just_rotated_log_reads_the_backup_alone(tmp_path):
    path = tmp_path / "agent-counter.log"
    path.with_name("agent-counter.log.1").write_text("only\n", encoding="utf-8")
    assert _log_tail(10, path) == (0, ["only"], [])


def test_no_log_yet_is_one_line_and_exit_1(tmp_path):
    code, out, lines = _log_tail(10, tmp_path / "agent-counter.log")
    assert (code, out) == (1, []) and len(lines) == 1 and "no event log yet" in lines[0]


def test_the_command_line_hands_log_its_tail_and_prints_the_path(monkeypatch, tmp_path, capsys):
    seen = []
    monkeypatch.setattr(cores, "log_tail", lambda tail: seen.append(tail) or 0)
    assert cores.main(["log"]) == 0 and cores.main(["log", "--tail", "5"]) == 0
    assert seen == [cores.DEFAULT_LOG_TAIL, 5]
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert cores.main(["log", "--path"]) == 0
    assert capsys.readouterr().out.strip() == str(tmp_path / "agent-counter" / "agent-counter.log")
    with pytest.raises(SystemExit):
        cores.main(["log", "--tail", "-1"])


@pytest.mark.parametrize("first_rotation", [True, False])
def test_a_rotation_between_the_tails_two_opens_loses_no_file(tmp_path, first_rotation):
    """The counter rotates while `log` opens its two files: the lines of the
    file that was current must still be printed, once, in order — also on
    the first rotation, when there was no backup to open before it."""
    path = tmp_path / "agent-counter.log"
    backup = path.with_name("agent-counter.log.1")
    if not first_rotation:
        backup.write_bytes(b"older\n")
    path.write_bytes(b"old 0\nold 1\n")
    calls = []

    def rotating_opener(file):
        opened = cores.open_log_shared(file)
        if not calls:  # the counter rotates right after the first open
            os.replace(path, backup)
            path.write_bytes(b"new 0\n")
        calls.append(file)
        return opened

    out, said = io.StringIO(), []
    assert cores.log_tail(0, path=path, say=said.append, out=out, opener=rotating_opener) == 0
    assert out.getvalue().splitlines() == ["old 0", "old 1", "new 0"] and said == []


@windows_only
def test_the_tails_reader_does_not_hold_off_a_rotation(tmp_path):
    """Python's `open` shares no delete: the counter's rename would fail for
    as long as `log` reads (`EventLog.cpp` then appends past its cap)."""
    path = tmp_path / "agent-counter.log"
    path.write_bytes(b"held\n")
    reader = cores.open_log_shared(path)
    try:
        os.replace(path, path.with_name("agent-counter.log.1"))
        assert reader.read() == b"held\n"
    finally:
        reader.close()
    assert cores.open_log_shared(path) is None


def test_the_tail_prints_what_the_console_cannot_spell_replaced(tmp_path):
    path = tmp_path / "agent-counter.log"
    path.write_bytes('ask label="\u0441\u0431\u043e\u0440\u043a\u0430"\n'.encode("utf-8") + b"\xff\n")
    raw = io.BytesIO()
    out = io.TextIOWrapper(raw, encoding="cp1252", errors="strict")
    assert cores.log_tail(0, path=path, say=pytest.fail, out=out) == 0
    assert raw.getvalue().decode("cp1252").splitlines() == ['ask label="??????"', "?"]


def test_a_run_without_a_label_is_named_by_its_executable_never_its_arguments(monkeypatch):
    """The label lands on disk in the counter's event log: `--token SECRET`
    must not."""
    seen = []

    @contextmanager
    def fake_lease(want, minimum, label, wait_s, **options):
        seen.append(label)
        yield 1

    def no_start(argv, env):
        raise OSError("not started")

    monkeypatch.setattr(cores, "lease", fake_lease)
    command = [str(Path("C:/tools/deploy.exe")), "--token", "SECRET"]
    assert cores.run(command, want=1, popen=no_start, make_job=lambda say: None, say=lambda line: None) == 127
    assert cores.run(command, want=1, label="deploy prod", popen=no_start, make_job=lambda say: None,
                     say=lambda line: None) == 127
    assert seen == ["deploy.exe", "deploy prod"]
