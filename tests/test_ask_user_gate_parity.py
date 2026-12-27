"""The ask-user-gate plugin's two implementations must not drift apart.

Until this file existed, `cpp/parity_check.py` was named in a README and run by
whoever remembered. That is a convention, not a mechanism: the live gate on a
machine that opted into the binary is a gitignored `.exe`, so editing
`hooks/ask_user_gate.py` leaves a stale binary guarding the session and nothing
says so -- not `git status`, not a test run. Here, a `pytest` does.

The parity case is skipped where the binary was never built, which is every CI
runner and every fresh clone. A binary older than its source FAILS it instead:
parity_check refuses to compare yesterday's port (newer_sources there). The
script's own `--self-test` is not skipped: it needs nothing but the checkout,
and it is the half that every plugin install actually runs.
"""

import argparse
import errno
import importlib.util
import json
import os
import re
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

PLUGIN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "claude-plugin", "ask-user-gate")
SCRIPT = os.path.join(PLUGIN, "hooks", "ask_user_gate.py")
PARITY = os.path.join(PLUGIN, "cpp", "parity_check.py")
BINARY = os.path.join(PLUGIN, "hooks",
                      "ask_user_gate.exe" if os.name == "nt" else "ask_user_gate")


# _run's timeouts, so a hang fails the test that hung instead of the whole
# suite. One launch of the script: `--self-test` 0.8 s alone, and the slowest
# single launch inside two concurrent parity runs 12.1 s and 15.0 s (measured
# 2026-09-29, parity_check.LAUNCH_TIMEOUT). The whole parity_check: 62.8 s
# alone, 108 s and 120 s beside a second run (2026-09-29, 8 jobs); at
# PARITY_JOBS=1 it took 506-772 s beside a second suite (2026-09-28).
SHORT_TIMEOUT = 60
PARITY_TIMEOUT = 1800


def _run(argv, timeout=SHORT_TIMEOUT):
    # stdin closed, not pytest's: whatever this starts never waits on a payload.
    return subprocess.run([sys.executable] + argv, capture_output=True,
                          stdin=subprocess.DEVNULL, text=True, encoding="utf-8",
                          errors="replace", timeout=timeout)


def test_reference_self_test():
    """The scanner, the wiring and both branches of the path resolver."""
    result = _run([SCRIPT, "--self-test"])
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.fixture(params=[
    [sys.executable, SCRIPT],
    pytest.param([BINARY], marks=pytest.mark.skipif(
        not os.path.isfile(BINARY), reason="native hook has not been built")),
], ids=["python", "native"])
def content_program(request):
    return request.param


@pytest.fixture
def content_hook(content_program, tmp_path, monkeypatch):
    if os.name != "nt":
        pytest.skip("Windows PowerShell defaults to ANSI")
    # The shell is discovered, never launched. Control the executable search
    # independently of which PowerShell versions the test machine has installed.
    (tmp_path / "powershell.exe").touch()
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.delenv("CLAUDE_AGENT_REVIEW_GATE", raising=False)

    def run(command, tool="PowerShell", malformed=False):
        payload = {"tool_name": tool, "cwd": str(tmp_path), "tool_input": {"command": command},
                   "unused": "unused-value"}
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if malformed:
            raw = raw.replace(b"unused-value", b"\xff")
        result = subprocess.run(content_program, input=raw, capture_output=True,
                                timeout=SHORT_TIMEOUT)
        assert result.returncode == 0, result.stderr
        if not result.stdout:
            return None
        decision = json.loads(result.stdout)["hookSpecificOutput"]
        assert decision["hookEventName"] == "PreToolUse"
        assert decision["permissionDecision"] == "deny"
        return decision["permissionDecisionReason"]

    return run


@pytest.mark.parametrize("tool, command, data, denied", [
    ("PowerShell", "Get-Content note.md", "текст".encode(), True),
    ("PowerShell", "GC -Raw -LiteralPath 'note.md'", b"\xc3\xa9", True),
    ("PowerShell", 'CAT "note.md"', b"\x80", True),
    ("PowerShell", "type note.md", b"\xff", True),
    ("PowerShell", "gc note.md -Encoding utf8", b"\xc3\xa9", False),
    ("PowerShell", "gc note.md", b"plain", False),
    ("PowerShell", "gc note.md", b"\xef\xbb\xbf\xc3\xa9", False),
    ("PowerShell", "gc note.md", b"\xff\xfe\xe9\x00", False),
    ("PowerShell", "gc note.md", b"\xfe\xff\x00\xe9", False),
    ("PowerShell", "gc note.md", b"\xff\xfe\x00\x00\xe9\x00\x00\x00", False),
    ("PowerShell", "gc note.md", b"\x00\x00\xfe\xff\x00\x00\x00\xe9", False),
    ("PowerShell", "gc note.md # comment", b"\xc3\xa9", False),
    ("PowerShell", "gc missing.md", None, False),
    ("Bash", "cat note.md", b"\xc3\xa9", False),
    ("PowerShell", "gc note.md", b"a" * 4095 + b"\x80", True),
    ("PowerShell", "gc note.md", b"a" * 4096 + b"\x80", False),
], ids=["cyrillic", "literal", "cat", "type", "encoding", "ascii", "utf8-bom",
        "utf16-le", "utf16-be", "utf32-le", "utf32-be", "unparsed", "missing", "bash",
        "byte-4095", "byte-4096"])
def test_content_encoding(content_hook, tool, command, data, denied, tmp_path):
    if data is not None:
        (tmp_path / "note.md").write_bytes(data)
    reason = content_hook(command, tool)
    assert bool(reason) == denied, reason


@pytest.mark.parametrize("command, filename, denied", [
    ("Get-Content -Path note.md", "note.md", True),
    ("gc note.md -Raw", "note.md", True),
    ("Get-Content note.md -TotalCount 2", "note.md", True),
    ("Get-Content note.md -Tail 2", "note.md", True),
    ("Get-Content note.md -Head 2", "note.md", True),
    ("gc note.md | Select-Object -First 2", "note.md", True),
    ("gc note.md | Select-Object -Last 2", "note.md", True),
    ("gc note.md -TotalCount 0", "note.md", False),
    ("gc note.md -Head 0", "note.md", False),
    ("gc note.md -Tail 00", "note.md", False),
    ("gc note.md -Head 2 | Select-Object -First 0", "note.md", False),
    ("gc note.md | Select-Object -Last 0", "note.md", False),
    ("gc note.md -Head 01", "note.md", True),
    ("gc note.md | Select-Object -First 2 | Out-String", "note.md", False),
    ("gc note.md\r\n", "note.md", True),
    ("gc заметки.md", "заметки.md", True),
    ('gc "{path}"', "note.md", True),
    ("gc {drive}note.md", "note.md", True),
    ("gc {other_drive}note.md", "note.md", False),
    ("gc 'can’t.md'", "can’t.md", False),
], ids=["path", "raw", "total-count", "tail", "head", "select-first", "select-last",
        "zero-total", "zero-head", "zero-tail", "zero-first", "zero-last", "positive-leading-zero",
        "extra-pipe", "newline", "raw-unicode", "absolute", "drive-relative", "other-drive", "smart-quote"])
def test_content_commands(content_hook, command, filename, denied, tmp_path):
    path = tmp_path / filename
    path.write_bytes(b"\x80")
    other_drive = "Y:" if path.drive.upper() == "Z:" else "Z:"
    reason = content_hook(command.format(path=path, drive=path.drive, other_drive=other_drive))
    assert bool(reason) == denied, reason


def test_content_shell_selection(content_hook, tmp_path):
    (tmp_path / "note.md").write_bytes("текст".encode())
    assert content_hook("gc note.md")
    (tmp_path / "pwsh.exe").touch()
    assert content_hook("gc note.md") is None


def test_content_uncertain_pwsh_status(content_hook, tmp_path, monkeypatch):
    (tmp_path / "note.md").write_bytes(b"\x80")
    # The second pwsh.exe query reports ERROR_INVALID_NAME even though
    # the first directory already supplied powershell.exe.
    monkeypatch.setenv("PATH", os.pathsep.join((str(tmp_path), str(tmp_path / "bad<name"))))
    assert content_hook("gc note.md") is None


def test_content_unknown_shell(content_hook, tmp_path):
    (tmp_path / "powershell.exe").unlink()
    (tmp_path / "note.md").write_bytes(b"\x80")
    assert content_hook("gc note.md") is None


def test_content_malformed_input(content_hook, tmp_path, monkeypatch):
    # A locale decoder would accept 0xff, even in an unused JSON field.
    monkeypatch.setenv("PYTHONIOENCODING", "cp1251")
    (tmp_path / "note.md").write_bytes(b"\x80")
    assert content_hook("gc note.md", malformed=True) is None


@pytest.mark.parametrize("review", [False, True], ids=["interactive", "review"])
def test_content_deny_reason(content_hook, content_program, tmp_path, monkeypatch, review):
    (tmp_path / "note.md").write_bytes("résumé".encode("utf-16-le"))
    reason = (f"Blocked by {content_program[-1]}: Non-ASCII file read without -Encoding "
              "(Windows PowerShell decodes it as ANSI): use the Read tool.")
    if review:
        monkeypatch.setenv("CLAUDE_AGENT_REVIEW_GATE", "1")
    else:
        reason += ("\n\nIf you want this exact command anyway, add the marker `allowAskUser` to it "
                   "(e.g. append ` # allowAskUser`) and it will be passed through unchanged.")
    assert content_hook("gc note.md") == reason


@pytest.mark.skipif(os.name != "nt", reason="Win32 drive classification")
@pytest.mark.parametrize("cwd, drive_queries", [
    (r"\\offline\share", []),
    (r"\\?\UNC\offline\share", []),
    (r"X:\offline", ["X:\\"]),
], ids=["unc", "extended-unc", "mapped"])
def test_content_remote_skips_file_status(cwd, drive_queries, monkeypatch):
    gate = _gate_module()
    queries = []
    file_checks = []

    def remote(root):
        queries.append(root)
        return 4  # DRIVE_REMOTE

    def missing(path):
        file_checks.append(path)
        return False

    monkeypatch.setattr(gate, "_CALLER_CWD", cwd)
    monkeypatch.setattr(gate, "drive_type", remote)
    monkeypatch.setattr(os.path, "isfile", missing)
    # Synchronous here so a failure in the probe reaches the test.
    monkeypatch.setattr(gate, "probe_with_deadline", gate.file_needs_encoding)
    # Even looking up an unrelated remedy under the hook cwd would access the share.
    monkeypatch.setattr(gate, "tool_path", lambda *args: pytest.fail("unexpected tool path lookup"))
    assert gate.scan("gc note.md", "powershell") == []
    assert queries == drive_queries
    assert file_checks == []


def test_content_probe_deadline(content_hook, tmp_path):
    import ctypes
    import _overlapped
    import _winapi

    path = tmp_path / "note.md"
    path.write_bytes(b"\x80")
    assert content_hook("gc note.md")
    # A batch oplock holds a competing open pending until the owner acknowledges
    # the break or closes its handle. Keep it open past the child process exit.
    handle = _winapi.CreateFile(str(path), _winapi.GENERIC_READ, 7, 0, _winapi.OPEN_EXISTING,
                                _winapi.FILE_FLAG_OVERLAPPED, 0)
    overlap = _overlapped.Overlapped()
    try:
        returned = ctypes.c_ulong()
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        ok = kernel.DeviceIoControl(ctypes.c_void_p(handle), 0x90008, None, 0, None, 0,
                                    ctypes.byref(returned), ctypes.c_void_p(overlap.address))
        assert not ok and ctypes.get_last_error() == 997  # ERROR_IO_PENDING
        assert _winapi.WaitForSingleObject(overlap.event, 0) == _winapi.WAIT_TIMEOUT
        assert content_hook("gc note.md") is None
        assert _winapi.WaitForSingleObject(overlap.event, 0) == _winapi.WAIT_OBJECT_0
    finally:
        _winapi.CloseHandle(handle)


def test_reference_check_file_it_cannot_read_says_so(tmp_path):
    """The message, and no traceback; the exit code is an ARGV_CASES row."""
    result = _run([SCRIPT, "--check-file", str(tmp_path / "missing.txt")])
    assert result.returncode == 2, result.stdout + result.stderr
    assert "cannot read" in result.stderr
    assert "Traceback" not in result.stderr


def _parity_module():
    """parity_check, loaded by path at collection (ARGV_CASES parametrizes).

    As a script it puts hooks/ first on sys.path and imports ask_user_gate by
    name; both are undone here, so the rest of the session resolves those names
    as it would without this file. The module keeps its own reference.
    """
    saved_path = list(sys.path)
    saved_module = sys.modules.get("ask_user_gate")
    try:
        spec = importlib.util.spec_from_file_location("parity_check_ref", PARITY)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = saved_path
        if saved_module is None:
            sys.modules.pop("ask_user_gate", None)
        else:
            sys.modules["ask_user_gate"] = saved_module
    return module


_PARITY = _parity_module()


@pytest.mark.parametrize("argv, code, text", _PARITY.ARGV_CASES,
                         ids=[ascii(case[0]) for case in _PARITY.ARGV_CASES])
def test_reference_command_line(argv, code, text):
    """The reference half of parity_check's ARGV_CASES, binary or not.

    That script compares the two halves only where the port was built; this
    holds the reference to the table's own answers everywhere else, through
    the same argv_verdict, so both read one output the same way.
    """
    # The table's rule, checked here rather than trusted to its comment: a
    # verdict with no text would pass on a crash (exit 1) or on hook mode's
    # silent pass-through (exit 0).
    assert code == 2 or text is not None, "a verdict row must name its text"
    got_code, got_text = _PARITY.argv_verdict([sys.executable, SCRIPT], argv)
    assert not got_text.startswith("<stderr>"), got_text
    assert got_code == code, got_text
    if text is not None:
        assert _PARITY.normalise(got_text) == _PARITY.normalise(text)


# A child that never answers and never reads stdin. 30 s and not forever: a
# regression that loses the timeout is a red after 30 s, not a stalled suite.
SLEEPER = [sys.executable, "-c", "import time; time.sleep(30)"]


@pytest.mark.parametrize("kind", ["check", "argv", "hook"])
def test_a_launch_that_never_answers_is_a_verdict_naming_its_argv(
        kind, monkeypatch, tmp_path, capsys):
    """A hung half fails its case by name instead of hanging the suite.

    The hook launch hands the sleeper 1 MB it never reads: the timeout covers
    feeding stdin as well (launch's docstring). That half bites only where
    communicate() writes its input in the calling thread -- Windows through
    3.13, where a pipe held the launch until the sleeper exited (31 s,
    measured 2026-09-29 on 3.13.7); 3.14 passes either way.
    """
    monkeypatch.setattr(_PARITY, "LAUNCH_TIMEOUT", 2)
    start = time.monotonic()
    if kind == "check":
        code, text = _PARITY.check_verdict(SLEEPER, "ls", "bash", "Bash",
                                           str(tmp_path))
        # The --check-file path is a fresh temporary name.
        launched = SLEEPER + ["--check-file", "PATH", "--shell", "bash",
                              "--tool", "Bash", "--platform", "windows"]
    elif kind == "argv":
        code, text = _PARITY.argv_verdict(SLEEPER, ["--check", "ls"])
        launched = SLEEPER + ["--platform", "windows", "--check", "ls"]
    else:
        code, text = _PARITY.hook_verdict(SLEEPER, b"x" * (1 << 20))
        launched = SLEEPER
    # 2.4-3.7 s measured 2026-09-29; the sleeper's own 30 s is the failure.
    elapsed = time.monotonic() - start
    diagnostic = capsys.readouterr().err
    assert elapsed < 20, (f"{kind} took {elapsed:.3f}s with a 2s timeout, "
                          f"{sys.version=} {sys.executable=} {code=} {text=} {diagnostic=}")
    assert re.search(r"parity timeout pid=\d+ start=[\d.]+s wait=[\d.]+s "
                     r"cleanup=[\d.]+s exit=-?\d+ argv=", diagnostic), diagnostic
    assert code == _PARITY.TIMED_OUT, text
    assert not isinstance(code, int), "a hang must not look like a return code"
    expected = re.escape(f"<no answer in 2 s from {ascii(launched)}>")
    assert re.fullmatch(expected.replace("PATH", "[^']+"), text), text


@pytest.mark.parametrize("kind", ["argv", "hook", "early_exit"])
def test_timeout_releases_inherited_handles(kind, monkeypatch, tmp_path):
    # The grandchild holds a lock as well as both output handles. A prompt
    # verdict alone would miss a change that left that process running.
    marker = tmp_path / "locked"
    ready = tmp_path / "ready"
    release = tmp_path / "release"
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
    if kind == "early_exit":
        body += f"\nwhile not os.path.exists({str(ready)!r}): time.sleep(0.01)\nprint('done')"
    else:
        body += "; p.wait()"
    relay = [sys.executable, "-c", body]
    wait = _PARITY._wait
    start = None

    def wait_until_ready(process):
        nonlocal start
        deadline = time.monotonic() + SHORT_TIMEOUT
        while not ready.exists():
            assert time.monotonic() < deadline, f"no grandchild ready after {SHORT_TIMEOUT}s"
            time.sleep(0.01)
        start = time.monotonic()
        return wait(process)

    monkeypatch.setattr(_PARITY, "_wait", wait_until_ready)
    monkeypatch.setattr(_PARITY, "LAUNCH_TIMEOUT", SHORT_TIMEOUT if kind == "early_exit" else 2)
    try:
        if kind == "early_exit":
            result = _PARITY.launch(relay)
            assert result is not None and result.returncode == 0, result
            assert result.stdout.splitlines() == [b"child out", b"done"], result
            assert result.stderr.splitlines() == [b"child err"], result
        elif kind == "argv":
            code, text = _PARITY.argv_verdict(relay, ["--check", "ls"])
        else:
            code, text = _PARITY.hook_verdict(relay, b"x" * (1 << 20))
        assert start is not None, "never waited for the relay"
        elapsed = time.monotonic() - start
        assert elapsed < 20, f"{kind} waited {elapsed:.3f}s for the grandchild"
        if kind != "early_exit":
            assert code == _PARITY.TIMED_OUT, text
        assert not _PARITY._LAUNCHES._live
        with marker.open("r+b") as stream:
            # The grandchild can finish releasing its lock after its parent.
            deadline = time.monotonic() + _PARITY.REAP_TIMEOUT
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
    finally:
        release.touch()  # also stop a survivor when testing a regression


@pytest.mark.skipif(os.name != "nt", reason="Windows job termination")
def test_job_termination_needs_no_second_kill(monkeypatch):
    def denied(process):
        pytest.fail(f"duplicate kill for pid={process.pid} after TerminateJobObject")

    monkeypatch.setattr(subprocess.Popen, "kill", denied)
    monkeypatch.setattr(_PARITY, "LAUNCH_TIMEOUT", 0)
    assert _PARITY.launch(SLEEPER) is None


def test_abort_continues_after_a_denied_kill(monkeypatch, capsys):
    launches = _PARITY._Launches()
    launches._live.update([1, 2])
    seen = []

    def denied(process):
        seen.append(process)
        if len(seen) == 1:
            raise PermissionError("already exiting")

    monkeypatch.setattr(_PARITY, "_stop", denied)
    launches.abort()
    assert len(seen) == 2
    assert "already exiting" in capsys.readouterr().err


@pytest.mark.parametrize("event", ["exit", "zombie", "lost"])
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
        if event == "zombie":
            raise PermissionError("Darwin zombie")

    def reap(timeout=None):
        calls.append("reap")
        process.returncode = 0
        return 0

    process.poll = process.wait = reap
    monkeypatch.setattr(_PARITY, "os", SimpleNamespace(
        name="posix", waitid=waitid, P_PID=0, WEXITED=1, WNOHANG=2, WNOWAIT=4, killpg=killpg))
    monkeypatch.setattr(_PARITY, "signal", SimpleNamespace(
        SIGKILL=9, SIGCHLD=17, SIG_IGN=1, getsignal=lambda sig: 0))
    monkeypatch.setattr(subprocess, "Popen", lambda *args, **kwargs: process)
    try:
        with _PARITY._posix_child(["relay"]) as child:
            _PARITY._wait(child)
    except ChildProcessError:
        assert event == "lost"
    assert calls == (["observe", "reap"] if event == "lost" else ["observe", "group", "reap"])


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
        assert count == 1 and timeout == _PARITY.LAUNCH_TIMEOUT
        if outcome == "exception":
            raise OSError(code, os.strerror(code))
        if outcome == "error_event":
            return [SimpleNamespace(flags=select.KQ_EV_ERROR, data=code)]
        return [SimpleNamespace(flags=0, data=0)] if outcome == "exit" else []

    # Like macOS Python 3.10, expose close() without a context manager.
    queue = SimpleNamespace(control=control, close=lambda: calls.append("close"))
    monkeypatch.setattr(_PARITY, "os", SimpleNamespace(name="posix", strerror=os.strerror))
    for key, value in dict(kqueue=lambda: queue,
                           kevent=lambda pid, filter, flags, fflags: (pid, filter, flags, fflags),
                           KQ_FILTER_PROC=1, KQ_EV_ADD=2, KQ_NOTE_EXIT=4, KQ_EV_ERROR=8).items():
        monkeypatch.setattr(select, key, value, raising=False)
    process = SimpleNamespace(pid=42, args=["relay"])
    if outcome in ("exception", "error_event") and code != errno.ESRCH:
        with pytest.raises(OSError) as error:
            _PARITY._wait(process)
        assert error.value.errno == code
    elif outcome == "timeout":
        with pytest.raises(subprocess.TimeoutExpired):
            _PARITY._wait(process)
    else:
        _PARITY._wait(process)
    assert calls == ["control", "close"]


def test_slow_reap_keeps_timeout_diagnostic(monkeypatch, capsys):
    wait = subprocess.Popen.wait
    pending = []

    def slow(process, timeout=None):
        if timeout == _PARITY.REAP_TIMEOUT:
            pending.append(process)
            raise subprocess.TimeoutExpired(process.args, timeout)
        return wait(process, timeout)

    monkeypatch.setattr(subprocess.Popen, "wait", slow)
    monkeypatch.setattr(_PARITY, "LAUNCH_TIMEOUT", 0)
    try:
        assert _PARITY.launch(SLEEPER) is None
        diagnostic = capsys.readouterr().err
        assert "still pending" in diagnostic and "parity timeout pid=" in diagnostic, diagnostic
        assert "exit=None" in diagnostic, diagnostic
    finally:
        for process in pending:
            wait(process, SHORT_TIMEOUT)


def test_parallel_launches_keep_both_binary_streams():
    with _PARITY.launch_pool(4) as pool:
        runs = []
        for i in range(8):
            payload = b"\x00\xff\r\n" * 50000 if i % 2 else None
            command = [sys.executable, "-c",
                       "import sys; data = sys.stdin.buffer.read(); "
                       f"sys.stdout.buffer.write(data + bytes([{i}])*200000); "
                       f"sys.stderr.buffer.write(bytes([{255-i}])*200000); sys.exit(7)"]
            runs.append((pool.submit(_PARITY.launch, command, payload), payload))
        for i, (run, payload) in enumerate(runs):
            result = run.result()
            assert result.returncode == 7
            assert result.stdout == (payload or b"") + bytes([i]) * 200000
            assert result.stderr == bytes([255-i]) * 200000


# What _stub_main passes as --exe: any existing file will do, and naming one
# skips the stale-binary check, which only reads the default binary.
GATE = [sys.executable]


def _stub_main(monkeypatch, launch, jobs):
    """parity_check.main() with every launch replaced by `launch`."""
    monkeypatch.setattr(_PARITY, "launch", launch)
    monkeypatch.setattr(sys, "argv", ["parity_check.py", "--exe", GATE[0],
                                      "--jobs", str(jobs)])
    return _PARITY.main()


def _quiet(argv, payload=None):
    """A launch both halves answer alike: exit 0, no output."""
    return subprocess.CompletedProcess(argv, 0, b"", b"")


def test_a_hung_hook_and_self_test_are_reported_by_name(monkeypatch, capsys):
    """The CRASH line and the self-test line for a launch that timed out."""
    def launch(argv, payload=None):
        if argv == GATE and payload == b"[1,2,3]":
            return None
        if argv == GATE + ["--self-test"]:
            return None
        return _quiet(argv)

    assert _stub_main(monkeypatch, launch, jobs=4) == 1
    out, err = capsys.readouterr()
    timeout = _PARITY.LAUNCH_TIMEOUT
    assert (f"CRASH [hook] top-level array: c++ <no answer in {timeout} s "
            f"from {ascii(GATE)}>\n") in err
    assert (f"c++ --self-test: <no answer in {timeout} s from "
            f"{ascii(GATE + ['--self-test'])}>\n") in out
    assert "python --self-test: \n" in out


def test_a_crashed_hook_names_each_code(monkeypatch, capsys):
    def launch(argv, payload=None):
        if payload == b"[1,2,3]":
            return subprocess.CompletedProcess(argv, 3 if argv == GATE else 1,
                                               b"", b"")
        return _quiet(argv)

    assert _stub_main(monkeypatch, launch, jobs=4) == 1
    assert ("CRASH [hook] top-level array: python exited 1, c++ exited 3\n"
            in capsys.readouterr().err)


def test_a_failing_case_stops_the_run_instead_of_draining_it(monkeypatch):
    """An exception in a worker surfaces now, not after ~630 queued launches.

    The first launch answers with bytes check_verdict cannot decode -- with
    two workers it is one half of the first case, which main() reads first --
    and the rest take 0.1 s each for the first 40 and nothing after, so a pool
    that drains its queue is a red in ~2 s. The bound is loose on purpose: the
    main thread may be slow to wake, and only the drain (every launch) is the
    defect.
    """
    lock = threading.Lock()
    calls = []

    def launch(argv, payload=None):
        with lock:
            calls.append(argv)
            count = len(calls)
        if count == 1:
            return subprocess.CompletedProcess(argv, 0, b"\xff\xfe", b"")
        if count <= 40:
            time.sleep(0.1)
        return _quiet(argv)

    with pytest.raises(UnicodeDecodeError):
        _stub_main(monkeypatch, launch, jobs=2)
    assert len(calls) <= 20, f"{len(calls)} launches ran in all"


def test_ctrl_c_kills_the_children_in_flight(monkeypatch):
    """KeyboardInterrupt leaves main() without waiting its children out.

    Real children (SLEEPER, 30 s) through the real launch; both halves of the
    first case -- the future main() reads first, whichever worker ran it --
    raise KeyboardInterrupt, as result() hands it to the main thread, once the
    third worker has started its child. Waiting that out would take 30 s;
    killing it took 2.2 s and 4.5 s (measured 2026-09-29), hence the 10. After the 12th launch the stub starts no
    child at all, so a regression costs one SLEEPER, not the corpus.
    """
    real = _PARITY.launch
    first = _PARITY.reference.SELF_TEST_CASES[0][0]
    lock = threading.Lock()
    calls = []

    def launch(argv, payload=None):
        with lock:
            calls.append(argv)
            count = len(calls)
        if "--check-file" in argv:
            with open(argv[argv.index("--check-file") + 1],
                      encoding="utf-8", newline="") as handle:
                if handle.read() == first:
                    time.sleep(2)  # the third worker's Popen has returned
                    raise KeyboardInterrupt
        if count > 12:
            return _quiet(argv)
        return real(SLEEPER)

    start = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        _stub_main(monkeypatch, launch, jobs=3)
    elapsed = time.monotonic() - start
    assert elapsed < 10, f"main() took {elapsed:.1f} s to stop"
    # The abort is over once main() is: the next launch runs.
    monkeypatch.setattr(_PARITY, "launch", real)
    result = _PARITY.launch([sys.executable, "-c", "print('ok')"])
    assert result is not None and result.stdout.strip() == b"ok"


def test_jobs_come_from_the_flag_then_the_environment_then_the_cpu_count():
    resolve = _PARITY.resolve_jobs
    assert resolve(None, {}) == min(_PARITY.DEFAULT_JOBS, os.cpu_count() or 1)
    assert resolve(None, {"PARITY_JOBS": "3"}) == 3
    assert resolve(5, {"PARITY_JOBS": "3"}) == 5
    # Refused, never read as "unset": the operator asked for something.
    for raw in ("0", "", "abc", " 3", "-2", "2.5", "٣"):
        with pytest.raises(ValueError, match="PARITY_JOBS"):
            resolve(None, {"PARITY_JOBS": raw})
    with pytest.raises(ValueError, match="--jobs"):
        resolve(0, {})


def test_run_closes_stdin_of_what_it_starts():
    """_run hands its child the null device, not the test process's stdin.

    fd 0 is made a pipe nobody writes to or closes, so a child that inherited
    it would wait on it until the timeout; with stdin closed it reads nothing
    and exits at once.
    """
    read_end, write_end = os.pipe()
    saved = os.dup(0)
    try:
        os.dup2(read_end, 0)
        result = _run(["-c", "import sys; print(repr(sys.stdin.read()))"],
                      timeout=20)
    finally:
        os.dup2(saved, 0)
        for descriptor in (saved, read_end, write_end):
            os.close(descriptor)
    assert result.stdout.strip() == "''", result.stdout + result.stderr


def _build_module():
    """cpp/build.py, loaded by path; importing it builds nothing."""
    spec = importlib.util.spec_from_file_location(
        "ask_user_gate_build", os.path.join(PLUGIN, "cpp", "build.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_port_options_are_generated_from_the_reference():
    """The committed kOptions.inc is what cpp/build.py writes, line for line
    (text mode: a core.autocrlf checkout holds it with CRLF).

    Bites on every checkout, no compiler needed: an option added to the script
    alone would otherwise stay unknown to the port -- a usage error there, a
    verdict here -- until someone built it (parity_check's per-option rows
    need the binary). And the .cpp must still take its table from the file:
    a hand-written kOptions beside a fresh, unused .inc would pass the rest.
    """
    build = _build_module()
    with open(build.OPTIONS_INC, encoding="utf-8") as handle:
        committed = handle.read()
    assert committed == build.options_inc(), (
        "cpp/kOptions.inc is stale: run `python cpp/build.py` and commit it")
    with open(os.path.join(PLUGIN, "cpp", "ask_user_gate.cpp"),
              encoding="utf-8") as handle:
        source = handle.read()
    assert ('constexpr CliOption kOptions[] = {\n#include "kOptions.inc"\n};'
            in source)


def test_option_generator_refuses_what_the_port_cannot_spell():
    """nargs other than a flag or one value, and a name a literal cannot hold,
    stop the build instead of being written as something the port misreads."""
    build = _build_module()
    for kwargs in ({"nargs": "?"}, {"nargs": 2}, {"action": "append", "nargs": "*"}):
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--x", **kwargs)
        with pytest.raises(ValueError, match="nargs="):
            build.options_inc(parser)
    parser = argparse.ArgumentParser(add_help=False, prefix_chars="-+")
    parser.add_argument("+x", action="store_true")
    with pytest.raises(ValueError, match="cannot be written"):
        build.options_inc(parser)


def test_the_generated_table_is_a_source_of_the_binary(tmp_path):
    """parity_check refuses a binary older than kOptions.inc or
    kSelfTestCases.inc, as it does one older than the .cpp: all are compiled
    in."""
    old = tmp_path / "gate.exe"
    old.write_bytes(b"")
    os.utime(old, (0, 0))
    stale = _PARITY.newer_sources(str(old))
    build = _build_module()
    assert build.OPTIONS_INC in stale
    assert build.SELF_TEST_INC in stale
    assert os.path.join(PLUGIN, "cpp", "ask_user_gate.cpp") in stale


def test_port_self_test_cases_are_generated_from_the_reference():
    """The committed kSelfTestCases.inc is what cpp/build.py writes from
    SELF_TEST_CASES, so a row added to the script reaches the binary's own
    --self-test without a hand copy -- parity_check runs the Python corpus
    through both halves, and a row missing from the C++ list was invisible to
    it. And the .cpp must take its cases from the file, not from a list of its
    own beside it."""
    build = _build_module()
    with open(build.SELF_TEST_INC, encoding="utf-8") as handle:
        committed = handle.read()
    assert committed == build.self_test_cases_inc(), (
        "cpp/kSelfTestCases.inc is stale: run `python cpp/build.py` and "
        "commit it")
    rows = [line for line in committed.splitlines()
            if not line.startswith("//")]
    assert len(rows) == len(build.reference_module().SELF_TEST_CASES)
    with open(os.path.join(PLUGIN, "cpp", "ask_user_gate.cpp"),
              encoding="utf-8") as handle:
        source = handle.read()
    assert ('std::vector<SelfTestCase> selfTestCases() {\n\treturn {\n'
            '#include "kSelfTestCases.inc"\n\t};\n}' in source)


def test_self_test_generator_spells_and_refuses():
    """Escapes come out as C++ reads them (octal, since `\\x` is greedy); a
    row the port cannot hold stops the build instead of being mis-written."""
    build = _build_module()
    text = build.self_test_cases_inc(
        [("a\"b\\c\nd\x01eя", "bash", True), ("x", "powershell", False,
                                                   "Monitor")], {})
    rows = text.splitlines()[2:]
    assert rows == ['{"a\\"b\\\\c\\nd\\001e\\321\\217", "bash", true, "Bash"},',
                    '{"x", "powershell", false, "Monitor"},']
    long_row = "y" * (build.LITERAL_LIMIT + 1)
    assert "std::string(9, 'y')" in build.self_test_cases_inc(
        [(long_row, "bash", True)], {long_row: "std::string(9, 'y')"})
    for case, match in (((long_row, "bash", True), "cpp_expressions"),
                        (("x", "zsh", True), "shell"),
                        (("x", "bash", 1), "non-bool"),
                        (("x", "bash", True, "a b"), "tool"),
                        (("a\0; cd x", "bash", True), "NUL"),
                        (("x", "bash"), "is not")):
        with pytest.raises(ValueError, match=match):
            build.self_test_cases_inc([case], {})


def _gate_module():
    spec = importlib.util.spec_from_file_location("ask_user_gate_ref", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_reference_parser_without_help_refuses_a_dash_equals_token():
    """The stand-in's tuple width comes from a probe of its own.

    It was copied from a `--hel` lookup on the parser in use, which is empty
    without --help: `-= x` then raised IndexError instead of a usage error.
    """
    gate = _gate_module()
    parser = gate._Parser(add_help=False, exit_on_error=False)
    parser.add_argument("--check")
    parser.add_argument("--tool")
    with pytest.raises(argparse.ArgumentError, match="ambiguous option"):
        parser.parse_args(["-= x"])
    # A flag, so not --check's value.
    with pytest.raises(argparse.ArgumentError, match="expected one argument"):
        parser.parse_args(["--check", "-= x"])


def test_reference_parser_refuses_allow_abbrev_false():
    """Its rules are abbreviation rules; with abbreviations off, newer argparse
    reads `-= x` as a value, which the stand-in would contradict."""
    with pytest.raises(ValueError, match="allow_abbrev=False"):
        _gate_module()._Parser(allow_abbrev=False)


def test_reference_parser_refuses_an_option_tuple_layout_it_never_measured(
        monkeypatch):
    """A 5-field tuple must stop the parse loudly, not be padded with None."""
    gate = _gate_module()
    real = argparse.ArgumentParser._get_option_tuples

    def five_fields(self, option_string):
        return [match + (None,) for match in real(self, option_string)]

    monkeypatch.setattr(argparse.ArgumentParser, "_get_option_tuples",
                        five_fields)
    with pytest.raises(RuntimeError, match="teach _option_tuple_fields"):
        gate._option_tuple_fields()
    parser = gate._Parser(exit_on_error=False)
    parser.add_argument("--check")
    parser.add_argument("--tool")
    with pytest.raises(RuntimeError, match="teach _option_tuple_fields"):
        parser.parse_args(["--check", "-= x"])


@pytest.mark.skipif(not os.path.isfile(BINARY),
                    reason="the C++ gate is an opt-in build; see cpp/build.py")
def test_port_agrees_with_the_reference():
    """Verdict, exit code and refusal text, over the CLI and over hook mode.

    Failure here is not always "the port is wrong": a rule edited in the script
    alone fails it too, and that is the point -- whichever half moved, the pair
    stopped being one gate. PARITY_JOBS in the environment sets its pool size.
    """
    result = _run([PARITY], timeout=PARITY_TIMEOUT)
    assert result.returncode == 0, result.stdout + result.stderr
