"""Worktree clone deadlines must end inherited pipe writers, not just Git."""

import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from llm_agents import gitlib
from llm_agents.git import live_workers
from llm_loop import procend


@pytest.mark.parametrize("leader_exits", [False, True])
@pytest.mark.parametrize("legacy_group", [False, pytest.param(True, marks=pytest.mark.skipif(
    os.name == "nt", reason="POSIX compatibility group"))])
def test_worktree_git_timeout_ends_real_grandchild(tmp_path, monkeypatch, leader_exits, legacy_group):
    if legacy_group:
        monkeypatch.setattr(procend, "POSIX_GROUPS", False)
    pidfile = tmp_path / "grandchild.pid"
    parent = ("import subprocess,sys,time\n"
              "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
              "open(sys.argv[1], 'w').write(str(p.pid))\n"
              + ("" if leader_exits else "time.sleep(60)\n"))
    original = procend.start_tree
    started = []
    children = []

    def ready(*args, **kwargs):
        proc = original(*args, **kwargs)
        children.append(proc)
        # Child startup measured up to 30 s under three slots' load in
        # test_procend_tree; allow twice that before starting the timeout clock.
        deadline = time.monotonic() + 60
        while not pidfile.exists() or not pidfile.read_text(encoding="utf-8"):
            assert time.monotonic() < deadline, "grandchild did not start"
            time.sleep(0.01)
        started.append(time.monotonic())
        return proc

    monkeypatch.setattr(procend, "start_tree", ready)
    executable = SimpleNamespace(argv=lambda unused: [sys.executable])
    try:
        with pytest.raises(subprocess.TimeoutExpired):
            gitlib.git(["-c", parent, str(pidfile)], pinned=executable, timeout=1)
        # 1.046 / 1.017 s total measured on Windows 2026-11-29 with timeout=1.
        # Two existing reap graces allow termination and pipe drainage. The
        # sleeping grandchild would otherwise keep communicate blocked for 60 s.
        elapsed = time.monotonic() - started[0]
        assert elapsed < 1 + 2 * procend.REAP_GRACE_S, elapsed
        pid = int(pidfile.read_text(encoding="utf-8"))
        if os.name != "nt" and (stat := Path(f"/proc/{pid}/stat")).exists():
            assert stat.read_text().split(")", 1)[1].split()[0] == "Z"
        else:
            assert not live_workers.same_process(pid, None), "grandchild survived the timeout"
        assert children[0].poll() is not None
        print(f"tree timeout including cleanup: {elapsed:.3f} s")
    finally:
        for proc in children:
            procend.end_process_tree(proc)


def test_an_interrupt_before_git_s_process_is_known_ends_it(monkeypatch):
    """A Ctrl+C on the way out of the launch; `started` keeps the process from
    the collector, as the interrupt's traceback does."""
    started, real = [], procend.start_tree

    def interrupted(*args, **kwargs):
        started.append(real(*args, **kwargs))
        raise KeyboardInterrupt

    monkeypatch.setattr(procend, "start_tree", interrupted)
    executable = SimpleNamespace(argv=lambda unused: [sys.executable])
    try:
        with pytest.raises(KeyboardInterrupt):
            gitlib.git(["-c", "import time; time.sleep(60)"], pinned=executable, timeout=60)
        assert started[0].poll() is not None
    finally:
        for proc in started:
            procend.end_process_tree(proc)


def test_worktree_git_owned_timeout_preserves_input_and_output():
    executable = SimpleNamespace(argv=lambda unused: [sys.executable])
    result = gitlib.git(["-c", "import sys; print(sys.stdin.read())"],
                        pinned=executable, input="hello", timeout=60)
    assert result.stdout == "hello\n" and result.returncode == 0


def test_worktree_git_refuses_unowned_timed_launch(monkeypatch):
    def refused(*args, **kwargs):
        raise OSError("ownership unavailable")

    if os.name == "nt":
        monkeypatch.setattr(procend.win_job, "create", refused)
    else:
        monkeypatch.setattr(procend, "_Popen", refused)
    monkeypatch.setattr(procend.subprocess, "Popen", lambda *a, **k: pytest.fail("unowned launch"))
    with pytest.raises(OSError, match="ownership unavailable"):
        procend.start_tree([sys.executable], require_owned=True)


def test_worktree_git_names_process_ownership_failure(monkeypatch, tmp_path):
    def refused(*args, **kwargs):
        raise OSError("job ownership unavailable")

    monkeypatch.setattr(procend, "start_tree", refused)
    with pytest.raises(gitlib.Fail, match="git push origin main could not start") as caught:
        gitlib.git(["push", "origin", "main"], cwd=tmp_path, timeout=120, failure="exit")
    assert str(tmp_path) in str(caught.value)
    assert "job ownership unavailable" in str(caught.value)
