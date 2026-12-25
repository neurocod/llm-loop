"""One optional core lease for the serial suite, including collection and teardown."""

import json
import os
import subprocess
import sys
import uuid
from contextlib import ExitStack
from pathlib import Path

import pytest

from llm_agents import agent_counter, cores, host_policy
from llm_loop import win_job

_active = False
_JOB = pytest.StashKey()


def session_job(config):
    """Measure the whole lease, including any wait for a grant."""
    if _JOB not in config.stash:
        stack = ExitStack()
        config.add_cleanup(stack.close)
        config.stash[_JOB] = _measurement(stack)
    return config.stash[_JOB]


def _host():
    """Only a Git superproject can supply a sibling llm_loop_pytest.py."""
    root = Path(__file__).resolve().parents[1]
    adapter = root.parent / "llm_loop_pytest.py"
    if (root / ".git").is_file() and adapter.is_file():
        parent = subprocess.check_output(
            ["git", "rev-parse", "--show-superproject-working-tree"], cwd=root,
            encoding="utf-8").strip()
        if parent and Path(parent).resolve() in adapter.parents:
            # Host imports can install their own search paths and modules.
            settings = json.loads(subprocess.check_output(
                [sys.executable, "-I", str(adapter)], cwd=root))
            return tuple(settings["counter_exes"]), settings["slot"]
    return (), None


def _measurement(stack):
    # Membership lasts until process exit. Never arm kill-on-close on pytest
    # itself, and let an independently started counter break away.
    name = f"Local\\llm-cores-{os.getpid()}-{uuid.uuid4().hex[:12]}"
    try:
        handle = win_job.create(name, win_job.BREAKAWAY_OK)
        stack.callback(win_job.kernel32().CloseHandle, handle)
        win_job.assign_current(handle)
    except OSError as exc:
        cores._say(f"pytest CPU usage will not be measured ({exc})")
        return None
    return name


@pytest.hookimpl(tryfirst=True)
def pytest_sessionstart(session):
    if (_active or os.name != "nt" or cores._inherited() is not None
            or os.environ.get(agent_counter.DISABLE_ENV, "").strip() == "0"):
        return
    # Even without a grant, in-process pytester sessions must not retry
    # the broker or attach this process to yet another permanent job.
    stack = ExitStack()
    session.config.add_cleanup(stack.close)
    patch = stack.enter_context(pytest.MonkeyPatch.context())
    patch.setattr(sys.modules[__name__], "_active", True)
    try:
        paths, slot = _host()
    except Exception as exc:
        cores._say(f"cannot load pytest counter settings ({exc})")
        paths, slot = (), None

    # Only discovery needs the host paths. Tests exercise the empty policy
    # and supply their own counters, including in a nested pytester run.
    with host_policy.installed(host_policy.HostPolicy(counter_exes=paths), Path.cwd()):
        # 21.1 CPU seconds in 51.8 s with Git and agent children, 2026-12-26.
        grant = stack.enter_context(cores.lease(
            1, label="llm-loop pytest", job=session_job(session.config), extend_wait=False,
            slot=os.environ.get(cores.SLOT_ENV) or slot))
    if grant is not None:
        patch = stack.enter_context(pytest.MonkeyPatch.context())
        patch.setenv(cores.LEASE_ENV, str(grant))
