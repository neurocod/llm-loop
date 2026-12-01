"""The ownership lock both bridges hold (`llm_agents.ownership_lock`): who is
refused, who may re-enter, and what a killed or forked holder leaves behind.
The bridges' own tests pin what each does with a refusal."""

import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from llm_agents import ownership_lock

SRC = Path(__file__).resolve().parents[1] / "src"


def _holder(path: Path, body: str = "    time.sleep(600)\n") -> subprocess.Popen:
    """A process that takes the lock on `path`, prints whether it got it,
    then runs `body` inside the block."""
    return subprocess.Popen(
        [sys.executable, "-c",
         "import os, sys, time\n"
         f"sys.path.insert(0, {str(SRC)!r})\n"
         "from llm_agents.ownership_lock import owned\n"
         f"with owned({str(path)!r}) as held:\n"
         "    print(held, flush=True)\n" + body],
        stdout=subprocess.PIPE, text=True)


def test_another_process_is_refused_until_the_holder_dies(tmp_path):
    path = tmp_path / "agent" / "x.lock"
    holder = _holder(path)
    try:
        assert holder.stdout.readline().strip() == "True"
        assert ownership_lock.is_held(path)
        with ownership_lock.owned(path) as owned:
            assert not owned
    finally:
        holder.kill()
        holder.wait(30)
    assert not ownership_lock.is_held(path)
    with ownership_lock.owned(path) as owned:
        assert owned


@pytest.mark.parametrize("reentrant", [False, True])
def test_another_thread_of_the_holder_is_refused(tmp_path, reentrant):
    path = tmp_path / "x.lock"
    seen = []
    with ownership_lock.owned(path, reentrant=reentrant) as owned:
        assert owned

        def other():
            with ownership_lock.owned(path, reentrant=reentrant) as theirs:
                seen.append(theirs)

        thread = threading.Thread(target=other)
        thread.start()
        thread.join(30.0)
    assert seen == [False]


def test_the_holding_thread_re_enters_only_when_asked(tmp_path):
    path = tmp_path / "x.lock"
    with ownership_lock.owned(path, reentrant=True) as owned:
        assert owned
        with ownership_lock.owned(path, reentrant=True) as again:
            assert again
        assert ownership_lock.is_held(path), "the inner exit freed the lock"
    assert not ownership_lock.is_held(path)
    with ownership_lock.owned(path) as owned:
        assert owned
        with ownership_lock.owned(path) as again:
            assert not again
        assert ownership_lock.is_held(path)
    assert not ownership_lock.is_held(path)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX fork only")
@pytest.mark.parametrize("reentrant", [False, True])
def test_a_forked_child_does_not_inherit_the_lock(tmp_path, reentrant):
    """A fork copies the holder map with the forking thread's ident; the
    child must take the lock for itself — and is refused, since its parent
    holds it."""
    path = tmp_path / "x.lock"
    with ownership_lock.owned(path, reentrant=reentrant) as owned:
        assert owned
        pid = os.fork()
        if pid == 0:
            with ownership_lock.owned(path, reentrant=reentrant) as child_owned:
                os._exit(0 if not child_owned else 1)
        _, status = os.waitpid(pid, 0)
        assert os.WEXITSTATUS(status) == 0, "the child re-entered its parent's lock"
        assert ownership_lock.is_held(path)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX fork only")
def test_a_forked_child_does_not_keep_a_dead_parents_lock(tmp_path):
    """A child shares its parent's locked file description; outliving a
    parent that died without unlocking, it used to keep the lock."""
    path = tmp_path / "x.lock"
    holder = _holder(path,
                     "    child = os.fork()\n"
                     "    if child == 0:\n"
                     "        time.sleep(60)\n"
                     "        os._exit(0)\n"
                     "    print(child, flush=True)\n"
                     "    os._exit(0)\n")
    assert holder.stdout.readline().strip() == "True"
    child = int(holder.stdout.readline())
    holder.wait(30)
    try:
        assert not ownership_lock.is_held(path)
    finally:
        os.kill(child, 9)
