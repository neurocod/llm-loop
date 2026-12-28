"""The ownership lock both bridges hold (`llm_agents.ownership_lock`): who is
refused, who may re-enter, and what a killed or forked holder leaves behind.
The bridges' own tests pin what each does with a refusal."""

import errno
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from llm_agents import ownership_lock
from _runfixtures import DIRECT_PYTHON

SRC = Path(__file__).resolve().parents[1] / "src"


@pytest.mark.parametrize("platform,code,contended", [
    ("nt", errno.EACCES, True),
    ("nt", errno.EAGAIN, False),
    ("posix", errno.EWOULDBLOCK, True),
    ("posix", errno.EAGAIN, True),
    ("posix", errno.EACCES, False),
])
def test_try_lock_platform_errors(tmp_path, monkeypatch, platform, code, contended):
    def fail(*args):
        raise OSError(code, "lock failed")

    monkeypatch.setattr(ownership_lock, "os", SimpleNamespace(name=platform))
    monkeypatch.setitem(sys.modules, "msvcrt", SimpleNamespace(locking=fail, LK_NBLCK=1))
    monkeypatch.setitem(sys.modules, "fcntl", SimpleNamespace(flock=fail, LOCK_EX=2, LOCK_NB=4))
    with (tmp_path / "x.lock").open("w+b") as stream:
        assert ownership_lock._try_lock(stream) is False
        if contended:
            assert ownership_lock._try_lock(stream, strict=True) is False
        else:
            with pytest.raises(OSError) as error:
                ownership_lock._try_lock(stream, strict=True)
            assert error.value.errno == code


def _holder(path: Path, body: str = "    sys.stdin.readline()\n") -> subprocess.Popen:
    """A process that takes the lock on `path`, prints whether it got it,
    then runs `body` inside the block."""
    return subprocess.Popen(
        [DIRECT_PYTHON, "-c",
         "import os, sys, time\n"
         f"sys.path.insert(0, {str(SRC)!r})\n"
         "from llm_agents.ownership_lock import owned\n"
         f"with owned({str(path)!r}) as held:\n"
         "    print(held, os.getpid(), flush=True)\n" + body],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)


def test_owner_pipe_eof_releases_the_lock(tmp_path):
    path = tmp_path / "x.lock"
    with _holder(path) as holder:
        try:
            # Interpreter and imports took 0.28 s (test_process_probe).
            out, _ = holder.communicate(timeout=30)
            assert out.strip() == f"True {holder.pid}"
            assert holder.returncode == 0
            assert not ownership_lock.is_held(path)
        finally:
            if holder.poll() is None:
                holder.kill()


def test_another_process_is_refused_until_the_holder_dies(tmp_path):
    path = tmp_path / "agent" / "x.lock"
    holder = _holder(path)
    try:
        assert holder.stdout.readline().strip() == f"True {holder.pid}"
        assert ownership_lock.is_held(path)
        with ownership_lock.owned(path) as owned:
            assert not owned
    finally:
        holder.kill()
        holder.stdin.close()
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


def _old_style_contender(path: Path) -> bool:
    """The Claude worker's lock as earlier releases took it: pad an empty
    file with one byte, then lock byte 0; False on contention."""
    with path.open("a+b") as stream:
        stream.seek(0, 2)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        return True


def test_an_older_bridge_meeting_a_held_lock_reads_it_as_held(tmp_path):
    """Mixed versions share one lock file: an older worker writes the pad
    byte only into an EMPTY file, and writing it over a byte this version
    holds raised before its contention check (Windows)."""
    path = tmp_path / "x.lock"
    with ownership_lock.owned(path) as owned:
        assert owned
        assert not _old_style_contender(path)


def test_a_contender_can_lose_the_race_to_pad_a_new_lock(tmp_path, monkeypatch):
    path = tmp_path / "x.lock"
    with path.open("a+b", buffering=0) as contender:
        def denied_write(data):
            path.write_bytes(data)  # the winning process padded the file
            raise PermissionError("the winning process locked byte zero")

        monkeypatch.setattr(contender, "write", denied_write)
        ownership_lock._pad(contender)
    assert path.read_bytes() == b"0"


def test_probe_only_builds_owner_keys_with_local_owners(tmp_path, monkeypatch):
    path = tmp_path / "agent.lock"
    path.write_bytes(b"0")
    normalized = []
    abspath = os.path.abspath

    def track(candidate):
        if candidate == path:
            normalized.append(candidate)
        return abspath(candidate)

    monkeypatch.setattr(os.path, "abspath", track)
    assert not ownership_lock.is_held(path, strict=True)
    assert not normalized
    with ownership_lock.owned(path) as held:
        assert held
        normalized.clear()
        assert ownership_lock.is_held(path, strict=True)
        assert normalized == [path]


def test_the_fork_guard_covers_opening_the_lock_file(tmp_path, monkeypatch):
    path = tmp_path / "x.lock"
    real_open = Path.open

    def guarded_open(self, *args, **kwargs):
        if self == path:
            assert ownership_lock._GUARD.locked(), "fork could inherit the future lock"
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    with ownership_lock.owned(path) as owned:
        assert owned
    assert not ownership_lock.is_held(path)


def test_child_cleanup_closes_the_stream_owned_by_the_inherited_context(tmp_path, monkeypatch):
    path = tmp_path / "x.lock"
    guard = threading.Lock()
    guard.acquire()
    with path.open("wb", buffering=0) as stream:
        monkeypatch.setattr(ownership_lock, "_GUARD", guard)
        monkeypatch.setattr(ownership_lock, "_HELD", {str(path): (os.getpid(), 0)})
        monkeypatch.setattr(ownership_lock, "_HELD_STREAMS", {str(path): stream})
        ownership_lock._forget_held_after_fork()
        assert stream.closed  # Context exit cannot close a reused fd number.
        assert not ownership_lock._GUARD.locked()
        assert not ownership_lock.is_held(path)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX fork only")
def test_a_fork_waits_for_a_lock_being_taken_to_be_recorded(
        tmp_path, monkeypatch):
    """A fork between the OS lock succeeding and its fd being recorded gave
    the child a locked description its fork hook never saw."""
    path = tmp_path / "x.lock"
    inside, release = threading.Event(), threading.Event()
    real_try_lock = ownership_lock._try_lock

    def slow_try_lock(stream):
        taken = real_try_lock(stream)
        inside.set()
        release.wait(30.0)
        return taken

    monkeypatch.setattr(ownership_lock, "_try_lock", slow_try_lock)
    forked = threading.Event()

    def take():
        with ownership_lock.owned(path):
            pass

    def fork():
        pid = os.fork()
        if pid == 0:
            os._exit(0)
        forked.set()
        os.waitpid(pid, 0)

    taker = threading.Thread(target=take)
    taker.start()
    assert inside.wait(30.0)
    forker = threading.Thread(target=fork)
    forker.start()
    try:
        assert not forked.wait(0.5), "fork ran while a lock was being taken"
    finally:
        release.set()
        taker.join(30.0)
        forker.join(30.0)
    assert forked.is_set()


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
                     "    import resource\n"
                     "    import signal\n"
                     "    from llm_agents.ownership_lock import is_held\n"
                     f"    path = {str(path)!r}\n"
                     "    ready, ack = os.pipe()\n"
                     # pipe took the lowest free fds after the lock opened.
                     # At this limit the lock fd exists but is outside dup2's range.
                     "    lock_fd = next(fd for fd in range(ready) if os.path.samefile(fd, path))\n"
                     "    _, hard = resource.getrlimit(resource.RLIMIT_NOFILE)\n"
                     "    resource.setrlimit(resource.RLIMIT_NOFILE, (lock_fd, hard))\n"
                     "    child = os.fork()\n"
                     "    if child == 0:\n"
                     "        os.close(ready)\n"
                     # Give the probe room to open the file. Bound a deadlock
                     # on the inherited guard so a broken child also exits.
                     "        resource.setrlimit(resource.RLIMIT_NOFILE, (max(ready, ack) + 1, hard))\n"
                     "        signal.alarm(60)\n"
                     "        if not is_held(path):\n"
                     "            os._exit(1)\n"
                     "        signal.alarm(0)\n"
                     "        os.write(ack, b'1')\n"
                     "        os.close(ack)\n"
                     "        sys.stdin.buffer.read(1)\n"
                     "        os._exit(0)\n"
                     "    os.close(ack)\n"
                     "    os._exit(0 if os.read(ready, 1) == b'1' else 1)\n")
    with holder:
        try:
            # Bound a missing acknowledgment. Success means the child has
            # returned from fork and cannot leave until we close its stdin.
            assert holder.wait(60) == 0
            assert holder.stdout.readline().strip() == f"True {holder.pid}"
            assert not ownership_lock.is_held(path)
        finally:
            holder.stdin.close()
            if holder.poll() is None:
                holder.kill()
