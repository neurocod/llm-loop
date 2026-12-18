"""File lock publication and holder records."""

import errno
import os
import stat
from contextlib import closing
from types import SimpleNamespace

import pytest

from llm_agents.git import live_workers
from llm_agents.git.live_workers import _FileLock


def test_record_survives_another_open_and_short_writes(tmp_path, monkeypatch):
    path = tmp_path / "locks" / "shared"
    write = os.write
    with closing(_FileLock(path, mode=0o660)) as holder:
        assert holder.try_lock(exclusive=True)
        holder.write_record(b"previous longer record")
        with monkeypatch.context() as patch:
            patch.setattr(os, "write", lambda fd, data: write(fd, data[:2]))
            holder.write_record(b"binary\nrecord")
        with closing(_FileLock(path, mode=0o660)) as other:
            assert not other.try_lock(exclusive=True)
            with path.open("rb") as reader:
                reader.seek(1)
                assert reader.read() == b"binary\nrecord"
            holder.clear()
            assert path.stat().st_size == 0
            assert not other.try_lock(exclusive=True)
            holder.unlock()
            assert other.try_lock(exclusive=True)


@pytest.mark.parametrize("zero", [False, True])
def test_failed_write_clears_partial_record(tmp_path, monkeypatch, zero):
    path = tmp_path / "lock"
    write = os.write

    def partial(fd, data):
        if data.startswith(b"\n"):
            return write(fd, data[:3])
        if zero:
            return 0
        raise OSError(errno.ENOSPC, "disk full")

    with closing(_FileLock(path)) as holder:
        assert holder.try_lock(exclusive=True)
        monkeypatch.setattr(os, "write", partial)
        with pytest.raises(OSError, match="short write" if zero else "disk full"):
            holder.write_record(b"name")
        assert path.stat().st_size == 0


def test_record_failure_is_reported_but_clear_is_best_effort(tmp_path, monkeypatch):
    def denied(fd, length):
        raise PermissionError

    with closing(_FileLock(tmp_path / "lock")) as holder:
        assert holder.try_lock(exclusive=True)
        with monkeypatch.context() as patch:
            patch.setattr(os, "write", lambda fd, data: 0)
            with pytest.raises(OSError, match="short write"):
                holder.write_record(b"name")
            patch.setattr(os, "ftruncate", denied)
            with pytest.raises(PermissionError):
                holder.write_record(b"name")
            holder.clear()


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_shared_mode_overrides_umask_and_only_adds_permissions(tmp_path):
    path = tmp_path / "lock"
    previous = os.umask(0o077)
    try:
        _FileLock(path, mode=0o660).close()
        assert path.stat().st_mode & 0o777 == 0o660
        path.write_bytes(b"existing")
        inode = path.stat().st_ino
        _FileLock(path, mode=0o604).close()
        _FileLock(path).close()
        assert path.stat().st_mode & 0o777 == 0o664
        assert path.stat().st_ino == inode
        assert path.read_bytes() == b"existing"
        assert list(tmp_path.iterdir()) == [path]
    finally:
        os.umask(previous)


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_another_owners_accessible_lock_can_still_be_used(tmp_path, monkeypatch):
    path = tmp_path / "lock"
    path.write_bytes(b"existing")
    path.chmod(0o600)

    attempted = []

    def denied(fd, mode):
        attempted.append((os.fstat(fd).st_ino, mode))
        raise PermissionError

    with monkeypatch.context() as patch:
        patch.setattr(os, "fchmod", denied)
        _FileLock(path, mode=0o660).close()
    assert attempted == [(path.stat().st_ino, 0o660)]
    assert path.read_bytes() == b"existing"


def _posix_flags(monkeypatch):
    if os.name == "nt":
        for flag in ("O_NOFOLLOW", "O_NONBLOCK", "O_NOCTTY", "O_DIRECTORY"):
            monkeypatch.setattr(os, flag, 0, raising=False)


def test_concurrent_publication_keeps_the_winner(tmp_path, monkeypatch):
    _posix_flags(monkeypatch)
    path = tmp_path / "lock"
    original = os.open
    winner = []
    changes = []

    def race(target, flags, *args):
        if flags & os.O_EXCL:
            target.write_bytes(b"winner")
            if os.name != "nt":
                target.chmod(0o604)
            winner.append(target.stat().st_ino)
        return original(target, flags, *args)

    monkeypatch.setattr(os, "open", race)
    if os.name == "nt":
        fstat = os.fstat

        def change(fd, mode):
            changes.append((fstat(fd).st_ino, mode))

        monkeypatch.setattr(os, "fchmod", change, raising=False)
        with monkeypatch.context() as patch:
            patch.setattr(os, "fstat", lambda fd: SimpleNamespace(
                st_mode=stat.S_IFREG | 0o604, st_nlink=1))
            os.close(live_workers._open_winner(path, 0o660))
        assert changes[-1] == (winner[0], 0o664)
    else:
        _FileLock(path, mode=0o660).close()
        assert path.stat().st_mode & 0o777 == 0o664
    assert winner == [path.stat().st_ino]
    assert path.read_bytes() == b"winner"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.skipif(os.name == "nt", reason="POSIX flock")
def test_permission_union_is_serialized_independently_of_holder(tmp_path, monkeypatch):
    import fcntl

    path = tmp_path / "lock"
    with closing(_FileLock(path)) as holder:
        path.chmod(0o600)
        assert holder.try_lock(exclusive=True)
        inode = path.stat().st_ino
        fstat = os.fstat
        fchmod = os.fchmod
        checks = []

        def check():
            probe = os.open(tmp_path, os.O_RDONLY)
            try:
                with pytest.raises(BlockingIOError):
                    fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                os.close(probe)

        def read(fd):
            info = fstat(fd)
            if info.st_ino == inode:
                check()
                checks.append("read")
            return info

        def widen(fd, mode):
            check()
            checks.append(mode)
            fchmod(fd, mode)

        monkeypatch.setattr(os, "fstat", read)
        monkeypatch.setattr(os, "fchmod", widen)
        for mode in (0o604, 0o660):
            with closing(_FileLock(path, mode=mode)) as other:
                assert not other.try_lock(exclusive=True)
        assert checks == ["read", 0o604, "read", 0o664]
        assert path.stat().st_mode & 0o777 == 0o664
        assert path.stat().st_ino == inode


@pytest.mark.skipif(os.name == "nt", reason="POSIX file types")
@pytest.mark.parametrize("kind", ["symlink", "hardlink", "fifo"])
def test_shared_lock_refuses_unsafe_files(tmp_path, kind):
    path = tmp_path / "lock"
    target = tmp_path / "target"
    target.write_bytes(b"untouched")
    target.chmod(0o600)
    if kind == "symlink":
        path.symlink_to(target)
    elif kind == "hardlink":
        os.link(target, path)
    else:
        os.mkfifo(path)
    with pytest.raises(OSError):
        _FileLock(path, mode=0o660).close()
    assert target.stat().st_mode & 0o777 == 0o600
    assert target.read_bytes() == b"untouched"


@pytest.mark.skipif(os.name == "nt", reason="POSIX directory access")
@pytest.mark.parametrize("existing", [False, True])
def test_search_only_directory_still_allows_existing_lock(tmp_path, monkeypatch, existing):
    path = tmp_path / "lock"
    if existing:
        path.touch()
        path.chmod(0o600)
    original = os.open

    def restricted(name, flags, *args):
        if name == tmp_path:
            raise PermissionError
        return original(name, flags, *args)

    monkeypatch.setattr(os, "open", restricted)
    with closing(_FileLock(path, mode=0o660)) as holder:
        assert holder.try_lock(exclusive=True)
    assert path.stat().st_mode & 0o777 == (0o600 if existing else 0o660)


@pytest.mark.parametrize("persistent", [False, True])
def test_unguarded_open_retries_only_until_publication_deadline(tmp_path, monkeypatch, persistent):
    _posix_flags(monkeypatch)
    path = tmp_path / "lock"
    path.touch()
    original = os.open
    attempts = []
    sleeps = []
    ticks = iter([0, live_workers.PROBE_S / 2, live_workers.PROBE_S])

    def restricted(name, flags, *args):
        assert name == path and flags & os.O_RDWR
        attempts.append(name)
        if persistent or len(attempts) == 1:
            raise PermissionError("publication pending")
        return original(name, flags, *args)

    monkeypatch.setattr(live_workers, "time", SimpleNamespace(
        monotonic=lambda: next(ticks), sleep=sleeps.append))
    monkeypatch.setattr(os, "open", restricted)
    monkeypatch.setattr(os, "fchmod", lambda *args: pytest.fail("unguarded chmod"), raising=False)
    if persistent:
        with pytest.raises(PermissionError, match="publication pending"):
            live_workers._open_winner(path, 0o660, widen=False)
    else:
        os.close(live_workers._open_winner(path, 0o660, widen=False))
    assert len(attempts) == 2
    assert len(sleeps) == 1 and 0 < sleeps[0] <= live_workers.PROBE_S / 2


@pytest.mark.parametrize("denied", ["unguarded", "read", "chmod"])
def test_losing_creator_retries_until_winner_is_accessible(tmp_path, monkeypatch, denied):
    _posix_flags(monkeypatch)
    path = tmp_path / "lock"
    original = os.open
    winner = []
    events = []

    def race(name, flags, *args):
        if flags & os.O_EXCL:
            path.write_bytes(b"winner")
            if os.name != "nt":
                path.chmod(0o600)
            winner.append(path.stat())
            events.append("race")
        elif not flags & os.O_RDWR:
            events.append("read")
            if denied == "read":
                raise PermissionError
        elif winner and "retry" not in events:
            events.append("denied")
            raise PermissionError
        return original(name, flags, *args)

    def unauthorized(fd, mode):
        events.append("chmod")
        raise PermissionError

    ticks = iter([0, live_workers.PROBE_S / 2, live_workers.PROBE_S])
    monkeypatch.setattr(live_workers, "time", SimpleNamespace(
        monotonic=lambda: next(ticks), sleep=lambda delay: events.append("retry")))
    monkeypatch.setattr(os, "open", race)
    monkeypatch.setattr(os, "fchmod", unauthorized, raising=False)
    fd = live_workers._open_winner(path, 0o600, widen=denied != "unguarded")
    try:
        assert os.path.samestat(winner[0], os.fstat(fd))
        assert os.read(fd, 10) == b"winner"
    finally:
        os.close(fd)
    recovery = {"unguarded": [], "read": ["read"], "chmod": ["read", "chmod"]}
    assert events == ["race", "denied", *recovery[denied], "retry"]
    assert path.stat().st_mode == winner[0].st_mode


@pytest.mark.parametrize("widen", [False, True])
def test_unwritable_directory_preserves_creation_error(tmp_path, monkeypatch, widen):
    _posix_flags(monkeypatch)
    original = os.open

    def restricted(name, flags, *args):
        if flags & os.O_CREAT:
            raise PermissionError("directory unwritable")
        return original(name, flags, *args)

    monkeypatch.setattr(os, "open", restricted)
    with pytest.raises(PermissionError, match="directory unwritable"):
        live_workers._open_winner(tmp_path / "lock", 0o660, widen=widen)


@pytest.mark.skipif(os.name == "nt", reason="POSIX descriptor permissions")
@pytest.mark.parametrize("existing", [False, True])
def test_mode_failure_closes_descriptors_and_keeps_visible_inode(tmp_path, monkeypatch, existing):
    path = tmp_path / "lock"
    if existing:
        path.touch()
        path.chmod(0o600)
    fchmod = os.fchmod
    opened = []
    original = os.open

    def track(*args):
        fd = original(*args)
        opened.append(fd)
        return fd

    def fail_visible(fd, mode):
        if path.exists():
            assert os.fstat(fd).st_ino == path.stat().st_ino
            raise OSError(errno.EIO, "mode failure")
        fchmod(fd, mode)

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", track)
        patch.setattr(os, "fchmod", fail_visible)
        with pytest.raises(OSError, match="mode failure"):
            _FileLock(path, mode=0o660)
    assert list(tmp_path.iterdir()) == [path]
    for fd in opened:
        with pytest.raises(OSError) as error:
            os.fstat(fd)
        assert error.value.errno == errno.EBADF


def test_interrupted_creation_leaves_one_visible_link(tmp_path, monkeypatch):
    path = tmp_path / "lock"

    def interrupted(fd, mode):
        assert os.fstat(fd).st_nlink == 1
        assert path.exists()
        raise OSError(errno.EIO, "publication failed")

    monkeypatch.setattr(os, "fchmod", interrupted, raising=False)
    with pytest.raises(OSError, match="publication failed"):
        live_workers._create_in_place(path, 0o660)
    assert list(tmp_path.iterdir()) == [path]
    assert path.stat().st_nlink == 1


def test_read_only_hardlink_is_rejected_before_chmod(tmp_path, monkeypatch):
    _posix_flags(monkeypatch)
    path = tmp_path / "lock"
    path.touch()
    os.link(path, tmp_path / "alias")
    original = os.open

    def restricted(name, flags, *args):
        if flags & os.O_RDWR:
            raise PermissionError
        return original(name, flags, *args)

    monkeypatch.setattr(os, "open", restricted)
    monkeypatch.setattr(os, "fchmod", lambda *args: pytest.fail("changed hardlink"), raising=False)
    with pytest.raises(OSError, match="single-link"):
        live_workers._open_winner(path, 0o660)


@pytest.mark.parametrize("replace", [False, True])
def test_read_only_owner_reopens_same_inode(tmp_path, monkeypatch, replace):
    _posix_flags(monkeypatch)
    path = tmp_path / "lock"
    other = tmp_path / "other"
    path.write_bytes(b"record")
    other.touch()
    if os.name != "nt":
        path.chmod(0o400)
    original = os.open
    changed = []
    chmod = getattr(os, "fchmod", None)

    def restricted(name, flags, *args):
        if flags & os.O_RDWR:
            if not changed:
                raise PermissionError
            if replace:
                name = other
        return original(name, flags, *args)

    def widen(fd, mode):
        assert os.fstat(fd).st_ino == path.stat().st_ino
        changed.append(mode)
        if os.name != "nt":
            chmod(fd, mode)

    monkeypatch.setattr(os, "open", restricted)
    monkeypatch.setattr(os, "fchmod", widen, raising=False)
    if replace:
        with pytest.raises(OSError, match="changed during reopen"):
            live_workers._open_winner(path, 0o660)
    else:
        os.close(live_workers._open_winner(path, 0o660))
    if os.name != "nt":
        assert changed == [0o660]
        assert path.stat().st_mode & 0o777 == 0o660
    assert path.read_bytes() == b"record"


@pytest.mark.parametrize("denied", ["read", "chmod", "transient"])
def test_guarded_denial_releases_guard_and_shares_deadline(tmp_path, monkeypatch, denied):
    import sys

    _posix_flags(monkeypatch)
    path = tmp_path / "lock"
    path.touch()
    original = os.open
    directory = os.open(path, os.O_RDONLY)
    events = []
    held = False

    def flock(fd, flags):
        nonlocal held
        assert fd == directory
        if not events:
            events.append("busy")
            raise BlockingIOError(errno.EAGAIN, "busy")
        assert flags == (4 if held else 3)
        held = not held
        events.append("lock" if held else "unlock")

    def restricted(name, flags, *args):
        if name == tmp_path:
            return directory
        assert held
        if denied == "transient" and events.count("lock") == 2:
            return original(name, flags, *args)
        if flags & os.O_RDWR or denied == "read":
            raise PermissionError("denied")
        return original(name, flags, *args)

    def unauthorized(fd, mode):
        assert held
        events.append("chmod")
        if denied == "transient" and events.count("lock") == 2:
            assert mode == 0o660
            return
        raise PermissionError("denied")

    def sleep(delay):
        assert not held
        events.append("sleep")

    ticks = iter([0, live_workers.PROBE_S / 4, live_workers.PROBE_S / 2, live_workers.PROBE_S])
    monkeypatch.setitem(sys.modules, "fcntl", SimpleNamespace(LOCK_EX=1, LOCK_NB=2, LOCK_UN=4, flock=flock))
    monkeypatch.setattr(live_workers, "time", SimpleNamespace(monotonic=lambda: next(ticks), sleep=sleep))
    monkeypatch.setattr(os, "open", restricted)
    monkeypatch.setattr(os, "fchmod", unauthorized, raising=False)
    if denied == "transient":
        with monkeypatch.context() as patch:
            patch.setattr(os, "fstat", lambda fd: SimpleNamespace(
                st_mode=stat.S_IFREG | 0o600, st_nlink=1))
            os.close(live_workers._open_shared_posix(path, 0o660))
        assert events == ["busy", "sleep", "lock", "chmod", "unlock", "sleep", "lock", "chmod"]
        return
    with pytest.raises(PermissionError, match="denied"):
        live_workers._open_shared_posix(path, 0o660)
    attempt = ["lock", "unlock"] if denied == "read" else ["lock", "chmod", "unlock"]
    assert events == ["busy", "sleep", *attempt, "sleep", *attempt]
    assert not held
    with pytest.raises(OSError) as error:
        os.fstat(directory)
    assert error.value.errno == errno.EBADF


@pytest.mark.parametrize("result", ["busy", "retry", "close_error"])
def test_directory_guard_is_bounded_and_closes_descriptors(tmp_path, monkeypatch, result):
    import sys

    _posix_flags(monkeypatch)
    path = tmp_path / "lock"
    path.touch()
    if os.name != "nt":
        path.chmod(0o600)
    directory = os.open(path, os.O_RDONLY)
    original = os.open
    close = os.close
    opened = []
    attempts = []

    def track(name, flags, *args):
        fd = directory if name == tmp_path else original(name, flags, *args)
        opened.append(fd)
        return fd

    def release(fd):
        close(fd)
        if fd == directory and result == "close_error":
            raise OSError(errno.EIO, "directory close")

    def flock(fd, flags):
        assert fd == directory and flags == 3
        attempts.append(fd)
        if result == "busy" or len(attempts) == 1:
            raise BlockingIOError(errno.EAGAIN, "busy")

    ticks = iter([0, live_workers.PROBE_S / 2, live_workers.PROBE_S])
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "fcntl", SimpleNamespace(LOCK_EX=1, LOCK_NB=2, flock=flock))
        patch.setattr(live_workers, "time", SimpleNamespace(
            monotonic=lambda: next(ticks), sleep=lambda delay: None))
        patch.setattr(os, "open", track)
        patch.setattr(os, "close", release)
        if result == "retry":
            os.close(live_workers._open_shared_posix(path, 0o600))
        else:
            with pytest.raises(OSError, match="busy" if result == "busy" else "directory close"):
                live_workers._open_shared_posix(path, 0o600)
    assert len(attempts) == 2
    for fd in opened:
        with pytest.raises(OSError) as error:
            os.fstat(fd)
        assert error.value.errno == errno.EBADF
