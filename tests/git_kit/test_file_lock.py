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
@pytest.mark.parametrize("fallback", [False, True])
def test_shared_mode_overrides_umask_and_only_adds_permissions(tmp_path, monkeypatch, fallback):
    path = tmp_path / "lock"
    link = os.link

    def publish(source, target):
        assert source.stat().st_mode & 0o777 == 0o660
        if fallback:
            raise OSError(errno.EPERM, "no hard links")
        link(source, target)

    monkeypatch.setattr(os, "link", publish)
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


@pytest.mark.parametrize("fallback", [False, True])
def test_concurrent_publication_keeps_the_winner(tmp_path, monkeypatch, fallback):
    path = tmp_path / "lock"
    link = os.link
    winner = []
    changes = []

    def race(source, target):
        target.write_bytes(b"winner")
        if os.name != "nt":
            target.chmod(0o604)
        winner.append(target.stat().st_ino)
        if fallback:
            raise OSError(errno.EPERM, "no hard links")
        link(source, target)

    monkeypatch.setattr(os, "link", race)
    if os.name == "nt":
        # Exercise both losing paths with real files and simulated POSIX modes.
        for flag in ("O_NOFOLLOW", "O_NONBLOCK", "O_NOCTTY"):
            monkeypatch.setattr(os, flag, 0, raising=False)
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
def test_search_only_directory_still_allows_existing_lock(tmp_path, monkeypatch):
    path = tmp_path / "lock"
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
    assert path.stat().st_mode & 0o777 == 0o600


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

    def unsupported(*args):
        raise OSError(errno.EPERM, "no hard links")

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", track)
        patch.setattr(os, "link", unsupported)
        patch.setattr(os, "fchmod", fail_visible)
        with pytest.raises(OSError, match="mode failure"):
            _FileLock(path, mode=0o660)
    assert list(tmp_path.iterdir()) == [path]
    for fd in opened:
        with pytest.raises(OSError) as error:
            os.fstat(fd)
        assert error.value.errno == errno.EBADF


@pytest.mark.parametrize("failure", ["fchmod", "link"])
def test_publication_failure_cleans_up_private_file(tmp_path, monkeypatch, failure):
    def fail(*args):
        raise OSError(errno.EIO, "publication failed")

    if failure == "link":
        monkeypatch.setattr(os, "fchmod", lambda fd, mode: None, raising=False)
    monkeypatch.setattr(os, failure, fail, raising=False)
    with pytest.raises(OSError, match="publication failed"):
        live_workers._publish_posix(tmp_path / "lock", 0o660)
    assert not list(tmp_path.iterdir())
