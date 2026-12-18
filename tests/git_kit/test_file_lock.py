"""File lock publication and holder records."""

import errno
import os
from contextlib import closing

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

    def denied(path, mode):
        raise PermissionError

    with monkeypatch.context() as patch:
        patch.setattr(os, "chmod", denied)
        _FileLock(path, mode=0o660).close()
    assert path.read_bytes() == b"existing"


@pytest.mark.parametrize("fallback", [False, True])
def test_concurrent_publication_keeps_the_winner(tmp_path, monkeypatch, fallback):
    path = tmp_path / "lock"
    link = os.link

    def race(source, target):
        target.write_bytes(b"winner")
        if fallback:
            raise OSError(errno.EPERM, "no hard links")
        link(source, target)

    monkeypatch.setattr(os, "link", race)
    monkeypatch.setattr(os, "fchmod", lambda fd, mode: None, raising=False)
    live_workers._publish_posix(path, 0o660)
    assert path.read_bytes() == b"winner"
    assert list(tmp_path.iterdir()) == [path]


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
