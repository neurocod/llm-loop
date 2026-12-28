"""An exclusive ownership lock the OS releases when its holder dies.

Both bridges need one writer per agent: the Codex bridge for an agent's turn
(`codex.store.AgentStore.turn_lock`), the Claude bridge for the worker that
drains an agent's queue (`claude.worker.work`). The lock is the OS's byte lock
on byte 0 of an open file (`msvcrt` on Windows, `flock` elsewhere), so a
killed holder frees it at once — no stale pid, no lease, no silence to age out.

On top of the OS lock this process keeps its own map of the locks it holds,
because the OS alone answers the in-process questions by accident of platform:

- another thread of this process is refused without asking the OS (byte locks
  belong to a handle, and whether a second handle of one process conflicts is
  the platform's choice);
- the holding thread may re-enter only where the caller asks for it
  (`reentrant=True`); otherwise a nested attempt is refused like a stranger's;
- a POSIX `fork` copies the map with the forking thread's ident, so the owner
  is recorded with its pid and the map is reset in the child — the child
  would otherwise take the re-entrant branch and work under a lock it never
  took. The child also drops its reference to each locked file (see
  `_forget_held_after_fork`), and leaving a `with` block in the child never
  unlocks the parent's lock.
"""

from __future__ import annotations

import errno
import os
import threading
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import BinaryIO, Iterator, Union

# Lock files this process holds -> (pid, holding thread).
_HELD: dict[str, tuple[int, int]] = {}
# Lock file -> unbuffered stream that owns its descriptor.
_HELD_STREAMS: dict[str, BinaryIO] = {}
# Guards both maps, and is held across every OS lock taken, recorded or
# released — including `is_held`'s probe — AND across `fork` (the hooks
# below). Without the fork half, a fork from another thread between an OS
# lock succeeding and its stream reaching `_HELD_STREAMS` gave a child the locked
# file description that the child hook never saw: outliving its parent, that
# child kept the lock.
_GUARD = threading.Lock()


def _before_fork() -> None:
    _GUARD.acquire()


def _after_fork_in_parent() -> None:
    _GUARD.release()


def _forget_held_after_fork() -> None:
    """In a forked child: forget the parent's locks, and drop the child's
    reference to each locked file. A POSIX flock belongs to the open file
    description the child shares, so a long-lived child would otherwise keep
    the lock after its parent died. Closing the stream works even if its fd
    exceeds the current soft limit. The inherited ExitStack can close that
    same object again safely after another file has reused the fd number."""
    global _HELD, _GUARD, _HELD_STREAMS
    _GUARD = threading.Lock()
    streams = _HELD_STREAMS.values()
    _HELD, _HELD_STREAMS = {}, {}
    for stream in streams:
        try:
            stream.close()
        except OSError:
            # A close error on one file must not strand the other locks.
            continue


if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_before_fork,
                        after_in_parent=_after_fork_in_parent,
                        after_in_child=_forget_held_after_fork)


def _pad(stream: BinaryIO) -> None:
    """Give an empty lock file the byte that is locked. Older bridges wrote
    it before locking; one of them meeting an empty file whose byte 0 this
    version holds would fail the write with OSError (Windows: a locked
    range) before its own contention check, instead of reading "held"."""
    stream.seek(0, 2)
    if stream.tell() == 0:
        try:
            stream.write(b"0")
        except PermissionError:
            # Another process can pad and lock byte 0 between our seek and
            # write. If the byte now exists, the normal lock attempt can
            # report contention. The stream is unbuffered so close cannot
            # retry the rejected write.
            if os.fstat(stream.fileno()).st_size == 0:
                raise


def _try_lock(stream: BinaryIO, *, strict: bool = False) -> bool:
    """Lock byte 0 of `stream` without waiting; False when another handle
    holds it. Released by the OS when the process dies."""
    stream.seek(0)
    return _try_lock_fd(stream.fileno(), strict=strict)


def _try_lock_fd(fd: int, *, strict: bool = False) -> bool:
    """Lock an open descriptor at its current offset (whole inode on POSIX)."""
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        # msvcrt reports contention as EACCES. Nonblocking flock uses
        # EWOULDBLOCK (usually EAGAIN). Ownership always fails closed.
        contention = (errno.EACCES,) if os.name == "nt" else (errno.EWOULDBLOCK, errno.EAGAIN)
        if strict and exc.errno not in contention:
            raise
        return False
    return True


def _unlock(stream: BinaryIO) -> None:
    stream.seek(0)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_UN)
    except OSError:
        pass


@contextmanager
def owned(path: Union[str, Path], *, reentrant: bool = False) -> Iterator[bool]:
    """Hold the lock on the file `path` (created with its directory) for the
    block; yields False when another process or another thread of this one
    holds it. With `reentrant`, the holding thread entering again yields True
    and the inner block's exit leaves the lock held; without it, that thread
    is refused too."""
    path = Path(path)
    key = os.path.abspath(path)
    me = (os.getpid(), threading.get_ident())
    with _GUARD:
        owner = _HELD.get(key)
    if owner is not None and owner[0] == me[0]:
        yield reentrant and owner == me
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as files:
        with _GUARD:
            # A fork before flock would share the same open description as
            # the future lock, before the child hook could know about it.
            stream = files.enter_context(path.open("a+b", buffering=0))
            _pad(stream)
            locked = _try_lock(stream)
            if locked:
                _HELD[key] = me
                _HELD_STREAMS[key] = stream
        if not locked:
            files.close()
            yield False
            return
        try:
            yield True
        finally:
            # A forked child leaving this block shares the parent's lock
            # (POSIX: one open file description); unlocking it would free
            # the parent's.
            if os.getpid() == me[0]:
                with _GUARD:
                    _HELD.pop(key, None)
                    _HELD_STREAMS.pop(key, None)
                    _unlock(stream)


def is_held(path: Union[str, Path], *, strict: bool = False) -> bool:
    """Whether some process holds `owned(path)` now (this one included).
    Strict probes propagate locking errors other than contention."""
    path = Path(path)
    with _GUARD:
        # A standalone status scan owns no locks. Avoid normalizing every
        # path for an empty map, still under the same fork guard.
        if _HELD:
            owner = _HELD.get(os.path.abspath(path))
            if owner is not None and owner[0] == os.getpid():
                return True
        try:
            # Like owned(), the probe needs only the raw descriptor.
            stream = path.open("r+b", buffering=0)
        except FileNotFoundError:
            return False
        with stream:
            if not _try_lock(stream, strict=strict):
                return True
            _unlock(stream)
            return False
