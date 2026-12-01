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

import os
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO, Iterator, Union

# Lock files this process holds -> (pid, holding thread).
_HELD: dict[str, tuple[int, int]] = {}
_HELD_GUARD = threading.Lock()
# Lock file -> the fd holding its lock, for the fork hook below.
_HELD_FDS: dict[str, int] = {}


def _forget_held_after_fork() -> None:
    """In a forked child: forget the parent's locks, and drop the child's
    reference to each locked file. A POSIX flock belongs to the open file
    description the child shares, so a long-lived child would otherwise keep
    the lock after its parent died. The fd is pointed at the null device
    rather than closed — the parent's `with` block may still close it in the
    child — and never `LOCK_UN`ed, which would free the parent's lock while
    it still runs."""
    global _HELD, _HELD_GUARD, _HELD_FDS
    for fd in _HELD_FDS.values():
        try:
            null = os.open(os.devnull, os.O_RDWR)
            try:
                os.dup2(null, fd)
            finally:
                os.close(null)
        except OSError:
            pass
    _HELD, _HELD_FDS = {}, {}
    _HELD_GUARD = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_held_after_fork)


def _try_lock(stream: BinaryIO) -> bool:
    """Lock byte 0 of `stream` without waiting; False when another handle
    holds it. Released by the OS when the process dies."""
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
    with _HELD_GUARD:
        owner = _HELD.get(key)
    if owner is not None and owner[0] == me[0]:
        yield reentrant and owner == me
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if not _try_lock(stream):
            yield False
            return
        with _HELD_GUARD:
            _HELD[key] = me
            _HELD_FDS[key] = stream.fileno()
        try:
            yield True
        finally:
            # A forked child leaving this block shares the parent's lock
            # (POSIX: one open file description); unlocking it would free
            # the parent's.
            if os.getpid() == me[0]:
                with _HELD_GUARD:
                    _HELD.pop(key, None)
                    _HELD_FDS.pop(key, None)
                _unlock(stream)


def is_held(path: Union[str, Path]) -> bool:
    """Whether some process holds `owned(path)` now (this one included)."""
    path = Path(path)
    with _HELD_GUARD:
        owner = _HELD.get(os.path.abspath(path))
    if owner is not None and owner[0] == os.getpid():
        return True
    try:
        stream = path.open("r+b")
    except FileNotFoundError:
        return False
    with stream:
        if not _try_lock(stream):
            return True
        _unlock(stream)
        return False
