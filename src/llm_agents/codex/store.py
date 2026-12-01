"""What one agent leaves on disk: its event log and its last answer.

The per-agent half of the package's state. The other half — names, thread ids
and the lock they share — is `registry.py`, and the two stay apart on purpose:
the registry's locking and this layout change for different reasons, so a new
layout (a directory per turn, rotation, compressed old logs) is a change to this
file alone rather than to every command that writes or reads an artifact.

The file names live here and nowhere else. `turn.run_turn` writes both files and
four `cli` commands read or move them; spelled out at each use they were an
unwritten contract between two modules, and renaming either literal made
`result`/`logs` go quiet — the file they look for is simply not there, which is
also what a fresh agent looks like. Tests go through the same object for the
same reason: a test that writes `last.md` by hand stops guarding the name.
"""

from __future__ import annotations

import json
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO, Callable, Iterable, Iterator, Optional

from .events import TurnTrace, iter_log, last_turn_trace
from .paths import state_dir

EVENTS_FILE = "events.jsonl"
ANSWER_FILE = "last.md"
STEER_DIR = "steer"
LOCK_FILE = "turn.lock"

# Lock files this process holds -> (pid, holding thread) (`turn_lock`): byte
# locks belong to a handle, so without this a second `send` from another
# thread of the same process would be told apart only by luck of the OS.
# The pid, and the reset below, because a POSIX fork copies this map with
# the forking thread's ident: the child would take the re-entrant branch
# and run a turn under a lock it never took.
_HELD: dict[str, tuple[int, int]] = {}
_HELD_GUARD = threading.Lock()
# Lock file -> the fd holding its lock, for the fork hook below.
_HELD_FDS: dict[str, int] = {}


def _forget_held_after_fork() -> None:
    """In a forked child: forget the parent's locks, and drop the child's
    reference to each locked file. A POSIX flock belongs to the open file
    description the child shares, so a long-lived child would otherwise keep
    the agent locked after its parent died. The fd is pointed at the null
    device rather than closed — the parent's `with` block may still close
    it in the child — and never `LOCK_UN`ed, which would free the parent's
    lock while it still runs."""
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


class AgentStore:
    """The artifacts of the agent `name` in the current state directory.

    Holds no state of its own: every path is resolved on use, so a store made
    before `CODEX_AGENTS_DIR` changes follows the change, as the free functions
    it replaced did.
    """

    def __init__(self, name: str) -> None:
        self.name = name

    @property
    def dir(self) -> Path:
        return state_dir() / self.name

    @property
    def events_path(self) -> Path:
        """The raw JSON-RPC stream of every turn this agent has run."""
        return self.dir / EVENTS_FILE

    @property
    def answer_path(self) -> Path:
        """The agent's most recent stored answer — what `result` prints."""
        return self.dir / ANSWER_FILE

    @property
    def steer_dir(self) -> Path:
        """Messages queued for the agent's running turn (`steer.SteerInbox`)."""
        return self.dir / STEER_DIR

    @property
    def lock_path(self) -> Path:
        """The file whose OS lock says a process is running this agent's turn
        (`turn_lock`); never archived, since its holder may be live."""
        return self.dir / LOCK_FILE

    def has_artifacts(self) -> bool:
        """Whether an earlier agent of this name left a log, an answer or
        queued messages behind (`archive` moves them)."""
        return any(path.exists() for path in
                   (self.events_path, self.answer_path, self.steer_dir))

    # --- the one writer ---------------------------------------------------

    @contextmanager
    def turn_lock(self) -> Iterator[bool]:
        """Hold this agent's turn for the block; yields False when another
        process — or another thread of this one — holds it.

        The single-writer rule for a thread: one turn of it at a time, from
        `spawn`/`send` through every retry and follow-up of `turn.run_turn`.
        The lock is the OS's on an open file, so a killed holder releases it
        at once — no stale pid, no lease, no silence to age out. Re-entered
        by the thread that holds it, so `cli` can take it before
        `run_turn` takes it again."""
        key = os.path.abspath(self.lock_path)
        me = (os.getpid(), threading.get_ident())
        with _HELD_GUARD:
            owner = _HELD.get(key)
        if owner is not None and owner[0] == me[0]:
            yield owner == me
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+b") as stream:
            if not _try_lock(stream):
                yield False
                return
            with _HELD_GUARD:
                _HELD[key] = me
                _HELD_FDS[key] = stream.fileno()
            try:
                yield True
            finally:
                # A forked child leaving this block shares the parent's
                # lock (POSIX: one open file description); unlocking it
                # would free the parent's turn.
                if os.getpid() == me[0]:
                    with _HELD_GUARD:
                        _HELD.pop(key, None)
                        _HELD_FDS.pop(key, None)
                    _unlock(stream)

    def turn_running(self) -> bool:
        """Whether some process holds `turn_lock` now (this one included)."""
        key = os.path.abspath(self.lock_path)
        with _HELD_GUARD:
            owner = _HELD.get(key)
        if owner is not None and owner[0] == os.getpid():
            return True
        try:
            stream = self.lock_path.open("r+b")
        except FileNotFoundError:
            return False
        with stream:
            if not _try_lock(stream):
                return True
            _unlock(stream)
            return False

    # --- the event log ----------------------------------------------------

    @contextmanager
    def event_log(self) -> Iterator[Callable[[dict], None]]:
        """Open the log for appending and yield the function that appends one
        message, flushed at once so `status` and `logs` see a running turn.

        Held open for a whole turn by `run_turn` rather than reopened per
        event: a turn writes thousands of lines.
        """
        path = self.events_path
        path.parent.mkdir(parents=True, exist_ok=True)
        _terminate_last_line(path)
        with path.open("a", encoding="utf-8") as handle:
            def append(message: dict) -> None:
                handle.write(json.dumps(message, ensure_ascii=False) + "\n")
                handle.flush()
            yield append

    def append_events(self, messages: Iterable[dict]) -> None:
        """Append `messages` in one opening of the log."""
        with self.event_log() as append:
            for message in messages:
                append(message)

    def has_events(self) -> bool:
        return self.events_path.exists()

    def events(self) -> Iterator[dict]:
        """Every parseable message of the log, oldest first — `events.iter_log`."""
        return iter_log(self.events_path)

    def last_turn(self) -> Optional[TurnTrace]:
        """The trace of the last turn, or None without a log or a turn."""
        return last_turn_trace(self.events_path)

    def events_silent_s(self) -> float:
        """Seconds since the log was last written. The log is appended on every
        event, so this is how long the turn writing it has said nothing."""
        return time.time() - self.events_path.stat().st_mtime

    # --- the answer -------------------------------------------------------

    def write_answer(self, text: str) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        self.answer_path.write_text(text, encoding="utf-8")

    def read_answer(self) -> Optional[str]:
        """The stored answer, or None when the agent has never produced one."""
        try:
            return self.answer_path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None

    # --- a reused name ----------------------------------------------------

    def archive(self) -> None:
        """Move the displaced agent's log and answer aside, keeping both.

        Not deletion: the previous run's findings are often the reason a new one
        is being started. Not appending either — `logs` and `result` would then
        mix two unrelated threads under one name and read as if a single agent
        had done all of it. Messages still queued for the displaced agent's
        turn go with them: the new agent's first turn would carry them as
        its own input (`steer.carried_input`).
        """
        currents = (self.events_path, self.answer_path, self.steer_dir)
        stamp = free_archive_stamp(
            lambda s: [_archived_name(c, s) for c in currents])
        for current in currents:
            if current.exists():
                current.replace(_archived_name(current, stamp))

    def archived(self) -> list[Path]:
        """The files earlier runs under this name were moved to, oldest first
        within each kind, events before answers."""
        if not self.dir.exists():
            return []
        found = []
        for current in (self.events_path, self.answer_path):
            prefix, suffix = f"{current.stem}.", current.suffix
            found += sorted(
                self.dir.glob(f"{prefix}*{suffix}"),
                key=lambda p: archive_stamp_order(p.name[len(prefix):-len(suffix)]))
        return found


def _archived_name(current: Path, stamp: str) -> Path:
    return current.with_name(f"{current.stem}.{stamp}{current.suffix}")


def free_archive_stamp(targets: Callable[[str], Iterable[Path]]) -> str:
    """The second-resolution stamp of now, or `<stamp>-2`, `-3`, … when any of
    the paths `targets(stamp)` already exists.

    Two archives of one name in one second are real: a `spawn` whose turn fails
    at once and a scripted retry. `Path.replace` overwrites a file target, so a
    shared stamp silently swapped the previous agent's log — the one the
    archive exists to keep — for the failed run's; onto an existing directory
    it raises instead. All targets of one archive share the suffix, so a log
    and its answer keep pairing by name.
    """
    base = time.strftime("%Y%m%d-%H%M%S")
    stamp, n = base, 1
    while any(path.exists() for path in targets(stamp)):
        n += 1
        stamp = f"{base}-{n}"
    return stamp


def archive_stamp_order(stamp: str) -> tuple[str, int]:
    """Sort key for a `free_archive_stamp` stamp. Plain string order puts
    `<s>-2` before `<s>` (`-` sorts below the `.` that follows a bare stamp)
    and `-10` before `-2`."""
    base, sep, n = stamp.rpartition("-")
    if sep and len(base) == 15 and n.isdigit():
        return base, int(n)
    return stamp, 1


def _terminate_last_line(log_path: Path) -> None:
    """A writer killed mid-line leaves the log without a final newline; the
    next turn's opening record would then be glued onto that fragment, and
    `events.iter_log` would drop the new turn boundary together with the
    fragment — `status` keeping the old trace (review 2026-09-13)."""
    try:
        with log_path.open("rb+") as handle:
            handle.seek(0, 2)
            if handle.tell() == 0:
                return
            handle.seek(-1, 2)
            if handle.read(1) != b"\n":
                handle.write(b"\n")
    except FileNotFoundError:
        return
