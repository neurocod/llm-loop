"""Telling the on-screen counter that this process is a running agent.

A background agent is invisible: the turn takes minutes, the chat that launched
it has moved on, and nothing on screen says work is still happening. `AgentCounter`
(a badge with provider icons and counts at the top, `extras/agent-counter/`) answers
that, and this module is the half that reports. The badge is OPTIONAL: without its
executable this module shows nothing, fails nothing, and says so once (`_complain`).

The report is the CONNECTION, not a message. This process opens the counter's
named pipe when the turn starts and holds it until the turn ends; the count is
the number of open connections. That choice is the whole design, and it buys
three things the obvious alternatives do not:

  * no goodbye to trust. `taskkill /F` (which this package itself uses), an
    unhandled exception, a hung turn killed by hand — every one of them closes
    the handle, because the kernel closes it, and the counter sees a broken pipe;
  * no pid to watch, and so no pid-reuse race and no polling timer;
  * no files. Nothing is written anywhere, so nothing is left behind to go stale
    and nothing has to be swept up after a crash.

What it costs, stated plainly: one thread per turn (`Beacon`), which repeats
the hello every period so that a counter restarted under running agents counts
them again, and a lag of up to that period before it does.

Nothing here may break a turn. Every failure is swallowed; the only trace is one
line on stderr, once per process, because a counter that silently never counts is
worse than no counter at all.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator, Optional

from . import host_policy


# The pipe name, spelled a SECOND time in `extras/agent-counter/Registry.cpp`. A
# disagreement is invisible at runtime — this side finds no server, starts one,
# and still cannot reach it — so a cross-check test
# (`test_the_pipe_prefix_is_spelled_the_same_in_both_halves`, tests/) reads both
# files and refuses a mismatch. Change one, change the other; a running counter
# of the old name stops seeing new clients until it is rebuilt and restarted,
# exactly as a version bump would. An exe built before the change is caught
# before it is started (`_listens_elsewhere`).
PIPE_PREFIX = "llm-agents.v2."

# Set to 0 to keep the counter out of the way (the test suite does exactly that:
# a gate run must not put a window on the operator's screen).
DISABLE_ENV = "AGENT_COUNTER_ENABLED"

# Mirrored by Registry.cpp::normalizedAgentType; the shared gate compares both.
KNOWN_AGENT_TYPES = ("claude", "codex")

# Where the counter is looked for: this variable, else the host's
# `HostPolicy.counter_exes` under its root, most-preferred first. An unbuilt
# exe is not an error: this package works fine without a badge.
EXE_ENV = "AGENT_COUNTER_EXE"

# How long to keep trying to reach a counter we just started. Qt's start-up plus
# the pipe going up is well under a second; the rest is headroom for a machine
# busy with the very agents being counted.
SPAWN_WAIT_S = 3.0
RETRY_STEP_S = 0.05

# Even a silent turn must find a restarted counter before its 20 s idle exit.
# Ten seconds leaves a second opportunity if a write races the restart.
HELLO_PERIOD_S = 10

# How long `close` lets the heartbeat finish a pending hello before cancelling
# it. A counter that reads answers in well under a millisecond; one that does
# not read must not hold the end of a turn for longer than this.
CLOSE_FLUSH_S = 0.5
# How long `close` then keeps cancelling a write that has not yet reached the
# pipe (Beacon._cancel_write), and how often: a write enters WriteFile within
# microseconds of being flagged unless its thread is descheduled.
CLOSE_CANCEL_S = 0.5
CLOSE_CANCEL_POLL_S = 0.005

# `exe --pipe-name` answers in 0.04-0.05 s (Release and Debug, measured
# 2026-11-07); the rest is headroom for a loaded machine. Asked once per exe
# per process, so even a timeout costs one turn this much, not every turn.
PIPE_NAME_TIMEOUT_S = 5.0

# ERROR_PIPE_BUSY is NOT "nobody is there": the pipe exists and every instance
# is momentarily taken, and Windows prescribes waiting for one. Read as absence
# it starts a second counter, which can only lose the claim and exit — and if
# the real counter stays busy past the retry window, the turn goes uncounted for
# its whole life. So it is waited out where it happens.
WIN_ERROR_PIPE_BUSY = 231
BUSY_WAIT_S = 1.0

# Mirrors the counter's own cap: a longer label would be cut there anyway, and
# bounded here one hello never exceeds one pipe buffer.
MAX_LABEL_CHARS = 120

# The hello's optional weekly-limit REMAINDER (0..100, whole percent), read by
# `Registry::handleLine` / `weekLeftFrom` in extras/agent-counter/Registry.cpp.
WEEK_LEFT_FIELD = "week_left"

# Windows' CreateProcess flag; `subprocess` does not name it.
CREATE_BREAKAWAY_FROM_JOB = 0x01000000

_complained = False
# Provider types already told "no weekly figure" in this process: a worker
# runs turn after turn, and a field the provider dropped for good would
# otherwise add the same line to its log once per turn.
_week_complained: set[str] = set()
# Guards both "once" flags above: `_complain` is reachable from a provider
# stream's thread (`Beacon.report_week_used`) while the turn's own thread
# announces, and an unlocked check-then-set can print the line twice.
_once_lock = threading.Lock()
# What each exe answered to `--pipe-name` in this process (None: no answer),
# keyed by path AND modification time: a long-lived host must ask again once
# the stale exe it was refusing has been rebuilt.
_exe_pipe_names: dict[tuple[str, Optional[int]], Optional[str]] = {}


def _fold_user(raw: str) -> str:
    """The user name as it appears in the pipe name.

    ASCII-only and crude on purpose: `Registry.cpp` reproduces this character
    for character, and anything richer (Python's Unicode-aware `lower` against
    Qt's) could differ on a name neither author will ever type.
    """
    kept = [ch.lower() if "A" <= ch <= "Z" else ch
            for ch in raw
            if ("A" <= ch <= "Z") or ("a" <= ch <= "z") or ("0" <= ch <= "9")]
    return "".join(kept)[:32] or "anon"


def pipe_path() -> str:
    return r"\\.\pipe\%s%s" % (PIPE_PREFIX, _fold_user(os.environ.get("USERNAME", "")))


def counter_exes() -> list[Path]:
    """The counter executables that exist, most preferred first: the
    `EXE_ENV` override alone when it is set, else the host policy's."""
    override = os.environ.get(EXE_ENV)
    if override:
        path = Path(override)
        return [path] if path.is_file() else []
    return [path for path in host_policy.counter_paths() if path.is_file()]


def counter_exe() -> Optional[Path]:
    found = counter_exes()
    return found[0] if found else None


def _complain(reason: str) -> None:
    """Say once, on stderr, that the badge will not be showing this agent.

    Once because a turn prints a report the operator reads, and a repeated
    diagnostic about a decoration would bury it. Not never, because a mismatched
    pipe name or a counter that refuses to start is exactly the failure this
    module cannot detect any other way.
    """
    global _complained
    with _once_lock:
        if _complained:
            return
        _complained = True
    try:
        print(f"agent_counter: agent counter unavailable ({reason})", file=sys.stderr)
    except Exception:  # noqa: BLE001
        # Reporting must not become the failure it reports. This runs from
        # inside `announce`'s own except block, so a closed or broken stderr
        # here would raise straight past it and into the turn.
        pass


def _complain_week(agent_type: str, why: str) -> None:
    """One line, once per provider per process, when a turn ended without a
    weekly figure: the badge then shows the count alone, and this line is
    what tells a missing figure apart from a counter that drew nothing."""
    with _once_lock:
        if agent_type in _week_complained:
            return
        _week_complained.add(agent_type)
    try:
        print(f"agent_counter: no weekly-limit figure for {agent_type} ({why}); "
              f"the badge shows the count alone", file=sys.stderr)
    except Exception:  # noqa: BLE001 - see `_complain`
        pass


def _line(message: dict) -> bytes:
    return json.dumps(message).encode("utf-8") + b"\n"


class Beacon:
    """What `announce` yields: the running agent's way to tell the badge how
    much of its provider's WEEKLY limit is left.

    The figure travels as the same hello repeated with `week_left` added — not
    as a new op, because a counter built before the field drops a client on an
    unknown op and would stop counting this agent (Registry.cpp, handleLine).

    Every write is the heartbeat thread's, and it writes outside the lock: a
    counter that stops reading (suspended in a debugger, wedged) blocks that
    thread alone, never the turn, a provider thread reporting a figure, or
    `close`. A figure only updates the hello and wakes the heartbeat, so
    figures reported faster than they are written collapse into the latest.

    A disabled or unreachable counter yields a Beacon with no handle, on which
    every call is a no-op, so callers report without asking first.
    """

    def __init__(self, handle: Optional[object] = None, hello: Optional[dict] = None,
                 agent_type: str = "unknown") -> None:
        self._handle = handle
        self._hello = hello or {}
        self._agent_type = agent_type
        # Guards the hello, the handle and the flags below; never held across
        # a write or a connect.
        self._lock = threading.Lock()
        self._stop = threading.Event()
        # A changed hello, a broken pipe or `close`: act now, not a period later.
        self._wake = threading.Event()
        # The hello has changed since it was last written (the first one too).
        self._dirty = True
        # The heartbeat is inside a write on `_handle`: `close` must leave the
        # handle to it, cancelling the write instead of closing under it.
        self._writing = False
        self._heartbeat: Optional[threading.Thread] = None
        self._figures = 0
        self._why = ""
        if handle is not None:
            self._heartbeat = threading.Thread(target=self._run, daemon=True)
            try:
                self._heartbeat.start()
            except RuntimeError as exc:
                self._heartbeat = None
                self._close_handle()
                _complain(str(exc))

    def _run(self) -> None:
        """The sole writer: the hello when it changed, again every
        HELLO_PERIOD_S, and on a fresh connection after the pipe broke.

        A reconnect only CONNECTS. Starting a counter is left to a turn's
        `announce` and to a core lease, so `AgentCounter --quit` stays quit
        while agents run, and a restarted counter still hears every running
        beacon within one period."""
        fresh = False
        while True:
            with self._lock:
                stopping = self._stop.is_set()
                handle = self._handle
                line = _line(self._hello) if handle is not None and self._dirty else None
                if line is not None:
                    self._dirty = False
                    self._writing = True
            if line is not None:
                try:
                    handle.write(line)
                    failed = False
                except Exception:  # noqa: BLE001 - a decoration must not fail a turn
                    failed = True
                with self._lock:
                    self._writing = False
                    if failed:
                        self._close_handle_locked()
                        self._dirty = True
                        # A counter that accepts and at once breaks must not
                        # be reconnected in a tight loop: only an established
                        # connection's failure retries before the period.
                        if not fresh:
                            self._wake.set()
                fresh = False
            elif handle is None and not stopping:
                try:
                    handle = _connect()
                except Exception:  # noqa: BLE001 - the next period retries
                    handle = None
                if handle is not None:
                    with self._lock:
                        if not self._stop.is_set():
                            self._handle, handle = handle, None
                            self._dirty = fresh = True
                            continue
                    _close_quietly(handle)
            if stopping:
                self._close_handle()
                return
            if not self._wake.wait(HELLO_PERIOD_S):
                with self._lock:
                    self._dirty = True
            self._wake.clear()

    def report_week_used(self, used: Optional[float], why: str = "") -> None:
        """The provider's weekly utilisation in PERCENT (both providers report
        it used, not left), or None with `why` when its report had no figure.

        The remainder is floored — the badge never shows more left than there
        is — after rounding away float noise, since a fraction times 100 can
        land a hair OVER a whole number: Claude's 0.55 becomes
        55.00000000000001, and a bare floor shows 44 % left instead of 45.
        A report without a figure changes nothing: a weekly remainder moves
        slowly, and one empty report must not blank a figure already shown.
        """
        if self._heartbeat is None:
            return
        if (not isinstance(used, (int, float)) or isinstance(used, bool)
                or not math.isfinite(used)):
            self._why = why or "the provider's report carried no weekly figure"
            return
        left = min(100, max(0, math.floor(round(100.0 - float(used), 6))))
        with self._lock:
            self._figures += 1
            if self._stop.is_set() or left == self._hello.get(WEEK_LEFT_FIELD):
                return
            self._hello[WEEK_LEFT_FIELD] = left
            self._dirty = True
        self._wake.set()

    def _close_handle_locked(self) -> None:
        handle, self._handle = self._handle, None
        _close_quietly(handle)

    def _close_handle(self) -> None:
        with self._lock:
            self._close_handle_locked()

    def _cancel_write(self) -> None:
        """Close the handle, or fail the heartbeat's write on it, which then
        closes it.

        The cancel is REPEATED: `_writing` is set under the lock before the
        write reaches WriteFile, and a cancel landing in that gap cancels
        nothing, after which the write would block on a counter that does not
        read. Past CLOSE_CANCEL_S the handle is left to the heartbeat: closing
        it under the write would not fail the write but wait for it, since the
        CRT locks the descriptor across `_write` and `_close` alike."""
        deadline = time.monotonic() + CLOSE_CANCEL_S
        while True:
            with self._lock:
                if not self._writing:
                    self._close_handle_locked()
                    return
                _cancel_pending_io(self._handle)
            if time.monotonic() >= deadline:
                return
            time.sleep(CLOSE_CANCEL_POLL_S)

    def close(self) -> None:
        """Release the registration; say once if no weekly figure ever came.

        Gives the heartbeat CLOSE_FLUSH_S to write a pending hello (the last
        weekly figure of the turn), then cancels whatever write is still
        pending (`_cancel_write`, CLOSE_CANCEL_S at most) and returns: it
        never waits on the counter.

        The weekly line only for the providers that do report a figure: an
        untyped sender has no source, and saying so every turn would be noise
        about nothing."""
        with self._lock:
            self._stop.set()
            live = self._handle is not None
        self._wake.set()
        heartbeat = self._heartbeat
        if heartbeat is not None and heartbeat is not threading.current_thread():
            heartbeat.join(CLOSE_FLUSH_S)
            self._cancel_write()
        else:
            self._close_handle()
        if live and self._figures == 0 and self._agent_type in KNOWN_AGENT_TYPES:
            _complain_week(self._agent_type,
                           self._why or "the provider stream carried none this turn")


def _close_quietly(handle: Optional[object]) -> None:
    if handle is not None:
        try:
            handle.close()
        except OSError:
            pass


def _cancel_pending_io(handle: Optional[object]) -> None:
    """Fail a write blocked on `handle` from another thread (CancelIoEx also
    reaches synchronous I/O); its writer then sees an error. Best effort: a
    fake or already-closed handle is left alone."""
    if handle is None or os.name != "nt":
        return
    try:
        import ctypes
        import msvcrt
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CancelIoEx.argtypes = (ctypes.c_void_p, ctypes.c_void_p)
        kernel32.CancelIoEx(ctypes.c_void_p(msvcrt.get_osfhandle(handle.fileno())), None)
    except Exception:  # noqa: BLE001 - see the docstring
        pass


def _connect() -> Optional[object]:
    """Open the counter's pipe, or None if nothing is listening.

    "Busy" and "absent" are answered differently on purpose — see
    WIN_ERROR_PIPE_BUSY. Only a pipe that is not there at all returns None
    quickly; a busy one is waited for, because starting a rival counter cannot
    help and losing the registration is the cost of getting it wrong.
    """
    deadline = time.monotonic() + BUSY_WAIT_S
    while True:
        try:
            return open(pipe_path(), "r+b", buffering=0)
        except FileNotFoundError:
            return None
        except OSError as exc:
            if getattr(exc, "winerror", None) != WIN_ERROR_PIPE_BUSY:
                raise
            if time.monotonic() >= deadline:
                return None
            time.sleep(RETRY_STEP_S)


def _spawn(exe: Path) -> None:
    # Detached and window-less: the counter outlives this turn on purpose (the
    # next agent should find it already up), and inheriting this process's
    # handles would keep the pipe of a finished turn open.
    flags = 0
    if os.name == "nt":
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NO_WINDOW
    options = dict(close_fds=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)
    if os.name == "nt":
        # Out of any job this process runs in: started from inside a leased
        # run (`cores.Job`, kill-on-close), the counter would otherwise die
        # with that run and take every other lease and agent with it. A job
        # that forbids breaking away refuses the flag; then it starts inside.
        try:
            subprocess.Popen([str(exe)], creationflags=flags | CREATE_BREAKAWAY_FROM_JOB, **options)
            return
        except OSError:
            pass
    subprocess.Popen([str(exe)], creationflags=flags, **options)


def _pipe_name_of(exe: Path) -> Optional[str]:
    """The pipe name `exe --pipe-name` answers, cached per (path, mtime); None
    for no answer (an exe older than the flag, a crash, a timeout)."""
    try:
        mtime: Optional[int] = exe.stat().st_mtime_ns
    except OSError:
        mtime = None
    key = (str(exe), mtime)
    if key not in _exe_pipe_names:
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        try:
            done = subprocess.run([str(exe), "--pipe-name"], capture_output=True, text=True,
                                  timeout=PIPE_NAME_TIMEOUT_S, creationflags=flags)
            _exe_pipe_names[key] = done.stdout.strip() if done.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            _exe_pipe_names[key] = None
    return _exe_pipe_names[key] or None


def _listens_elsewhere(exe: Path) -> Optional[str]:
    """The pipe name `exe` listens on when it is NOT this client's, else None.

    An exe built before a `PIPE_PREFIX` change would be started on every turn
    and waited for `SPAWN_WAIT_S` in vain; asking it first turns that into one
    line and no spawn. No answer is not a mismatch (`_open_or_start` still
    tries such an exe, after every confirmed one).
    """
    named = _pipe_name_of(exe)
    return named if named and pipe_path() != "\\\\.\\pipe\\" + named else None


def _open_or_start(complain: Callable[[str], None] = _complain) -> Optional[object]:
    """Connect, starting the counter first if nobody listens; None with one
    `complain(reason)` when it cannot be had. The core lease (`cores`) passes
    its own sink: its one line names the fallback it takes, not the badge.

    Every candidate (`counter_exes`) that does not listen elsewhere is tried
    in turn until one is reached: first those that CONFIRM this client's pipe
    name, then those that give no answer (an exe older than `--pipe-name`, or
    one that crashes on it), each in the host's order. One checkout's stale or
    broken build must not hide another's current one (a host naming several,
    e.g. a main tree's and a worktree's), and a start or connect that fails
    moves on to the next. The one complaint names every attempt and every
    stale build."""
    handle = _connect()
    if handle is not None:
        return handle
    candidates = counter_exes()
    if not candidates:
        override = os.environ.get(EXE_ENV)
        named = host_policy.counter_paths()
        complain(f"{EXE_ENV}={override} is not a file" if override else
                 f"{named[0].name} is not built" if named else
                 "no counter executable (the host policy names none)")
        return None
    confirmed: list[Path] = []
    unknown: list[Path] = []
    stale_ones = []
    for candidate in candidates:
        named = _pipe_name_of(candidate)
        if named is None:
            unknown.append(candidate)
        elif pipe_path() == "\\\\.\\pipe\\" + named:
            confirmed.append(candidate)
        else:
            stale_ones.append(f"{candidate} listens on {named}")
    if not confirmed and not unknown:
        complain(f"{'; '.join(stale_ones)}, not {pipe_path()}; "
                 f"rebuild {'it' if len(stale_ones) == 1 else 'one of them'}")
        return None
    failures = []
    for number, exe in enumerate(confirmed + unknown):
        if number:
            # The previous one may have come up just after its wait ended.
            handle = _connect()
            if handle is not None:
                return handle
        try:
            _spawn(exe)
        except OSError as exc:
            failures.append(f"cannot start {exe}: {exc}")
            continue
        deadline = time.monotonic() + SPAWN_WAIT_S
        while time.monotonic() < deadline:
            time.sleep(RETRY_STEP_S)
            handle = _connect()
            if handle is not None:
                return handle
        failures.append(f"started {exe.name} but could not reach it on {pipe_path()}")
    complain("; ".join(failures + [f"{line} (skipped)" for line in stale_ones]))
    return None


@contextmanager
def announce(label: str, *, agent_type: str = "unknown", disable_env: str | None = None) -> Iterator[Beacon]:
    """Count this process as one running agent for the length of the block.

    Counter setup/cleanup never fails the body; exceptions from the body propagate.
    AGENT_COUNTER_ENABLED=0 disables both providers; disable_env adds a provider
    switch such as CODEX_AGENTS_COUNTER or CLAUDE_AGENTS_COUNTER.
    agent_type is explicit wire metadata, independent of the human label.
    Unspecified/unrecognized types remain visible as an unbranded group.
    The yielded `Beacon` carries the weekly-limit figure, if the caller has one.
    """
    if os.name != "nt" or any(os.environ.get(key, "").strip() == "0"
                              for key in (DISABLE_ENV, disable_env) if key):
        yield Beacon()
        return
    handle = None
    hello = {"op": "hello", "label": label[:MAX_LABEL_CHARS],
             "agent_type": agent_type if agent_type in KNOWN_AGENT_TYPES else "unknown"}
    try:
        handle = _open_or_start()
    except Exception as exc:  # noqa: BLE001 - see the docstring: nothing propagates
        _complain(str(exc))
    beacon = Beacon(handle, hello, hello["agent_type"])
    try:
        yield beacon
    finally:
        # Closing is what decrements the count. It happens here for a tidy exit
        # and in the kernel for every other kind, which is the point of holding
        # a handle rather than sending a message.
        beacon.close()
