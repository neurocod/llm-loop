"""Lease CPU cores from the counter for one heavy child process.

    python -m llm_agents.cores run --want 8 --min 2 [--run R] -- npm test
    python -m llm_agents.cores status [--table]
    python -m llm_agents.cores hold --want 3 [--min M] [--wait S] [--label L] [--run R] [--reserve] [--try | --now]
    python -m llm_agents.cores progress --run R --done D --total T [--slot S]
    python -m llm_agents.cores budget [N|off]
    python -m llm_agents.cores log [--tail N] [--path]

A test suite, a compiler and a probe batch started side by side each take
every core, none knowing of the others, and a timeout under that load stops
meaning a defect. `run` asks the core broker inside `AgentCounter`
(`extras/agent-counter/CoreBroker.h` has the rules: what "free" is, first
come first served, a waiter's patience) for up to `--want` cores, at least
`--min`, and starts the child with the answer K in `LLM_CORES` (`LEASE_ENV`).
Reading it is the child's business — or its wrapper's: this module knows no
test runner's or compiler's flags.

The lease is the CONNECTION, exactly as an agent's registration is
(`agent_counter`'s docstring): it is held for the child's whole life and
returned when this process exits, however it exits — a `taskkill /F` of this
wrapper closes the handle in the kernel, and the broker hands the cores to
the next waiter. There is no "release" message to forget. And the child goes
with it: `run` puts it in a kill-on-close job object (`Job`), so a wrapper
killed without `/T` does not leave a child burning K cores nobody holds.
The job closes armed after a normal exit too, unless the caller opts in to
keeping what a build leaves behind (`run`'s `keep_descendants`,
`--keep-descendants`). With `--allow-shrink` a supporting broker lets the
direct child lower its ceiling via `LLM_CORES_SHRINK` and `write_shrink`.
Nested runs never receive this channel.

Nested runs do not lease again: an inner `run` (one whose environment already
carries `LEASE_ENV`) takes min(want, outer K) of the OUTER lease. Several
inner runs started side by side therefore SHARE those K cores — the caller
that starts them in parallel divides K among them, as it would have divided
the machine. Leasing them from the broker under the outer budget would need
the outer wrapper to serve a sub-broker of its own while it waits on its
child, for a pattern no caller has.

Nothing here may fail the run it wraps. Without a broker — the counter not
built, `AGENT_COUNTER_ENABLED=0`, not Windows, a counter that refuses or
does not answer — the child runs exactly as it would have without this
wrapper (`LLM_CORES` left as it was, so its own defaults, all cores), and one
line on stderr says why. Its exit code is returned unchanged, always.

Unless the HOST says otherwise: a host whose runs share one machine may refuse
a run without a broker (`HostPolicy.no_broker`), since an unleased run takes
every core beside the leased ones and nobody sees it. Then the lease raises
`NoBroker` with the host's exit code, and `run`/`hold` start nothing and exit
with it. The empty policy never refuses.

Leases are LABELLED for the people reading the badge, not for the broker's
rules (allocation ignores them): which checkout asked (`SLOT_ENV`), which run
the lease belongs to (`RUN_ENV`, begun at `RUN_STARTED_ENV`). A runner wraps
itself in `labelled_run`, so every lease its children take — a build inside a
test inside a mutation batch — reports as that one outer run, and reports how
far it has got with `progress`. A counter that predates labels still leases;
one line says so.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from collections import deque
from contextlib import contextmanager, nullcontext
from pathlib import Path
from threading import Lock
from typing import Callable, Iterator, Optional, Sequence

from llm_loop import win_job

from . import agent_counter, host_policy

# The variable the child reads its lease from: a whole number >= 1.
LEASE_ENV = "LLM_CORES"
SHRINK_ENV = "LLM_CORES_SHRINK"


def write_shrink(path: Path, request: bytes) -> None:
    """Share delete access with the Windows owner. Never recreate a dead channel."""
    import _winapi

    # O_TEMPORARY on a writer would mark the file for deletion on its
    # first close, preventing subsequent updates.
    share = 1 | 2 | 4  # FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE
    handle = _winapi.CreateFile(str(path), _winapi.GENERIC_WRITE, share, 0,
                                5, 0, 0)  # TRUNCATE_EXISTING
    try:
        _winapi.WriteFile(handle, request)
    finally:
        _winapi.CloseHandle(handle)


class _Drain:
    """One direct child's monotonically decreasing ceiling. Only the wrapper
    owns the pipe. A missing or partial file update leaves the grant intact."""

    def __init__(self):
        self.channel = None
        self.path = None
        self.transport = None
        self.held = 0

    def offer(self, env, say):
        if self.transport is None:
            return
        try:
            self.channel = tempfile.NamedTemporaryFile()
            self.path = Path(self.channel.name)
            env[SHRINK_ENV] = str(self.path)
        except OSError as exc:
            say(f"cannot offer lease reduction: {exc}")

    def update(self, say):
        try:
            self.channel.seek(0)
            raw = self.channel.read()
            if not raw.endswith(b"\n") or not raw[:-1].isdigit():
                return
            keep = int(raw)
            if 0 < keep < self.held:
                self.transport.send({"op": "shrink", "cores": keep})
                say(f"returning {self.held - keep} cores, keeping {keep}")
                self.held = keep
        except (OSError, ValueError, Closed) as exc:
            say(f"lease reduction failed: {exc}")
            self.close()

    def close(self):
        if self.path is not None:
            try:
                self.channel.close()
            except OSError:
                pass
            self.path = None

# How long a request below its `min` waits before the broker grants `min`
# anyway, marked forced (CoreBroker::settle). The counter's own default for a
# request without `wait_s` is the same figure (Registry.cpp, kDefaultWaitS).
# Five minutes: longer than the suite-sized runs it waits behind usually
# take, short enough that a gate stuck behind a neighbour's hour-long batch
# runs over-committed instead of looking hung.
DEFAULT_WAIT_S = 300.0

# The broker answers a lease within its own tick (1 s) once it may grant; the
# client gives up only past the longest FIFO patience plus this,
# so a hung counter costs a run this much and then the no-broker fallback —
# never a wait for ever.
ANSWER_SLACK_S = 15.0
POLL_S = 0.05
RESIZE_WRITE_S = 2 * POLL_S
RESIZE_REPLY_S = 0.3

WIN_ERROR_BROKEN_PIPE = 109

# The labels (module docstring) a process tree's leases and progress reports
# carry by default. A label the counter would refuse — empty, too long, a
# start time that is not a number — is clipped or left out here instead: a
# cosmetic field must never cost the lease (`bad-lease`).
SLOT_ENV = "LLM_SLOT"
RUN_ENV = "LLM_RUN"
RUN_STARTED_ENV = "LLM_RUN_STARTED"
# The process that began the run (`labelled_run`): the counter watches it and
# shows the run ended once it exits, rather than guessing from silence.
RUN_PID_ENV = "LLM_RUN_PID"
MAX_SLOT_CHARS = 32
MAX_RUN_CHARS = 120

# A progress report is sent once per step of a run that must not wait on it:
# one connect (`agent_counter._connect`, at most its busy wait) and this long
# for the answer, which the counter gives within its own event loop turn.
PROGRESS_ANSWER_S = 1.0

PREDATES_LABELS = ("the running counter predates run labels: rebuild AgentCounter and "
                   "`AgentCounter --quit` the old one (the lease goes on unlabelled)")
PREDATES_PROGRESS = ("the running counter predates progress: rebuild AgentCounter and "
                     "`AgentCounter --quit` the old one")

# The exit code of a run interrupted (Ctrl+C) before its child started: the
# shell convention for SIGINT, 128 + 2.
INTERRUPTED_EXIT = 130


class Job:
    """A Windows job object holding the leased child and its descendants.

    Two jobs in one: KILL_ON_JOB_CLOSE ends the child when the last handle
    goes — this wrapper's, and the broker's, which opens the job by `name`
    (sent in the lease) to read its CPU time and so tell the lease's own load
    from foreign load (`CoreBroker::addSample`). BREAKAWAY_OK lets a process
    meant to outlive the run leave it (`agent_counter._spawn`: a counter
    started from inside a leased run must not die with it).

    The child is started SUSPENDED and resumed once it is in the job
    (`win_job.start`), so no grandchild can be spawned outside it in between.
    """

    def __init__(self, name: str, handle: int) -> None:
        self.name = name
        self._handle = handle

    @classmethod
    def create(cls) -> "Job":
        """A new named job; OSError when Windows will not make one."""
        # Session-local and unguessable enough: the broker runs as the same
        # user in the same session, and only ever opens it for a query.
        name = f"Local\\llm-cores-{os.getpid()}-{uuid.uuid4().hex[:12]}"
        return cls(name, win_job.create(name, win_job.KILL_ON_JOB_CLOSE | win_job.BREAKAWAY_OK))

    def start(self, argv: Sequence[str], env: dict, popen=subprocess.Popen):
        """Start `argv` inside the job. OSError from the start itself; a child
        that cannot be put in the job is killed and the error raised, so the
        caller can start it plainly instead."""
        return win_job.start(self._handle, argv, popen, env=env)

    def disarm(self) -> None:
        """Clear KILL_ON_JOB_CLOSE, keeping BREAKAWAY_OK, so closing the job
        afterwards leaves what still runs in it alone. For a child that ended
        NORMALLY and left processes running on purpose: MSBuild's reusable
        nodes, or an `mspdbsrv.exe` another slot's build may be talking to —
        killing those with the job breaks that build. OSError when Windows
        refuses (the job then stays armed)."""
        win_job.set_limits(self._handle, win_job.BREAKAWAY_OK)

    def terminate(self, code: int = INTERRUPTED_EXIT) -> None:
        win_job.kernel32().TerminateJobObject(self._handle, code)

    def end(self, timeout_s: float, code: int = INTERRUPTED_EXIT) -> bool:
        """Terminate the job and wait, up to `timeout_s`, until its processes
        have exited (`win_job.terminate_and_wait`): for a caller about to hand
        its tree lock on, which must not leave a compiler still writing."""
        return win_job.terminate_and_wait(self._handle, code, int(timeout_s * 1000))

    def close(self) -> None:
        if self._handle:
            win_job.kernel32().CloseHandle(self._handle)
            self._handle = 0


class Closed(Exception):
    """The counter closed the connection."""


class NoBroker(Exception):
    """The host refused a run without a broker (`HostPolicy.no_broker`): its
    line was said already; `code` is the exit code the host asked for."""

    def __init__(self, code: int, line: str) -> None:
        super().__init__(line)
        self.code = code


class PipeTransport:
    """Line-delimited JSON over the counter's pipe handle, read WITHOUT blocking.

    A blocking `read` on the handle cannot be given a timeout, and reading on a
    helper thread is worse: Windows serializes synchronous I/O on one handle, so
    a read parked on a thread would also block the close at the end. So the
    pipe is peeked (`PeekNamedPipe`) and only what is already there is read.
    """

    def __init__(self, handle) -> None:
        self._handle = handle
        self._pending = b""

    def send(self, message: dict) -> None:
        data = json.dumps(message).encode("utf-8") + b"\n"
        if message.get("op") in ("grow", "shrink"):
            # This pipe now belongs to a granted lease. A stalled reader
            # must not block a phase transition (including rollback) or
            # drain. PIPE_NOWAIT on a byte pipe permits short writes.
            import _winapi
            import msvcrt

            handle = msvcrt.get_osfhandle(self._handle.fileno())
            _winapi.SetNamedPipeHandleState(handle, 1, None, None)
            # A zero-buffer server may still be posting its next read
            # after a shrink. Allow two polling intervals for each write.
            deadline = time.monotonic() + RESIZE_WRITE_S
            while data:
                # Read the native count. Some CRT versions surface a
                # zero-byte nonblocking write as ENOSPC through FileIO.
                written, _ = _winapi.WriteFile(handle, data)
                if written:
                    data = data[written:]
                if data:
                    if time.monotonic() >= deadline:
                        raise Closed("counter did not accept a complete resize request")
                    time.sleep(0.001)
            return
        self._handle.write(data)

    def _available(self) -> int:
        import ctypes
        import msvcrt
        from ctypes import wintypes

        avail = wintypes.DWORD(0)
        os_handle = msvcrt.get_osfhandle(self._handle.fileno())
        ok = ctypes.windll.kernel32.PeekNamedPipe(
            wintypes.HANDLE(os_handle), None, 0, None, ctypes.byref(avail), None)
        if not ok:
            raise Closed(f"peek failed (winerror {ctypes.GetLastError()})")
        return avail.value

    def poll(self) -> Optional[dict]:
        """One complete line as a dict, or None if none has arrived yet."""
        if b"\n" not in self._pending:
            count = self._available()
            if count:
                data = self._handle.read(count)
                if not data:
                    raise Closed("end of stream")
                self._pending += data
        if b"\n" not in self._pending:
            return None
        line, self._pending = self._pending.split(b"\n", 1)
        message = json.loads(line)
        if not isinstance(message, dict):
            raise ValueError(f"not a JSON object: {line!r}")
        return message

    def close(self) -> None:
        try:
            self._handle.close()
        except OSError:
            pass


def _say(line: str) -> None:
    try:
        print(f"cores: {line}", file=sys.stderr, flush=True)
    except Exception:  # noqa: BLE001 - a report must not become the failure
        pass


def _machine_cores() -> int:
    return os.cpu_count() or 1


def _clip(raw, limit: int) -> str:
    return str(raw).strip()[:limit].strip() if raw is not None else ""


#: The broker refuses a `run_started` above this (year ~5100) or below 0 as a
#: bad line — and a refused lease is LOST, so the client drops such a start
#: instead of sending it: a cosmetic label must never cost the cores.
MAX_EPOCH_S = 1e11


def _epoch(raw) -> Optional[float]:
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) and 0 <= value <= MAX_EPOCH_S else None


#: The counter takes a pid up to the 32-bit range and refuses the line past
#: it; like a bad start, such a pid is left out, never sent.
MAX_PID = 0xFFFFFFFF


def _pid(raw) -> Optional[int]:
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return value if 1 <= value <= MAX_PID else None


def run_labels(slot: Optional[str] = None, run: Optional[str] = None,
               run_started: Optional[float] = None, env=None,
               run_pid: Optional[int] = None) -> dict:
    """The label fields a request carries: `slot`/`run` as given, else from
    the environment (`SLOT_ENV`, `RUN_ENV`); an explicit "" means none.
    `run_started` as given, else `RUN_STARTED_ENV` — but only for the run the
    environment names, since that time is ITS start. Without a run, no start.
    `run_pid` as given, else `RUN_PID_ENV`, on the same terms: the owner of
    the run the environment names, and of no other."""
    env = os.environ if env is None else env
    fields: dict = {}
    slot = _clip(env.get(SLOT_ENV) if slot is None else slot, MAX_SLOT_CHARS)
    if slot:
        fields["slot"] = slot
    env_run = _clip(env.get(RUN_ENV), MAX_RUN_CHARS)
    run = env_run if run is None else _clip(run, MAX_RUN_CHARS)
    if run:
        fields["run"] = run
        started = _epoch(run_started) if run_started is not None else (
            _epoch(env.get(RUN_STARTED_ENV)) if run == env_run else None)
        if started is not None:
            fields["run_started"] = started
        owner = _pid(run_pid) if run_pid is not None else (
            _pid(env.get(RUN_PID_ENV)) if run == env_run else None)
        if owner is not None:
            fields["run_pid"] = owner
    return fields


@contextmanager
def labelled_run(run: str, *, env=None,
                 clock: Callable[[], float] = time.time) -> Iterator[Optional[str]]:
    """Name the block's run for every lease and progress report under it,
    children included (`RUN_ENV`, `RUN_STARTED_ENV` = now, `RUN_PID_ENV` =
    this process, whose exit the counter reads as the run's end), restored after.
    The owner is the PROCESS, not the block: a process that goes on after the
    block keeps its run "between leases" on the badge until it exits.
    The OUTER run wins: inside a block whose environment already names one,
    nothing changes and that run is yielded — a build inside a test inside a
    mutation batch belongs to the batch. Yields the run in effect (None for an
    empty `run` with no outer one)."""
    env = os.environ if env is None else env
    outer = _clip(env.get(RUN_ENV), MAX_RUN_CHARS)
    run = _clip(run, MAX_RUN_CHARS)
    if outer or not run:
        yield outer or None
        return
    before = {name: env.get(name) for name in (RUN_ENV, RUN_STARTED_ENV, RUN_PID_ENV)}
    env[RUN_ENV] = run
    env[RUN_STARTED_ENV] = f"{clock():.3f}"
    env[RUN_PID_ENV] = str(os.getpid())
    try:
        yield run
    finally:
        for name, value in before.items():
            if value is None:
                env.pop(name, None)
            else:
                env[name] = value


class PhaseGrant:
    """Pass to one lease() at a time. Resize only between child runs.

    A reduction is voluntary and immediate. Recovering those cores is
    best-effort: never wait for capacity while holding another resource.
    """

    def __init__(self):
        self._owner = Lock()
        self._transport = None
        self.held: Optional[int] = None
        self._supported = False
        self._say = _say

    @contextmanager
    def _bind(self, say: Callable[[str], None]) -> Iterator[None]:
        # Even an unleased fallback owns the phase until its block exits.
        if not self._owner.acquire(blocking=False):
            raise ValueError("phase control already in use")
        try:
            self._say = say
            yield
        finally:
            self._transport = None
            self.held = None
            self._supported = False
            self._say = _say
            self._owner.release()

    def _activate(self, cores: int, transport=None) -> None:
        self.held = cores
        if self._supported:
            self._transport = transport

    @property
    def available(self) -> bool:
        return self._transport is not None

    def resize(self, target: int) -> Optional[int]:
        """Return the usable grant, unchanged when unsupported, None without a lease."""
        if not self.available or type(target) is not int or target < 1 or target == self.held:
            return self.held
        before = self.held
        try:
            if target < before:
                # Even a failed write might have delivered the reduction.
                self.held = target
                self._transport.send({"op": "shrink", "cores": target})
            else:
                # Local pipe round trip up to 57 ms measured 2026-12-29.
                # About 0.55 s including both writes and one final poll interval.
                answer = _ask(self._transport, {"op": "grow", "cores": target}, timeout=RESIZE_REPLY_S)
                added = answer.get("added") if answer and answer.get("op") == "grow" else None
                if type(added) is not int or not 0 <= added <= target - before:
                    raise ValueError(f"invalid growth reply: {answer!r}")
                self.held += added
        except BaseException as exc:
            # Even if the caller catches an interrupt, never consume a
            # late reply as the next phase's increment. Undo an unconfirmed
            # grow on the same ordered stream before abandoning it.
            transport = self._transport
            self._transport = None
            if target > before:
                self.held = before
                try:
                    transport.send({"op": "shrink", "cores": before})
                except Exception:  # best effort, the pipe may already be closed
                    pass
            if not isinstance(exc, (Closed, OSError, ValueError)):
                raise
            self._say(f"cannot resize lease ({exc}), keeping {self.held}")
        return self.held


def negotiate(transport, want: int, minimum: int, label: str, wait_s: float, *,
              _phase: Optional[PhaseGrant] = None,
              _drain: Optional[_Drain] = None,
              extend_wait: bool = True,
              job: Optional[str] = None, reserve: bool = False, try_only: bool = False, now: bool = False,
              slot: Optional[str] = None, run: Optional[str] = None,
              run_started: Optional[float] = None, run_pid: Optional[int] = None,
              say: Callable[[str], None] = _say,
              clock: Callable[[], float] = time.monotonic,
              sleep: Callable[[float], None] = time.sleep) -> tuple[Optional[int], str]:
    """Ask for the lease and wait for its answer: (K, line) on a grant,
    (None, reason) when there is no lease to be had, (0, line) when the
    counter ANSWERED that it gives none: a `try_only` request it could not
    serve at once, or a counter that predates the `reserve`/`try` asked for.
    A "queued" notice is said at once — the run is about to sit silent for
    up to `wait_s`, extended by default to the remaining patience ahead of it.
    `job`: the name of the job object the child will run in
    (`Job`).

    `reserve`: the lease takes cores but is not counted as burning them
    (`CoreLease::reserve`); `try_only`: granted now or not at all, never
    queued or forced (`CoreBroker::tryGrant`), `wait_s` sent as 0. A counter
    built before either IGNORES the field and would serve an ordinary lease
    — queued, or forced at once — so each is checked for the counter's echo
    in its first answer, and a missing echo is a (0, line) naming the fix.

    `now`: account immediately for work that starts even if the machine is
    busy. Send `try` too so an older counter serves a plain try on the same
    connection. Keep an immediate grant even from a counter predating try.
    A denied or queued request leaves the run unleased and reports how its
    CPU will appear on the counter.

    `slot`/`run`/`run_started`/`run_pid`: the lease's labels (`run_labels`,
    which fills them from the environment). Echoed the same way (`run_pid`
    is not echoed), but a missing echo only SAYS `PREDATES_LABELS` and the
    lease goes on: a label is cosmetic, the cores are not."""
    if now or try_only:
        wait_s = 0.0
    request = {"op": "lease", "want": want, "min": minimum, "label": label, "wait_s": wait_s}
    labels = run_labels(slot, run, run_started, run_pid=run_pid)
    request.update(labels)
    echo_checked = False
    if job is not None:
        request["job"] = job
    if reserve:
        request["reserve"] = True
    if now or try_only:
        request["try"] = True
    if now:
        request["now"] = True
    transport.send(request)
    started = clock()
    budget_s = wait_s
    queued = False
    while True:
        try:
            message = transport.poll()
        except Closed:
            return None, "the counter closed the connection without a grant (a build without leases?)"
        if message is None or (queued and message.get("op") == "queued"):
            if clock() >= started + budget_s + ANSWER_SLACK_S:
                return None, f"no grant within {budget_s + ANSWER_SLACK_S:.0f} s"
            sleep(POLL_S)
            continue
        op = message.get("op")
        if op in ("queued", "grant"):
            if now and (op != "grant" or message.get("cores") == 0):
                if message.get("now") is not True:
                    return 0, (f"the running counter predates --now; {label} runs unleased "
                               "and its load shows as foreign: rebuild AgentCounter and "
                               "`AgentCounter --quit` the old one")
                return None, f"unexpected answer to an immediate hold: {message!r}"
            missing = [flag for flag, asked in (("reserve", reserve), ("try", try_only))
                       if asked and message.get(flag) is not True]
            if missing:
                return 0, (f"the running counter predates {'/'.join(missing)} leases, so {label} "
                           f"takes no cores: rebuild AgentCounter and `AgentCounter --quit` the "
                           f"old one")
            if not echo_checked:
                echo_checked = True
                if any(key in labels and key not in message for key in ("slot", "run")):
                    say(PREDATES_LABELS)
        if op == "grant" and try_only and message.get("cores") == 0:
            return 0, (f"no cores now for {label} ({message.get('why')}: free "
                       f"{message.get('free')} of {message.get('total')}, "
                       f"{message.get('ahead')} waiting); a try is never queued")
        if op == "queued":
            queued = True
            # A single enqueue snapshot, optional on older counters. Reject
            # values outside Registry.cpp's kMaxWaitS before converting to float.
            ahead_ms = message.get("ahead_ms")
            if (extend_wait and not try_only and type(ahead_ms) is int
                    and 0 <= ahead_ms <= 24 * 3600 * 1000):
                budget_s = max(wait_s, ahead_ms / 1000)
            say(f"waiting for {minimum} core(s) for {label} (free {message.get('free')} of "
                f"{message.get('total')}, {message.get('ahead')} ahead), up to {budget_s:.0f} s")
            continue
        if op == "error":
            got = f", {message['got']}" if "got" in message else ""
            return None, f"the counter refused the lease ({message.get('error')}{got})"
        cores = message.get("cores")
        if op != "grant" or not isinstance(cores, int) or isinstance(cores, bool) or cores < 1:
            return None, f"unexpected answer from the counter: {message!r}"
        total = message.get("total")
        # The usual grant omits the wait from its human-readable summary.
        # A landing may see several grants, including overlapping children.
        if os.environ.get("LLM_GATE_TIMINGS") and type(message.get("waited_s")) in (int, float):
            _say(f"gate wait cores {message['waited_s']} ending {time.monotonic()} queued {int(queued)}")
        if _drain is not None and message.get("shrink") is True:
            _drain.transport = transport
            _drain.held = cores
        elif _phase is not None and message.get("shrink") is True and message.get("grow") is True:
            _phase._supported = True
        # A forced minimum exceeds the reported free cores. Before the first
        # meter sample the broker reports zero free.
        unmeasured = ("; its load is not measured (the counter could not open its job)"
                      if job is not None and message.get("measured") is False else "")
        if message.get("forced"):
            return cores, (f"waited {message.get('waited_s', 0):.0f} s; {label} runs with its "
                           f"min {cores} anyway, over the {message.get('free')} free of "
                           f"{total}{unmeasured}")
        reserved = "; a reserve: what runs inside it counts as foreign load" if reserve else ""
        return cores, (f"{cores} of {total} for {label} (asked {want}, min {minimum}; "
                       f"free {message.get('free')}, foreign {message.get('foreign')})"
                       f"{unmeasured}{reserved}")


def _inherited() -> Optional[int]:
    raw = os.environ.get(LEASE_ENV, "").strip()
    if not raw.isdecimal():
        return None
    try:
        limit = int(raw)
    except ValueError:  # Beyond the interpreter's integer string length limit.
        return None
    return limit or None


@contextmanager
def lease(want: int, minimum: int = 1, label: str = "", wait_s: float = DEFAULT_WAIT_S, *,
          phase: Optional[PhaseGrant] = None,
          _drain: Optional[_Drain] = None,
          extend_wait: bool = True,
          job: Optional[str] = None, reserve: bool = False, try_only: bool = False, now: bool = False,
          slot: Optional[str] = None, run: Optional[str] = None,
          run_started: Optional[float] = None, run_pid: Optional[int] = None,
          say: Callable[[str], None] = _say,
          connect: Optional[Callable[[Callable[[str], None]], Optional[object]]] = None,
          transport_of: Callable[[object], object] = PipeTransport) -> Iterator[Optional[int]]:
    """Hold a lease for the block: yields K, or None for "no broker, use the
    machine's defaults". Says exactly one line, plus a "waiting" one if queued
    and `PREDATES_LABELS` from a counter that drops labels (`negotiate`, which
    also takes `slot`/`run`/`run_started`/`run_pid`).

    Inside a lease already (`LEASE_ENV` set by an outer `run`), no new one is
    asked: the outer lease already counts these cores, and a second would
    count them twice. The inner run takes min(want, outer) — of the outer's
    K, shared with any inner run beside it (the module docstring).

    With `extend_wait=False` a longer queue cannot extend the local wait
    past `wait_s` plus answer slack. The request is unchanged.

    `phase`: optional owner control. Check `phase.available` inside the
    block. Inherited shares and older brokers keep the original grant.

    `job`: the job object the block's work runs in (`Job.name`), so the
    broker measures its load; without one the lease is assumed to burn all
    it holds. A Ctrl+C while waiting for the grant returns nothing and
    propagates: there is no lease, and nothing has started.

    `reserve` / `try_only` / `now`: `negotiate`. A counter that answers "none" to
    them yields None after its one line, WITHOUT the host's `no_broker`
    rule: the broker is there and was asked, and a caller asking to try
    has said that going without is its plan, not a fault.

    `connect(complain)` returns the counter's handle or None after one
    complaint (default: `agent_counter._open_or_start`, which starts the
    counter if nobody listens); `transport_of` wraps it. Both exist for tests.

    Every "no broker" branch goes through the host's `no_broker` rule (the
    module docstring): refused, the host's line replaces the fallback line
    and `NoBroker` is raised before the block starts. A late or forced grant
    is a grant, and an outer lease is never refused.
    """
    label = (label or "lease")[:agent_counter.MAX_LABEL_CHARS]
    with phase._bind(say) if phase is not None else nullcontext():
        outer = _inherited()
        if outer is not None:
            cores = min(want, outer)
            say(f"inside a lease of {outer}: {label} takes {cores} of it without a new one "
                f"(inner runs side by side share it)")
            if phase is not None:
                phase._activate(cores)
            yield cores
            return

        def unleased(reason: str) -> None:
            """Say the fallback line, or the host's refusal and raise `NoBroker`."""
            rule = host_policy.active().no_broker
            refusal = rule(reason, label) if rule is not None else None
            if refusal is not None:
                code, line = refusal
                say(line)
                raise NoBroker(code, line)
            say(f"no core broker ({reason}); {label} runs with its own defaults "
                f"({_machine_cores()} cores on this machine)")

        if os.name != "nt":
            unleased("the broker speaks a Windows named pipe")
            yield None
            return
        if os.environ.get(agent_counter.DISABLE_ENV, "").strip() == "0":
            unleased(f"{agent_counter.DISABLE_ENV}=0")
            yield None
            return
        reasons: list[str] = []
        transport = None
        try:
            cores: Optional[int] = None
            why = ""
            declined = False
            try:
                handle = (connect or agent_counter._open_or_start)(reasons.append)
                if handle is None:
                    why = reasons[0] if reasons else "no counter"
                else:
                    transport = transport_of(handle)
                    cores, line = negotiate(transport, want, minimum, label, wait_s, job=job,
                                            _drain=_drain, _phase=phase,
                                            extend_wait=extend_wait,
                                            reserve=reserve, try_only=try_only, now=now, slot=slot, run=run,
                                            run_started=run_started, run_pid=run_pid, say=say)
                    if cores == 0:
                        say(line)
                        cores = None
                        declined = True
                    elif cores is not None:
                        say(line)
                    else:
                        why = line
            except Exception as exc:  # noqa: BLE001 - see the docstring: the run goes on
                cores = None
                why = f"{type(exc).__name__}: {exc}"
            if cores is None:
                if transport is not None:
                    # No grant, so nothing to hold — and a request the broker still
                    # queues would be granted LATE, holding cores for a run that is
                    # already going on without them.
                    failed_transport, transport = transport, None
                    failed_transport.close()
                if not declined:
                    unleased(why)
            if phase is not None and cores is not None:
                phase._activate(cores, transport)
            yield cores
        finally:
            # Returning the lease is this close and nothing else.
            if transport is not None:
                transport.close()


def _create_job(say: Callable[[str], None]) -> Optional[Job]:
    """The run's job, or None (one line) when Windows will not make one."""
    if os.name != "nt" or _inherited() is not None:
        return None  # nested: the child is in the outer run's job already
    try:
        return Job.create()
    except OSError as exc:
        say(f"no job object for the child ({exc}): it is not killed with this wrapper, "
            f"and the broker cannot measure its load")
        return None


def _wait(child, job: Optional[Job], say: Callable[[str], None],
          drain: Optional[_Drain] = None) -> tuple[int, bool]:
    """(The child's exit code, whether THIS wrapper left it alone — no second
    Ctrl+C ended it; a crash or a foreign kill also reads True), through any
    number of Ctrl+C. The first is the child's to answer (the console
    delivered it there too); a second ends it — the whole job — and the wait
    goes on until it has been reaped, because returning first would release
    the lease under a child still running."""
    interrupts = 0
    while True:
        try:
            if drain is not None and drain.path is not None and not interrupts:
                try:
                    return child.wait(timeout=0.25), True
                except subprocess.TimeoutExpired:
                    drain.update(say)
                    continue
            return child.wait(), interrupts < 2
        except KeyboardInterrupt:
            interrupts += 1
            if interrupts == 1:
                say("interrupted: waiting for the child to stop (Ctrl+C again ends it)")
                continue
            if interrupts == 2:
                say("interrupted again: ending the child")
                if job is not None:
                    job.terminate()
                else:
                    child.kill()


def _child_run_env(lease_options: dict, *,
                   clock: Callable[[], float] = time.time) -> dict:
    """`RUN_ENV`/`RUN_STARTED_ENV`/`RUN_PID_ENV` for `run`'s child (None = removed): an
    explicit `run` that is not the environment's own replaces it, so the
    child's leases and progress report under the run this lease names rather
    than under a stale outer one. Its start is the `run_started` given, else
    now — written into `lease_options` too (with `run_pid` for a new run), so
    lease and child agree. Without
    an explicit `run` the environment passes on unchanged ({})."""
    explicit = lease_options.get("run")
    if explicit is None:
        return {}
    run_name = _clip(explicit, MAX_RUN_CHARS)
    if not run_name:
        return {RUN_ENV: None, RUN_STARTED_ENV: None, RUN_PID_ENV: None}
    labels = run_labels(slot="", run=run_name, run_started=lease_options.get("run_started"))
    own_run = run_name == _clip(os.environ.get(RUN_ENV), MAX_RUN_CHARS)
    if "run_started" not in labels and not own_run:
        labels["run_started"] = lease_options["run_started"] = clock()
    started = labels.get("run_started")
    child = {RUN_ENV: run_name,
             RUN_STARTED_ENV: f"{started:.3f}" if started is not None else None}
    if not own_run:
        # A new run's owner is this wrapper, which outlives the child; the
        # outer run's pid must not pass to it. Its own lease names it too,
        # or a child that never leases leaves the run to silence.
        child[RUN_PID_ENV] = str(os.getpid())
        lease_options["run_pid"] = os.getpid()
    return child


def command_label(command: Sequence[str]) -> str:
    """A run's default label: its executable's name, never its arguments.
    The label is shown on the badge and written to the counter's event log
    on disk, and an argument may be a secret (`--token ...`); a caller who
    wants more says so with `--label`."""
    return Path(command[0]).name if command else "run"


def run(command: Sequence[str], want: int, minimum: int = 1, label: str = "",
        wait_s: float = DEFAULT_WAIT_S, *, popen=subprocess.Popen,
        make_job: Optional[Callable[[Callable[[str], None]], Optional[Job]]] = None,
        keep_descendants: bool = False, allow_shrink: bool = False, **lease_options) -> int:
    """Run `command` under a lease; return its exit code unchanged,
    INTERRUPTED_EXIT for a Ctrl+C before it started, or the host's code of a
    refusal without a broker (`NoBroker`), the command never started.
    `popen`/`make_job` exist for tests.

    By default the job closes ARMED however the child ends: what it left
    running dies with it, so a test runner's stray worker or a crashed
    root's descendants do not keep burning cores nobody holds.
    `keep_descendants` (opt-in, for a build) disarms it (`Job.disarm`) once
    the child has exited without this wrapper ending it — with any exit
    code: MSBuild's reusable nodes and `mspdbsrv` serve the next build
    whether this one compiled or not. The price, named: a build root killed
    from outside reads the same as a failed one, and its leftovers are kept.
    """
    label = label or command_label(command)
    say = lease_options.get("say", _say)
    run_env = _child_run_env(lease_options)
    drain = _Drain()
    job = (make_job or _create_job)(say)
    try:
        try:
            with lease(want, minimum, label, wait_s, job=job.name if job else None,
                       _drain=drain if allow_shrink else None,
                       **lease_options) as cores:
                env = dict(os.environ)
                env.pop(SHRINK_ENV, None)
                if cores is not None and job is not None:
                    drain.offer(env, say)
                for name, value in run_env.items():
                    if value is None:
                        env.pop(name, None)
                    else:
                        env[name] = value
                if cores is not None:
                    env[LEASE_ENV] = str(cores)
                # `npm` is `npm.cmd` on Windows: CreateProcess needs the full name.
                argv = [shutil.which(command[0]) or command[0], *command[1:]]
                # The child must NOT inherit the pipe handle (Python's handles
                # are non-inheritable, PEP 446, and nothing here passes it on):
                # a child holding it would keep the lease alive after this
                # wrapper is killed.
                child_job = None
                if job is not None and cores is not None:
                    try:
                        child = job.start(argv, env, popen)
                        child_job = job
                    except OSError as exc:
                        say(f"cannot put {command[0]} in a job ({exc}); started plainly")
                        env.pop(SHRINK_ENV, None)
                        drain.close()
                if child_job is None:
                    try:
                        child = popen(argv, env=env)
                    except OSError as exc:
                        say(f"cannot start {command[0]}: {exc}")
                        return 127
                code, left_alone = _wait(child, child_job, say, drain)
                if child_job is not None and keep_descendants and left_alone:
                    try:
                        child_job.disarm()
                    except OSError as exc:
                        say(f"the job of {label} could not be disarmed ({exc}): what it "
                            f"left running ends now")
                return code
        except KeyboardInterrupt:
            say(f"interrupted while waiting for cores; {label} did not start")
            return INTERRUPTED_EXIT
        except NoBroker as refused:
            return refused.code
    finally:
        drain.close()
        if job is not None:
            job.close()


def hold(want: int, minimum: int = 1, label: str = "hold", wait_s: float = DEFAULT_WAIT_S, *,
         reserve: bool = False, try_only: bool = False, now: bool = False,
         stdin=None, stdout=None, **lease_options) -> int:
    """Hold a lease until `stdin` reaches end of file, for a client that is not
    Python and cannot keep the broker's pipe itself (a node script): the lease
    is taken in THIS process, ONE stdout line `LLM_CORES=<K>` answers it
    (`LLM_CORES=` without a lease; the `cores: ...` line on stderr says why),
    and it is held until the parent closes the other end of the pipe — which
    is the parent's exit, however it exits. No job object: the work is the
    parent's, not this process's, so the broker counts the lease as burning
    all it holds — unless `reserve` (`--reserve`) makes it a reservation
    counted as burning none, for a parent that only keeps cores free (a
    measurement window: what runs inside it then shows as foreign load
    instead of hiding in the lease). `try_only` (`--try`): answered at once,
    `LLM_CORES=` when the broker cannot serve it now (`negotiate`). `now`
    (`--now`) grants at least the budget-clamped minimum immediately.

    From the answer on, SIGINT is ignored: the lease's end is the parent's
    (stdin's EOF), not the console's — a Ctrl+C reaches this process too, and
    returning the lease on it would hand the cores away while the parent still
    tears down. A Ctrl+C while still waiting for the grant propagates, as in
    `lease`. `stdin` (bytes) / `stdout` default to this process's own;
    `lease_options` go to `lease` (tests).

    A host's refusal without a broker (`NoBroker`) answers NO line and exits
    at once with the host's code: the parent reads the exit as the refusal
    (its `cores:` line on stderr says why), not as "no lease, go on"."""
    stdin = sys.stdin.buffer if stdin is None else stdin
    stdout = sys.stdout if stdout is None else stdout
    previous = None
    try:
        with lease(want, minimum, label, wait_s, reserve=reserve, try_only=try_only, now=now,
                   **lease_options) as granted:
            print(f"{LEASE_ENV}={granted or ''}", file=stdout, flush=True)
            previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
            try:
                stdin.read()
            except OSError:
                pass
    except NoBroker as refused:
        return refused.code
    finally:
        if previous is not None:
            signal.signal(signal.SIGINT, previous)
    return 0


def status(table: bool = False, *, connect: Optional[Callable[[], Optional[object]]] = None,
           transport_of: Callable[[object], object] = PipeTransport,
           say: Callable[[str], None] = _say, out=None) -> int:
    """Print the counter's core figures as JSON — or, with `table`, the
    human table the badge's popup shows, verbatim; never starts a counter."""
    out = sys.stdout if out is None else out
    if connect is None:
        if os.name != "nt":
            say("no counter off Windows")
            return 1
        connect = agent_counter._connect
    handle = connect()
    if handle is None:
        say("no counter is running")
        return 1
    transport = transport_of(handle)
    try:
        message = _ask(transport, {"op": "status"})
    except (Closed, OSError, ValueError) as exc:
        say(f"status failed: {exc}")
        return 1
    finally:
        transport.close()
    if message is None:
        say("the counter did not answer")
        return 1
    figures = message.get("cores")
    if not table:
        print(json.dumps(figures if figures is not None else {}, indent=1), file=out, flush=True)
        return 0 if figures is not None else 1
    text = figures.get("table") if isinstance(figures, dict) else None
    if not isinstance(text, str):
        say("the running counter predates the table: rebuild AgentCounter")
        return 1
    print(text, file=out, end="" if text.endswith("\n") else "\n", flush=True)
    return 0


def _ask(transport, message: dict, *, timeout: float = 5.0,
         clock: Callable[[], float] = time.monotonic,
         sleep: Callable[[float], None] = time.sleep) -> Optional[dict]:
    """Send one line and return the first answer, or None within `timeout` s."""
    transport.send(message)
    deadline = clock() + timeout
    while clock() < deadline:
        answer = transport.poll()
        if answer is not None:
            return answer
        sleep(POLL_S)
    return None


def budget(cores: Optional[int], *, change: bool = True,
           connect: Optional[Callable[[], Optional[object]]] = None,
           transport_of: Callable[[object], object] = PipeTransport,
           say: Callable[[str], None] = _say, out=None) -> int:
    """Set (`cores` >= 1), lift (`cores` None) or, with `change=False`, only
    read the broker's budget: a ceiling on all leases together
    (`CoreBroker::setBudget` has the rule). Prints one line, returns 0 when
    the counter answered.

    Setting one STARTS a counter if none runs — the budget lives in that
    process, and the counter does not retire while one is set. Lifting or
    reading never starts one: no counter means no budget."""
    out = sys.stdout if out is None else out
    if connect is not None:
        handle = connect()
    elif os.name != "nt":
        say("no counter off Windows: no budget")
        return 1
    elif change and cores is not None:
        reasons: list[str] = []
        handle = agent_counter._open_or_start(reasons.append)
        if handle is None:
            say(f"no counter to hold the budget ({reasons[0] if reasons else 'none started'})")
            return 1
    else:
        handle = agent_counter._connect()
    if handle is None:
        print("budget: none (no counter is running)", file=out, flush=True)
        return 0
    transport = transport_of(handle)
    try:
        message: dict = {"op": "budget"}
        if change:
            message["cores"] = cores
        answer = _ask(transport, message)
    except (Closed, OSError, ValueError) as exc:
        say(f"budget failed: {exc}")
        return 1
    finally:
        transport.close()
    if answer is None:
        say("the counter did not answer the budget")
        return 1
    if answer.get("op") == "error":
        if answer.get("error") == "unknown-op":
            say("the running counter predates budgets: let it retire or `AgentCounter --quit` it, "
                "then ask again")
        else:
            say(f"the counter refused the budget ({answer.get('error')}: {answer.get('detail', '')})")
        return 1
    if answer.get("op") != "budget":
        say(f"unexpected answer from the counter: {answer!r}")
        return 1
    held = answer.get("budget")
    print(f"budget: {held if held is not None else 'none'}; leases share {answer.get('total')} "
          f"of {answer.get('machine')} cores, {answer.get('leased')} leased now", file=out, flush=True)
    return 0


_progress_said: set[str] = set()


def progress(run: Optional[str], done: int, total: int, *, slot: Optional[str] = None,
             run_started: Optional[float] = None,
             connect: Optional[Callable[[], Optional[object]]] = None,
             transport_of: Callable[[object], object] = PipeTransport,
             say: Callable[[str], None] = _say,
             clock: Callable[[], float] = time.monotonic,
             sleep: Callable[[float], None] = time.sleep) -> int:
    """Tell the counter how far `run` has got: `done` of `total` steps (a
    mutant, a suite, a probe). 0 when the counter took it, else 1.

    A report must never fail or slow the run that sends it, so this never
    raises, never STARTS a counter (no counter: nothing to tell, and silence),
    connects once (`agent_counter._connect`) and waits `PROGRESS_ANSWER_S`
    for the answer. A counter that predates the op, or refuses a field, is
    said once per process, not once per step. `run`/`slot`/`run_started`:
    `run_labels`, so None takes the environment's."""
    def once(line: str) -> None:
        if line not in _progress_said:
            _progress_said.add(line)
            say(line)

    try:
        labels = run_labels(slot, run, run_started)
        if "run" not in labels:
            once(f"progress: no run named (--run, or {RUN_ENV}): nothing reported")
            return 1
        if (not all(isinstance(n, int) and not isinstance(n, bool) for n in (done, total))
                or total < 1 or not 0 <= done <= total):
            say(f"progress: need 0 <= done <= total, total >= 1 (got {done!r} of {total!r})")
            return 1
        if connect is None:
            if os.name != "nt" or os.environ.get(agent_counter.DISABLE_ENV, "").strip() == "0":
                return 1
            connect = agent_counter._connect
        handle = connect()
        if handle is None:
            return 1
        transport = transport_of(handle)
        try:
            answer = _ask(transport, {"op": "progress", **labels, "done": done, "total": total},
                          timeout=PROGRESS_ANSWER_S, clock=clock, sleep=sleep)
        finally:
            transport.close()
        if answer is None:
            once(f"the counter did not answer a progress report within {PROGRESS_ANSWER_S:.0f} s")
            return 1
        if answer.get("op") == "error":
            if answer.get("error") == "unknown-op":
                once(PREDATES_PROGRESS)
            else:
                once(f"the counter refused the progress report ({answer.get('error')}: "
                     f"{answer.get('detail', '')})")
            return 1
        if answer.get("op") != "progress":
            once(f"unexpected answer to a progress report: {answer!r}")
            return 1
        return 0
    except Exception as exc:  # noqa: BLE001 - the docstring: never fails the run
        once(f"progress not reported ({type(exc).__name__}: {exc})")
        return 1


#: Where the counter logs its events (`extras/agent-counter/EventLog.h`,
#: `EventLog::defaultPath`, which spells it a second time — the cross-check
#: test pins the two), and its one backup.
LOG_DIR_NAME = "agent-counter"
LOG_FILE_NAME = "agent-counter.log"
LOG_BACKUP_SUFFIX = ".1"

#: `log` without `--tail`: about a quarter of an hour of a busy broker, a
#: screen or two.
DEFAULT_LOG_TAIL = 40


def log_path(env=None) -> Optional[Path]:
    """The counter's event log, or None without LOCALAPPDATA (then it keeps none)."""
    env = os.environ if env is None else env
    local = env.get("LOCALAPPDATA", "")
    return Path(local) / LOG_DIR_NAME / LOG_FILE_NAME if local else None


def open_log_shared(path: Path):
    """Open `path` for binary reading, letting the counter rename or replace
    it meanwhile; None when it does not exist.

    Python's own `open` on Windows shares read and write but not delete, and
    a reader holding the log so would make every rotation the counter tries
    fail (it then appends past its cap and retries later, `EventLog.cpp`) —
    so the reader asks for FILE_SHARE_DELETE itself."""
    if os.name != "nt":
        try:
            return open(path, "rb")
        except FileNotFoundError:
            return None
    import ctypes
    import msvcrt
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.restype = wintypes.HANDLE
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    generic_read, share_all, open_existing, normal = 0x80000000, 0x7, 3, 0x80
    handle = create(str(path), generic_read, share_all, None, open_existing, normal, None)
    if handle is None or handle == wintypes.HANDLE(-1).value:
        error = ctypes.get_last_error()
        if error in (2, 3):  # ERROR_FILE_NOT_FOUND, ERROR_PATH_NOT_FOUND
            return None
        raise ctypes.WinError(error)
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except OSError:
        kernel.CloseHandle(wintypes.HANDLE(handle))
        raise
    return open(fd, "rb")


def _same_file(a, b) -> bool:
    first, second = os.fstat(a.fileno()), os.fstat(b.fileno())
    return (first.st_dev, first.st_ino) == (second.st_dev, second.st_ino)


def _open_log_pair(path: Path, opener):
    """(backup, current) as open files or None, consistent with each other.
    The current file is opened FIRST: a rotation after that only renames the
    file already held to `.1`, so opening `.1` next finds that same file —
    seen by identity, and the new current file is opened in its place.
    Opening `.1` first would let a rotation between the two opens skip the
    old current file's lines entirely."""
    current = opener(path)
    backup = opener(path.with_name(path.name + LOG_BACKUP_SUFFIX))
    if current is not None and backup is not None and _same_file(current, backup):
        backup.close()
        backup, current = current, opener(path)
    return backup, current


def log_tail(tail: int = DEFAULT_LOG_TAIL, *, path: Optional[Path] = None,
             say: Callable[[str], None] = _say, out=None, opener=open_log_shared) -> int:
    """Print the last `tail` lines of the event log (0 = all of it), reading
    into the `.1` backup when the file itself holds fewer — a rotation must
    not cut "what happened" in half. Needs no counter: the log outlives it.
    1 with one line when there is no log yet. A label is a client's text in
    any script: what `out`'s encoding cannot spell is printed replaced, never
    raised."""
    out = sys.stdout if out is None else out
    path = log_path() if path is None else path
    if path is None:
        say("no event log: LOCALAPPDATA is not set")
        return 1
    try:
        backup, current = _open_log_pair(path, opener)
    except OSError as exc:
        say(f"cannot read {path}: {exc}")
        return 1
    if backup is None and current is None:
        say(f"no event log yet at {path} (the counter writes it while it runs)")
        return 1
    kept: deque[bytes] = deque(maxlen=tail if tail > 0 else None)
    try:
        for file in (backup, current):
            if file is not None:
                kept.extend(line.rstrip(b"\r\n") for line in file)
    except OSError as exc:
        say(f"cannot read {path}: {exc}")
        return 1
    finally:
        for file in (backup, current):
            if file is not None:
                file.close()
    reconfigure = getattr(out, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(errors="replace")
    for line in kept:
        print(line.decode("utf-8", errors="replace"), file=out)
    out.flush()
    return 0


def _budget_arg(raw: str) -> Optional[int]:
    if raw == "off":
        return None
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError("a whole number of cores >= 1, or off")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m llm_agents.cores", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="action", required=True)
    go = sub.add_parser("run", help="run a command under a core lease")
    go.add_argument("--want", type=int, required=True, help="cores the command can use")
    go.add_argument("--min", type=int, default=1, dest="minimum",
                    help="fewer than this is not worth running with: wait for it (default 1)")
    go.add_argument("--label", default="", help="the name the badge's status shows (default: the command's executable name, never its arguments)")
    go.add_argument("--wait", type=float, default=DEFAULT_WAIT_S, dest="wait_s",
                    help=f"seconds before forcing --min at the FIFO head (default {DEFAULT_WAIT_S:.0f}, "
                         "earlier requests may delay the grant)")
    go.add_argument("--allow-shrink", action="store_true",
                    help="let the direct child write a smaller positive core ceiling and newline "
                         "to LLM_CORES_SHRINK when all remaining work fits it")
    go.add_argument("--keep-descendants", action="store_true",
                    help="a build: what the command leaves running once it has exited "
                         "(MSBuild nodes, mspdbsrv) is kept, not killed with the job")
    go.add_argument("--run", default=None, help=f"the run this lease belongs to (default: {RUN_ENV})")
    go.add_argument("command", nargs=argparse.REMAINDER, help="-- then the command")
    look = sub.add_parser("status", help="print the broker's leases, queue and load as JSON")
    look.add_argument("--table", action="store_true", help="print the badge popup's table instead")
    step = sub.add_parser("progress", help="tell the counter how far a run has got (never fails the run)")
    step.add_argument("--run", default=None, help=f"the run (default: {RUN_ENV})")
    step.add_argument("--done", type=int, required=True, help="steps done")
    step.add_argument("--total", type=int, required=True, help="steps in all")
    step.add_argument("--slot", default=None, help=f"the checkout (default: {SLOT_ENV})")
    keep = sub.add_parser("hold", help="hold a core lease for a non-Python parent until stdin closes")
    keep.add_argument("--want", type=int, required=True, help="cores the parent can use")
    keep.add_argument("--min", type=int, default=1, dest="minimum",
                      help="fewer than this is not worth running with: wait for it (default 1)")
    keep.add_argument("--label", default="hold", help="the name the badge's status shows")
    keep.add_argument("--wait", type=float, default=DEFAULT_WAIT_S, dest="wait_s",
                      help=f"seconds before forcing --min at the FIFO head (default {DEFAULT_WAIT_S:.0f}, "
                           "earlier requests may delay the grant)")
    keep.add_argument("--run", default=None, help=f"the run this lease belongs to (default: {RUN_ENV})")
    keep.add_argument("--reserve", action="store_true",
                      help="a reservation: the cores are kept from other leases, but what runs in "
                           "them counts as foreign load, not as this lease's")
    keep.add_argument("--try", action="store_true", dest="try_only",
                      help="answer at once: the cores now, or none (LLM_CORES=) — never queued "
                           "behind others, never forced; --wait is ignored")
    keep.add_argument("--now", action="store_true",
                      help="account immediately for running work, forcing --min if necessary")
    cap = sub.add_parser("budget", help="cap all leases together at N cores, or lift the cap (off); "
                                        "without an argument print it")
    # Parsed in `main`, not by `type=`: Python before 3.11 runs the type on
    # an absent optional positional's default too, so no default can mean
    # "not given" there.
    cap.add_argument("cores", nargs="?", default=None, help="N >= 1, or off")
    history = sub.add_parser("log", help="print the tail of the counter's event log (no counter needed)")
    history.add_argument("--tail", type=int, default=DEFAULT_LOG_TAIL,
                         help=f"lines to print, 0 = all (default {DEFAULT_LOG_TAIL})")
    history.add_argument("--path", action="store_true", help="print where the log is, and nothing else")
    return parser


def main(argv: Optional[Sequence[str]] = None, *, policy: Optional[host_policy.HostPolicy] = None,
         root: Optional[Path] = None) -> int:
    """`policy`/`root`: a host's entry point names its counter executable
    this way (`HostPolicy.counter_exes`), as it does for the bridges; without
    one the counter is found through `AGENT_COUNTER_EXE`, or only if running."""
    parser = _parser()
    args = parser.parse_args(argv)
    with host_policy.installed(policy or host_policy.EMPTY, root):
        if args.action == "status":
            return status(table=args.table)
        if args.action == "progress":
            return progress(args.run, args.done, args.total, slot=args.slot)
        if args.action == "log":
            if args.tail < 0:
                parser.error("log: --tail is a number of lines >= 0")
            if args.path:
                where = log_path()
                if where is None:
                    _say("no event log: LOCALAPPDATA is not set")
                    return 1
                print(where, flush=True)
                return 0
            return log_tail(args.tail)
        if args.action == "budget":
            if args.cores is None:
                return budget(None, change=False)
            try:
                return budget(_budget_arg(args.cores))
            except argparse.ArgumentTypeError as exc:
                parser.error(f"budget: {exc}")
        if args.action == "hold":
            if args.want < 1 or not 1 <= args.minimum <= args.want or args.wait_s < 0:
                parser.error("hold: need --want >= 1, 1 <= --min <= --want, --wait >= 0")
            if args.now and (args.reserve or args.try_only):
                parser.error("hold: --now cannot be combined with --reserve or --try")
            return hold(args.want, args.minimum, args.label, args.wait_s,
                        reserve=args.reserve, try_only=args.try_only, now=args.now, run=args.run)
        command = list(args.command)
        if command and command[0] == "--":
            command = command[1:]
        if not command:
            parser.error("run: no command after --")
        if args.want < 1 or not 1 <= args.minimum <= args.want or args.wait_s < 0:
            parser.error("run: need --want >= 1, 1 <= --min <= --want, --wait >= 0")
        return run(command, args.want, args.minimum, args.label, args.wait_s,
                   keep_descendants=args.keep_descendants, allow_shrink=args.allow_shrink, run=args.run)


if __name__ == "__main__":
    raise SystemExit(main())
