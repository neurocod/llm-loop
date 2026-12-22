"""Starting and ending a child process tree: the escalation every owner of a
child shares.

A leaf module on purpose — standard library and the leaves `stopclock` and
`win_job` only — so both the turn runner (`providers`) and the quota server
(`codex_usage`, which `providers` imports) can reach it without an import
running against that direction. Each caller keeps only its own prologue
(which pipe to close first, whether the child gets an EOF to exit on) and
hands the rest to `end_process_tree`.

On Windows a tree started with `start_tree` has a lifetime the OS owns: the
child is started SUSPENDED in a job object of its own with KILL_ON_JOB_CLOSE
(`win_job.start`), so every descendant is in the job from its first
instruction. `TerminateJobObject` ends the whole tree at once by that
identity, never by a numeric pid, so its ending can be cut to the ending's
stop budget (`stopclock.within`) with nothing handed to a reaper that
outlives the wait; the handle closing — `close`, or Windows closing it when
this process dies in any way — ends what is left.

A nested job is fine: a run inside a job of its own (`llm_agents.cores` hold,
a worker's `WorkerJob`, a bridge's `ChildJob`) puts the child in both, and
the outer job's limits are kill-on-close and breakaway-OK, neither of which
refuses the nesting. CREATE_BREAKAWAY_FROM_JOB is therefore not asked for —
it would take the child OUT of the outer job, whose closing must still end
it. Unless ownership is required, failure to create the job, a confirmed
JOB_LIST setup refusal (access denied or unsupported), or failure of legacy
adoption allows a plain launch. Assignment errors reported only by
CreateProcessW cannot be distinguished from executable failures and
propagate without a retry.

On POSIX a tree started with `start_tree` lives in a process group of its
own, and the group is signalled only by a KEEPER: a `/bin/sh` that leads
the group, ignores SIGINT/SIGTERM/SIGHUP and reads a pipe only this process
holds the write end of. A line on the pipe makes the keeper send SIGTERM
(and SIGCONT, so a member stopped by SIGTTIN hears it) to its own group;
the pipe's EOF — `close`, or the OS closing it when this process dies in any
way — makes it send SIGKILL. `kill(0, ...)` from inside the group names the
group by the keeper's own membership, never by a number, so the group's
ending needs no pinned id and no exclusive reaping: any `poll()`/`wait()` on
the provider (`streamrender`, `parallel`, `codex_usage`, the runners' own)
may reap the leader at any time, and SIGCHLD=SIG_IGN changes nothing (the
keeper's death only loses the group kill, see `_GroupTree`). No pidfd, no
`os.waitid`.

Python 3.11 or newer only (`POSIX_GROUPS`): joining the keeper's group
needs `setpgid` between fork and exec, which is `Popen(process_group=)`
from 3.11 and before it only `preexec_fn` — Python code in a forked child
of a threaded runner, which can deadlock on a lock another thread held at
the fork. 3.9 and 3.10 (both past end of life) keep the pre-2496 ending: a
plain `Popen` in the runner's own group, the pid-based sequence outside the
stop budget, a descendant outliving the leader left on its pipe, and no
ending on the owner's death. Callers requiring ownership instead use a small
fresh Python process to setpgid and exec: no Python runs between fork and exec
in the threaded parent, and the same keeper still owns the resulting group.

What the group costs, said aloud: the tree is a new process GROUP in the
runner's session — `start_new_session` would drop the controlling terminal
as well, and is not used. A group that is not the terminal's foreground one
no longer hears the terminal's Ctrl+C (nor Ctrl+Z or Ctrl+\\), just as the
Windows child under CREATE_NO_WINDOW does not; the run's press ends the turn
through `providers.ended_on_press`, whose hook asks the tree to end (the
keeper's SIGTERM) and arms `end_after_grace` — the reader may be blocked on
a child that prints nothing, so the escalation cannot wait for the stream
to notice the press. A member that reads the terminal is stopped by
SIGTTIN where it used to read the operator's keys; the ending's SIGKILL ends
a stopped member too. A descendant that leaves the group itself (`setsid`,
`setpgid`) leaves the ending with it — what Windows' job would still hold.

An unowned child — a job Windows will not make, a keeper POSIX cannot start,
a stand-in `Popen` — gets the pid-based sequence of `end_process_tree`.
"""

import errno
import os
import select
import subprocess
import sys
import threading
import weakref

from . import stopclock, win_job

# Whether `start_tree` owns a POSIX tree on this Python (module docstring).
POSIX_GROUPS = os.name != "nt" and sys.version_info >= (3, 11)

# How long a provider child gets after being told to end before it is killed
# outright, and the ceiling on the `taskkill` call itself. The bound is what
# keeps the reaping from becoming a second hang inside the guard that exists to
# end the first one: the parallel runner calls it from a thread that is ALREADY
# dying, so nothing above it is left to notice a wait that never returns.
REAP_GRACE_S = 2.0


class _JobTree:
    """A Windows child's job: the tree's identity, independent of any pid.

    `ask` is reentrant, because it is a Ctrl+C hook (`providers.ended_on_press`)
    and `ctrlc.Interrupt.press` runs hooks from the SIGINT handler — on the
    main thread, between any two bytecodes of whatever it was doing, an `ask`
    or a `close` of this very tree included. So the lock is an RLock (a plain
    one held by the interrupted call deadlocks the handler), and `close`
    detaches the handle BEFORE closing it: a handler running inside `close`
    sees either the open handle or None, never a closed number Windows may
    already have handed to another object."""

    def __init__(self, handle: int) -> None:
        self._handle = handle
        self._lock = threading.RLock()

    def ask(self, proc) -> None:
        """End every process in the job. There is nothing to ask a console
        child WITH on Windows (`ask_agent_process_to_end`), so the ask is the
        kill — of the tree, at once."""
        with self._lock:
            handle = self._handle
            if handle:
                win_job.kernel32().TerminateJobObject(handle, 1)

    def end(self, proc) -> None:
        self.ask(proc)
        try:
            proc.wait(timeout=stopclock.within(REAP_GRACE_S))
        except (OSError, subprocess.TimeoutExpired):
            pass  # reclaimed, or not yet collected: the job is ended either way
        self.close()

    def close(self, wait: bool = True) -> None:
        """Close the job, ending whatever is left in it. Idempotent; `wait`
        is `_GroupTree.close`'s — closing a handle has nothing to wait for."""
        with self._lock:
            handle, self._handle = self._handle, None
            if handle:
                win_job.kernel32().CloseHandle(handle)


# The keeper (see the module docstring). Every `kill` names group 0 — the
# keeper's own — and the keeper ignores the polite signals it sends, so it
# is still there for the next line and for the EOF. `read` fails on the EOF
# (and on a partial last line), which ends the loop into the SIGKILL.
_KEEPER = ("trap '' INT TERM HUP\n"
           "while read line; do kill -s TERM 0; kill -s CONT 0; done\n"
           "kill -s KILL 0\n")

# The real class, taken before any test stands a fake in for
# `subprocess.Popen`: the keeper is always a real process, and a provider
# `Popen` that is not one of these is a stand-in left unowned.
_Popen = subprocess.Popen

def _reap_later(keeper) -> None:
    """Reap a keeper whose EOF was not waited for (a finalizer, a spent
    budget) as soon as it exits, on a daemon thread of its own: a blocking
    `wait` on that one pid — it signals nothing — so no keeper stays a
    zombie until some later launch. A keeper exits within milliseconds of
    its EOF; one that will not (stopped from outside) keeps its thread, and
    the interpreter's exit does not wait for it."""
    def reap():
        try:
            keeper.wait()
        except OSError:
            pass  # reaped already: SIGCHLD=SIG_IGN
    threading.Thread(target=reap, name="procend-keeper-reap", daemon=True).start()


class _GroupTree:
    """A POSIX child's group, ended through its keeper's pipe (module
    docstring). Reentrant for the same reason as `_JobTree`, and `close`
    detaches the keeper before closing its pipe the same way.

    A keeper that died (killed from outside) takes the group's ending with
    it: a write to its pipe fails, and the ending falls back to the leader's
    own `Popen`, which signals it only while unreaped."""

    def __init__(self, keeper) -> None:
        self._keeper = keeper
        self._lock = threading.RLock()

    def _tell(self, line: bytes) -> bool:
        """Write `line` to the keeper; False when there is none to hear it."""
        with self._lock:
            keeper = self._keeper
            if keeper is None:
                return False
            try:
                os.write(keeper.stdin.fileno(), line)
                return True
            except (OSError, ValueError):
                return False  # the keeper is gone, or its pipe already closed

    def ask(self, proc) -> None:
        """SIGTERM (then SIGCONT) to every process in the group; without a
        live keeper, SIGTERM to the leader alone."""
        if not self._tell(b"\n") and proc is not None:
            _signal_leader(proc, kill=False)

    def end(self, proc) -> None:
        self.ask(proc)
        if _waited(proc):
            self.close()
            return
        self.close()  # the EOF: SIGKILL to the group
        if _waited(proc):
            return
        # No keeper heard the EOF (or the kill is not through yet): the
        # leader by its own Popen, so a provider never outlives the ending.
        _signal_leader(proc, kill=True)
        _waited(proc)

    def close(self, wait: bool = True) -> None:
        """Close the keeper's pipe, ending whatever is left in the group.
        Idempotent. `wait` reaps the keeper within the stop budget; a
        finalizer passes False. What is not reaped here, `_reap_later`
        reaps."""
        with self._lock:
            keeper, self._keeper = self._keeper, None
            if keeper is None:
                return
            try:
                keeper.stdin.close()
            except OSError:
                pass
        if wait:
            try:
                keeper.wait(timeout=stopclock.within(REAP_GRACE_S))
                return
            except OSError:
                return  # reaped already: SIGCHLD=SIG_IGN
            except subprocess.TimeoutExpired:
                pass
        _reap_later(keeper)


def _waited(proc) -> bool:
    """Whether `proc` exited within what the stop budget leaves of the grace;
    True also for a handle the OS has already reclaimed."""
    try:
        proc.wait(timeout=stopclock.within(REAP_GRACE_S))
        return True
    except OSError:
        return True
    except subprocess.TimeoutExpired:
        return False


def _signal_leader(proc, kill: bool) -> None:
    try:
        proc.kill() if kill else proc.terminate()
    except OSError:
        pass  # it died between the poll and here


class LaunchEnded(OSError):
    """The owner ended the launch (`Launch.end`) before its start was over:
    whatever the start had made has been ended."""

    def __init__(self) -> None:
        super().__init__("the launch was ended by its owner")


class Launch:
    """One `start_tree`, held by its caller from before the process exists.

    `start_tree` puts the tree here before it launches the child into it, and
    the child as soon as it has it. A Ctrl+C at any point, the return
    included, so leaves the caller something to `end`. Without it the process
    is ended only when the collector takes its Popen (`_own`), and both the
    traceback of that Ctrl+C and a thread reading the process keep it.

    A keeper interrupted before its tree is here leads an empty group: no
    child was launched, and it ends with this process at the latest.

    An end is for good, and may come from another thread or from a signal
    handler inside the start. The start uses the tree's handle (or its
    keeper's pid) until the child is in it, so an end never touches the tree
    meanwhile: it leaves its mark, and the start ends what it made and raises
    `LaunchEnded`."""

    def __init__(self) -> None:
        self.tree = None
        self.proc = None
        self._ended = False
        # Held by the starting thread for the whole start.
        self._starting = threading.RLock()

    def refuse_ended(self) -> None:
        if self._ended:
            raise LaunchEnded()

    def cancel(self, timeout: float = 0.0) -> bool:
        """Mark the launch ended, without ending anything. True when no start
        is under way, waiting up to `timeout` for one: nothing will be started
        from then on. False from inside the start itself."""
        self._ended = True
        if self._starting._is_owned():  # as `threading.Condition` asks it
            return False
        settled = False
        try:
            settled = self._starting.acquire(timeout=timeout)
        finally:
            if settled:
                self._starting.release()
        return settled

    def end(self) -> bool:
        """End what was launched, on `end_unless_exited`'s bounds. True once
        its leader has exited, or when there is nothing to end; False also for
        a start cut short before it had the leader (its tree is closed, but no
        handle is left to confirm the exit by) and for one still under way
        after `REAP_GRACE_S`, which will end what it makes. Idempotent."""
        return self.cancel(stopclock.within(REAP_GRACE_S)) and self._end_started()

    def _end_started(self) -> bool:
        """`end` for the start itself, and once no start is under way."""
        if self.proc is None:
            if self.tree is None:
                return True
            self.tree.close()
            return False
        if self.tree is not None and not owns(self.proc):
            _own(self.proc, self.tree)  # interrupted before `start_tree` did
        end_unless_exited(self.proc)
        try:
            return self.proc.poll() is not None
        except OSError:
            return True  # a handle the OS has already reclaimed

    def close(self) -> bool:
        """Close the tree, ending whatever is left in it. False when a start
        is still under way, which will end what it makes."""
        if not self.cancel(stopclock.within(REAP_GRACE_S)):
            return False
        if self.tree is not None:
            self.tree.close()
        return True


def _unwind(launch, error) -> None:
    """End a start that failed. A plain failure of `Popen` itself has left no
    child, so nothing remains to be ended or confirmed; an interrupted one may
    have, and stays in `launch`. Not `Launch.end`, which would forbid the
    unowned start that may follow."""
    launch._end_started()
    if launch.proc is None and isinstance(error, Exception):
        launch.tree = None


def _start_unowned(argv, options, launch):
    launch.refuse_ended()
    launch.proc = subprocess.Popen(argv, **options)
    return launch.proc


def _start_group(argv, options, require_owned, launch):
    """`start_tree`'s POSIX half: the keeper first, then the child in its
    group. A caller's own group or session options leave the child
    unowned, as does a Python before 3.11 (`POSIX_GROUPS`) or a keeper
    `/bin/sh` will not start."""
    if ((not POSIX_GROUPS and not require_owned) or {"preexec_fn", "process_group"} & options.keys()
            or options.get("start_new_session")):
        if require_owned:
            raise OSError("an owned process group is required")
        return _start_unowned(argv, options, launch)
    try:
        if POSIX_GROUPS:
            keeper = _Popen(["/bin/sh", "-c", _KEEPER], stdin=subprocess.PIPE,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            bufsize=0, process_group=0)
        else:
            keeper = _compat_keeper()
    except (OSError, subprocess.SubprocessError):
        if require_owned:
            raise
        return _start_unowned(argv, options, launch)
    tree = launch.tree = _GroupTree(keeper)
    try:
        launch.refuse_ended()
        if POSIX_GROUPS:
            launch.proc = subprocess.Popen(argv, **dict(options, process_group=keeper.pid))
        else:
            # Python 3.9/3.10 have no Popen(process_group=). A fresh interpreter
            # can join the keeper safely and exec with the same PID and pipes.
            join = ("import os,sys; os.setpgid(0,int(sys.argv[1])); "
                    "os.execvpe(sys.argv[2],sys.argv[2:],os.environ)")
            command = [argv] if isinstance(argv, (str, bytes)) else list(argv)
            _require_executable(command, options)
            launch.proc = subprocess.Popen([sys.executable, "-I", "-S", "-c", join,
                                            str(keeper.pid), *command], **options)
        if isinstance(launch.proc, _Popen):
            _own(launch.proc, tree)
        else:
            tree.close()
            launch.tree = None
        return launch.proc
    except BaseException as error:
        _unwind(launch, error)
        raise


def _require_executable(command, options) -> None:
    """Raise what `Popen` raises for a program that is not there. Behind the
    launcher of `_start_group` only the launcher could tell, too late: callers
    say "not found" from this error. The launcher searches from the child's
    `cwd`, so relative and empty PATH entries are resolved there too."""
    name = os.fsdecode(command[0])
    cwd = os.fsdecode(options.get("cwd") or "")
    folders = [""] if os.path.dirname(name) else os.get_exec_path(options.get("env"))
    if not any(os.path.exists(os.path.join(cwd, folder, name)) for folder in folders):
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), name)


def _compat_keeper():
    """Start the same keeper without preexec_fn on older supported Pythons."""
    script = _KEEPER.replace("while read line", "printf x\nwhile read line", 1)
    setup = f"import os; os.setpgid(0,0); os.execv('/bin/sh',['/bin/sh','-c',{script!r}])"
    keeper = _Popen([sys.executable, "-I", "-S", "-c", setup], stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
    try:
        # Double the existing 30 s loaded Python-start allowance in
        # test_procend_tree; there is no direct measurement for older Pythons.
        if not select.select([keeper.stdout], [], [], 60)[0] or keeper.stdout.read(1) != b"x":
            raise OSError("the process-group keeper did not become ready")
        return keeper
    except BaseException:
        keeper.stdin.close()
        keeper.kill()
        keeper.wait(timeout=REAP_GRACE_S)
        raise
    finally:
        keeper.stdout.close()


# Process (or a wrapper standing for it, `share_tree`) -> its job. Weak, so a
# dropped Popen takes its entry with it; the handle is closed by the
# finalizer `_own` registers.
_trees: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def _own(proc, tree) -> None:
    _trees[proc] = tree
    # Not waiting: a finalizer runs inside whatever the collector interrupted.
    finalizer = weakref.finalize(proc, tree.close, False)
    # Not at interpreter exit: the job's closing would kill a quota server
    # before its owner's own exit hook closes it politely; the OS closes the
    # handle after every hook has run anyway.
    finalizer.atexit = False


def _tree(proc):
    try:
        return _trees.get(proc)
    except TypeError:
        return None  # not weak-referenceable: nobody's tree


def owns(proc) -> bool:
    """Whether `proc` was started by `start_tree` in a job (Windows) or a
    kept group (POSIX) of its own."""
    return _tree(proc) is not None


def share_tree(wrapper, proc) -> None:
    """Let `wrapper` — an object standing in for `proc` with the same
    `poll`/`wait`/`returncode` — be ended as `proc`'s tree."""
    tree = _tree(proc)
    if tree is not None:
        _trees[wrapper] = tree


def release_exited(proc) -> None:
    """After `proc` has exited: close its job or its keeper's pipe, ending
    what it left (a descendant still holding its stdout). Nothing for an
    unowned child."""
    tree = _tree(proc)
    if tree is not None:
        tree.close()


def start_tree(argv, *, require_owned=False, launch=None, outer_job=0, **options):
    """`subprocess.Popen(argv, **options)`, on Windows in a job of its own,
    on POSIX in a kept process group of its own (see the module docstring);
    the caller's own `creationflags` are kept.

    require_owned refuses launch if ownership cannot be established, instead
    of falling back to a plain process whose descendants may escape a timeout.
    A stand-in `Popen` (a test's) without an OS process behind it is
    returned unowned.

    `launch`: the caller's `Launch`, for one that must be able to end the
    process whatever interrupts this call. `outer_job` (Windows): a job of the
    caller's own that holds the tree's job, for an owner of several trees.
    `LaunchEnded` when the `launch` was ended before the start was over."""
    launch = launch or Launch()
    try:
        with launch._starting:
            launch.refuse_ended()
            if os.name != "nt":
                proc = _start_group(argv, options, require_owned, launch)
            else:
                proc = _start_in_job(argv, options, require_owned, launch, outer_job)
    finally:
        # Outside the lock, so that an end coming after this look is no longer
        # one "inside the start" and does its own ending.
        if launch._ended:
            launch.end()
    launch.refuse_ended()
    return proc


def _start_in_job(argv, options, require_owned, launch, outer_job):
    """`start_tree`'s Windows half."""
    try:
        handle = win_job.create(None, win_job.KILL_ON_JOB_CLOSE)
    except OSError:
        if require_owned:
            raise
        return _start_unowned(argv, options, launch)
    tree = launch.tree = _JobTree(handle)
    try:
        launch.refuse_ended()
        launch.proc = win_job.start(handle, argv, outer=outer_job, **options)
        if getattr(launch.proc, "_handle", None) is None:
            tree.close()
            launch.tree = None
        else:
            _own(launch.proc, tree)
        return launch.proc
    except BaseException as error:
        _unwind(launch, error)
        if require_owned or not getattr(error, "job_refused", False):
            raise
        return _start_unowned(argv, options, launch)


def ask_agent_process_to_end(proc) -> None:
    """Aim the ending at the provider CLI, not at the shim standing in front of it.

    On Windows the handle we hold is usually `cmd.exe`: `runtime_argv` resolves
    the provider to an npm `.cmd` shim and CreateProcess runs a batch file
    through the interpreter, so the CLI itself is a GRANDCHILD. TerminateProcess
    on the shim leaves it running, still holding the stdout handle it inherited
    and still printing over whatever the terminal does next — which is the whole
    symptom being fixed, so the Windows branch has to reach the tree: the job
    of a `start_tree` child, `taskkill /T` of any other. On POSIX an npm bin is
    the executable itself (a shebang script), so the handle IS the provider;
    a `start_tree` child's SIGTERM goes to its whole group (its keeper's),
    any other's to the child alone.

    ASYMMETRY WORTH KNOWING, because the two halves do NOT offer the same deal:
    POSIX gets a real request — SIGTERM, which a CLI can catch and use to close
    its session store — and only then, after `REAP_GRACE_S`, the kill. Windows
    gets no such step, because there is nothing to ask WITH: `taskkill` without
    `/F` posts WM_CLOSE, which a windowless console process never receives, so
    the polite spelling would do nothing at all and the child would be killed
    two seconds later regardless. `/F` (and `TerminateJobObject`) is therefore
    not impatience — it is the only thing that ends the tree there, and the
    cost (a session store torn mid-write) is charged on Windows whichever
    spelling is used.
    """
    tree = _tree(proc)
    if tree is not None:
        tree.ask(proc)
        return
    if os.name == "nt":
        try:
            done = subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                                  capture_output=True, timeout=REAP_GRACE_S)
            if done.returncode == 0:
                return
            # Non-zero means the tree was NOT ended (no such pid, access
            # denied): fall through rather than return, or the caller's wait
            # would be a two-second pause on the way to the same `kill`.
        except (OSError, subprocess.SubprocessError):
            pass  # no taskkill, or it hung — fall back to the handle we hold
    try:
        proc.terminate()
    except OSError:
        pass  # it died between the poll and here; `wait` below collects it


# Children `end_after_grace` is already escalating: one watchdog per child,
# however many presses (and a `wake=True` hook runs twice per press).
_escalating: "weakref.WeakSet" = weakref.WeakSet()
# Reentrant for the same reason as `_JobTree`'s.
_escalating_lock = threading.RLock()


def end_after_grace(proc) -> None:
    """After an ask nothing else will follow up — a Ctrl+C hook, whose turn
    reader may be blocked on a child that prints nothing and ignores
    SIGTERM, so the stream never comes round to notice the press — end the
    tree once the child has exited or `REAP_GRACE_S` (capped by the
    caller's stop budget) has passed. A descendant that outlives the child
    may hold its pipes; the killing closes them, which is what unblocks the
    reader, and a writer.

    From a daemon thread, which only ever acts by identity on an owned
    tree (the job, the keeper's EOF) — a thread the exiting interpreter
    freezes leaves nothing half-done that the OS will not finish (the
    handle's or the pipe's closing). An unowned child gets `Popen.kill`,
    which signals only an unreaped child. Never raises; once per child.
    """
    try:
        with _escalating_lock:
            if proc in _escalating:
                return
            _escalating.add(proc)
    except TypeError:
        pass  # not weak-referenceable: armed every time, which is harmless
    deadline = stopclock.deadline()

    def escalate():
        try:
            with stopclock.ending(deadline):
                exited = _waited(proc)
                tree = _tree(proc)
                if tree is not None:
                    tree.close()
                elif not exited:
                    _signal_leader(proc, kill=True)
        except Exception:  # noqa: BLE001 - a watchdog must not die loudly
            pass

    threading.Thread(target=escalate, name="procend-press-escalation",
                     daemon=True).start()


def end_unless_exited(proc) -> None:
    """`end_process_tree`, unless the child has already exited.

    `poll()` is guarded too: on Windows it raises `OSError` on a handle the OS
    has already reclaimed, and then there is nothing left to end. An exited
    `start_tree` child's tree is closed (`release_exited`). Never raises
    `OSError`, like the escalation it fronts.
    """
    try:
        exited = proc.poll() is not None
    except OSError:
        exited = True
    if exited:
        release_exited(proc)
    else:
        end_process_tree(proc)


def end_process_tree(proc) -> None:
    """Ask the child (tree) to end, wait, kill, wait — never raises.

    POSIX descendants that explicitly leave the owned process group can survive.

    A `start_tree` child: its job is terminated (Windows), or its group is
    asked and, past the grace, killed through the keeper (POSIX); every wait
    for the child takes what is left of the ending's stop budget
    (`stopclock.within`, at most `REAP_GRACE_S`), and a spent budget does
    not wait. What is not waited for still lands: the job's termination, the
    keeper's SIGKILL on its pipe's EOF — neither needs this process alive.

    Any other child gets the pid-based sequence: at most `REAP_GRACE_S` for
    the ask's `taskkill` plus two waits of `REAP_GRACE_S` each, NOT bounded
    by the stop budget, 6 s per tree past it at worst. Cutting it short
    hands the tree to something that outlives the wait — a daemon thread the
    exiting interpreter freezes, or a reaper working from the numeric pid,
    which can kill an unrelated process once the pid is reused.

    `OSError` from `wait` means the OS has already reclaimed the handle
    (Windows raises it there), so there is nothing left to end;
    `KeyboardInterrupt` is NOT absorbed here — that is the caller's call
    (`providers.reap_agent_process`).
    """
    tree = _tree(proc)
    if tree is not None:
        tree.end(proc)
        return
    ask_agent_process_to_end(proc)
    try:
        proc.wait(timeout=REAP_GRACE_S)
    except OSError:
        return
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except OSError:
            pass  # gone between the wait and here — `wait` below collects it
        try:
            proc.wait(timeout=REAP_GRACE_S)
        except OSError:
            return
        except subprocess.TimeoutExpired:
            # Unkillable (a stuck kernel-mode handle) — deliberately not waited
            # on any longer. In the parallel runner the thread is dying either
            # way, and hanging here would take the rest of the fleet with it,
            # which is the one thing this whole seam exists to prevent.
            pass
