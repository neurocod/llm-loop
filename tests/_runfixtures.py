"""What the runner pins hand `run_loop` / `run_parallel`: arguments, drivers, a
quota policy, the two "provably elsewhere" project roots, the git a pusher
runs (`FakeGitModule`), a note nobody delivered (`stage_undelivered_note`) —
and `isolated_run`, which keeps what such a run leaves in the process inside
the test.

Imported by name (`from _runfixtures import ...`), never through an autouse
`conftest.py`: a pin that reads a helper it can see explains itself, and one that
leans on an invisible fixture does not.

The argument builders are the reason this module exists. `runlifecycle.begin_run`
reads the whole command-line contract, so a namespace written out by hand in each
test file broke as a set — eleven of them — every time the contract grew an
attribute, and the copies had already drifted apart on which attributes they
carried. These take the namespace from the runner's own parser instead, so a new
option reaches every pin the day it reaches `clispec`.
"""

from __future__ import annotations

import argparse
import atexit
import logging
import os
import subprocess
import sys
import threading
import time
from contextlib import contextmanager

from llm_loop import (clispec, console, cyclecore, exitlog, operator, parallel,
                      projectroot, providers, runlifecycle, scriptlock)
from llm_loop.agentwork import ClaudeCommand, Driver
from llm_loop.drivers import ListFileDriver
from llm_loop.stopchannel import RunResult


# On Windows a venv's python.exe starts a second process. Killing the launcher
# can leave the interpreter holding its lock. For crash tests the Popen PID
# must own the resource. These children import the checkout directly.
DIRECT_PYTHON = (getattr(sys, "_base_executable", sys.executable)
                 if os.name == "nt" else sys.executable)


def renamed_text(path, give_up) -> str:
    """The text of a file another process renames into place, once it is there.

    `give_up()` runs before each retry and raises to end the wait. Waiting for
    `path.exists()` is not enough on Windows: the rename holds the file open
    with DELETE access for a moment after the new name appears, which Python's
    `open` does not share, and the read is a PermissionError (seen 2026-12-22
    with the parts of the suite running together)."""
    while True:
        try:
            return path.read_text()
        except (FileNotFoundError, PermissionError):
            give_up()
            time.sleep(0.01)


@contextmanager
def isolated_launch_locks(monkeypatch, tmp_path):
    """Keep locks local and close them before the caller's monkeypatch teardown.

    Use the caller's patch stack: tests may override LOCK_DIR again, and a
    separate stack restored first would let their teardown resurrect our path.
    """
    launches = {}
    monkeypatch.setattr(scriptlock, "LOCK_DIR", tmp_path / "script-locks")
    monkeypatch.setattr(scriptlock, "_launches", launches)
    monkeypatch.setattr(scriptlock, "_launch_decision", None)
    try:
        yield
    finally:
        for lock in launches.values():
            if lock is not None:
                atexit.unregister(lock.close)
                lock.close()


def ok_job(job_id, command, mailbox=None):
    return 0, 0.0, 0.01


def run_either(runner, driver, tmp_path, monkeypatch, *, job=ok_job,
               seq_rc=0, seq_fields=None, par_fields=None) -> RunResult | SystemExit:
    """Run either engine; return expected exits, propagate unexpected errors.

    `seq_rc` may be a streaming stub when a pin records calls or stages an
    event. Field overrides use the real parsers; the finite sequential cap
    disables quota machinery. Process isolation belongs to the caller.
    """
    if runner not in ("sequential", "parallel"):
        raise ValueError(f"unknown runner: {runner}")
    with monkeypatch.context() as patch:
        patch.setattr(parallel, "run_job", job)
        patch.setattr(cyclecore, "run_claude_streaming",
                      seq_rc if callable(seq_rc) else lambda *a, **kw: seq_rc)
        try:
            if runner == "parallel":
                fields = dict(jobs=1, no_statusline=True)
                fields.update(par_fields or {})
                # Preserve the ownership pins' existing 20 s hang watchdog.
                return run_parallel_thread(
                    driver, par_args(tmp_path, **fields), timeout=20.0,
                    app_name="pytest-ownership", wait_on_start=False)
            fields = dict(max=10, no_statusline=True)
            fields.update(seq_fields or {})
            return cyclecore.run_loop(driver, seq_args(tmp_path, **fields),
                                      wait_on_start=False)
        except SystemExit as exc:
            return exc


def run_parallel_thread(driver, args, *, timeout, app_name, wait_on_start=True,
                        timeout_message="run_parallel did not return") -> RunResult | SystemExit:
    """Bound a fleet's runtime; carry its result or exception off the thread."""
    box = []
    done = threading.Event()
    test = os.environ.get("PYTEST_CURRENT_TEST", app_name)

    def go():
        try:
            box.append(parallel.run_parallel(driver, args, app_name=app_name,
                                             wait_on_start=wait_on_start))
        except BaseException as exc:
            box.append(exc)
        finally:
            done.set()

    threading.Thread(target=go, daemon=True).start()
    assert done.wait(timeout), f"{test}: {timeout_message} within {timeout:g} s"
    assert box, "run_parallel returned nothing and raised nothing"
    result = box[0]
    if isinstance(result, BaseException) and not isinstance(result, SystemExit):
        raise result
    return result


@contextmanager
def isolated_run(monkeypatch, tmp_path):
    """Keep what a staged run leaves in the PROCESS inside the test that ran it.

    A run that is not dry opens an exit record and raises the tee, and both are
    process-wide: the record sits in `console.LOG_DIR` — the operator's real log
    dir under the home directory — with its closing line registered on `atexit`,
    and `begin` is idempotent per process, so the next unisolated run inherits
    it. Inside this block the log dir is `tmp_path / "logs"` (yielded) and the
    record slot starts empty; on the way out the record is finished, and the
    streams the tee wrapped, the project root the run anchored, the mirror
    logger and the live-message transport `begin_run` set are put back.

    Every mirror handler is closed on the way in AND out, whatever `app_name`
    the run used, so a caller cannot name the wrong one: a mirror left open
    holds its file, which on Windows keeps the test's directory from being
    removed.

    The mirror loggers' `propagate` and level are put back too
    (`_logger_settings`): `setup_file_logging` turns propagation off, and pytest
    hangs its capture handler on every non-propagating logger it finds at the
    start of each phase, so a logger left that way is captured in every later
    test that never ran it. Handler lists are NOT restored wholesale: pytest's
    handler of the phase the snapshot was taken in is gone by the teardown, and
    putting it back would leave a stale capture handler behind.

    Called explicitly, from a thin autouse fixture in each file that stages runs;
    `conftest.py` fails any test that leaves a record open, the root moved or
    a stream replaced without it.
    """
    logs = tmp_path / "logs"
    monkeypatch.setattr(console, "LOG_DIR", logs)
    monkeypatch.setattr(console, "_FILE_LOGGER", console._FILE_LOGGER)
    monkeypatch.setattr(providers, "_LIVE_MESSAGES", providers._LIVE_MESSAGES)
    monkeypatch.setattr(exitlog, "_record", None)
    root = projectroot.project_dir()
    streams = sys.stdout, sys.stderr
    settings = _logger_settings()
    _close_mirror_handlers()
    try:
        yield logs
    finally:
        finish_record()
        sys.stdout, sys.stderr = streams
        projectroot.set_project_root(root)
        _close_mirror_handlers()
        _restore_logger_settings(settings)


def finish_record(reason=None):
    """Finish the process's open exit record, if any, and take its closing line
    off `atexit` — else it would print again at interpreter exit for a run that
    ended long ago. Returns the record it finished (None when there was none);
    `exitlog._record` is left for the caller, who knows what belongs there."""
    record = exitlog.current()
    if record is not None:
        atexit.unregister(record.finish)
        record.finish(reason)
    return record


def _registered_loggers():
    """Every logger in the registry, read as it is: `logging.getLogger` on a
    placeholder name would create one."""
    return [logger for logger in list(logging.Logger.manager.loggerDict.values())
            if isinstance(logger, logging.Logger)]


def _close_mirror_handlers():
    """Close and detach every mirror handler (`console._MirrorLogHandler`), on
    whichever logger holds it."""
    for logger in _registered_loggers():
        for handler in [handler for handler in logger.handlers
                        if isinstance(handler, console._MirrorLogHandler)]:
            handler.close()
            logger.removeHandler(handler)


# The loggers `console.setup_file_logging` configures: "runCycle.<app_name>".
_MIRROR_LOGGER_PREFIX = "runCycle."


def _logger_settings() -> dict:
    """`propagate` and level of each mirror logger, by name (`isolated_run`)."""
    return {logger.name: (logger.propagate, logger.level)
            for logger in _registered_loggers()
            if logger.name.startswith(_MIRROR_LOGGER_PREFIX)}


def _restore_logger_settings(settings: dict) -> None:
    """Put `_logger_settings`' snapshot back; a mirror logger created since gets
    a new logger's own (propagating, NOTSET), since the registry cannot forget
    it."""
    for logger in _registered_loggers():
        if logger.name.startswith(_MIRROR_LOGGER_PREFIX):
            logger.propagate, level = settings.get(logger.name,
                                                   (True, logging.NOTSET))
            logger.setLevel(level)


def capture_run_context(monkeypatch) -> dict:
    """Hand the pin the run's own `RunContext` as `made["ctx"]`, once the
    shared prologue (`runlifecycle.begin_run`) has built it.

    The seam for a pin that edits a knob mid-run: `ctx.registry` is the one
    registry whose setters write the run's `RunSettings`, so an edit through it
    is an edit the runner has to see. Wrapped rather than replaced, so the run
    goes through the real prologue.
    """
    made = {}
    real_begin_run = runlifecycle.begin_run     # captured before the patch

    def _begin_run(*args, **kwargs):
        made["ctx"] = real_begin_run(*args, **kwargs)
        return made["ctx"]

    monkeypatch.setattr(runlifecycle, "begin_run", _begin_run)
    return made


def record_exit_pushes(monkeypatch) -> list:
    """Record every call to the EXIT push, and stop it reaching git.

    Returns the list the calls land in, as `(policy, project_dir)` pairs.
    Replaced on `runlifecycle`, not on `gitpush`: the epilogue imported the name,
    so that is the binding its call resolves — patching the owner would leave the
    real push running and the recorder empty.
    """
    calls = []
    monkeypatch.setattr(runlifecycle, "final_git_push",
                        lambda policy, project_dir, abort=None: calls.append(
                            (policy, project_dir)))
    return calls


# What the operator typed and never got delivered. One string, asserted by
# identity, so a run that printed SOME note would not satisfy a pin about THIS
# one.
NOTE = "please look at the third file"


def stage_undelivered_note(monkeypatch, *, after_workers: bool = False
                           ) -> "operator.Mailbox":
    """Give the run one mailbox holding NOTE, and return that mailbox.

    Put there by replacing the constructor, because the mailbox is the RUN's —
    made inside `run_loop` / `run_parallel` and never handed to the caller — so
    a pin that wants to know what happens to a note nobody delivered has no
    other way to stage one. The pin may type more notes into the returned box.

    By default NOTE is typed now, before the run. `after_workers` types it once
    `parallel.join_workers` has returned instead: a note in the mailbox while a
    parallel worker still claims is spliced into that worker's prompt, and is
    delivered after all.
    """
    box = operator.Mailbox()
    monkeypatch.setattr(operator, "Mailbox", lambda: box)
    if not after_workers:
        box.submit(NOTE)
        return box
    real_join = parallel.join_workers

    def join_then_type(threads):
        real_join(threads)
        box.submit(NOTE)

    monkeypatch.setattr(parallel, "join_workers", join_then_type)
    return box


class FakeGitModule:
    """Stands in for `gitpush.subprocess`, recording (argv, cwd) per call.

    Installed as `monkeypatch.setattr(gitpush, "subprocess", FakeGitModule())`.
    A replacement MODULE rather than a patched `subprocess.run`: the real
    attribute is shared by every module in the process, so patching it would
    also silently rewire the provider launcher and anything else a runner
    reaches for during the same test.

    Every `git` invocation succeeds. `rev-list --count` answers 1 until the
    first push and `ahead_after_push` after it: the default 1 makes the policy
    take each branch that runs git at all rather than short-circuiting on
    "nothing to push"; 0 makes a pusher push exactly once, its later turns
    finding nothing to push.

    `pushed` fires on each `git push`: a pusher runs on a thread of its own,
    and the only way to know it has taken a turn without guessing at a sleep is
    to wait for the push itself. With `let_push` given, each `git push` first
    waits for that event (failing after `let_push_timeout_s`) — the gate that
    holds a push until the pin has staged what must come before it.

    `Popen` is the way in of a git call that carries a `PushAbort` (its child
    is started under the abort's lock, see `gitpush._run_git`): by default the
    call is made, and recorded, by `run` from the process's `communicate` —
    i.e. after the start, outside the lock, where a real git call spends its
    time. A pin about the child itself passes `popen`, a factory called as
    `popen(argv, **kwargs)` in its place.
    """

    PIPE = subprocess.PIPE
    STDOUT = subprocess.STDOUT
    TimeoutExpired = subprocess.TimeoutExpired
    CompletedProcess = subprocess.CompletedProcess

    def __init__(self, *, ahead_after_push: int = 1,
                 let_push: "threading.Event | None" = None,
                 let_push_timeout_s: float = 10.0, popen=None):
        self.calls = []
        self.pushed = threading.Event()
        self._ahead_after_push = ahead_after_push
        self._let_push = let_push
        self._let_push_timeout_s = let_push_timeout_s
        self._popen = popen

    def Popen(self, argv, **kwargs):
        if self._popen is not None:
            return self._popen(argv, **kwargs)
        return _FakeGitProcess(self, argv, kwargs)

    def run(self, argv, **kwargs):
        self.calls.append((tuple(argv), kwargs.get("cwd")))
        if tuple(argv)[:2] == ("git", "push"):
            if self._let_push is not None:
                assert self._let_push.wait(self._let_push_timeout_s), \
                    "the pin never let the pusher push"
            self.pushed.set()
            return subprocess.CompletedProcess(argv, 0, stdout="")
        ahead = self._ahead_after_push if self.pushed.is_set() else 1
        return subprocess.CompletedProcess(argv, 0, stdout=str(ahead))

    @property
    def dirs(self):
        return {cwd for _, cwd in self.calls}

    @property
    def pushes(self):
        """Only the `git push` calls.

        Asserting on `calls` cannot tell a push from the `rev-list` that decides
        whether to push, so a run that stopped pushing entirely still filled
        `calls` and still passed. Measured: neutering the exit push's `git_push`
        left every pin in test_git_push green.
        """
        return [call for call in self.calls if call[0][:2] == ("git", "push")]


class HeldCountGit(FakeGitModule):
    """`FakeGitModule` whose `rev-list` — the first git call of a push check
    and of the exit push — waits for `release` (at most `hold_timeout_s`);
    `counting` says it has started."""

    def __init__(self, *, hold_timeout_s: float = 10.0, **kwargs):
        super().__init__(**kwargs)
        self.counting = threading.Event()
        self.release = threading.Event()
        self._hold_timeout_s = hold_timeout_s

    def run(self, argv, **kwargs):
        if tuple(argv)[:2] == ("git", "rev-list"):
            self.counting.set()
            self.release.wait(timeout=self._hold_timeout_s)
        return super().run(argv, **kwargs)


class _FakeGitProcess:
    """What `FakeGitModule.Popen` starts by default: `communicate` makes the
    call."""

    def __init__(self, git, argv, kwargs):
        self._git = git
        self._argv = argv
        self._kwargs = kwargs
        self.returncode = None

    def communicate(self, timeout=None):
        done = self._git.run(self._argv, timeout=timeout, **self._kwargs)
        self.returncode = done.returncode
        return done.stdout, None

    def kill(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class StubSource:
    """Stands in for a UsageSource without an endpoint behind it.

    Only the two calls a closing run makes are answered; the status area is a
    Null object under `--no-statusline`, so nothing else reaches for it.
    """

    def get_usage(self):
        return None

    def invalidate(self):
        pass


def _parsed(mode: str, project_dir, fields: dict) -> argparse.Namespace:
    """`mode`'s parser run on an empty argv, then `project_dir` and `fields` set.

    A field the parser does not declare is refused rather than set: the runners
    read exactly what the parser produces, so a misspelt override would build an
    attribute no code reads and leave the pin testing the default it meant to
    change.
    """
    args = clispec.build_parser(mode, prog="pytest").parse_args([])
    unknown = sorted(set(fields) - set(vars(args)))
    if unknown:
        raise TypeError(f"the {mode} parser declares no {', '.join(unknown)}")
    args.project_dir = str(project_dir)
    for name, value in fields.items():
        setattr(args, name, value)
    return args


def seq_args(project_dir, **fields) -> argparse.Namespace:
    """Arguments of a sequential run, as `cyclecore.parse_args` would build them.

    One departure from the command line's defaults: `git_push` is "none". The
    parser's default policy pushes, and the loop pushes at the top of every pass,
    so a pin that did not name a policy would run `git push` against its tmp dir —
    harmless there and a real push the day a tmp dir sits inside a repository
    with an upstream. A pin about pushing names its policy.
    """
    fields.setdefault("git_push", "none")
    return _parsed(clispec.SEQUENTIAL, project_dir, fields)


def par_args(project_dir, *, jobs: int, **fields) -> argparse.Namespace:
    """Arguments of a parallel run, as `parallel.parse_args` would build them.

    `jobs` is required: the parser's default leaves the width to the driver, and
    through it to `clispec.DEFAULT_JOBS` workers, which no pin here is about.
    Besides `git_push` (see `seq_args`), `ignore_usage` defaults on — a pin that
    wants the closing usage snapshot turns it off and supplies a source itself.
    """
    fields.setdefault("git_push", "none")
    fields.setdefault("ignore_usage", True)
    return _parsed(clispec.PARALLEL, project_dir, dict(fields, jobs=jobs))


class StubPolicy:
    """A LimitPolicy that never reads the usage report and never pauses.

    `log_snapshot` RECORDS the call instead of doing nothing: the closing
    snapshot is one of the steps `test_abnormal_exit_epilogue` pins, and a stub
    that swallowed it would leave that step unpinned while looking pinned.
    `logged` holds each call whole — `(source, label, cache_value)`, for the pins
    about which source was read and whether fresh — and `snapshots` the labels
    alone, for the pins about which snapshots were taken.
    """

    def __init__(self):
        self.logged = []

    @property
    def snapshots(self):
        return [label for _source, label, _cache_value in self.logged]

    def describe(self):
        return "stub"

    def log_snapshot(self, source, label="", cache_value=True):
        self.logged.append((source, label, cache_value))

    def check_and_wait(self, source, session_start, note="",
                       cache_value=True, should_stop=None, *, report_status=True):
        return False, session_start


class NoWorkDriver(Driver):
    """A driver whose queue is empty from the start."""

    def __init__(self):
        self.limit_policy = StubPolicy()

    def next_command(self):
        return None


class OneShotDriver(NoWorkDriver):
    """Hands out a single command, then reports the work exhausted.

    `served` counts the commands handed out, which is how a pin tells "the loop
    ran" from "the loop reported and returned".
    """

    def __init__(self):
        super().__init__()
        self.served = 0

    def next_command(self):
        if self.served:
            return None
        self.served += 1
        return ClaudeCommand("do the thing", "", "the-thing")


class MemListDriver(ListFileDriver):
    """ListFileDriver backed by an in-memory list (no files, no real provider).

    Walked in list order so a pin can name the item that goes first, and locked
    because the parallel runner claims and strikes from several workers.

    A parallel pin needs at least one item: a run with nothing pending reports
    "nothing to do" and returns before its exit push, its closing snapshot and
    everything else a pin could look at.
    """

    target_suffix = ".out.md"
    pick_order = "list"

    def __init__(self, items):
        super().__init__()
        self._items = list(items)
        self._lock = threading.Lock()
        self.limit_policy = StubPolicy()

    def prompt(self, source, target):
        return f"do {os.path.basename(source)}"

    def pending_lines(self):
        with self._lock:
            return list(self._items)

    def strike(self, line):
        with self._lock:
            if line in self._items:
                self._items.remove(line)
                return True
            return False


def root_not_cwd(tmp_path) -> str:
    """A project root that is provably not the directory this process stands in.

    For the pins that follow a root through a handover (which directory git runs
    in): on a machine where pytest happened to run from tmp_path they would pass
    while proving nothing, so that case fails here instead.
    """
    root = os.path.abspath(str(tmp_path))
    assert os.path.normcase(root) != os.path.normcase(os.getcwd()), \
        "the project root and the process cwd are the same directory, so these " \
        "pins cannot tell a handed-over root from an ambient one"
    return root


def root_named_unlike_cwd(tmp_path) -> str:
    """A project root whose FOLDER NAME is provably not this process's own.

    Stronger than `root_not_cwd`, and not interchangeable with it: the mirror
    log's file name carries only the project folder's basename, so two different
    directories with one name are exactly what a pin about that name cannot tell
    apart.
    """
    project = tmp_path / "some-project"
    project.mkdir(exist_ok=True)
    root = os.path.abspath(str(project))
    assert os.path.normcase(os.path.basename(root)) != \
        os.path.normcase(os.path.basename(os.getcwd())), \
        "the project folder and the process cwd share a name, so this pin " \
        "cannot tell an anchored root from an ambient one"
    return root
