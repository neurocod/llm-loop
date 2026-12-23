"""The parallel runner's half of the pinned status line (wave 3).

Two things are pinned here, and only the first is cosmetic:

  * one Job per worker, each fed by the worker that owns it — the same data feed
    the sequential loop performs on its single Job, so the rows come out of the
    same renderer with no "parallel" branch anywhere in it; and
  * the stop grace. A stop request closes new claims but never kills work in
    flight, and while a job is still running the sentinel disappearing REOPENS
    the claims and the run carries on — which is what makes a mis-pressed `s`
    recoverable. Two things must NOT get that grace: a sentinel this run did not
    write (nobody is at the terminal to press `s` again) and a --max-runs
    boundary (a cap is not a request).
"""

import json
import threading

import pytest

from llm_loop import (ctrlc, cyclecore, exitlog, fleetclaims, parallel,
                     runlifecycle, stopchannel)
from llm_loop.agentwork import AgentCommand, Driver, LoopStop
from llm_loop import statusline as sl
from llm_loop import termio as tio

from _runfixtures import (MemListDriver, NoWorkDriver, capture_run_context,
                          isolated_run, par_args, seq_args)
from _termfixtures import LiveTerminal


@pytest.fixture(autouse=True)
def _isolated_run(tmp_path, monkeypatch):
    with isolated_run(monkeypatch, tmp_path):
        yield


class _MemDriver(MemListDriver):
    """The shared in-memory list, with a model for the job rows to show and a
    way to grow the queue while a run is draining it."""

    def model(self):
        return "opus"

    def add(self, item):
        with self._lock:
            self._items.append(item)


def _live_statusline(monkeypatch, made, *, live=True):
    """Make run_parallel build a status line the test can drive, and capture it."""
    real_app_class = sl.StatusApp        # captured before the patch below

    def _app(**kwargs):
        enabled = kwargs.pop("enabled", True)
        terminal = LiveTerminal() if (live and enabled) else tio.NullTerminal()
        app = real_app_class(terminal=terminal,
                             input_source=tio.NullInputSource(), refresh=60,
                             **kwargs)
        made["app"] = app
        made.setdefault("enabled", enabled)
        return app

    monkeypatch.setattr(sl, "StatusApp", _app)

    real_shared_class = parallel.Shared

    def _shared(driver, settings, **kwargs):
        shared = real_shared_class(driver, settings, **kwargs)
        made["shared"] = shared
        return shared

    monkeypatch.setattr(parallel, "Shared", _shared)
    return made


def test_parallel_weekly_key_changes_the_shared_policy(tmp_path, monkeypatch):
    from llm_loop.limits import LimitPolicy, WeeklyLimit
    from test_statusline import _CountingSource

    made = _live_statusline(monkeypatch, {})
    driver = _MemDriver(["item.md"])
    driver.limit_policy = LimitPolicy([WeeklyLimit(98)])
    source = _CountingSource()
    monkeypatch.setattr(runlifecycle, "usage_source_for", lambda provider: source)

    def run(*args, **kwargs):
        app = made["app"]
        for key in ("w", "down", "\r"):
            app.handle_event(tio.Key(key))
        assert isinstance(app.mode, sl.NormalMode)
        assert "97%" in " ".join(app.render(200))
        return 0, 0.0, 0.01

    monkeypatch.setattr(parallel, "run_job", run)
    args = par_args(tmp_path, jobs=1, ignore_usage=False)
    parallel.run_parallel(driver, args, setup_logging=False, wait_on_start=False)
    assert driver.limit_policy.rules[0].limit == 97


def test_weekly_ceiling_finishes_active_tasks_and_names_waiting_rows(tmp_path,
                                                                  monkeypatch):
    """Admitted tasks finish at the policy ceiling; successors wait without old context."""
    from llm_loop.limits import LimitPolicy, WeeklyLimit
    from llm_loop.usage import Usage, UsageReading

    # 0.03 s measured 2026-10-04; retain generous headroom for loaded CI hosts.
    wait_seconds = 20
    made = _live_statusline(monkeypatch, {})
    started = threading.Barrier(2, timeout=wait_seconds)
    gate_entered = threading.Event()
    release_budget = threading.Event()
    all_waiting = threading.Event()
    tasks = []

    class Source:
        percent = 96

        def get_usage(self, cache_value=True):
            return Usage(UsageReading(None, None), UsageReading(self.percent, None),
                         UsageReading(None, None), [])

        def invalidate(self):
            pass

    source = Source()
    policy = LimitPolicy([WeeklyLimit(97)])

    def hold_budget(source, session_start, should_stop=None):
        gate_entered.set()
        assert release_budget.wait(wait_seconds), "the test never released the usage gate"
        return True, session_start

    monkeypatch.setattr(policy, "_wait", hold_budget)
    monkeypatch.setattr(runlifecycle, "usage_source_for", lambda provider: source)
    real_update = sl.Job.update

    def watch_waiting(job, **fields):
        # A state call: the live rows are this thread's to read here, and
        # `snapshot()` would answer with the copy from before this batch.
        real_update(job, **fields)
        app = made.get("app")
        if app is not None and all(j.waiting_for_usage for j in app._status.jobs):
            all_waiting.set()

    monkeypatch.setattr(sl.Job, "update", watch_waiting)

    def run(job_id, command, mailbox=None):
        tasks.append(command.label)
        job = made["app"].job(job_id)
        made["app"].painter.drain()     # the worker's own posts, applied
        row = job.snapshot()
        assert row.running and not row.waiting_for_usage
        job.update(context_tokens=88_764, context_window=258_400)
        if row.iteration == 1:
            started.wait()
            source.percent = 97
            if job_id == 1:
                assert gate_entered.wait(wait_seconds), "the active turn never saw the other worker wait"
        return 0, 0.0, 0.01

    monkeypatch.setattr(parallel, "run_job", run)
    driver = _MemDriver([f"products/f{i}.md" for i in range(4)])
    driver.limit_policy = policy
    args = par_args(tmp_path, jobs=2, provider="codex", ignore_usage=False)
    done = None
    try:
        done, result = _run_in_thread(driver, args)
        assert gate_entered.wait(wait_seconds), "the fleet never reached 97%"
        all_waiting.clear()
        if not all(j.waiting_for_usage for j in made["app"].snapshot().jobs):
            assert all_waiting.wait(wait_seconds), "a worker waiting for the usage lock looked idle"
        assert len(tasks) == 2
        assert made["shared"].done == 2
        assert not made["shared"].busy()
        rows = made["app"].render(200)
        job_rows = [row for row in rows if " job " in row]
        assert len(job_rows) == 2
        assert all("waiting for usage budget" in row for row in job_rows)
        assert all("ctx" not in row and "▶" not in row for row in job_rows)
        source.percent = 96
    finally:
        release_budget.set()
        if done is not None:
            assert done.wait(wait_seconds), "the released fleet did not finish"

    assert result["value"].completed == 4
    assert len(tasks) == 4 and driver.pending_lines() == []
    assert all(not job.waiting_for_usage for job in made["app"].snapshot().jobs)


def _run_in_thread(driver, args, done=None):
    done = done or threading.Event()
    result = {}

    def go():
        try:
            result["value"] = parallel.run_parallel(
                driver, args, app_name="pytest-parallel-statusline")
        except SystemExit:
            pass
        finally:
            done.set()

    thread = threading.Thread(target=go, daemon=True)
    thread.start()
    return done, result


# --- one Job per worker, fed by the worker that owns it -------------------------


def test_a_job_row_per_worker_carries_its_item_and_model(tmp_path, monkeypatch):
    """-j 3 pins three rows, and each one shows what ITS worker is running."""
    made = _live_statusline(monkeypatch, {})
    seen = {}
    running = threading.Barrier(3, timeout=5)

    def record_job(job_id, command, mailbox=None):
        made["app"].painter.drain()     # the worker's own posts, applied
        frozen = made["app"].snapshot()
        seen[job_id] = [j for j in frozen.jobs if j.job_id == job_id][0]
        running.wait()          # hold all three at once: three rows, three items
        return 0, 0.0, 0.01

    monkeypatch.setattr(parallel, "run_job", record_job)
    driver = _MemDriver([f"products/f{i}.md" for i in range(3)])
    parallel.run_parallel(driver, par_args(tmp_path, jobs=3),
                          app_name="pytest-parallel-statusline")

    app = made["app"]
    assert [j.job_id for j in app.snapshot().jobs] == [1, 2, 3]
    assert sorted(seen) == [1, 2, 3]
    for job_id, job in seen.items():
        assert job.running and job.started_at > 0
        assert job.item.endswith(".md") and job.model == "opus"
        assert job.iteration == 1        # its first file, counted on the claim
        assert job.prompt.startswith("do ")
    # Distinct items: a worker must feed its OWN row, not a shared one.
    assert len({job.item for job in seen.values()}) == 3
    # And every row is idle again once the run is over.
    assert all(not job.running and job.started_at == 0
               for job in app.snapshot().jobs)
    assert app.snapshot().iteration == 3     # the run's own counter, not a job's


def test_each_worker_row_learns_the_model_its_own_stream_resolved(tmp_path,
                                                                  monkeypatch):
    """The worker binds its Job around `run_job`, so a stream's init event lands
    on THAT worker's row — never on a neighbour's, with three streams at once."""
    made = _live_statusline(monkeypatch, {})
    running = threading.Barrier(2, timeout=5)

    def stream(job_id, command, mailbox=None):
        sl.observe_claude_event({"type": "system", "subtype": "init",
                                 "model": f"claude-test-{job_id}"})
        running.wait()          # both streams in flight before either reports
        sl.observe_claude_event({"type": "result", "modelUsage": {
            f"claude-test-{job_id}": {"contextWindow": 200_000 * job_id}}})
        made["app"].painter.drain()     # the painter applies the events
        frozen = made["app"].snapshot()
        labels[job_id] = [j for j in frozen.jobs
                          if j.job_id == job_id][0].model_label()
        return 0, 0.0, 0.01

    labels = {}
    monkeypatch.setattr(parallel, "run_job", stream)
    parallel.run_parallel(_MemDriver(["products/a.md", "products/b.md"]),
                          par_args(tmp_path, jobs=2),
                          app_name="pytest-parallel-statusline")

    assert labels == {1: "claude-test-1 · 200k", 2: "claude-test-2 · 400k"}


def test_plus_starts_another_worker_and_adds_its_live_surfaces(tmp_path,
                                                               monkeypatch):
    """`+` widens the running pool, status rows and message addresses together."""
    made = _live_statusline(monkeypatch, {})
    entered = {1: threading.Event(), 2: threading.Event()}
    release = threading.Event()

    def hold(job_id, command, mailbox=None):
        entered[job_id].set()
        assert release.wait(5), "the test never released the provider turns"
        return 0, 0.0, 0.01

    monkeypatch.setattr(parallel, "run_job", hold)
    driver = _MemDriver([f"products/f{i}.md" for i in range(3)])
    try:
        done, result = _run_in_thread(driver, par_args(tmp_path, jobs=1))
        assert entered[1].wait(5), "the initial worker never started"

        app = made["app"]
        assert dict(app.legend_entries())["+/-"] == "add/remove workers"
        app.handle_event(tio.Key("+"))
        assert entered[2].wait(5), "the + key did not start worker 2"

        assert [job.job_id for job in app.snapshot().jobs] == [1, 2]
        assert app.messages.target_ids == (1, 2)
        assert "worker 2 started" in app.snapshot().note

        release.set()
        assert done.wait(10), "the widened pool did not drain the queue"
    finally:
        release.set()

    assert result["value"].completed == 3
    assert driver.pending_lines() == []


def test_minus_retires_one_worker_after_its_current_file(tmp_path, monkeypatch):
    """`-` narrows the live run without abandoning either in-flight item."""
    made = _live_statusline(monkeypatch, {})
    entered = {1: threading.Event(), 2: threading.Event()}
    release = threading.Event()
    calls = []

    def hold(job_id, command, mailbox=None):
        calls.append(job_id)
        entered[job_id].set()
        if len(calls) <= 2:
            assert release.wait(5), "the test never released the provider turns"
        return 0, 0.0, 0.01

    monkeypatch.setattr(parallel, "run_job", hold)
    driver = _MemDriver([f"products/f{i}.md" for i in range(4)])
    progress = sl.InvocationProgress()
    try:
        done = threading.Event()
        result = {}

        def go():
            try:
                result["value"] = parallel.run_parallel(
                    driver, par_args(tmp_path, jobs=2),
                    app_name="pytest-parallel-statusline", progress=progress)
            finally:
                done.set()

        threading.Thread(target=go, daemon=True).start()
        assert entered[1].wait(5) and entered[2].wait(5), \
            "the initial workers never started"

        app = made["app"]
        app.handle_event(tio.Key("-"))
        assert app.messages.target_ids == (1,)
        assert "worker 2 retiring" in app.snapshot().note

        release.set()
        assert done.wait(10), "the narrowed pool did not drain the queue"
    finally:
        release.set()

    assert result["value"].completed == 4
    assert calls.count(2) == 1
    assert [job.job_id for job in made["app"].snapshot().jobs] == [1]
    assert progress.worker_count(99) == 1


def test_minus_keeps_the_last_worker():
    pool = parallel.WorkerPool(
        [threading.Thread(target=lambda: None)],
        lambda job_id: threading.Thread(target=lambda: None),
        lambda job_id: None)
    action = parallel.ResizeWorkerPoolAction(pool)
    app = sl.StatusApp(enabled=False)

    action.run_key(app, "-")

    assert "at least one worker" in app.snapshot().note
    assert pool.shrink() == (None, 1)


def test_a_wider_live_pool_is_retained_for_the_next_batch():
    progress = sl.InvocationProgress()

    assert progress.worker_count(2) == 2
    progress.set_worker_count(3)
    assert progress.worker_count(2) == 3


def test_plus_in_the_statusline_startup_window_does_not_restart_its_thread():
    """Input is live before initial startup; an early added thread starts once."""
    ran = []

    def make_thread(job_id):
        return threading.Thread(target=lambda: ran.append(job_id))

    pool = parallel.WorkerPool([make_thread(1)], make_thread, lambda job_id: None)

    assert pool.grow() == 2
    pool.start_initial()
    pool.join_all()

    assert sorted(ran) == [1, 2]


def test_minus_then_plus_in_the_startup_window_cancels_the_retirement():
    """A quick correction keeps the original thread; it must not start twice."""
    ran = []

    def make_thread(job_id):
        return threading.Thread(target=lambda: ran.append(job_id))

    pool = parallel.WorkerPool(
        [make_thread(1), make_thread(2)], make_thread, lambda job_id: None)

    assert pool.shrink() == (2, 1)
    assert pool.grow() == 2
    pool.start_initial()
    pool.join_all()

    assert sorted(ran) == [1, 2]


def test_a_removed_idle_worker_cannot_claim_another_file():
    """The resize and claim boundary is atomic, not two racy checks."""
    claimed = []

    class _Shared:
        def claim(self):
            claimed.append(True)
            return "products/extra.md"

    pool = parallel.WorkerPool(
        [threading.Thread(target=lambda: None),
         threading.Thread(target=lambda: None)],
        lambda job_id: threading.Thread(target=lambda: None),
        lambda job_id: None)

    assert pool.shrink() == (2, 1)
    assert pool.claim(2, _Shared()) == (False, None)
    assert claimed == []


@pytest.mark.filterwarnings(
    # The worker below is killed on purpose; that IS the fixture. Silenced here
    # rather than globally, so a worker dying anywhere else is still news.
    "ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_a_dead_worker_leaves_no_row_claiming_to_run(tmp_path, monkeypatch):
    """A worker killed mid-turn must close its own row, not freeze it mid-file.

    `shared.start_turn` and `job.start` open the pair together, so the guard that
    gives the claim back has to close both. Otherwise the row of a thread that no
    longer exists goes on saying "running", with its clock still ticking, for the
    rest of the run — the display's version of the claim the guard hands back.
    """
    made = _live_statusline(monkeypatch, {})

    def explode(job_id, command, mailbox=None):
        raise BrokenPipeError("the provider CLI died mid-stream")

    monkeypatch.setattr(parallel, "run_job", explode)
    driver = _MemDriver(["products/only.md"])
    # One worker and one file: nothing here depends on the fleet outliving the
    # death, only on the row the dead worker leaves behind.
    parallel.run_parallel(driver, par_args(tmp_path, jobs=1),
                          app_name="pytest-parallel-statusline")

    assert [(j.job_id, j.running, j.started_at)
            for j in made["app"].snapshot().jobs] == [(1, False, 0.0)]


def test_the_summary_row_shows_the_run_counters(tmp_path, monkeypatch):
    """--max-runs caps FILES here; one claimed file is one iteration of work."""
    made = _live_statusline(monkeypatch, {})
    monkeypatch.setattr(parallel, "run_job", lambda job_id, cmd, mailbox=None: (0, 0.0, 0.01))
    driver = _MemDriver([f"products/f{i}.md" for i in range(5)])
    parallel.run_parallel(driver, par_args(tmp_path, jobs=2, max=2),
                          app_name="pytest-parallel-statusline")

    app = made["app"]
    assert app.snapshot().max_iterations == 2
    assert app.snapshot().iteration == 2
    # The cap is the counter's denominator, so it gets no field of its own.
    assert not [entry for entry in app.snapshot().script_limits
                if entry[0] == "max-runs"]
    summary = app.render(width=200)[1]
    assert "iter 2/2" in summary and "2 jobs" in summary
    assert "max-runs" not in summary


def test_no_statusline_reaches_the_parallel_runner(tmp_path, monkeypatch):
    """The flag the periodic wrapper forwards must actually disable the area."""
    made = _live_statusline(monkeypatch, {})
    monkeypatch.setattr(parallel, "run_job", lambda job_id, cmd, mailbox=None: (0, 0.0, 0.01))
    parallel.run_parallel(_MemDriver(["products/a.md"]),
                          par_args(tmp_path, jobs=1, no_statusline=True),
                          app_name="pytest-parallel-statusline")

    assert made["enabled"] is False
    assert not made["app"].enabled


# --- the stop grace -------------------------------------------------------------


def test_cancelling_the_stop_reopens_claims_while_a_job_runs(tmp_path, monkeypatch):
    """`s` twice, with a job still moving, must leave no trace on the run."""
    made = _live_statusline(monkeypatch, {})
    driver = _MemDriver(["products/a.md"])
    in_flight = threading.Event()
    release = threading.Event()

    def block_the_first_job(job_id, command, mailbox=None):
        if not in_flight.is_set():
            in_flight.set()
            assert release.wait(5), "the test never released the in-flight job"
        return 0, 0.0, 0.01

    monkeypatch.setattr(parallel, "run_job", block_the_first_job)
    try:
        done, result = _run_in_thread(driver, par_args(tmp_path, jobs=2))
        assert in_flight.wait(5), "no worker ever started a file"

        app = made["app"]
        app.request_stop()                       # the `s` key, pressed here
        shared = made["shared"]
        assert shared.stop_requested.wait(5), "the request never closed claims"
        assert not done.wait(0.5), "the run ended while a job was in flight"

        app.cancel_stop()                        # `s` again, mind changed
        driver.add("products/b.md")              # provable only if claims reopen
        release.set()
        assert done.wait(10), "the run did not carry on after the cancel"
    finally:
        release.set()

    assert driver.pending_lines() == [], "claims never reopened"
    assert result["value"].reason is not stopchannel.RunStopReason.STOP_FILE
    assert result["value"].completed == 2
    assert not (tmp_path / "stop").exists()


def test_an_interactive_stop_left_alone_ends_the_run(tmp_path, monkeypatch):
    """The other half of the toggle: not cancelled means stopped, in-flight work
    finished, nothing new claimed — and no sentinel anywhere, so a second run in
    the same root is untouched by this one's `s`."""
    made = _live_statusline(monkeypatch, {})
    monkeypatch.setattr(stopchannel, "STOP_GRACE_SECONDS", 0.05)
    driver = _MemDriver(["products/a.md", "products/b.md"])
    in_flight = threading.Event()
    release = threading.Event()

    def block_the_first_job(job_id, command, mailbox=None):
        if not in_flight.is_set():
            in_flight.set()
            assert release.wait(5), "the test never released the in-flight job"
        return 0, 0.0, 0.01

    monkeypatch.setattr(parallel, "run_job", block_the_first_job)
    try:
        with stopchannel.stop_file_lifecycle():
            done, result = _run_in_thread(driver, par_args(tmp_path, jobs=1))
            assert in_flight.wait(5)
            made["app"].request_stop()
            assert not done.wait(0.3), "in-flight work was cut short"
            release.set()
            assert done.wait(10), "the stop request was never acted on"
            assert not (tmp_path / "stop").exists(), "the s key wrote a sentinel"
    finally:
        release.set()

    assert result["value"].reason is stopchannel.RunStopReason.STOP_KEY
    assert driver.pending_lines() == ["products/b.md"]   # nothing new claimed


def test_a_sentinel_this_run_did_not_write_is_not_reopenable(tmp_path, monkeypatch):
    """An external `touch stop` gets no grace even with the status line live —
    nobody is sitting at this terminal to take it back.

    Pinned on the promptness, which is where the two paths differ: the run must
    latch the stop while a job is STILL in flight, instead of holding the request
    open (and cancellable) until the last one drains.
    """
    made = _live_statusline(monkeypatch, {})
    driver = _MemDriver(["products/a.md"])
    in_flight = threading.Event()
    release = threading.Event()

    def block_the_first_job(job_id, command, mailbox=None):
        if not in_flight.is_set():
            in_flight.set()
            assert release.wait(5)
        return 0, 0.0, 0.01

    monkeypatch.setattr(parallel, "run_job", block_the_first_job)
    try:
        with stopchannel.stop_file_lifecycle():
            done, result = _run_in_thread(driver, par_args(tmp_path, jobs=2))
            assert in_flight.wait(5)
            (tmp_path / "stop").write_text("", encoding="utf-8")   # not the `s` key
            driver.add("products/b.md")     # offered only after the sentinel
            assert made["shared"].stop.wait(5), \
                "an external sentinel waited for the run to drain"
            release.set()
            assert done.wait(10), "an external sentinel did not stop the run"
    finally:
        release.set()

    assert made["app"].enabled is False   # released with the run, but it WAS live
    assert result["value"].reason is stopchannel.RunStopReason.STOP_FILE
    assert driver.pending_lines() == ["products/b.md"]   # nothing new claimed


def test_a_max_items_stop_is_never_reopened():
    """The cap and the request both close claims; only the request is undoable."""
    driver = _MemDriver(["a", "b"])
    shared = fleetclaims.Shared(driver, runlifecycle.RunSettings(max_runs=1))

    assert shared.claim() in ("a", "b")
    assert shared.claim() is None and shared.claims_closed.is_set()
    assert not shared.reopen_claims(), "the cap looked like a cancellable request"

    # Even after a stop request comes and goes, the cap keeps claims shut.
    shared.request_stop(1)
    assert shared.reopen_claims()
    assert shared.claim() is None
    assert shared.stop_reason is stopchannel.RunStopReason.LIMIT_REACHED


def test_only_one_worker_owns_the_pending_request():
    """N workers counting down together would each latch on their own deadline."""
    shared = fleetclaims.Shared(_MemDriver(["a"]), runlifecycle.RunSettings())

    assert shared.request_stop(2) == (True, True)     # owner, and the first pass
    assert shared.request_stop(3) == (False, False)
    assert shared.request_stop(2) == (True, False)    # still ours, no second log
    assert shared.reopen_claims() and shared.stop_owner is None


# --- periodic runs alternate the two runners --------------------------------------


class _RegionLoggingTerminal(LiveTerminal):
    """A live terminal that logs when its region opens and closes.

    The terminal itself goes into the log, not its id(). That reference is
    load-bearing, not incidental: id() is unique only among *live* objects, and
    every region here is closed before the next one opens, so a released
    terminal can be collected and the next one handed the very same address.
    Logging ids made the distinctness check below report 3 objects where 4 were
    created - a false alarm that surfaced once on one CI cell and would have
    read as a real region leak. Holding the objects keeps their addresses
    distinct by construction.
    """

    def __init__(self, log):
        super().__init__()
        self.log = log

    def reserve(self, rows):
        self.log.append(("reserve", self))
        return super().reserve(rows)

    def release(self):
        if self._on:
            self.log.append(("release", self))
        super().release()


def test_a_batching_wrapper_never_stacks_two_status_areas(tmp_path, monkeypatch):
    """A wrapper alternating parallel batches with sequential sweeps: two
    regions pinned at once would fight over the same screen rows."""
    log = []
    real_app_class = sl.StatusApp

    def _app(**kwargs):
        kwargs.pop("enabled", None)
        return real_app_class(terminal=_RegionLoggingTerminal(log),
                              input_source=tio.NullInputSource(), refresh=60,
                              **kwargs)

    monkeypatch.setattr(sl, "StatusApp", _app)
    monkeypatch.setattr(parallel, "run_job", lambda job_id, cmd, mailbox=None: (0, 0.0, 0.01))
    monkeypatch.setattr(runlifecycle, "usage_source_for", lambda provider: None)

    for _batch in range(2):
        parallel.run_parallel(
            _MemDriver(["products/a.md"]), par_args(tmp_path, jobs=2),
            app_name="pytest-parallel-statusline", setup_logging=False,
            wait_on_start=False)
        cyclecore.run_loop(NoWorkDriver(), seq_args(tmp_path, max=1),
                           app_name="pytest-parallel-statusline",
                           setup_logging=False, wait_on_start=False)

    assert [event for event, _ in log] == ["reserve", "release"] * 4
    # Each region is closed by the run that opened it, and every run gets a new
    # one — no region survives its runner to be inherited by the next phase.
    pairs = list(zip(log[::2], log[1::2]))
    assert all(opened is closed for (_r, opened), (_x, closed) in pairs)
    # `log` holds every terminal alive, so identity here really does mean
    # "four different objects" — see _RegionLoggingTerminal on why ids would
    # not.
    assert len({id(opened) for (_r, opened) in log[::2]}) == 4


# --- the counters belong to the invocation, not to one runner call ---------------
#
# A batching wrapper calls run_parallel once per batch.
# Everything below pins the figures a user reads against the whole invocation:
# per-call counters made the summary row freeze at `iter <claimed>/<batch cap>`
# and restarted every job row at 1.


class _CodexDriver(_MemDriver):
    """The same work, provider-shaped like the run that reported the bug.

    Nothing on the counter path is supposed to be gated on the provider; a codex
    run is what proves it rather than assuming it.
    """

    def model(self):
        return "gpt-5.6-terra"


def _codex_args(project_dir, jobs, *, max_runs=None):
    return par_args(project_dir, jobs=jobs, max=max_runs, provider="codex")


def _batch(driver, args, progress):
    """One runner call of a multi-batch invocation."""
    return parallel.run_parallel(
        driver, args, app_name="pytest-parallel-statusline",
        setup_logging=False, wait_on_start=False, progress=progress)


@pytest.mark.parametrize("live", [False, True])
@pytest.mark.parametrize("promotion_ending", ["return", "exit", "exception"])
def test_product_and_promotion_counts_share_the_header_and_exit_record(
        tmp_path, monkeypatch, capsys, live, promotion_ending):
    """20 products + one kit turn + 11 products survive every phase ending."""
    made = _live_statusline(monkeypatch, {}, live=live)
    samples = []
    progress = sl.InvocationProgress()

    def finish_product(job_id, command, mailbox=None):
        # A read on a worker sees the job start it posted only once the painter
        # has run it (`StatusApp.snapshot`); a slow painter left it at 21.
        made["app"].painter.drain()
        samples.append(made["app"].snapshot().total_iterations)
        return 0, 0.0, 0.01

    class Promotion(Driver):
        provider = "codex"
        served = False

        def next_command(self):
            if not self.served:
                self.served = True
                return AgentCommand("promote the kit", "", "promotion")
            if promotion_ending == "exit":
                raise LoopStop("promotion made no progress", exit_code=1)
            if promotion_ending == "exception":
                raise RuntimeError("promotion failed")
            return None

    monkeypatch.setattr(parallel, "run_job", finish_product)
    monkeypatch.setattr(cyclecore, "run_agent_streaming", lambda *a, **k: 0)
    monkeypatch.setattr(runlifecycle, "usage_source_for", lambda provider: None)
    driver = _CodexDriver([f"products/f{i}.md" for i in range(40)])
    first = _batch(driver, _codex_args(str(tmp_path), 2, max_runs=20), progress)
    assert (first.attempted, first.completed) == (20, 20)

    def promote():
        return cyclecore.run_loop(
            Promotion(), seq_args(tmp_path, provider="codex", no_statusline=not live),
            app_name="pytest-parallel-statusline", setup_logging=False,
            wait_on_start=False, progress=progress.new_stream())

    if promotion_ending == "return":
        promote()
    else:
        error = SystemExit if promotion_ending == "exit" else RuntimeError
        with pytest.raises(error):
            promote()
    assert progress.count_fields() == dict(iterations=21, completed=21)
    record = json.loads(exitlog.current().path.read_text(encoding="utf-8"))
    assert (record["iterations"], record["completed"]) == (21, 21)

    second = _batch(driver, _codex_args(str(tmp_path), 2, max_runs=11), progress)
    # RunResult stays local: wrappers subtract it from the product-only cap.
    assert (second.attempted, second.completed) == (11, 11)
    assert min(samples[20:]) >= 22
    assert made["app"].snapshot().iteration == 31   # completed products, same queue
    assert made["app"].snapshot().total_iterations == 32
    assert "total 32" in sl.IterationSegment().text(made["app"].snapshot())
    assert progress.count_fields() == dict(iterations=32, completed=32)
    exitlog.finish()
    assert "32 iteration(s), 32 completed" in capsys.readouterr().out


def test_a_released_claim_preserves_earlier_stream_counts():
    progress = sl.InvocationProgress()
    progress.start_run()
    progress.record_counts(20, 19)  # one failed attempt must remain visible
    promotion = progress.new_stream()
    promotion.start_run()
    promotion.record_counts(1, 1)
    progress.start_run()
    shared = fleetclaims.Shared(_MemDriver(["a"]), runlifecycle.RunSettings(),
                                progress=progress)
    line = shared.claim()
    assert progress.count_fields() == dict(iterations=21, completed=20)
    shared.release(line)
    assert progress.count_fields() == dict(iterations=21, completed=20)
    # The same reservation may be returned after Ctrl+C cuts its turn short.
    # It no longer consumes the cap, but the provider iteration happened.
    line = shared.claim()
    shared.start_turn(line)
    assert progress.count_fields() == dict(iterations=22, completed=20)
    shared.release(line)
    assert shared.claimed == 0
    assert progress.count_fields() == dict(iterations=22, completed=20)


@pytest.mark.parametrize("runner", ["parallel", "sequential"])
def test_an_interrupted_turn_stays_in_the_invocation_exit_total(
        tmp_path, monkeypatch, capsys, runner):
    progress = sl.InvocationProgress()
    progress.start_run()
    progress.record_counts(20, 20)
    promotion = progress.new_stream()
    promotion.start_run()
    promotion.record_counts(1, 1)

    def interrupted(*args, **kwargs):
        ctrlc.current().press()
        return ctrlc.INTERRUPTED_TURN

    monkeypatch.setattr(runlifecycle, "usage_source_for", lambda provider: None)
    monkeypatch.setattr(cyclecore, "run_agent_streaming", interrupted)
    monkeypatch.setattr(parallel, "run_job",
                        lambda *a, **k: (interrupted(), 0.0, 0.01))

    class OneTurn(Driver):
        provider = "codex"

        def next_command(self):
            return AgentCommand("work", "", "interrupted-turn")

    with pytest.raises(SystemExit) as left:
        if runner == "parallel":
            parallel.run_parallel(
                _CodexDriver(["products/a.md"]),
                _codex_args(str(tmp_path), 1),
                app_name="pytest-parallel-statusline", setup_logging=False,
                wait_on_start=False, progress=progress)
        else:
            cyclecore.run_loop(
                OneTurn(), seq_args(tmp_path, provider="codex", no_statusline=True),
                app_name="pytest-parallel-statusline", setup_logging=False,
                wait_on_start=False, progress=promotion)
    assert left.value.code == ctrlc.EXIT_CODE
    assert progress.count_fields() == dict(iterations=22, completed=21)
    record = json.loads(exitlog.current().path.read_text(encoding="utf-8"))
    assert (record["iterations"], record["completed"]) == (22, 21)
    exitlog.finish()
    assert "22 iteration(s), 21 completed" in capsys.readouterr().out


def test_batches_of_one_invocation_share_one_rising_counter(tmp_path, monkeypatch):
    """Seven products in batches of three: `done` rises, the total never moves."""
    made = _live_statusline(monkeypatch, {})
    samples = []

    def sample_then_finish(job_id, command, mailbox=None):
        # Sampled from inside the work, so a batch is also pinned where it OPENS
        # — before any of its own files have finished.
        samples.append((made["app"].snapshot().iteration,
                        made["app"].snapshot().max_iterations))
        return 0, 0.0, 0.01

    monkeypatch.setattr(parallel, "run_job", sample_then_finish)
    driver = _CodexDriver([f"products/f{i}.md" for i in range(7)])
    progress = sl.InvocationProgress()          # no --max: the queue is the total
    args = _codex_args(str(tmp_path), jobs=2, max_runs=3)   # 3 = the BATCH slice
    seen = []
    opening = []

    while driver.pending_lines():
        first = len(samples)
        _batch(driver, args, progress)
        opening.append(samples[first])
        status = made["app"].snapshot()
        seen.append((status.iteration, status.max_iterations))

    assert seen == [(3, 7), (6, 7), (7, 7)]
    assert opening == [(0, 7), (3, 7), (6, 7)]
    assert "iter 7/7" in made["app"].render(width=200)[1]


def test_the_denominator_is_the_smaller_of_the_queue_and_the_cap(tmp_path,
                                                                 monkeypatch):
    """min(pending at the start, --max), checked both ways round."""
    made = _live_statusline(monkeypatch, {})
    monkeypatch.setattr(parallel, "run_job", lambda job_id, cmd, mailbox=None: (0, 0.0, 0.01))
    # Cap smaller than the queue: the run promises only what it will do.
    capped = _MemDriver([f"products/f{i}.md" for i in range(5)])
    progress = sl.InvocationProgress(max_items=2)
    args = par_args(tmp_path, jobs=2, max=1)     # one file per batch
    _batch(capped, args, progress)
    first = (made["app"].snapshot().iteration, made["app"].snapshot().max_iterations)
    _batch(capped, args, progress)
    second = (made["app"].snapshot().iteration, made["app"].snapshot().max_iterations)

    # Queue smaller than the cap: the queue is all there is to do.
    short = _MemDriver([f"products/g{i}.md" for i in range(3)])
    roomy = sl.InvocationProgress(max_items=10)
    args = par_args(tmp_path, jobs=2, max=2)
    _batch(short, args, roomy)
    third = (made["app"].snapshot().iteration, made["app"].snapshot().max_iterations)
    _batch(short, args, roomy)
    fourth = (made["app"].snapshot().iteration, made["app"].snapshot().max_iterations)

    assert (first, second) == ((1, 2), (2, 2))
    assert (third, fourth) == ((2, 3), (3, 3))


def test_job_rows_resume_in_the_next_call_of_the_invocation(tmp_path, monkeypatch):
    """Each row keeps counting its OWN work across the batch boundary."""
    made = _live_statusline(monkeypatch, {})
    both = threading.Barrier(2, timeout=5)

    def one_file_each(job_id, command, mailbox=None):
        both.wait()       # neither worker can take the other's file in a batch
        return 0, 0.0, 0.01

    monkeypatch.setattr(parallel, "run_job", one_file_each)
    driver = _CodexDriver([f"products/f{i}.md" for i in range(4)])
    progress = sl.InvocationProgress()
    args = _codex_args(str(tmp_path), jobs=2, max_runs=2)   # two files per batch
    rows = []

    for _batch_number in (1, 2):
        _batch(driver, args, progress)
        both.reset()
        status = made["app"].snapshot()
        rows.append({job.job_id: job.iteration for job in status.jobs})
        assert status.provider == "codex"
        assert all(job.model == "gpt-5.6-terra" for job in status.jobs)

    # One file each per batch: two rows, each counting only what it ran itself.
    assert rows == [{1: 1, 2: 1}, {1: 2, 2: 2}]
    assert "iter 2   " in made["app"].render(width=200)[2]


def test_a_batchs_cap_edit_reaches_the_claim_loop(tmp_path, monkeypatch):
    """Under a wrapper this batch's cap sizes THIS batch: the claim loop must
    obey the edit, and the invocation's denominator must not move with it.

    Who owns the denominator is pinned once, on the shared prologue
    (`test_statusline.test_only_the_invocation_moves_the_denominator_on_a_cap_edit`);
    this is the claim loop's half, run the way a batching wrapper runs it.
    The invocation-cap assert guards that this runner uses the prologue's
    registry, not one of its own.
    """
    _live_statusline(monkeypatch, {})   # for the live terminal; `made` unread
    made = capture_run_context(monkeypatch)
    edited = threading.Event()

    def raise_the_cap_from_the_first_file(job_id, command, mailbox=None):
        if not edited.is_set():
            edited.set()
            made["ctx"].registry.get("max-runs").set(3)
        return 0, 0.0, 0.01

    monkeypatch.setattr(parallel, "run_job", raise_the_cap_from_the_first_file)
    driver = _MemDriver([f"products/f{i}.md" for i in range(5)])
    invocation = sl.InvocationProgress(max_items=99)
    _batch(driver, par_args(tmp_path, jobs=1, max=1), invocation)

    assert edited.is_set(), "no file ran, so nothing edited the cap"
    assert len(driver.pending_lines()) == 2, \
        "the claim loop did not act on the edited cap (expected 3 of 5 claimed)"
    assert invocation.max_items == 99, \
        "a batch rewrote the invocation's cap"


def test_a_capped_run_never_reports_more_than_it_promised():
    """`done` follows the list, and a preflight can strike items this run never
    touched — but the row must not report past the cap it displayed."""
    progress = sl.InvocationProgress(max_items=2)
    progress.track_total(5)
    progress.note_remaining(1)      # four gone: two run, two struck as finished

    assert progress.summary_fields() == {"iteration": 2, "max_iterations": 2}


def test_the_job_pool_grows_but_never_resurrects_an_idle_row():
    """A narrower batch shows only the rows it runs; the rest keep their counts."""
    progress = sl.InvocationProgress()
    wide = progress.jobs(3)
    for job in wide:
        job.start(item="products/x.md")

    narrow = progress.jobs(2)
    assert [job.job_id for job in narrow] == [1, 2]
    assert narrow[0] is wide[0] and narrow[1] is wide[1]

    again = progress.jobs(3)
    assert again[2] is wide[2] and again[2].iteration == 1


# --- the dry run prints job 1's prompt ------------------------------------------


def test_a_parallel_dry_run_prints_the_prompt_block_once(tmp_path, capsys):
    """The joined `-p …` argv line hides the prompt; the block is what shows it."""
    driver = _MemDriver(["products/a.md", "products/b.md"])
    parallel.run_parallel(driver, par_args(tmp_path, jobs=2, dry_run=True),
                          app_name="pytest-parallel-statusline")

    out = capsys.readouterr().out
    assert "DRY-RUN:" in out                       # unchanged, tests match on it
    assert out.count("prompt · job 1") == 1        # once, not per file
    assert "prompt · job 1 · a.md · 7 chars" in out
    assert out.index("DRY-RUN:") < out.index("prompt · job 1")
