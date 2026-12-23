"""Regression tests for the delegated Codex worker (`llm_agents.codex`).

Everything here runs offline: the real `codex` CLI is never started. What talks
to the client instead is a stand-in app-server (`llm_agents.codex.testing.wire`)
launched as a REAL child process, so the wire tests exercise the actual pipes,
encoding and line buffering rather than a mock's idea of them.

What is pinned is the part that fails SILENTLY in production — the registry
shared by parallel agents, and the request/approval shapes, where a wrong field
name reads as "the agent had nothing to say" rather than as an error.

Every monkeypatch below names the module that LOOKS THE TARGET UP, which is the
CONSUMER, not the one that defines it: the package is written in `from x import
y` style, so each consumer holds its own binding and rebinding `turn.run_turn`
leaves `cli.run_turn` pointing at the original. A patch on the wrong side does
not fail — it passes while the real code runs, which for these tests means
spending a real Codex turn per run.

Where a name's definer and its only consumer are the same module
(`protocol._server_argv`, `registry.LOCK_WAIT_S`), both readings coincide; that is
a coincidence, not the rule.
"""

import dataclasses
import errno
import http.client
import json
import math
import multiprocessing as mp
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from _runfixtures import DIRECT_PYTHON

SRC = Path(__file__).resolve().parents[2] / "src"

from llm_agents.codex import (
    cli, events, gates as gates_module, paths, protocol,
    registry as registry_module, sandbox, service, steer, subagent_wait,
    subagents, turn,
)
from llm_loop import appserver
from llm_agents import agent_counter as beacon
from llm_agents import host_policy, ownership_lock
from llm_agents.answer_contract import followed_up_note
from llm_agents.codex.paths import agent_name
from llm_agents.codex.registry import AgentRecord, Registry, RegistryError
from llm_agents.codex.store import AgentStore
from llm_agents.codex.turn import TurnOutcome, TurnRunner
from llm_agents.codex.testing import wire
from llm_agents.codex.testing.fixtures import no_badge, worker_report  # noqa: F401
from llm_agents.codex.testing.wire import (
    LOGGED_DROP, LOGGED_NETWORK_WAIT, LOGGED_OVERLOAD, LOGGED_RECONNECT,
    NETWORK_WAIT_TIMES,
)
from core_policy import core_main

WRITERS = 6


@pytest.fixture
def network_clock_base():
    """Where the virtual clock starts: the real monotonic reading by default.

    Kept large and arbitrary on purpose, like production uptimes: credit is
    computed from differences of such readings. Parametrize this name to pin
    a base that once broke the accounting.
    """
    return time.monotonic()


# Bases that made float credit sums miss exact totals before
# service.NetworkWait._at, found by sweeping the network tests over 1600
# bases (2026-11-09). Small ones are a fresh CI runner's uptime: there the
# readings cross binades, and whole-second offsets stop being exact.
DRIFT_BASES = [
    # Not a reproducible base: this machine's real clock at import, so the
    # run also covers whatever uptime it happens to have.
    pytest.param(time.monotonic(), id="live-clock"),
    pytest.param(34.49236500170073, id="732-short"),     # 731.9999999999998
    pytest.param(159.79856631731644, id="732-over"),     # 732.0000000000002
    pytest.param(1879.1222829485598, id="366-short"),    # 365.9999999999998
    pytest.param(67106795.36360639, id="2-26-binade"),   # 253.86800000071526
]


@pytest.fixture
def network_clock(monkeypatch, network_clock_base):
    """Real fake-server pipes, virtual elapsed time from the recorded events.

    All three deadline consumers see the same monotonic clock. Startup keeps
    protocol.STARTUP_TIMEOUT_S; virtual work budgets below are scenario
    boundaries, not guesses about how fast this machine runs.
    """
    now = [network_clock_base]
    clock = SimpleNamespace(monotonic=lambda: now[0], strftime=time.strftime)
    for module in (turn, appserver, subagent_wait, steer):
        monkeypatch.setattr(module, "time", clock)
    original_take = appserver.Connection.take

    def timed_take(server, deadline, what):
        message = getattr(server, "_test_pending_message", None)
        if message is None:
            message = original_take(server, deadline, what)
        if "emittedAtMs" in message:
            if not hasattr(server, "_test_network_epoch"):
                server._test_network_epoch = now[0]
            arrives = (server._test_network_epoch
                       + (message["emittedAtMs"] - NETWORK_WAIT_TIMES[0]) / 1000)
            if arrives > deadline:
                # Model the empty queue waking BEFORE the next event. Merely
                # jumping the clock in on_event skips this deadline entirely.
                server._test_pending_message = message
                now[0] = deadline
                raise TimeoutError(f"codex app-server did not answer {what} in time")
            now[0] = arrives
        server._test_pending_message = None
        return message

    monkeypatch.setattr(appserver.Connection, "take", timed_take)
    original = TurnRunner.on_event
    progress = []

    def timed_event(runner, message):
        original(runner, message)
        if runner.network.started is not None:
            store = AgentStore("w")
            progress.append(cli._turn_in_progress(store, store.last_turn()))

    monkeypatch.setattr(TurnRunner, "on_event", timed_event)
    return progress


@pytest.mark.parametrize("network_clock_base", DRIFT_BASES)
def test_network_wait_completes_beyond_attempt_budget(
        tmp_path, monkeypatch, network_clock, capsys):
    outcome = wire.run_fake_turn(
        tmp_path, monkeypatch, "network-complete", timeout=100,
        reachable=lambda: False, sleep=lambda _: None)
    assert outcome.status == "completed" and not outcome.error
    assert outcome.service_retries == 0
    # Exact at any clock base: credit is whole microseconds (service._us).
    assert outcome.network_wait_s == 253.868
    assert outcome.network_wait_s > 100
    assert any("RECONNECTING since " in line and "(5 tries)" in line
               for line in network_clock)
    assert cli.print_outcome("w", outcome, quiet=False) == 0
    assert "waited 4.2 min for network" in capsys.readouterr().out
    assert core_main(["logs", "w", "--tail", "0"]) == 0
    printed = capsys.readouterr().out
    assert "RECONNECTING since " in printed and "(5 tries)" in printed
    assert "waited 4.2 min for network" in printed
    assert AgentStore("w").last_turn().reconnecting_since == ""


def test_network_wait_ceiling_is_terminal(tmp_path, monkeypatch, network_clock):
    monkeypatch.setattr(service, "MAX_NETWORK_WAIT_S", 100.0)
    checks = []
    outcome = wire.run_fake_turn(
        tmp_path, monkeypatch, "network-ceiling", timeout=100,
        reachable=lambda: checks.append(True), sleep=lambda _: None)
    assert outcome.status == "failed"
    assert "no network for 1.7 min (wait limit reached)" in outcome.error
    assert outcome.network_wait_s == 100
    assert not checks and outcome.service_retries == 0


@pytest.mark.parametrize("network_clock_base", DRIFT_BASES)
def test_network_wait_timeout_resends_same_thread(
        tmp_path, monkeypatch, network_clock):
    checks, pauses = [], []
    outcome = wire.run_fake_turn(
        tmp_path, monkeypatch, "network-stale", timeout=100,
        reachable=lambda: checks.append(True) or True, sleep=pauses.append)
    assert outcome.status == "completed" and not outcome.error
    assert outcome.service_retries == 1
    assert outcome.network_wait_s == 366
    assert checks == [True] and pauses == [turn.SERVICE_RETRY_PAUSES_S[0]]
    resumed = [m for m in wire.received(tmp_path) if m.get("method") == "thread/resume"]
    assert len(resumed) == 1 and resumed[0]["params"]["threadId"] == "th-fake"
    starts = wire.turn_starts(tmp_path)
    assert len(starts) == 2 and starts[1]["params"]["threadId"] == "th-fake"
    prompt = starts[1]["params"]["input"][0]["text"]
    assert prompt == turn.NETWORK_RETRY_PROMPT
    assert "network outage" in prompt and "git diff --stat" in prompt
    assert "unable to verify model access" not in prompt


@pytest.mark.parametrize("scenario", ["network-429", "network-stream-drop"])
def test_non_network_retries_keep_attempt_budget(
        tmp_path, monkeypatch, network_clock, scenario):
    checks = []
    outcome = wire.run_fake_turn(
        tmp_path, monkeypatch, scenario, timeout=100,
        reachable=lambda: checks.append(True), sleep=lambda _: None)
    assert outcome.status == "timeout"
    assert "did not answer turn in time" in outcome.error
    assert outcome.network_wait_s == 0 and not network_clock
    assert outcome.service_retries == 0 and not checks


def test_network_wait_ceiling_is_shared_by_resends(
        tmp_path, monkeypatch, network_clock):
    monkeypatch.setattr(service, "MAX_NETWORK_WAIT_S", 600.0)
    outcome = wire.run_fake_turn(
        tmp_path, monkeypatch, "network-ceiling-across-retries", timeout=100,
        reachable=lambda: True, sleep=lambda _: None)
    assert outcome.status == "failed" and outcome.service_retries == 1
    assert "no network for 10.0 min (wait limit reached)" in outcome.error
    assert outcome.network_wait_s == 600


def test_network_wait_recovery_keeps_only_elapsed_credit():
    wait = service.NetworkWait(main_thread=LOGGED_NETWORK_WAIT["params"]["threadId"])
    wait.observe(LOGGED_NETWORK_WAIT, 10, "2026-11-07 12:30:00")
    # A quiet queue must wait for the next heartbeat even with only 20 s of
    # work left; on recovery it gets back only the 60 s actually waited.
    assert wait.deadline(30, 0, 10) == 376
    wait.observe({"method": "item/started", "params": {
        "threadId": LOGGED_NETWORK_WAIT["params"]["threadId"]}},
        70, "2026-11-07 12:31:00")
    assert wait.deadline(30, 0, 70) == 90
    assert wait.seconds(1000) == 60 and wait.started is None
    wait.observe(LOGGED_NETWORK_WAIT, 80, "2026-11-07 12:32:00")
    assert wait.tries == 1 and wait.since == "2026-11-07 12:32:00"
    wait.observe({"method": "error", "params": {**LOGGED_RECONNECT["params"],
                 "threadId": LOGGED_NETWORK_WAIT["params"]["threadId"]}},
                 90, "2026-11-07 12:32:10")
    assert wait.seconds(1000) == 70 and wait.started is None


def test_network_wait_completion_at_ceiling_keeps_answer(
        tmp_path, monkeypatch, network_clock):
    monkeypatch.setattr(service, "MAX_NETWORK_WAIT_S", 100)
    checks = []
    outcome = wire.run_fake_turn(
        tmp_path, monkeypatch, "network-complete-at-ceiling", timeout=100,
        reachable=lambda: checks.append(True), sleep=lambda _: None)
    assert outcome.status == "completed" and not outcome.error
    assert outcome.text == "complete answer"
    assert outcome.network_wait_s == 100 and not checks


def test_network_wait_an_ulp_short_of_the_ceiling_is_exhausted():
    """ubuntu CI 2026-11-08 summed a wait that met the ceiling to an ULP short
    of it; that must still end the turn as exhausted, not as a resendable
    timeout through a deadline that rounds to `now`. A float total handed in
    from an earlier attempt is still a float: whole microseconds make it the
    ceiling (service._us)."""
    wait = service.NetworkWait(main_thread=LOGGED_NETWORK_WAIT["params"]["threadId"])
    now = 1_000_000.0
    wait.observe(LOGGED_NETWORK_WAIT, now, "2026-11-08 12:00:00")
    wait.total_s = math.nextafter(service.MAX_NETWORK_WAIT_S, 0.0)
    assert wait.seconds(now) == service.MAX_NETWORK_WAIT_S
    with pytest.raises(service.NetworkWaitTimeout) as raised:
        wait.deadline(0.0, 0.0, now)
    assert raised.value.exhausted


def test_network_wait_credit_is_exact_from_a_half_microsecond_base():
    """A reading half a microsecond off the grid: rounding raw readings to
    microseconds would round one end of the wait up and the other down
    (253.868001 here); rounding their difference from the account's first
    reading (service.NetworkWait._at) cannot."""
    start = 9461670.6750565
    end = start + 253.868
    # The hazard's precondition, or the case tests nothing.
    assert round(end * 1e6) - round(start * 1e6) != 253_868_000
    wait = service.NetworkWait(main_thread=LOGGED_NETWORK_WAIT["params"]["threadId"])
    wait.observe(LOGGED_NETWORK_WAIT, start, "2026-11-09 12:00:00")
    wait.observe({"method": "item/started", "params": {
        "threadId": LOGGED_NETWORK_WAIT["params"]["threadId"]}},
        end, "2026-11-09 12:04:14")
    assert wait.seconds(end) == 253.868 and wait.started is None


MAIN = LOGGED_NETWORK_WAIT["params"]["threadId"]


@pytest.mark.parametrize("epoch, start", [
    (22473.291321015793, 22473.395043515793),  # Codex review of 5764dc3
    (41.4233037, 87.9370772),                  # Claude review: 4 of 200,000
], ids=["codex-review", "claude-review"])
def test_network_wait_deadline_at_the_freshness_bound_is_not_due(epoch, start):
    """`last + NETWORK_WAIT_GAP_S` in float and the freshness bound in whole
    microseconds can round 1 us apart. At such a `now` the wait was not yet
    stale, but the float projection already equalled `now`: `_pump_main`
    raised a plain "did not answer turn in time" instead of stopping the
    stale wait and keeping the remaining work budget."""
    wait = service.NetworkWait(main_thread=MAIN)
    wait.seconds(epoch)  # the account's first reading is its epoch
    wait.observe(LOGGED_NETWORK_WAIT, start, "2026-11-09 12:00:00")
    now = start + service.NETWORK_WAIT_GAP_S
    # The hazard's precondition, or the case tests nothing.
    assert wait._at(now) < wait._fresh_until_us()
    base = start + 1000.0
    for _ in range(4):
        due = wait.deadline(base, 0.0, now)
        # The main thread is waiting: a due deadline is a generic timeout.
        assert due > now
        if wait.started is None:
            break
        now = due
    assert wait.started is None and wait.seconds(now) == service.NETWORK_WAIT_GAP_S
    assert due == base + service.NETWORK_WAIT_GAP_S


def test_network_wait_a_fraction_of_a_microsecond_short_of_the_ceiling():
    """Readings are rounded to whole microseconds (service.NetworkWait._at):
    unrounded, a wait that met the ceiling came a fraction of a microsecond
    short of it, and `deadline` kept that fraction `remaining` (the
    retryable-instead-of-exhausted bug of ubuntu CI 2026-11-08)."""
    wait = service.NetworkWait(main_thread=MAIN)
    start = 1_000_000.0
    for offset in [*range(0, 7199, 360), 7199]:
        wait.observe(LOGGED_NETWORK_WAIT, start + offset, "2026-11-09 12:00:00")
    now = start + service.MAX_NETWORK_WAIT_S - 3e-7
    with pytest.raises(service.NetworkWaitTimeout) as raised:
        wait.deadline(start + 10_000.0, 0.0, now)
    assert raised.value.exhausted


def test_network_wait_credit_does_not_depend_on_event_spacing():
    """One continuous wait folded at ten events 0.4 us apart credits what it
    credits settled once: readings are rounded, not intervals, so the sum
    telescopes (service.NetworkWait._at). Rounding each interval credits 0."""
    wait = service.NetworkWait(main_thread=MAIN)
    start = 100.0
    wait.observe(LOGGED_NETWORK_WAIT, start, "2026-11-09 12:00:00")
    for k in range(1, 11):
        assert not wait.observe({"method": "account/rateLimits/updated",
                                 "params": {}}, start + k * 4e-7, "")
    wait.observe({"method": "item/started", "params": {"threadId": MAIN}},
                 start + 4e-6, "")
    assert wait.started is None and wait.seconds(start + 4e-6) == 4e-6


@pytest.mark.parametrize("child_s, total_s, credited_s, expected_s", [
    # Credited up to now already: an ULP short is the child cap exactly.
    (math.nextafter(service.MAX_CHILD_NETWORK_WAIT_S, 0.0),
     math.nextafter(service.MAX_CHILD_NETWORK_WAIT_S, 0.0), 0.0,
     service.MAX_CHILD_NETWORK_WAIT_S),
    # With main credit besides and the current wait far past the cap: the
    # main credit plus the child's remaining cap, on whole microseconds.
    # Under float sums `deadline`'s child credit landed ULPs short here.
    (21.231827103605987, 3650.522797641964, service.MAX_CHILD_NETWORK_WAIT_S,
     4361.290971),
], ids=["child-only", "with-main-credit"])
def test_child_credit_an_ulp_short_of_the_child_cap_is_the_cap(
        child_s, total_s, credited_s, expected_s):
    """macos-latest 3.12 CI 2026-11-09 summed a child-only wait that met the
    child cap to 731.9999999999999 of 732. That ULP must not stay
    `remaining`: `now + remaining` rounds to `now`, a deadline that is
    already due instead of the attempt's own budget."""
    # The inputs are off the microsecond grid, or the case tests nothing.
    assert all(x != round(x, 6) for x in (child_s, total_s))
    wait = service.NetworkWait(main_thread="main")
    now = 1_000_000.0
    child = {**LOGGED_NETWORK_WAIT, "params": {
        **LOGGED_NETWORK_WAIT["params"], "threadId": "child"}}
    wait.observe(child, now, "2026-11-09 12:00:00")
    wait.child_s, wait.total_s = child_s, total_s
    wait.credited_at = now - credited_s
    spent = wait.seconds(now)
    assert spent == expected_s
    base = now + 1800.0
    assert wait.deadline(base, 0.0, now) == base + spent
    wait.stop(now)
    assert wait.child_s == service.MAX_CHILD_NETWORK_WAIT_S


@pytest.mark.parametrize("network_clock_base", DRIFT_BASES)
@pytest.mark.parametrize("gap", [366.0, 128.0])
def test_network_wait_rev1277_recovers_without_resend(
        tmp_path, monkeypatch, network_clock, gap):
    # The measured gap is covered by the production allowance; even the old,
    # under-measured allowance must only stop crediting, not kill the turn.
    monkeypatch.setattr(service, "NETWORK_WAIT_GAP_S", gap)
    checks = []
    outcome = wire.run_fake_turn(
        tmp_path, monkeypatch, "network-rev-d", timeout=1800,
        reachable=lambda: checks.append(True), sleep=lambda _: None)
    assert outcome.status == "completed" and not outcome.error
    assert outcome.text == "recovered without a resend"
    assert outcome.service_retries == 0 and not checks
    # min(gap, 182.785) + 77.717, exact (service._us).
    assert outcome.network_wait_s == {366.0: 260.502, 128.0: 205.717}[gap]


def test_network_wait_error_exactly_on_the_freshness_bound_starts_a_new_wait():
    """`_stale` is `>=`: an error landing exactly on the bound belongs to a
    new continuous wait. Readings are whole seconds from the account's first
    (its epoch), so the bound is exact on the microsecond grid."""
    wait = service.NetworkWait(main_thread=MAIN)
    child = {**LOGGED_NETWORK_WAIT, "params": {
        **LOGGED_NETWORK_WAIT["params"], "threadId": "child"}}
    start = 1_000_000.0
    wait.observe(LOGGED_NETWORK_WAIT, start, "2026-11-09 12:00:00")
    wait.observe(child, start + 100, "2026-11-09 12:01:40")
    assert wait.tries == 2
    bound = start + 100 + service.NETWORK_WAIT_GAP_S
    # The hazard's precondition, or the case tests nothing.
    assert wait._at(bound) == wait._fresh_until_us()
    credit = wait.seconds(bound)
    assert credit == 100 + service.NETWORK_WAIT_GAP_S
    wait.observe(LOGGED_NETWORK_WAIT, bound, "2026-11-09 12:07:46")
    assert wait.started == bound and wait.credited_at == bound
    assert wait.tries == 1 and wait.since == "2026-11-09 12:07:46"
    assert wait.seconds(bound) == credit
    assert wait.pending == {MAIN: bound, "child": start + 100}


def test_network_wait_staleness_keeps_remaining_work_budget():
    wait = service.NetworkWait(main_thread=LOGGED_NETWORK_WAIT["params"]["threadId"])
    wait.observe(LOGGED_NETWORK_WAIT, 187.371, "2026-10-15 12:30:00")
    # Wake on the freshness deadline, as an empty protocol queue does.
    end = wait.deadline(1800, 0, 187.371)
    assert end == pytest.approx(553.371)
    assert wait.deadline(1800, 0, end) == pytest.approx(2166)
    assert wait.started is None
    with pytest.raises(service.NetworkWaitTimeout, match="attempt budget expired"):
        wait.deadline(1800, 0, 2166)
    # Recovery of the newest waiting thread must not retract credit already
    # earned while it was fresh, even if the remaining thread is stale.
    shared = service.NetworkWait()
    shared.observe(LOGGED_NETWORK_WAIT, 0, "2026-10-15 12:30:00")
    newer = {**LOGGED_NETWORK_WAIT, "params": {
        **LOGGED_NETWORK_WAIT["params"], "threadId": "newer"}}
    shared.observe(newer, 100, "2026-10-15 12:31:40")
    shared.observe({"method": "item/started", "params": {"threadId": "newer"}},
                   400, "2026-10-15 12:36:40")
    assert shared.seconds(1000) == 400 and shared.started is None


def test_sub_agent_only_network_wait_extends_main_budget(
        tmp_path, monkeypatch, network_clock):
    monkeypatch.setattr(AgentStore, "events_silent_s", lambda _: service.NETWORK_WAIT_GAP_S)
    outcome = wire.run_fake_turn(
        tmp_path, monkeypatch, "network-child-only", timeout=100,
        reachable=lambda: False, sleep=lambda _: None)
    assert outcome.status == "completed" and not outcome.error
    assert outcome.network_wait_s == 253.868
    assert outcome.service_retries == 0
    assert any("(5 tries)" in line for line in network_clock)
    assert all("process was killed?" not in line for line in network_clock)


@pytest.mark.parametrize("scenario, credit", [
    # The freshness bound: one gap of credit.
    ("network-child-stale", 366.0),
    # The child cap; under float sums 731.9999999999999 (macos-latest 3.12),
    # 731.9999999999998 (ubuntu 3.9, macos 3.11) and 732.0000000000002
    # (macos 3.10) on CI 2026-11-09, by clock base.
    ("network-child-heartbeats", 732.0),
], ids=["network-child-stale-366.0", "network-child-heartbeats-732.0"])
@pytest.mark.parametrize("network_clock_base", DRIFT_BASES)
def test_child_wait_with_busy_main_times_out_without_resend(
        tmp_path, monkeypatch, network_clock, scenario, credit):
    checks = []
    outcome = wire.run_fake_turn(
        tmp_path, monkeypatch, scenario, timeout=1800,
        reachable=lambda: checks.append(True) or True, sleep=lambda _: None)
    assert outcome.status == "timeout"
    assert "did not answer turn in time" in outcome.error
    assert not outcome.network_wait_timeout
    assert outcome.network_wait_s == credit
    assert outcome.service_retries == 0 and not checks
    assert len(wire.turn_starts(tmp_path)) == 1


@pytest.mark.parametrize("waiting_thread", ["main", "child"])
def test_only_main_pending_makes_deadline_retryable(waiting_thread):
    wait = service.NetworkWait(main_thread="main")
    event = {**LOGGED_NETWORK_WAIT, "params": {
        **LOGGED_NETWORK_WAIT["params"], "threadId": waiting_thread}}
    wait.observe(event, 10, "2026-11-07 12:30:00")
    assert wait.deadline(1800, 0, 376) == 2166
    if waiting_thread == "main":
        with pytest.raises(service.NetworkWaitTimeout) as caught:
            wait.deadline(1800, 0, 2166)
        assert not caught.value.exhausted
    else:
        assert wait.deadline(1800, 0, 2166) == 2166


def test_child_credit_cap_survives_recovery_and_preserves_main_credit():
    wait = service.NetworkWait(main_thread="main")
    event = {**LOGGED_NETWORK_WAIT, "params": {
        **LOGGED_NETWORK_WAIT["params"], "threadId": "child"}}
    for start in (0, 300, 600):
        wait.observe(event, start, "2026-11-07 12:30:00")
        wait.observe({"method": "item/started", "params": {"threadId": "child"}},
                     start + 300, "2026-11-07 12:35:00")
    assert wait.seconds(900) == 732
    event["params"]["threadId"] = "main"
    wait.observe(event, 900, "2026-11-07 12:45:00")
    wait.observe({"method": "item/started", "params": {"threadId": "main"}},
                 1000, "2026-11-07 12:46:40")
    assert wait.deadline(1800, 0, 1000) == 1800 + 732 + 100
    runner = TurnRunner()
    runner.network = wait
    runner.outcome.network_wait_s = wait.seconds(1000)
    resumed = TurnRunner(earlier=runner)
    resumed.network.observe(event, 1100, "2026-11-07 12:48:20", "other-main")
    assert resumed.network.seconds(1200) == 832


# --- the wire -------------------------------------------------------------


@pytest.mark.parametrize("scenario, source, differs", [
    ("report-file", "file", True),
    ("report-same", "file", False),
    ("report-newline", "file", False),
    ("report-absent", "message", None),
    ("report-empty", "message", None),
])
def test_worker_answer_source_and_stored_result(
        tmp_path, monkeypatch, capsys, worker_report, scenario, source, differs):
    record, report = worker_report
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, scenario,
                             sandbox=record.sandbox, role=record.role)
    message = "## Report\n### Not done / open questions\nnone"
    expected = report.read_text(encoding="utf-8") if source == "file" else message
    assert outcome.status == "completed" and not outcome.error
    assert outcome.text == expected and outcome.report_source == source
    notes = [m for m in AgentStore("w").events()
             if m.get("_meta") == events.REPORT_META]
    assert notes == [{"_meta": events.REPORT_META, "name": "w",
                      "status": "completed",
                      "path": str(report), "source": source, "differs": differs,
                      **({"read_error": "FileNotFoundError"}
                         if scenario == "report-absent" else {})}]
    assert AgentStore("w").read_answer() == expected
    cli.cmd_result(cli.build_parser().parse_args(["result", "w"]))
    assert capsys.readouterr().out == expected
    cli.print_outcome("w", outcome, quiet=False)
    assert f" · {source}" in capsys.readouterr().out.splitlines()[0]
    cli.cmd_logs(cli.build_parser().parse_args(["logs", "w"]))
    report_line = f"--- report: {source}"
    if differs:
        report_line += " (differs from the message)"
    assert report_line in capsys.readouterr().out.splitlines()
    assert AgentStore("w").last_turn().ended
    briefing = wire.first_request(tmp_path, "thread/start")["params"]["developerInstructions"]
    assert str(report) in briefing


@pytest.mark.parametrize("scenario", ["report-utf8-bom", "report-utf16", "report-cp1252"])
def test_worker_report_decodes_shell_encodings(
        tmp_path, monkeypatch, worker_report, scenario):
    record, report = worker_report
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, scenario,
                             sandbox=record.sandbox, role=record.role)
    expected = "## Report\n### Done\nEdited café.\n### Not done / open questions\nnone\n"
    if scenario == "report-cp1252":
        expected = expected.replace("é", "\ufffd")
    assert outcome.text.replace("\r\n", "\n") == expected
    assert outcome.report_source == "file"
    assert AgentStore("w").read_answer() == expected


def test_worker_report_directory_falls_back_to_message(
        tmp_path, monkeypatch, worker_report):
    record, report = worker_report
    report.parent.mkdir(parents=True, exist_ok=True)
    report.mkdir()
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "report-directory",
                             sandbox=record.sandbox, role=record.role)
    assert outcome.status == "completed" and not outcome.error
    assert outcome.report_source == "message"
    assert outcome.text == "## Report\n### Not done / open questions\nnone"
    assert AgentStore("w").read_answer() == outcome.text
    # Windows reports PermissionError for directories; POSIX uses IsADirectoryError.
    try:
        report.read_bytes()
    except OSError as exc:
        expected_error = type(exc).__name__
    notes = list(AgentStore("w").events())
    selection = next(m for m in notes if m.get("_meta") == events.REPORT_META)
    assert selection["read_error"] == expected_error
    assert any(m.get("_meta") == "report_unlink_error" for m in notes)


@pytest.mark.parametrize("scenario", ["report-partial", "report-missing"])
def test_worker_expect_reads_the_file_and_requests_a_complete_file(
        tmp_path, monkeypatch, worker_report, scenario):
    record, report = worker_report
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, scenario,
                             sandbox=record.sandbox, role=record.role,
                             expect="^### Not done")
    assert outcome.status == "completed" and outcome.follow_ups == 1
    assert outcome.text == report.read_text(encoding="utf-8")
    assert outcome.text.count("## Report") == 1
    starts = wire.turn_starts(tmp_path)
    assert len(starts) == 2
    prompt = starts[1]["params"]["input"][0]["text"]
    assert str(report) in prompt and "COMPLETE report" in prompt
    assert "finish it first" in prompt
    assert "without repeating" not in prompt


def test_worker_send_does_not_reuse_the_previous_report(
        tmp_path, monkeypatch, worker_report):
    record, report = worker_report
    first = wire.run_fake_turn(tmp_path, monkeypatch, "report-stale",
                           sandbox=record.sandbox, role=record.role)
    assert first.report_source == "file" and report.exists()
    record.thread_id = first.thread_id
    second = turn.run_turn(record=record, prompt="next task", resume=True)
    assert second.status == "completed" and second.report_source == "message"
    assert second.text != first.text and not report.exists()
    notes = [m for m in AgentStore("w").events()
             if m.get("_meta") == events.REPORT_META]
    assert [m["source"] for m in notes] == ["file", "message"]


@pytest.mark.parametrize("failed", [False, True])
def test_worker_followup_without_a_file_keeps_one_answer(
        tmp_path, monkeypatch, capsys, worker_report, failed):
    record, report = worker_report
    outcome = wire.run_fake_turn(tmp_path, monkeypatch,
                             "report-failed" if failed else "report-fallback",
                             sandbox=record.sandbox, role=record.role,
                             expect="^### Not done")
    assert outcome.follow_ups == 1 and not report.exists()
    if failed:
        assert outcome.status == "failed" and "first answer is kept" in outcome.error
        assert outcome.report_source == "file"
        assert outcome.text == "## Report\n### Done\nEdited café."
    else:
        assert outcome.status == "completed" and not outcome.error
        assert outcome.report_source == "file"
        assert outcome.text == ("## Report\n### Done\nEdited café.\n\n"
                                "## Report\n### Not done / open questions\nnone")
        assert outcome.report_note == "follow-up answered in the message"
        cli.print_outcome("w", outcome, quiet=False)
        assert outcome.report_note in capsys.readouterr().out.splitlines()[0]
    assert AgentStore("w").read_answer() == outcome.text


def test_worker_repeated_message_keeps_file_provenance(
        tmp_path, monkeypatch, worker_report):
    record, report = worker_report
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "report-repeat",
                             sandbox=record.sandbox, role=record.role,
                             expect="^### Not done")
    assert outcome.status == "completed" and outcome.follow_ups == 1
    assert outcome.text == "## Report\n### Done\nEdited café."
    assert outcome.report_source == "file"
    assert outcome.report_note == "follow-up answered in the message"


def test_worker_locked_report_cleanup_does_not_abort_either_attempt(
        tmp_path, monkeypatch, worker_report):
    record, report = worker_report
    unlink = Path.unlink

    def locked(path, *args, **kwargs):
        if path == report:
            raise PermissionError("report is locked")
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", locked)
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "report-partial",
                             sandbox=record.sandbox, role=record.role,
                             expect="^### Not done")
    assert outcome.status == "completed" and not outcome.error
    assert outcome.follow_ups == 1 and outcome.report_source == "file"
    assert "### Not done" in outcome.text
    errors = [m for m in AgentStore("w").events()
              if m.get("_meta") == "report_unlink_error"]
    assert errors == [{"_meta": "report_unlink_error", "path": str(report),
                       "error": "PermissionError"}] * 2


def test_worker_report_is_read_once_after_service_retries(
        tmp_path, monkeypatch, worker_report):
    record, report = worker_report
    reads = []
    read_bytes = Path.read_bytes

    def capture(path, *args, **kwargs):
        if path == report:
            reads.append(int((tmp_path / "attempts.txt").read_text(encoding="utf-8")))
        return read_bytes(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_bytes", capture)
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "report-retry",
                             sandbox=record.sandbox, role=record.role,
                             sleep=lambda _: None, reachable=lambda: True)
    assert outcome.status == "completed" and outcome.service_retries == 1
    assert outcome.report_source == "file" and "Edited café." in outcome.text
    assert reads == [2]


@pytest.mark.parametrize("scenario", ["report-silent", "report-file-only"])
def test_worker_silent_followup_keeps_file_provenance(
        tmp_path, monkeypatch, worker_report, scenario):
    record, report = worker_report
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, scenario,
                             sandbox=record.sandbox, role=record.role,
                             expect="^### Not done")
    assert outcome.status == "completed" and not outcome.error
    assert outcome.follow_ups == 1 and outcome.message_text == ""
    assert outcome.text == "## Report\n### Done\nEdited café."
    assert outcome.report_source == "file" and outcome.report_differs is True
    assert outcome.report_note == ""
    assert AgentStore("w").read_answer() == outcome.text


@pytest.mark.parametrize("interrupted", [False, True])
def test_worker_aborted_turn_has_no_report_selection(
        tmp_path, monkeypatch, worker_report, interrupted):
    record, report = worker_report
    if interrupted:
        def interrupt(record):
            raise KeyboardInterrupt
        monkeypatch.setattr(sandbox, "prepare_workspace", interrupt)
    else:
        record.cwd = str(tmp_path / "missing")
    with pytest.raises(KeyboardInterrupt if interrupted else SystemExit):
        turn.run_turn(record=record, prompt="task", resume=False)
    notes = list(AgentStore("w").events())
    assert not any(m.get("_meta") == events.REPORT_META for m in notes)
    assert notes[-1]["status"] == "aborted"


@pytest.mark.parametrize("kind, error, advise", [
    ("usageLimitExceeded", "No more requests", True),
    ("rateLimitExceeded", "Try later", True),
    ("other", "You've hit your usage limit.", True),
    ("contextWindowExceeded", "Usage limit reached", False),
    ("", "You've hit your usage limit.", True),
    ("contextWindowExceeded", "Context limit reached", False),
    ("sessionBudgetExceeded", "Session limit reached", False),
    ("", "Server unavailable", False),
])
def test_limit_advice(capsys, kind, error, advise):
    failed = TurnOutcome(status="failed", error_kind=kind, error=error)
    for quiet in (True, False):
        assert cli.print_outcome("w", failed, quiet=quiet) == 1
        output = capsys.readouterr().out
        assert error in output
        assert output.count("consider pausing the current task") == int(advise)


def test_limit_advice_ignores_expect(capsys):
    failed = TurnOutcome(status="failed", expect="Too Many Requests",
                         error="follow-up for /Too Many Requests/ failed: offline")
    assert cli.print_outcome("w", failed, quiet=True) == 1
    assert "consider pausing" not in capsys.readouterr().out


@pytest.mark.parametrize("kind, message, advise", [
    ("usageLimitExceeded", "No more requests", True),
    ("sessionBudgetExceeded", "Session limit reached", False),
])
def test_limit_advice_keeps_discarded_kind(kind, message, advise):
    from llm_agents.codex import subagent_wait
    runner = TurnRunner()
    runner.outcome.status = "completed"
    kept = runner.answer()
    runner.outcome.status = "failed"
    runner.outcome.error = message
    runner.outcome.error_kind = kind
    subagent_wait._keep_first_answer(runner, kept, "continuation", runner.main_verdict())
    account = subagents.SubAgentAccount.fold([runner.sub_agents, subagents.SubAgentAccount()])
    assert ("consider pausing" in account.under_answer("first", "w")) == advise


def test_limit_advice_for_unread_child(capsys):
    fate = subagents.SubAgentFate("child", "id", status="failed", error="Usage limit reached")
    account = subagents.SubAgentAccount(late=[fate])
    assert "consider pausing" not in account.under_answer("first", None)
    text = account.under_answer("first", "w")
    assert text.count("consider pausing") == 1
    failed = TurnOutcome(status="failed", text=text, sub_agents=account, error="Usage limit reached")
    assert cli.print_outcome("w", failed, quiet=True) == 1
    assert capsys.readouterr().out.count("consider pausing") == 1
    fate.told = True
    assert "consider pausing" not in account.under_answer("first", "w")


@pytest.mark.parametrize("state,told,status,visible", [
    ("finished", False, "failed", True),
    ("finished", True, "failed", False),
    ("cut", False, "failed", False),
    ("finished", False, "completed", False),
])
def test_limit_advice_tracks_printed_verdict(capsys, state, told, status, visible):
    child = subagents.SubAgentFate("child", "id", state=state, told=told, status=status,
                                 error="Usage limit reached", answer="Usage limit reached")
    account = subagents.SubAgentAccount(late=[child])
    assert account.under_answer("", "w") == ""
    assert account.block.count("consider pausing") == int(visible)
    failed = TurnOutcome(status="failed", sub_agents=account, error="Usage limit reached")
    assert cli.print_outcome("w", failed, quiet=True) == 1
    assert capsys.readouterr().out.count("consider pausing") == 1
    # Neither the anonymous provider nor a fresh fold inherits CLI advice.
    assert not subagents.SubAgentAccount.fold([account]).shows_limit
    assert "consider pausing" not in account.under_answer("first", None)
    assert not account.shows_limit
    assert not account.block


def test_latest_untyped_failure_replaces_the_previous_limit():
    previous = subagents.TurnFailure("discarded turn", "usageLimitExceeded")
    current = subagents.TurnFailure("transport stopped")
    account = subagents.SubAgentAccount.fold([
        subagents.SubAgentAccount(failure=previous),
        subagents.SubAgentAccount(failure=current),
        subagents.SubAgentAccount(),
    ])
    assert account.failure == current
    assert "consider pausing" not in account.under_answer("first", "w")


def test_worker_failed_attempt_does_not_select_its_file(
        tmp_path, monkeypatch, worker_report):
    record, report = worker_report
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "report-terminal-failure",
                             sandbox=record.sandbox, role=record.role)
    assert report.is_file()
    assert outcome.status == "failed" and outcome.error_kind == "usageLimitExceeded"
    assert outcome.report_source == "message" and outcome.report_differs is None
    assert outcome.text == "## Report\n### Not done / open questions\nnone"
    assert outcome.follow_ups == 0 and outcome.service_retries == 0
    notes = list(AgentStore("w").events())
    assert next(m for m in notes if m.get("_meta") == events.REPORT_META)["status"] == "failed"
    assert AgentStore("w").read_answer() == outcome.text


def test_spawn_prints_the_same_report_path_as_the_briefing(
        tmp_path, monkeypatch, capsys, worker_report):
    record, report = worker_report
    wire.install_fake_server(monkeypatch, tmp_path, "report-file")
    assert core_main(["spawn", record.name, "task", "--cwd", str(tmp_path),
                     "--role", "worker"]) == 0
    assert f"[codex:w] report {report}" in capsys.readouterr().out
    briefing = wire.first_request(tmp_path, "thread/start")["params"]["developerInstructions"]
    assert str(report) in briefing
    cli.cmd_status(cli.build_parser().parse_args(["status", "w"]))
    assert f"report={report}" in capsys.readouterr().out
    assert core_main(["send", "w", "next task"]) == 0
    assert capsys.readouterr().out.splitlines()[0] == f"[codex:w] report {report}"
    assert core_main(["send", "w", "next task", "--quiet"]) == 0
    assert f"[codex:w] report {report}" not in capsys.readouterr().out


def test_initialize_opts_out_of_delta_notifications_on_the_wire(tmp_path, monkeypatch):
    """The point of the wrapper: the caller pays for the answer, not the
    stream. Deltas are the bulk of the traffic and are never rendered — but a
    list that never reaches `initialize` opts out of nothing."""
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "plain")
    assert outcome.status == "completed"
    capabilities = wire.first_request(tmp_path, "initialize")["params"]["capabilities"]
    assert capabilities["optOutNotificationMethods"] == protocol.NOISY_NOTIFICATIONS
    assert "item/agentMessage/delta" in capabilities["optOutNotificationMethods"]
    assert protocol.N_ITEM_COMPLETED not in capabilities["optOutNotificationMethods"]


def test_a_full_turn_returns_the_final_message_and_its_counters(tmp_path, monkeypatch):
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "plain", timeout=10.0)
    assert outcome.status == "completed"
    assert outcome.error == ""
    assert outcome.thread_id == "th-fake"
    assert outcome.text == "fake answer"
    assert (outcome.commands, outcome.file_changes) == (1, 2)
    assert (outcome.input_tokens, outcome.output_tokens) == (120, 8)
    assert AgentStore("w").read_answer() == "fake answer"
    started = wire.first_request(tmp_path, "turn/start")["params"]
    assert started["threadId"] == "th-fake"
    assert started["input"] == [{"type": "text", "text": "do the thing"}]


def test_the_thread_opener_is_bracketed_in_the_log(tmp_path, monkeypatch):
    """`status` grants the thread opener's long bound only between its two
    lines (`test_status_allows_a_pending_thread_open_its_own_bound`), so the
    writer must close the bracket before the turn runs."""
    wire.run_fake_turn(tmp_path, monkeypatch, "plain", timeout=10.0)
    log = list(AgentStore("w").events())
    openers = [i for i, m in enumerate(log) if m.get("_meta") == events.OPENER_META]
    assert [log[i]["phase"] for i in openers] == [events.OPENER_THREAD_OPEN,
                                                  events.OPENER_DONE]
    assert log[openers[0]]["grace_s"] == turn.THREAD_OPEN_GRACE_S
    first_item = next(i for i, m in enumerate(log)
                      if m.get("method") == protocol.N_ITEM_COMPLETED)
    assert openers[1] < first_item
    assert events.last_turn_trace(AgentStore("w").events_path).opener_grace_s == 0


def test_explicit_finals_share_one_durable_answer(tmp_path, monkeypatch, capsys):
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "split-finals",
                                 expect=r"^## Coverage")
    answer = "## Coverage\nfirst\n\n## Findings\nsecond"
    assert outcome.status == "completed" and outcome.expect_met
    assert outcome.follow_ups == 0 and len(wire.turn_starts(tmp_path)) == 1
    assert outcome.message_text == outcome.text == AgentStore("w").read_answer() == answer
    cli.print_outcome("w", outcome, quiet=True)
    assert capsys.readouterr().out.rstrip() == answer


def test_stale_final_cannot_supply_coverage_before_start_reply(tmp_path, monkeypatch):
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "early-final",
                                 expect=r"^## Coverage")
    assert outcome.expect_met is False and outcome.follow_ups == 1
    assert not outcome.error and len(wire.turn_starts(tmp_path)) == 2
    assert outcome.message_text == "answer 2"
    assert outcome.text == "answer 1\n\nanswer 2"
    assert AgentStore("w").read_answer() == outcome.text


@pytest.mark.parametrize("source", ["reply", "notification"])
def test_turn_identity_and_late_events(source):
    runner = TurnRunner()

    def final(turn_id, text):
        runner.on_event({"method": "item/completed", "params": {
            "turnId": turn_id, "item": {"type": "agentMessage",
                                       "phase": "final_answer", "text": text}}})

    def boundary(method, turn_id):
        runner.on_event({"method": method, "params": {"turn": {"id": turn_id}}})

    final("old", "## Coverage")
    boundary("turn/completed", "old")
    assert not runner.done and not runner.message()
    stale = {"method": "error", "params": {"turnId": "old", "willRetry": False,
                                           "error": {"message": "stale"}}}
    runner.on_event(stale)
    final("new", "first")
    if source == "reply":
        runner.turn_start_answered("new")
    else:
        boundary("turn/started", "new")
    assert not runner.outcome.error
    runner.on_event(stale)
    assert not runner.outcome.error
    boundary("turn/completed", "old")
    assert not runner.done and runner.active_turn == "new"
    final("new", "second")
    boundary("turn/completed", "new")
    assert runner.done
    final("new", "late")
    assert runner.message() == "first\n\nsecond"
    boundary("turn/started", "")
    final("", "continuation")
    boundary("turn/completed", "")
    assert runner.done and runner.message() == "continuation"


def test_matching_early_error_and_completion_survive_start_reply():
    runner = TurnRunner()
    runner.on_event(_event("error", {"turnId": "new", "willRetry": False,
                                     "error": {"message": "current failure"}}))
    runner.on_event(_event("turn/completed", {"turn": {"id": "new", "status": "failed"}}))
    assert not runner.done and not runner.outcome.error
    runner.turn_start_answered("new")
    assert runner.done and runner.outcome.error == "current failure"
    assert runner.outcome.status == "failed" and not runner.active_turn


def test_message_phases_across_main_turns():
    runner = turn.TurnRunner()

    def say(text, **fields):
        runner.on_event({"method": "item/completed", "params": {"item": {
            "type": "agentMessage", "text": text, **fields}}})

    say("progress", phase="commentary")
    assert runner.message() == ""
    say("draft")
    say("legacy answer", phase=None)
    assert runner.message() == "legacy answer"
    say("first", phase="final_answer")
    runner.on_event({"method": "turn/completed", "params": {"turn": {"id": "a"}}})
    runner.on_event({"method": "turn/started", "params": {"turn": {"id": "b"}}})
    say("replacement", phase="final_answer")
    assert runner.message() == "replacement"


def test_an_answer_lacking_the_expected_section_is_followed_up_once(
        tmp_path, monkeypatch, capsys):
    """Codex answers one question of five and stops; the operator's fix was
    one `send` naming the gap (three times on 2026-09-13, once the day
    after). `--expect` sends it: the second turn resumes the SAME thread, the
    prompt names the missing pattern, the two answers are joined oldest
    first, the work of both is counted, and the log reopens the turn for
    `status` while it runs."""
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "partial",
                             expect=r"^## Coverage", timeout=15.0)
    assert outcome.status == "completed" and outcome.error == ""
    assert outcome.text == "## Findings\n1. one thing\n\n## Coverage\nall of them"
    assert outcome.follow_ups == 1 and outcome.expect == r"^## Coverage"
    assert outcome.commands == 2
    assert AgentStore("w").read_answer() == outcome.text
    starts = wire.turn_starts(tmp_path)
    assert len(starts) == 2
    follow_up = starts[1]["params"]["input"][0]["text"]
    assert "^## Coverage" in follow_up and "without repeating" in follow_up
    # A worker's missing section is usually unfinished WORK (`topology`,
    # `lotrules` 2026-09-13: gates unrun, report says "NOT RUN"), so the
    # follow-up orders the work finished before the answer is completed.
    assert "finish it first" in follow_up
    # Resumed, not restarted: a fresh thread would not have the first answer.
    resumed = wire.first_request(tmp_path, "thread/resume")["params"]
    assert resumed["threadId"] == "th-fake"
    trace = AgentStore("w").last_turn()
    assert trace.ended and trace.follow_ups == 1 and trace.commands == 2
    cli.cmd_logs(cli.build_parser().parse_args(["logs", "w"]))
    assert "--- follow-up: the answer lacked /^## Coverage/" in capsys.readouterr().out
    assert outcome.expect_met is True
    assert cli.print_outcome("w", outcome, quiet=False) == 0
    printed = capsys.readouterr().out
    assert followed_up_note("^## Coverage", 1) in printed
    assert "Incomplete" not in printed


def test_a_sub_agent_finishing_first_neither_ends_the_turn_nor_answers_it(
        tmp_path, monkeypatch):
    """Four reviews of 2026-10-24 came back as "answered a subset": Codex had
    handed half the review to a child, the child's `turn/completed` was read
    as ours, and its `final_answer` ("none in the client portion", Coverage
    "not reviewed by this subtask") was returned while the main thread was
    still working on the server half (`llm_loop.wire.codex_app_from_sub_agent`
    has the census). The turn ends on the MAIN thread's completion, the answer
    is the main thread's — also against a child that speaks after it — the child's
    error is not the turn's, and the `--expect` judge reads the main answer,
    which has its Coverage, so nothing is resent. Both children ended before
    the main answer, so nothing is waited for either: no grace, no line."""
    monkeypatch.setattr(subagents, "SUB_AGENT_GRACE_S", 20.0)
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "sub-agent",
                             expect=r"^## Coverage", timeout=15.0)
    assert outcome.sub_agents.late == [] and outcome.sub_agents.wait_s == 0
    assert _sub_agent_lines() == [] and outcome.duration_s < 10
    main_answer = "## Findings\n1. server half\n## Coverage\nall of them"
    # First, because it is the defect: the pre-fix wrapper returned
    # "## Findings\nnone in the client portion" here, and a wrapper that
    # takes the children's items as the main thread's returns the late
    # child's "## Findings\nthe late child's subtask".
    assert outcome.text == main_answer and outcome.message_text == main_answer
    assert (outcome.status, outcome.error) == ("completed", "")
    assert outcome.thread_id == "th-fake"
    assert outcome.follow_ups == 0 and outcome.expect_met is True
    assert len(wire.turn_starts(tmp_path)) == 1
    assert AgentStore("w").read_answer() == main_answer
    # The child's command was really run; its tokens were really billed; its
    # window is not the one a `send` resumes.
    assert outcome.commands == 2
    assert outcome.input_tokens == 433471 + 501566
    assert outcome.output_tokens == 1837 + 2163
    assert outcome.context_tokens == 79835
    logged = list(AgentStore("w").events())
    completions = [i for i, message in enumerate(logged)
                   if message.get("method") == protocol.N_TURN_COMPLETED]
    end = next(i for i, message in enumerate(logged)
               if message.get("_meta") == events.END_META)
    assert len(completions) == 3 and completions[-1] < end
    assert logged[completions[-1]]["params"]["threadId"] == "th-fake"


@pytest.mark.parametrize("scenario", ["sub-agent-follow-up", "sub-agent-retry"])
def test_a_sub_agents_tokens_outlive_the_attempt_that_spawned_it(
        tmp_path, monkeypatch, scenario):
    """Every attempt of one caller turn starts a fresh `TurnRunner`, and the
    main thread's cumulative total carries the earlier attempts' spend by
    itself — a child's does not: its thread is over, and the next attempt
    hears nothing of it. review-a spent 433k on its child in attempt 1;
    after the `--expect` follow-up the summary showed the main thread's
    total alone. The bill is the main thread's newest total plus every
    child's last, whichever attempt it ran in."""
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, scenario,
                             expect=r"^## Coverage", timeout=15.0,
                             sleep=lambda _: None, reachable=lambda: True)
    assert outcome.status == "completed" and "## Coverage" in outcome.text
    assert len(wire.turn_starts(tmp_path)) == 2
    assert outcome.input_tokens == 560000 + 433471
    assert outcome.cached_input_tokens == 480000 + 382336
    assert outcome.output_tokens == 2500 + 1837
    assert outcome.context_tokens == 81000
    if scenario == "sub-agent-retry":
        # Both children ended inside the turn the service dropped.
        assert "none in the client portion" in _asked(wire.turn_starts(tmp_path)[1])


def test_a_resend_that_delivers_a_result_corrects_the_line_that_called_it_unread(
        tmp_path, monkeypatch, capsys):
    """Both children ended inside the turn the service dropped, so the line of
    its server calls them unread; the resend's text delivers them, and nothing
    of them is news under its answer."""
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "sub-agent-retry", timeout=15.0,
                                 sleep=lambda _: None, reachable=lambda: True)
    assert outcome.status == "completed" and outcome.sub_agents.late == []
    ends = [[(child["path"], child["told"]) for child in line["finished"]]
            for line in _sub_agent_lines() if line["phase"] == events.SUB_AGENTS_END]
    children = ["/root/client_review", "/root/late_check"]
    assert ends == [[(path, False) for path in children], [(path, True) for path in children]]
    said = [line for line in _cli(capsys, "logs", "w", "--tail", "0").splitlines()
            if line.startswith("--- sub-agent /root/client_review ended")]
    assert len(said) == 2 and "UNREAD" in said[0]
    assert said[1].endswith("ended inside an earlier main turn; result passed to the main thread")


def _sub_agent_lines(name="w"):
    return [message for message in AgentStore(name).events()
            if message.get("_meta") == events.SUB_AGENTS_META]


def _interrupts(tmp_path):
    return [message["params"] for message in wire.received(tmp_path)
            if message.get("method") == protocol.M_TURN_INTERRUPT]


def _asked(start):
    return start["params"]["input"][0]["text"]


def _fates(outcome):
    return [(fate.path, fate.state, fate.files, fate.told)
            for fate in outcome.sub_agents.late]


def _cli(capsys, *argv):
    capsys.readouterr()
    args = cli.build_parser().parse_args(list(argv))
    args.func(args)
    return capsys.readouterr().out


@pytest.mark.parametrize("explicit", [None, "low", "medium", "high", "xhigh"])
def test_cli_effort_on_wire_is_per_turn(tmp_path, monkeypatch, capsys, explicit):
    """A resumed thread must receive today's default, not its last override."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path / "state"))
    wire.install_fake_server(monkeypatch, tmp_path, "ok")
    options = [] if explicit is None else ["--effort", explicit]
    _cli(capsys, "spawn", "effort", "task", "--cwd", str(tmp_path),
         "--sandbox", "read-only", "--quiet", *options)
    stored = Registry().get("effort")
    assert stored.thread_id == "th-fake"
    assert "effort" not in stored.to_json()
    _cli(capsys, "send", "effort", "continue", "--quiet", *options)
    _cli(capsys, "send", "effort", "continue again", "--quiet")
    starts = wire.turn_starts(tmp_path)
    assert [start["params"].get("effort") for start in starts] == [
        explicit or "medium", explicit or "medium", "medium"]
    assert len([m for m in wire.received(tmp_path)
                if m.get("method") == "thread/resume"]) == 2


def test_a_child_outliving_the_main_answer_is_waited_for_and_its_result_sent(
        tmp_path, monkeypatch, capsys):
    """rev-a (line 708): the main thread answered after a 10 s `wait_agent`
    with two children running, and closing the server killed them. Now the
    server stays open (user decision 2026-10-24) and, once the child is
    done, the main thread gets one more turn on the same server — with the
    child's result IN ITS TEXT: the stand-in has no inbox, so "saw: the
    kid's result" is only possible if the prompt carried it."""
    monkeypatch.setattr(subagents, "SUB_AGENT_GRACE_S", 20.0)
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "sub-agent-live",
                             timeout=15.0)
    assert (outcome.status, outcome.error) == ("completed", "")
    starts = wire.turn_starts(tmp_path)
    assert len(starts) == 2 and starts[1]["params"]["threadId"] == "th-fake"
    asked = _asked(starts[1])
    assert "finished only after your final answer" in asked
    assert "the kid's result" in asked and "kid.py" in asked
    assert outcome.message_text == "## Findings\nsaw: the kid's result, kid.py"
    assert not any(message.get("method") == "thread/resume"
                   for message in wire.received(tmp_path))
    assert _interrupts(tmp_path) == []
    assert _fates(outcome) == [("/root/kid", "finished", ["kid.py"], True)]
    assert outcome.sub_agents.cut == [] and outcome.sub_agents.note == ""
    assert outcome.sub_agents.turn == subagents.DONE_TURN
    assert 0.1 < outcome.sub_agents.wait_s < 20
    assert ("- /root/kid: finished after a main turn had ended; its result was "
            "passed to the main thread; touched kid.py.") in outcome.text
    assert AgentStore("w").read_answer() == outcome.text
    lines = _sub_agent_lines()
    assert [line["phase"] for line in lines] == [
        events.SUB_AGENTS_WAITING, events.SUB_AGENTS_FOLLOW_UP,
        events.SUB_AGENTS_END]
    assert (lines[1]["kind"], lines[1]["finished"]) == ("done", ["/root/kid"])
    trace = AgentStore("w").last_turn()
    assert trace.ended and trace.status == "completed" and trace.cut_sub_agents == ()
    printed = _cli(capsys, "logs", "w", "--tail", "0")
    assert ("--- sub-agents still running after the main answer: /root/kid "
            "(waiting up to 20.0s)") in printed
    assert ("--- sub-agents finished: /root/kid; their results sent to the "
            "main thread") in printed
    assert ("--- sub-agent /root/kid finished after a main turn had ended; result "
            "passed to the main thread; touched kid.py") in printed
    assert cli.print_outcome("w", outcome, quiet=False) == 0
    assert "then gave their results to the main thread" in capsys.readouterr().out


def test_a_child_known_only_by_its_spawn_record_is_waited_for(
        tmp_path, monkeypatch):
    """The parent's `subAgentActivity started` record precedes the child's
    `turn/started` (rev-a: lines 52 and 57, 36 ms); a main turn
    completing in that gap left a child the wrapper did not know was
    running, and it closed the server on it."""
    monkeypatch.setattr(subagents, "SUB_AGENT_GRACE_S", 20.0)
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "sub-agent-gap",
                             timeout=15.0)
    assert _sub_agent_lines()[0]["open"] == ["/root/kid"]
    starts = wire.turn_starts(tmp_path)
    assert len(starts) == 2 and "the kid's result" in _asked(starts[1])
    assert _fates(outcome) == [("/root/kid", "finished", ["kid.py"], True)]


def test_an_older_turns_late_completion_does_not_close_the_newer_one(
        tmp_path, monkeypatch):
    """A child thread runs several turns (rev-a: `/root/nav` started
    `01a12549-e200` and later `01a1254c-3b6f`); the completion of the older
    one, arriving late, said nothing about the newer — read as the child's
    end, it let the wrapper close the server on a running child."""
    monkeypatch.setattr(subagents, "SUB_AGENT_GRACE_S", 0.5)
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "sub-agent-stale",
                             timeout=15.0)
    assert _interrupts(tmp_path) == [{"threadId": "th-kid", "turnId": "t-kid2"}]
    assert [fate.path for fate in outcome.sub_agents.cut] == ["/root/kid"]
    # Nor do its words speak for the newer turn.
    asked = _asked(wire.turn_starts(tmp_path)[1])
    assert "kid2 progress" in asked and "stale text" not in asked


def test_a_cut_child_and_grandchild_are_named_and_the_main_thread_asked_to_restart(
        tmp_path, monkeypatch, capsys):
    """The deadline passes: each still-open thread — the grandchild too,
    whose spawn only its parent's thread recorded — gets its own
    `turn/interrupt`, and the main thread gets ONE turn naming them, their
    files and that their work may need restarting (user decision
    2026-10-24: "the worker can track it and restart its sub-agent"). That
    turn's answer is the outcome; the cut is still said everywhere a caller
    looks."""
    monkeypatch.setattr(subagents, "SUB_AGENT_GRACE_S", 0.5)
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "sub-agent-stuck",
                             timeout=15.0)
    assert (outcome.status, outcome.error) == ("completed", "")
    assert _interrupts(tmp_path) == [
        {"threadId": "th-kid", "turnId": "t-kid"},
        {"threadId": "th-grand", "turnId": "t-grand"}]
    starts = wire.turn_starts(tmp_path)
    assert len(starts) == 2
    asked = _asked(starts[1])
    for told in ("restart it", "/root/kid/grand", "kid.py", "grand.py"):
        assert told in asked and told in outcome.message_text
    assert "PARTIAL" in asked and "unfinished notes" in asked
    assert outcome.sub_agents.turn == subagents.RESTART_TURN
    assert _fates(outcome) == [("/root/kid", "cut", ["kid.py"], True),
                               ("/root/kid/grand", "cut", ["grand.py"], True)]
    assert ("- /root/kid: CUT — interrupted while still running; the main "
            "thread was asked to restart it or finish its work; touched "
            "kid.py.") in outcome.text
    assert AgentStore("w").read_answer() == outcome.text
    lines = _sub_agent_lines()
    assert [line["phase"] for line in lines] == [
        events.SUB_AGENTS_WAITING, events.SUB_AGENTS_CUT,
        events.SUB_AGENTS_FOLLOW_UP, events.SUB_AGENTS_END]
    assert lines[1]["cut"] == ["/root/kid", "/root/kid/grand"]
    assert lines[3]["cut"] == [
        {"path": "/root/kid", "thread": "th-kid", "files": ["kid.py"],
         "told": True, "told_part": False, "late": True, "maybe_read": False,
         "status": "interrupted", "restarted": False},
        {"path": "/root/kid/grand", "thread": "th-grand",
         "files": ["grand.py"], "told": True, "told_part": False, "late": True,
         "maybe_read": False, "status": "interrupted", "restarted": False}]

    for quiet in (False, True):
        assert cli.print_outcome("w", outcome, quiet=quiet) == 0
        assert ("[codex:w] warning: 2 sub-agent(s) cut while still running: "
                "/root/kid (1 file(s)), /root/kid/grand (1 file(s)) — the main "
                "thread was asked to restart them" in capsys.readouterr().out)
    printed = _cli(capsys, "logs", "w", "--tail", "0")
    assert ("--- asking the main thread to restart or finish the cut "
            "sub-agents: /root/kid, /root/kid/grand (finished: none)") in printed
    assert ("--- sub-agent /root/kid/grand CUT: interrupted; the main thread "
            "was asked to restart it; touched grand.py") in printed
    Registry().put(AgentRecord(name="w", thread_id="th-fake", sandbox="read-only"))
    printed = _cli(capsys, "status", "w")
    assert "last turn cut 2 sub-agent(s): /root/kid, /root/kid/grand" in printed
    assert "RUNNING" not in printed
    # An ended turn is not a running one, whatever it cut.
    assert "(1 idle agent(s) not listed" in _cli(capsys, "status", "--running")


def test_a_cut_and_a_finished_child_go_into_one_restart_turn(
        tmp_path, monkeypatch):
    """One child finishes after the answer, the other has to be cut: one
    turn carries both — the finished one's result and the cut one's news."""
    monkeypatch.setattr(subagents, "SUB_AGENT_GRACE_S", 0.5)
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "sub-agent-mixed",
                             timeout=15.0)
    assert _interrupts(tmp_path) == [{"threadId": "th-b", "turnId": "t-b"}]
    starts = wire.turn_starts(tmp_path)
    assert len(starts) == 2
    for told in ("A's result", "/root/b", "a.py", "b.py"):
        assert told in _asked(starts[1]) and told in outcome.message_text
    assert _fates(outcome) == [("/root/a", "finished", ["a.py"], True),
                               ("/root/b", "cut", ["b.py"], True)]


def _fate_of(outcome, path):
    return next(fate for fate in outcome.sub_agents.late if fate.path == path)


def test_a_cut_child_the_restart_turn_resumes_on_its_thread_is_not_cut_again(
        tmp_path, monkeypatch):
    """The user's decision at work: the restart turn resumes the cut child
    on its own thread (Codex v2 `followup_task` starts a new turn there) and
    waits for it. That new turn belongs to the main turn that started it —
    read as part of the expired wait, it was interrupted at once."""
    monkeypatch.setattr(subagents, "SUB_AGENT_GRACE_S", 0.5)
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "sub-agent-revive",
                             timeout=15.0)
    assert (outcome.status, outcome.error) == ("completed", "")
    assert _interrupts(tmp_path) == [{"threadId": "th-kid", "turnId": "t-kid"}]
    assert outcome.message_text == "## Findings\nrestarted the kid"
    kid = _fate_of(outcome, "/root/kid")
    assert (kid.state, kid.restarted, kid.files) == (
        "finished", True, ["kid.py", "kid2.py"])
    assert outcome.sub_agents.cut == []
    assert "restarted by the main thread after its cut" in outcome.text
    assert "> the kid's second result" in outcome.text


def test_a_grandchild_spawned_during_the_wait_is_waited_for_too(
        tmp_path, monkeypatch):
    """A child spawning its own child while the main thread is idle: the
    grandchild runs on the same deadline. Otherwise the turn about the
    children went out with it still running, and its result vanished."""
    monkeypatch.setattr(subagents, "SUB_AGENT_GRACE_S", 20.0)
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "sub-agent-idle-grand",
                             timeout=15.0)
    starts = wire.turn_starts(tmp_path)
    assert len(starts) == 2
    asked = _asked(starts[1])
    assert "the kid's result" in asked and "the grand's result" in asked
    grand = _fate_of(outcome, "/root/kid/grand")
    assert (grand.state, grand.told) == ("finished", True)


@pytest.mark.parametrize("scenario", ["sub-agent-done-fail",
                                      "sub-agent-done-reject"])
def test_a_turn_about_the_children_that_fails_leaves_their_results_quoted(
        tmp_path, monkeypatch, scenario):
    """Told is what a COMPLETED turn carried: a rejected (an input over
    Codex's size limit) or failed one delivered nothing, so the results are
    quoted under the kept answer and the failure is noted there — in
    `result` too, not only in the summary."""
    monkeypatch.setattr(subagents, "SUB_AGENT_GRACE_S", 20.0)
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, scenario, timeout=15.0)
    assert (outcome.status, outcome.error) == ("completed", "")
    assert outcome.message_text == "## Findings\nwithout the kid"
    assert _fates(outcome) == [("/root/kid", "finished", ["kid.py"], False)]
    stored = AgentStore("w").read_answer()
    assert "> the kid's result" in stored
    assert "Note: sub-agent done turn failed" in stored


def test_a_restart_turn_that_times_out_keeps_the_answer_and_the_cut(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(subagents, "SUB_AGENT_GRACE_S", 0.3)
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "sub-agent-restart-timeout",
                             timeout=2.0)
    assert (outcome.status, outcome.error) == ("completed", "")
    assert outcome.message_text == "## Findings\nwithout the kid"
    assert outcome.sub_agents.note.startswith(
        "sub-agent restart turn failed: codex app-server did not answer")
    assert _fates(outcome) == [("/root/kid", "cut", ["kid.py"], False)]
    cli.print_outcome("w", outcome, quiet=True)
    assert "check the tree for edits the answer does not describe" in (
        capsys.readouterr().out)


def test_a_child_the_restart_turn_starts_and_leaves_running_is_cut_and_named(
        tmp_path, monkeypatch):
    monkeypatch.setattr(subagents, "SUB_AGENT_GRACE_S", 0.3)
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "sub-agent-restart-spawn",
                             timeout=15.0)
    assert outcome.message_text == "## Findings\nstarted a new one"
    assert _interrupts(tmp_path) == [{"threadId": "th-kid", "turnId": "t-kid"},
                                     {"threadId": "th-new", "turnId": "t-new"}]
    assert _fates(outcome) == [("/root/kid", "cut", ["kid.py"], True),
                               ("/root/new", "cut", ["new.py"], False)]
    assert "- /root/new: CUT — interrupted while still running; touched new.py." in outcome.text


# What the `subrep-*` stand-in writes as the report of its first answer.
FIRST_REPORT = "## Report\n### Done\nfirst\n### Not done / open questions\nnone\n"


def test_a_late_report_write_cannot_replace_the_restored_report(
        tmp_path, monkeypatch, worker_report):
    """The turn about the children times out while the main thread is still
    writing the report: put back before the server is stopped, the first
    report was overwritten by the partial one and read as the answer."""
    record, report = worker_report
    monkeypatch.setattr(subagents, "SUB_AGENT_GRACE_S", 20.0)
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "subrep-timeout",
                             sandbox=record.sandbox, role=record.role,
                             timeout=2.0)
    first = FIRST_REPORT
    assert report.read_text(encoding="utf-8") == first
    assert outcome.text.startswith(first) and outcome.status == "completed"


def test_a_turn_about_the_children_without_a_new_report_keeps_the_first(
        tmp_path, monkeypatch, worker_report):
    """The report was set aside for the turn; one that completes answering
    in its message only must not cost the complete first report — it is
    put back, and the message goes under it."""
    record, report = worker_report
    monkeypatch.setattr(subagents, "SUB_AGENT_GRACE_S", 20.0)
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "subrep-silent",
                             sandbox=record.sandbox, role=record.role,
                             timeout=15.0)
    first = FIRST_REPORT
    assert report.read_text(encoding="utf-8") == first
    assert outcome.text.startswith(
        first + "\nmerged the kid's result in the message only\n")
    assert outcome.report_source == "file" and outcome.sub_agents.note == ""


def test_the_reply_joined_under_a_kept_report_survives_a_failed_gate_follow_up(
        tmp_path, monkeypatch, worker_report):
    """The turn about the children answered in its message only; joined
    under the put-back report only at the very end, it was dropped when a
    gate follow-up failed and kept the answer before it — with the children
    marked delivered, so not quoted either."""
    record, report = worker_report
    monkeypatch.setattr(subagents, "SUB_AGENT_GRACE_S", 20.0)
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    wire.install_fake_server(monkeypatch, tmp_path, "subrep-silent-gatefail")
    gated = AgentRecord(name="w", cwd=str(tmp_path), sandbox=record.sandbox,
                        role=record.role, gates=["npm test"])

    def red(command, cwd, timeout):
        return gates_module.GateRun(command, str(cwd), 1, "FAILED boom", 1.0)

    outcome = turn.run_turn(record=gated, prompt="do the thing", resume=False,
                            timeout=15.0, run_gate=red)
    assert outcome.gate_follow_ups == 1 and "gate follow-up failed" in outcome.error
    assert "merged the kid's result in the message only" in outcome.text
    assert "merged the kid's result in the message only" in (
        AgentStore("w").read_answer())


def test_a_capped_child_answer_points_at_a_command_that_prints_it_whole(
        tmp_path, monkeypatch, capsys):
    """The quote of a long child message is capped; the command it names
    must print the rest — the line-per-action `logs` keeps one line."""
    monkeypatch.setattr(subagents, "SUB_AGENT_GRACE_S", 20.0)
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "sub-agent-long",
                             timeout=15.0)
    command = subagents.full_text_command("w", "/root/kid")
    assert command in outcome.text and "TAIL-MARK" not in outcome.text
    printed = _cli(capsys, "logs", "w", "--child", "/root/kid")
    # The stand-in's `LONG_ANSWER`, whole and once.
    whole = "L" * 30000 + "TAIL-MARK"
    assert whole in printed and printed.count("TAIL-MARK") == 1


def test_a_child_whose_turn_failed_is_not_passed_off_as_finished(
        tmp_path, monkeypatch):
    """A failed child turn's last message is commentary, not a result: the
    turn about it names the verdict and labels the message partial."""
    monkeypatch.setattr(subagents, "SUB_AGENT_GRACE_S", 20.0)
    wire.run_fake_turn(tmp_path, monkeypatch, "sub-agent-child-fail", timeout=15.0)
    asked = _asked(wire.turn_starts(tmp_path)[1])
    assert "### Finished (failed: child broke): /root/kid" in asked
    assert "PARTIAL" in asked and "half-done notes" in asked


def test_a_child_that_completed_during_its_interrupt_is_finished_not_cut(
        tmp_path, monkeypatch):
    """Its verdict came back `completed`: it finished on its own, so it is
    passed on as finished, not reported as interrupted."""
    monkeypatch.setattr(subagents, "SUB_AGENT_GRACE_S", 0.3)
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "sub-agent-drain-done",
                             timeout=15.0)
    assert _fates(outcome) == [("/root/kid", "finished", ["kid.py"], True)]
    asked = _asked(wire.turn_starts(tmp_path)[1])
    assert "### Finished: /root/kid" in asked and "Interrupted" not in asked
    assert outcome.sub_agents.turn == subagents.DONE_TURN


def test_a_failed_continuation_costs_the_continuation_not_the_answer(
        tmp_path, monkeypatch):
    """A complete answer, then a turn the main thread started by itself and
    the service dropped: read as the attempt's verdict, it sent the complete
    answer to `_retry_service_drops`."""
    monkeypatch.setattr(subagents, "SUB_AGENT_GRACE_S", 20.0)
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "sub-agent-continue-fail",
                             timeout=15.0, sleep=lambda _: None,
                             reachable=lambda: True)
    assert (outcome.status, outcome.error) == ("completed", "")
    assert outcome.message_text == "## Findings\nwithout the kid"
    assert outcome.service_retries == 0 and len(wire.turn_starts(tmp_path)) == 1
    assert outcome.sub_agents.note.startswith(
        "the main thread's own continuation failed")
    assert [fate.path for fate in outcome.sub_agents.cut] == ["/root/kid"]


def test_a_long_child_answer_is_capped_in_the_turn_about_it():
    """Codex rejects a turn over 1 048 576 characters: each quoted message is
    capped, the rest pointed at in `logs`, and the total is bounded."""
    tracker = subagents.SubAgentTracker()
    for n in range(15):
        thread = f"th-{n}"
        tracker.on_record({"type": "subAgentActivity", "kind": "started",
                           "agentThreadId": thread, "agentPath": f"/root/c{n}"})
        tracker.on_turn_started(thread, f"t-{n}")
    tracker.main_completed()
    for n in range(15):
        tracker.on_turn_completed(f"th-{n}", {"id": f"t-{n}", "status": "completed",
                                              "items": [{"type": "agentMessage",
                                                         "text": "x" * 50_000}]})
    tracker.main_answered()
    delivered = []
    for quoted in (9, 6):
        prompt = tracker.turn_prompt("", "w")
        assert prompt.kind == subagents.DONE_TURN and prompt.cut == []
        assert len(prompt.finished) == quoted
        assert len(prompt.text) < subagents.PROMPT_CHARS + 20_000
        assert prompt.text.count("(omitted: one prompt quotes at most") == (
            15 - len(delivered) - quoted)
        assert (f"more characters: `python -m llm_agents.codex logs w --child "
                f"{prompt.finished[0]}` prints them") in prompt.text
        # A turn that carried only the command to print a result has not
        # delivered it: it is owed to the next one, and to the caller.
        delivered += prompt.finished
        tracker.main_started()
        tracker.main_completed()
        tracker.main_answered()
        fates = tracker.fates()
        assert [fate.path for fate in fates if fate.told] == delivered
        assert all(fate.told_part for fate in fates if fate.told)
        assert all(len(fate.answer) == 50_000 for fate in fates if not fate.told)
    assert tracker.turn_prompt("", "w") is None
    assert ("the first 20000 characters of its result were passed to the main "
            "thread (`python -m llm_agents.codex logs w --child /root/c0` prints "
            "it whole)") in subagents.render_block(fates, "", "w")


def test_a_main_thread_continuing_by_itself_is_waited_out_not_prodded(
        tmp_path, monkeypatch, capsys):
    """rust-v0.164.0 does not wake the main thread when a child finishes
    (agent/control/api.rs:129-135, session/turn_input.rs:734-746), so this
    is a defensive path: a turn the main thread starts by itself is waited
    out like the first and its answer replaces the first. A child finishing
    INSIDE it is not sent back, and whether the turn read it by itself is not
    known, so its answer is quoted to the caller and labelled so."""
    monkeypatch.setattr(subagents, "SUB_AGENT_GRACE_S", 20.0)
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "sub-agent-continue",
                             timeout=15.0)
    assert (outcome.status, outcome.error) == ("completed", "")
    assert outcome.message_text == "## Findings\ncontinued"
    assert len(wire.turn_starts(tmp_path)) == 1 and _interrupts(tmp_path) == []
    assert outcome.sub_agents.turn == ""
    assert _fates(outcome) == [("/root/kid", "finished", ["kid.py"], False)]
    assert ("ended inside a later main turn, which may have read its result; "
            "touched kid.py. Its answer:\n  > the kid's result") in outcome.text
    assert [line["phase"] for line in _sub_agent_lines()] == [
        events.SUB_AGENTS_WAITING, events.SUB_AGENTS_END]
    assert "may have read its result (quoted under the answer)" in _cli(
        capsys, "logs", "w", "--tail", "0")


def test_a_main_thread_busy_with_its_own_turn_does_not_extend_the_wait(
        tmp_path, monkeypatch):
    """The children's deadline holds while the main thread streams a turn
    of its own: a review reproduced 1000 s of waiting under a 600 s grace
    when only an idle main thread was checked. The interrupt is logged
    before that turn completes, and the cut child is then the restart
    turn's."""
    monkeypatch.setattr(subagents, "SUB_AGENT_GRACE_S", 0.3)
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "sub-agent-busy-continue",
                             timeout=15.0)
    logged = list(AgentStore("w").events())
    cut_at = next(i for i, message in enumerate(logged)
                  if message.get("phase") == events.SUB_AGENTS_CUT)
    continued = next(i for i, message in enumerate(logged)
                     if message.get("method") == protocol.N_TURN_COMPLETED
                     and (message["params"].get("turn") or {}).get("id") == "t-main2")
    assert cut_at < continued
    assert _interrupts(tmp_path) == [{"threadId": "th-kid", "turnId": "t-kid"}]
    assert outcome.sub_agents.turn == subagents.RESTART_TURN
    assert len(wire.turn_starts(tmp_path)) == 2


class _BusyServer:
    """A server whose stream never pauses: `Queue.get(timeout=0)` on a queue
    that always holds a message never expires, so only a clock check ends a
    loop over it."""
    finished = False

    def __init__(self):
        self.pumps = 0
        self.sent = []

    def pump(self, deadline, on_event):
        self.pumps += 1
        if self.pumps > 200000:
            raise AssertionError("pumped long past the deadline")
        on_event({"method": protocol.N_TOKEN_USAGE, "params": {
            "threadId": "th-kid", "tokenUsage": {}}})

    def send_request(self, method, params=None):
        self.sent.append((method, params))
        return len(self.sent)


def test_every_wait_ends_by_the_clock_even_on_a_stream_that_never_pauses(
        monkeypatch):
    """The main-turn loop, the children's wait and the interrupt drain each
    check the clock themselves."""
    monkeypatch.setattr(subagents, "SUB_AGENT_INTERRUPT_S", 0.05)
    runner = TurnRunner()
    runner.outcome.thread_id = "th-main"
    wait = subagent_wait.SubAgentWait(log=lambda message: None, name="w")
    with pytest.raises(TimeoutError):
        subagent_wait._pump_main(_BusyServer(), runner,
                                 time.monotonic() + 0.05, wait)

    runner.subs.on_turn_started("th-kid", "t-kid")
    runner.subs.main_completed()
    runner.done = True
    runner.subs.open_window(time.monotonic() + 0.05)
    busy = _BusyServer()
    assert subagent_wait._pump_idle_main(busy, runner, wait) is True
    assert busy.sent == [(protocol.M_TURN_INTERRUPT,
                          {"threadId": "th-kid", "turnId": "t-kid"})]
    assert not runner.subs.open_threads()


def test_a_late_main_failure_during_the_drain_keeps_the_timeout_verdict(
        tmp_path, monkeypatch):
    """The attempt timed out with a child open; interrupting the child, the
    server reports the never-finished main turn as failed by a service drop.
    Read, it turned the timeout into a "failed" the retry logic resends."""
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "sub-agent-late-root",
                             timeout=1.0, sleep=lambda _: None,
                             reachable=lambda: True)
    assert outcome.status == "timeout" and "did not answer" in outcome.error
    assert outcome.service_retries == 0 and len(wire.turn_starts(tmp_path)) == 1
    assert _interrupts(tmp_path) == [{"threadId": "th-kid", "turnId": "t-kid"}]
    assert [fate.path for fate in outcome.sub_agents.cut] == ["/root/kid"]


def test_a_failed_main_turn_cuts_its_children_at_once(tmp_path, monkeypatch):
    """A main turn that failed for a reason nobody will retry (a usage limit)
    is not waited past: its child is interrupted and named without a waiting
    line or a turn about it. A service drop is the other case
    (`test_a_dropped_turn_keeps_its_server_and_child_for_the_resend`)."""
    monkeypatch.setattr(subagents, "SUB_AGENT_GRACE_S", 20.0)
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "sub-agent-fail",
                             timeout=15.0)
    assert outcome.status == "failed" and "usage limit" in outcome.error
    assert outcome.duration_s < 10 and len(wire.turn_starts(tmp_path)) == 1
    assert _interrupts(tmp_path) == [{"threadId": "th-kid", "turnId": "t-kid"}]
    assert [line["phase"] for line in _sub_agent_lines()] == [
        events.SUB_AGENTS_CUT, events.SUB_AGENTS_END]
    assert _fates(outcome) == [("/root/kid", "cut", ["kid.py"], False)]


def test_a_child_that_ignores_its_interrupt_costs_the_drain_bound_once(
        tmp_path, monkeypatch):
    """No `turn/completed` ever comes for the interrupted child: it is
    written off after `SUB_AGENT_INTERRUPT_S`, and not interrupted again
    when the attempt ends."""
    monkeypatch.setattr(subagents, "SUB_AGENT_GRACE_S", 0.3)
    monkeypatch.setattr(subagents, "SUB_AGENT_INTERRUPT_S", 0.5)
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "sub-agent-deaf",
                             timeout=15.0)
    assert outcome.duration_s < 8
    assert _interrupts(tmp_path) == [{"threadId": "th-kid", "turnId": "t-kid"}]
    assert [fate.path for fate in outcome.sub_agents.cut] == ["/root/kid"]
    assert outcome.sub_agents.turn == subagents.RESTART_TURN


@pytest.mark.parametrize("scenario", ["subrep-live", "subrep-fail"])
def test_a_worker_report_is_set_aside_for_the_sub_agent_turn(
        tmp_path, monkeypatch, capsys, worker_report, scenario):
    """As `_send_follow_up` clears it: the report is gone when the turn about
    the children starts, so an unchanged file cannot pass for its answer —
    and when that turn fails, the file, the complete first answer and its
    status are put back (the gates still run on a completed turn), with the
    loss named."""
    record, report = worker_report
    monkeypatch.setattr(subagents, "SUB_AGENT_GRACE_S", 20.0)
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, scenario,
                             sandbox=record.sandbox, role=record.role,
                             timeout=15.0)
    assert (tmp_path / "report_at_wrapper.txt").read_text(encoding="utf-8") == "False"
    first = FIRST_REPORT
    assert (outcome.status, outcome.error) == ("completed", "")
    if scenario == "subrep-live":
        assert outcome.text.startswith(
            "## Report\n### Done\nmerged the kid's result\n")
        assert outcome.report_source == "file" and outcome.sub_agents.note == ""
        return
    assert report.read_text(encoding="utf-8") == first
    assert outcome.text.startswith(first) and outcome.report_source == "file"
    assert outcome.sub_agents.note.startswith(
        "sub-agent done turn failed: You've hit your usage limit.")
    assert cli.print_outcome("w", outcome, quiet=True) == 0
    output = capsys.readouterr().out
    assert "Note: sub-agent done turn failed" in output
    assert output.count("consider pausing the current task") == 1
    # `result` too, and the child the failed turn never delivered is quoted.
    stored = AgentStore("w").read_answer()
    assert "Note: sub-agent done turn failed" in stored
    assert cli.cmd_result(SimpleNamespace(name="w")) == 0
    replay = capsys.readouterr().out
    assert replay == stored
    assert replay.count("consider pausing the current task") == 1
    assert "UNREAD by the main thread" in stored and "> the kid's result" in stored


def test_with_no_answer_the_sub_agent_account_does_not_become_the_stored_answer(
        tmp_path, monkeypatch, capsys):
    """A main thread that never said anything: the account of its children
    is printed, but stored as the answer it would replace an earlier turn's
    real one in `last.md` with a list of children."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    AgentStore("w").write_answer("an earlier turn's answer")
    monkeypatch.setattr(subagents, "SUB_AGENT_GRACE_S", 0.3)
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "sub-agent-mute",
                             timeout=15.0)
    assert outcome.text == ""
    assert outcome.sub_agents.block.startswith(subagents.BLOCK_HEADING)
    assert AgentStore("w").read_answer() == "an earlier turn's answer"
    cli.print_outcome("w", outcome, quiet=True)
    assert subagents.BLOCK_HEADING in capsys.readouterr().out


def test_a_caller_turn_s_sub_agent_account_folds_each_field_by_its_rule():
    """The attempts of one caller turn (a service resend, follow-ups) fold
    into one account: children concatenated, waits summed, the turn and the
    note of the last attempt that had one, the reply of the last attempt,
    and no block — it is rendered after the fold."""
    first = subagents.SubAgentFate(path="/root/a", thread_id="th-a")
    second = subagents.SubAgentFate(path="/root/b", thread_id="th-b",
                                    state="cut")
    folded = subagents.SubAgentAccount.fold([
        subagents.SubAgentAccount(late=[first], wait_s=2.0,
                                  turn=subagents.DONE_TURN,
                                  failure=subagents.TurnFailure("lost one"),
                                  block="stale", reply="first reply"),
        subagents.SubAgentAccount(late=[second], wait_s=3.5,
                                  turn=subagents.RESTART_TURN, reply="second"),
        subagents.SubAgentAccount(),
    ])
    assert folded.late == [first, second] and folded.cut == [second]
    assert folded.wait_s == 5.5
    assert folded.turn == subagents.RESTART_TURN
    assert folded.note == "lost one"
    assert folded.reply == "" and folded.block == ""
    assert subagents.SubAgentAccount.fold([]) == subagents.SubAgentAccount()


def test_a_sub_agent_account_field_without_a_fold_rule_fails_the_fold():
    """A field the fold has no rule for raises instead of reading as empty
    on the caller turn's outcome."""
    @dataclasses.dataclass
    class Wider(subagents.SubAgentAccount):
        extra: int = 0

    with pytest.raises(TypeError, match="extra"):
        Wider.fold([Wider(extra=1)])


def _waiting_log(store, *more):
    store.append_events([
        {"_meta": events.TURN_META, "name": "wait", "prompt": "p",
         "at": "2026-10-24 12:00:00", "timeout": 60.0},
        _event(protocol.N_TURN_STARTED, {"threadId": "th-main", "turn": {
            "id": "t-main"}}),
        _event(protocol.N_TURN_COMPLETED, {"threadId": "th-main", "turn": {
            "id": "t-main", "status": "completed"}}),
        {"_meta": events.SUB_AGENTS_META, "phase": events.SUB_AGENTS_WAITING,
         "name": "wait", "open": ["/root/a", "/root/b"], "grace_s": 600.0},
        *more])


def test_a_turn_waiting_for_sub_agents_is_running_for_as_long_as_it_said(
        tmp_path, monkeypatch, capsys):
    """While the wrapper waits, the log may stay silent past the turn's
    timeout plus the startup grace — `status` called that a killed process
    — so the waiting line names its grace and `status` adds it; past that
    too, it is a killed process again."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    Registry().put(AgentRecord(name="wait", thread_id="th-main",
                               sandbox="read-only"))
    store = AgentStore("wait")
    _waiting_log(store)
    for silent_s, running in ((60 + turn.TURN_STARTUP_GRACE_S + 300, True),
                              (60 + turn.TURN_STARTUP_GRACE_S + 600 + 30, False)):
        stamp = time.time() - silent_s
        os.utime(store.events_path, (stamp, stamp))
        printed = _cli(capsys, "status", "wait")
        assert ("RUNNING since 2026-10-24 12:00:00" in printed) is running, silent_s
        assert ("killed" in printed) is not running, silent_s
        assert "waiting for up to 2 sub-agent(s)" in printed


def test_a_sub_agent_wait_stays_running_across_main_turns(
        tmp_path, monkeypatch, capsys):
    """A main turn completing inside the wait (a continuation, or the turn
    sent about the children) is not the end: `status --running` lists the
    agent until the closing line."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    Registry().put(AgentRecord(name="wait", thread_id="th-main",
                               sandbox="read-only"))
    store = AgentStore("wait")
    _waiting_log(store,
                 _event(protocol.N_TURN_STARTED, {"threadId": "th-main", "turn": {
                     "id": "t-main2"}}),
                 _event(protocol.N_TURN_COMPLETED, {"threadId": "th-main", "turn": {
                     "id": "t-main2", "status": "completed"}}))
    assert "RUNNING since" in _cli(capsys, "status", "--running")
    store.append_events([
        {"_meta": events.SUB_AGENTS_META, "phase": events.SUB_AGENTS_END,
         "name": "wait", "cut": [], "finished": []},
        {"_meta": events.END_META, "name": "wait", "status": "completed"}])
    assert "(1 idle agent(s) not listed" in _cli(capsys, "status", "--running")


def test_server_capacity_retry_is_visible_until_main_thread_resumes(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    Registry().put(AgentRecord(name="busy", thread_id="main", sandbox="read-only"))
    store = AgentStore("busy")
    error = {"willRetry": True, "error": {"codexErrorInfo": "serverOverloaded",
             "message": "private message", "additionalDetails": "private details"}}
    retry = _event(protocol.N_ERROR, {**error, "threadId": "main"})
    store.append_events([
        {"_meta": events.TURN_META, "prompt": "p", "timeout": 600.0},
        _event(protocol.N_TURN_STARTED, {"threadId": "main", "turn": {"id": "t"}}),
        _event(protocol.N_ERROR, {**error, "threadId": "child"}),
        _event(protocol.N_ERROR, {**error, "threadId": "main", "willRetry": False}),
    ])
    assert "serverOverloaded" not in _cli(capsys, "status", "--running")
    store.append_events([retry, _event(protocol.N_RATE_LIMITS, {}),
                         _event(protocol.N_ITEM_STARTED, {"threadId": "child"})])
    for output in (_cli(capsys, "status", "--running"),
                   _cli(capsys, "logs", "busy", "--tail", "3")):
        assert output.count("serverOverloaded") == 1 and "retrying" in output
        assert "private" not in output
    trace = store.last_turn()
    assert not trace.retries and not trace.reconnecting_since and not trace.ended
    store.append_events([_event(protocol.N_ITEM_STARTED, {"threadId": "main"})])
    assert "serverOverloaded" not in _cli(capsys, "status", "--running")
    store.append_events([retry, {"_meta": events.END_META, "status": "completed"}])
    assert not store.last_turn().capacity_retry and store.last_turn().ended


def test_capacity_retry_shows_latest_counter_and_local_event_time(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    Registry().put(AgentRecord(name="busy", thread_id="main", sandbox="read-only"))
    store = AgentStore("busy")
    store.append_events([
        {"_meta": events.TURN_META, "prompt": "p", "timeout": 600.0},
        _event(protocol.N_TURN_STARTED, {"threadId": "main", "turn": {"id": "t"}}),
    ])
    notices = []
    for attempt, stamp in [(1, 1797909841444), (2, 1797909961999)]:
        retry = _event(protocol.N_ERROR, {"threadId": "main", "willRetry": True,
                       "error": {"codexErrorInfo": "serverOverloaded",
                                 "message": f"Reconnecting... {attempt}/5"}})
        store.append_events([{**retry, "emittedAtMs": stamp}])
        local = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stamp // 1000))
        notices.append(f"server retrying {attempt}/5 (reported {local})")
        assert notices[-1] in _cli(capsys, "status", "busy")
    assert notices[0] not in _cli(capsys, "status", "busy")
    log = _cli(capsys, "logs", "busy", "--tail", "2")
    assert all(note in log for note in notices)


@pytest.mark.parametrize("stamp", [None, "invalid", True, -1, 10**100])
def test_capacity_retry_ignores_invalid_stamp_and_nonstandard_text(stamp):
    retry = _event(protocol.N_ERROR, {"willRetry": True,
                   "error": {"codexErrorInfo": "serverOverloaded",
                             "message": "Reconnecting... 1/5 private"}})
    assert events.capacity_retry_note({**retry, "emittedAtMs": stamp}) == (
        "model at capacity (serverOverloaded), server retrying")


def test_capacity_retry_survives_network_bookkeeping_until_main_progress(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    Registry().put(AgentRecord(name="busy", thread_id="main", sandbox="read-only"))
    store = AgentStore("busy")
    retry = _event(protocol.N_ERROR, {"threadId": "main", "willRetry": True,
                                      "error": {"codexErrorInfo": "serverOverloaded"}})
    waiting = {"_meta": events.NETWORK_WAIT_META, "active": True, "since": "12:00"}
    resumed = {"_meta": events.NETWORK_WAIT_META, "active": False}
    store.append_events([
        {"_meta": events.TURN_META, "prompt": "p", "timeout": 600.0},
        _event(protocol.N_TURN_STARTED, {"threadId": "main", "turn": {"id": "t"}}),
        waiting, retry, resumed,
    ])
    assert "serverOverloaded" in _cli(capsys, "status", "busy")
    store.append_events([
        _event(protocol.N_ERROR, {"threadId": "child", "willRetry": True}),
        waiting, _event("turn/plan/updated", {"threadId": "child"}), resumed,
    ])
    assert "serverOverloaded" in _cli(capsys, "status", "busy")
    store.append_events([_event("turn/plan/updated", {"threadId": "main"})])
    assert "serverOverloaded" not in _cli(capsys, "status", "busy")
    store.append_events([retry, waiting])
    stamp = time.time() - 86400
    os.utime(store.events_path, (stamp, stamp))
    status = _cli(capsys, "status", "busy")
    assert "killed" in status and "server retrying" not in status
    assert "RECONNECTING" not in status


def test_logs_label_powershell_command_status(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    cases = [
        (r'"C:\Windows\powershell.exe" -Command "run test"', 1, "  -> shell exit 1"),
        ("pwsh -NoProfile -c run", 75, "  -> shell exit 75"),
        (r"C:\Windows\PowerShell.exe -Command run", 1, "  -> shell exit 1"),
        ("mypwsh.exe -c run", 1, "  -> exit 1"),
        (r'"C:\Tools\mypowershell.exe" -Command run', 1, "  -> exit 1"),
        ("powershell -Command run", 0, ""),
        ("cmd /c run", 1, "  -> exit 1"),
        ("run test", 1, "  -> exit 1"),
    ]
    AgentStore("codes").append_events([
        _event(protocol.N_ITEM_COMPLETED, {"threadId": "main", "item": {
            "type": "commandExecution", "command": command, "exitCode": code,
            "aggregatedOutput": "child reports exit 75"}})
        for command, code, _ in cases])
    lines = _cli(capsys, "logs", "codes", "--tail", "0").splitlines()
    assert lines == [f"$ {command}{suffix}" for command, _, suffix in cases]


def test_status_and_logs_tell_a_sub_agent_from_the_main_thread(
        tmp_path, monkeypatch, capsys):
    """The log readers make the same call as the live turn. `status` on a log
    without a closing line (the wrapper still running, or one written before
    that line existed) must not call the turn over at the child's completion,
    and `logs` marks the child's lines with its path — unmarked, its final
    answer read as the main thread's in the middle of the turn. A resumed turn
    has no `thread/started` in the log, so the main thread is learnt from the
    first `turn/started`."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    main = {"threadId": "th-main", "turnId": "t-main"}
    child = {"threadId": "th-child", "turnId": "t-child"}
    store = AgentStore("split")
    store.append_events([
        {"_meta": events.TURN_META, "name": "split", "prompt": "p",
         "at": "2026-10-24 03:40:00", "timeout": 600.0},
        _event(protocol.N_TURN_STARTED, {"threadId": "th-main", "turn": {
            "id": "t-main", "rootTurnId": "t-main"}}),
        _event(protocol.N_ITEM_COMPLETED, {**main, "item": {
            "type": "subAgentActivity", "kind": "started",
            "agentThreadId": "th-child", "agentPath": "/root/client_review"}}),
        _event(protocol.N_TURN_STARTED, {"threadId": "th-child", "turn": {
            "id": "t-child", "rootTurnId": "t-main"}}),
        _event(protocol.N_ITEM_COMPLETED, {**child, "item": {
            "type": "commandExecution", "command": "git show a"}}),
        _event(protocol.N_ITEM_COMPLETED, {**child, "item": {
            "type": "agentMessage", "text": "none in the client portion"}}),
        _event(protocol.N_TURN_COMPLETED, {"threadId": "th-child", "turn": {
            "id": "t-child", "rootTurnId": "t-main", "status": "completed"}}),
    ])
    trace = store.last_turn()
    assert trace is not None and not trace.ended and trace.commands == 1

    cli.cmd_logs(cli.build_parser().parse_args(["logs", "split"]))
    printed = capsys.readouterr().out
    assert "--- sub-agent /root/client_review started" in printed
    assert "[/root/client_review] $ git show a" in printed
    assert "[/root/client_review] = none in the client portion" in printed

    store.append_events([
        _event(protocol.N_ITEM_COMPLETED, {**main, "item": {
            "type": "agentMessage", "text": "server half reviewed"}}),
        _event(protocol.N_TURN_COMPLETED, {"threadId": "th-main", "turn": {
            "id": "t-main", "rootTurnId": "t-main", "status": "completed"}}),
    ])
    trace = store.last_turn()
    assert trace.ended and trace.status == "completed"
    cli.cmd_logs(cli.build_parser().parse_args(["logs", "split"]))
    assert "\n= server half reviewed" in capsys.readouterr().out


def test_logs_label_a_grandchild_and_show_an_interrupted_child(
        tmp_path, monkeypatch, capsys):
    """A child that spawns its own child records the spawn on ITS thread,
    so labels learnt from the main thread's records alone printed the
    grandchild's lines as a bare "[sub-agent]". And the main thread
    interrupting a child (`kind: interrupted`, seven times in the logs up to
    2026-10-24, e.g. `.codex-agents/rev-f` line 204) is as much the child's
    fate as its completion, and printed nothing."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    main = {"threadId": "th-main", "turnId": "t-main"}
    child = {"threadId": "th-child", "turnId": "t-child"}
    grand = {"threadId": "th-grand", "turnId": "t-grand"}
    store = AgentStore("nest")
    store.append_events([
        {"_meta": events.TURN_META, "name": "nest", "prompt": "p",
         "at": "2026-10-24 05:00:00", "timeout": 600.0},
        _event(protocol.N_TURN_STARTED, {"threadId": "th-main", "turn": {
            "id": "t-main", "rootTurnId": "t-main"}}),
        _event(protocol.N_ITEM_COMPLETED, {**main, "item": {
            "type": "subAgentActivity", "kind": "started",
            "agentThreadId": "th-child", "agentPath": "/root/server"}}),
        _event(protocol.N_ITEM_COMPLETED, {**child, "item": {
            "type": "subAgentActivity", "kind": "started",
            "agentThreadId": "th-grand", "agentPath": "/root/server/net"}}),
        _event(protocol.N_ITEM_COMPLETED, {**grand, "item": {
            "type": "commandExecution", "command": "git show c"}}),
        # A child's own record of its parent names the parent, not itself.
        _event(protocol.N_ITEM_COMPLETED, {**child, "item": {
            "type": "subAgentActivity", "kind": "interacted",
            "agentThreadId": "th-main", "agentPath": "/root"}}),
        _event(protocol.N_ITEM_COMPLETED, {**main, "item": {
            "type": "subAgentActivity", "kind": "interrupted",
            "agentThreadId": "th-child", "agentPath": "/root/server"}}),
    ])
    cli.cmd_logs(cli.build_parser().parse_args(["logs", "nest"]))
    printed = capsys.readouterr().out.splitlines()
    assert "[/root/server/net] $ git show c" in printed
    assert "--- sub-agent /root/server/net started" in printed
    assert "--- sub-agent /root/server interrupted" in printed
    assert not any("/root interacted" in line for line in printed)


def test_an_answer_still_incomplete_after_the_follow_up_says_so(
        tmp_path, monkeypatch, capsys):
    """Two answers without `## Coverage` once came out completed, exit 0, with
    only "the first answer lacked" — read by the orchestrator as a gap the
    follow-up closed. The joined answer is re-judged: the status and exit code
    stay (the answer is kept), and the `Incomplete` line is the one
    `claude_agent` prints, so one search finds it in both reviews."""
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "partial-twice",
                             expect=r"^## Coverage", timeout=15.0)
    assert outcome.status == "completed" and outcome.error == ""
    assert outcome.text == "## Findings\n1. one thing\n\n2. another thing"
    assert outcome.follow_ups == 1 and outcome.expect_met is False
    assert len(wire.turn_starts(tmp_path)) == 2  # one follow-up, not a loop
    for quiet in (False, True):
        assert cli.print_outcome("w", outcome, quiet=quiet) == 0
        assert ("[codex:w] Incomplete: the answer still lacks /^## Coverage/ "
                "after 1 follow-up(s)") in capsys.readouterr().out


def test_an_empty_completed_follow_up_keeps_the_first_answer(
        tmp_path, monkeypatch, capsys):
    """A follow-up that completes without a word must not erase the first
    answer (`_carry_over` restores it before `join_answers` sees it), and the
    answer is still judged incomplete rather than passed as a gap closed."""
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "partial-then-silent",
                             expect=r"^## Coverage", timeout=15.0)
    assert outcome.status == "completed" and outcome.error == ""
    assert outcome.text == "## Findings\n1. one thing"
    assert outcome.follow_ups == 1 and outcome.expect_met is False
    assert AgentStore("w").read_answer() == outcome.text
    assert cli.print_outcome("w", outcome, quiet=False) == 0
    printed = capsys.readouterr().out
    # Literal, not `followed_up_note(...)`: the oracle must not share the
    # wording it checks.
    assert "1 follow-up(s): the first answer lacked /^## Coverage/" in printed
    assert ("[codex:w] Incomplete: the answer still lacks /^## Coverage/ "
            "after 1 follow-up(s)") in printed


def test_an_answer_that_matches_is_not_followed_up(tmp_path, monkeypatch):
    """The other half of the contract: a match costs nothing — no second
    turn, no resume, the answer as it came."""
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "plain",
                             expect=r"fake answer", timeout=10.0)
    assert outcome.status == "completed"
    assert outcome.text == "fake answer"
    assert outcome.follow_ups == 0 and outcome.expect_met is True
    assert len(wire.turn_starts(tmp_path)) == 1
    assert not any(message.get("method") == "thread/resume"
                   for message in wire.received(tmp_path))


def test_each_approval_request_is_answered_in_its_own_shape(tmp_path, monkeypatch):
    """Three different reply shapes share one table, and each wrong one fails
    quietly in its own way: the server BLOCKS on an approval until it is
    answered, so a refusal it cannot parse stalls the turn until the timeout.
    The turn reaching `turn/completed` here is the proof that all four answers
    were accepted."""
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "approvals", timeout=15.0)
    assert outcome.status == "completed"
    assert outcome.text == "approvals handled"
    answers = wire.answers(tmp_path)
    # No `decision` field exists for permissions: an empty granted profile IS
    # the refusal.
    assert answers[9001]["result"] == {"permissions": {}}
    assert answers[9002]["result"] == {"decision": "decline"}
    # The legacy pair uses ReviewDecision, which has no "decline" member.
    assert "denied" in answers[9003]["result"]["decision"]
    assert answers[9005]["result"] == {"decision": "decline"}


def test_an_unknown_server_request_gets_an_error_not_an_invented_answer(
        tmp_path, monkeypatch):
    """A made-up payload can be accepted as a real answer and change what the
    agent does; a JSON-RPC error cannot."""
    wire.run_fake_turn(tmp_path, monkeypatch, "approvals", timeout=15.0)
    unknown = wire.answers(tmp_path)[9004]
    assert "result" not in unknown
    assert unknown["error"]["code"] == -32601


def test_a_server_that_dies_mid_turn_is_reported_instead_of_waited_out(
        tmp_path, monkeypatch):
    """Without the end-of-stream sentinel the client would sit out the whole
    turn timeout and then blame a slow model for a crash."""
    began = time.monotonic()
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "die", timeout=5.0)
    elapsed = time.monotonic() - began
    assert outcome.status == "failed"
    assert "closed the connection" in outcome.error
    assert elapsed < 4.0


@pytest.fixture
def servers(monkeypatch):
    """Every app-server process started, in order; each must have been closed
    by the wrapper itself, once, and be gone when that close returns — on
    Windows the worker's job would end a leaked one later, on POSIX nothing
    would. A close a Ctrl+C cut short is no close."""
    started, closed = [], []
    real_spawn, real_close = appserver.spawn, appserver.Connection.close

    def spawn(*args, **kwargs):
        started.append(real_spawn(*args, **kwargs))
        return started[-1]

    def close(connection):
        real_close(connection)
        closed.append((connection.proc, connection.proc.poll() is not None))

    monkeypatch.setattr(appserver, "spawn", spawn)
    monkeypatch.setattr(appserver.Connection, "close", close)
    yield started
    for server in started:
        assert [gone for proc, gone in closed if proc is server] == [True], \
            "not closed exactly once, or still running after its close"


def test_a_server_that_stops_reading_fails_the_turn_in_bounded_time(
        tmp_path, monkeypatch, servers):
    """`turn/start` with a text longer than the pipe's buffer: the wrapper
    hung in the write, past every deadline it had."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    monkeypatch.setattr(appserver, "WRITE_TIMEOUT_S", 0.5)
    wire.install_fake_server(monkeypatch, tmp_path, "deaf")
    began = time.monotonic()
    outcome = turn.run_turn(
        record=AgentRecord(name="w", cwd=str(tmp_path), sandbox="read-only"),
        prompt="x" * 1_000_000, resume=False, timeout=5.0)
    # The stand-in lives for 60 s; 0.7 s measured 2026-12-22.
    assert time.monotonic() - began < 30
    assert outcome.status == "failed" and "stopped reading its input" in outcome.error
    assert len(servers) == 1


def test_a_stall_while_only_a_child_runs_keeps_the_complete_answer(
        tmp_path, monkeypatch, servers):
    """The main turn is done and answered. An approval the child asked for
    cannot be delivered: that costs the child, not the answer, which was
    reported as a failed turn."""
    monkeypatch.setattr(appserver, "WRITE_TIMEOUT_S", 0.5)
    monkeypatch.setitem(protocol.APPROVAL_ANSWERS, "execCommandApproval",
                        {"decision": {"denied": {"rejection": "x" * 1_000_000}}})
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "sub-agent-stall")
    assert (outcome.status, outcome.error) == ("completed", "")
    assert outcome.text.startswith("## Findings\nwithout the kid")
    assert [fate.path for fate in outcome.sub_agents.cut] == ["/root/kid"]
    assert len(servers) == 1


def test_a_server_whose_pid_cannot_be_recorded_is_stopped(
        tmp_path, monkeypatch, servers):
    """The record failed before the block that stops the server was entered.
    The turn fails with the reason; the pool could not have seen the worker."""
    from llm_agents.git import live_workers

    def full(self, pid):
        raise OSError("no space left on device")

    monkeypatch.setattr(live_workers.LiveRecord, "add_process", full)
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "ok")
    assert len(servers) == 1 and wire.turn_starts(tmp_path) == []
    assert (outcome.status, outcome.error) == ("failed", "no space left on device")


@pytest.mark.parametrize("job_object", [True, False])
@pytest.mark.parametrize("noted", [False, True])
def test_an_interrupt_before_the_wrapper_holds_the_server_leaves_no_process(
        tmp_path, monkeypatch, job_object, noted):
    """Ctrl+C once the process exists and before `spawn` returned it: only the
    turn's `WorkerJob` knows of it. Without a job object (what `create` gives
    off Windows) it kept nothing, and the server ran on; then it kept the
    process only once the launch had returned (`noted`)."""
    from llm_agents.git import live_workers
    from llm_loop import procend

    owner, name = ((live_workers.WorkerJob, "start") if noted
                   else (procend, "start_tree"))
    started, real = [], getattr(owner, name)

    def start(*args, **kwargs):
        child = real(*args, **kwargs)
        if protocol._server_argv() not in args:
            return child  # git, asked about the worktree
        started.append(child)
        raise KeyboardInterrupt

    monkeypatch.setattr(owner, name, start)
    if not job_object:
        monkeypatch.setattr(live_workers.WorkerJob, "create", live_workers.WorkerJob)
    try:
        with pytest.raises(KeyboardInterrupt):
            wire.run_fake_turn(tmp_path, monkeypatch, "ok")
        assert len(started) == 1
        # The job was terminated; the process's own handle may tell a moment
        # later. One left alone reads its stdin for good.
        started[0].wait(timeout=30)
        assert AgentStore("w").last_turn().ended
    finally:
        for child in started:
            if child.poll() is None:
                child.kill()
                child.wait()


def test_a_failed_log_write_at_the_end_of_an_attempt_still_stops_the_server(
        tmp_path, monkeypatch, servers):
    """The attempt's last act before stopping the server is a log line about
    the network wait; a full disk there skipped the stop."""
    def full(self):
        raise OSError("no space left on device")

    monkeypatch.setattr(TurnRunner, "stop_network_wait", full)
    with pytest.raises(OSError, match="no space left"):
        wire.run_fake_turn(tmp_path, monkeypatch, "ok")
    assert len(servers) == 1


def test_the_thread_id_is_handed_over_before_the_turn_ends(tmp_path, monkeypatch):
    """`on_thread` exists so a Ctrl+C mid-turn cannot orphan a live Codex
    thread. The stand-in withholds `turn/completed` until the callback's file
    appears, so a callback that fires only at the end reads as "no"."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    wire.install_fake_server(monkeypatch, tmp_path, "callback")
    seen = tmp_path / "thread_seen"
    outcome = turn.run_turn(
        record=AgentRecord(name="w", cwd=str(tmp_path), sandbox="read-only"),
        prompt="p", resume=False, timeout=30.0,
        on_thread=lambda thread_id: seen.write_text(thread_id, encoding="utf-8"))
    assert outcome.text == "callback:yes"
    assert seen.read_text(encoding="utf-8") == "th-fake"


@pytest.mark.parametrize("error", [RegistryError, OSError])
def test_spawn_reports_an_unsaved_thread_before_starting_the_turn(
        tmp_path, monkeypatch, capsys, error):
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    wire.install_fake_server(monkeypatch, tmp_path, "ok")

    def refuse_write(self, record):
        assert record.thread_id == "th-fake"
        raise error("registry unavailable")

    monkeypatch.setattr(Registry, "put", refuse_write)
    assert core_main(["spawn", "w", "private task", "--cwd", str(tmp_path), "--quiet"]) == 2
    captured = capsys.readouterr()
    assert "created thread 'th-fake'" in captured.err
    assert "registry unavailable" in captured.err
    assert "task was not sent" in captured.err
    assert "spawn w" in captured.err
    assert "private task" not in captured.err + captured.out
    assert wire.turn_starts(tmp_path) == []
    assert not Registry().get("w").thread_id


def test_spawn_does_not_rewrite_the_same_thread_on_follow_up(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    wire.install_fake_server(monkeypatch, tmp_path, "partial")
    put = Registry.put
    writes = []

    def refuse_duplicate(self, record):
        update = (record.thread_id, record.turns)
        if update in writes:
            raise RegistryError("redundant registry write")
        writes.append(update)
        put(self, record)

    monkeypatch.setattr(Registry, "put", refuse_duplicate)
    assert core_main(["spawn", "w", "review", "--cwd", str(tmp_path),
                      "--expect", "^## Coverage"]) == 0
    assert len(wire.turn_starts(tmp_path)) == 2
    assert wire.first_request(tmp_path, "thread/resume")["params"]["threadId"] == "th-fake"
    assert writes == [("th-fake", 0), ("th-fake", 1)]
    assert "## Coverage\nall of them" in capsys.readouterr().out


# --- a running turn: `send` refuses, `steer` joins it ------------------------


def _agent_w(tmp_path, monkeypatch, thread_id="th-fake"):
    """Record agent "w" — read-only, in `tmp_path`, on `thread_id` — in
    the state directory `tmp_path`; returns the record. Called again, it is
    the agent replaced by another of the name."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    record = AgentRecord(name="w", cwd=str(tmp_path), sandbox="read-only",
                         thread_id=thread_id)
    Registry().put(record)
    return record


def _start_steered_turn(tmp_path, monkeypatch, scenario):
    """Agent "w"'s resumed turn against `scenario`, run in a thread the way
    a background `send` runs; returns (thread, box with "outcome") once the
    stand-in has the turn under way."""
    monkeypatch.setattr(steer, "STEER_POLL_S", 0.1)
    record = _agent_w(tmp_path, monkeypatch)
    wire.install_fake_server(monkeypatch, tmp_path, scenario)
    box = {}

    def run():
        box["outcome"] = turn.run_turn(record=record, prompt="do the thing",
                                       resume=True, timeout=20.0)

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    deadline = time.monotonic() + 20.0
    while not (tmp_path / "turn_active").exists():
        assert worker.is_alive() and time.monotonic() < deadline, \
            "the stand-in never started the turn"
        time.sleep(0.02)
    return worker, box


def _cli_code(*argv):
    args = cli.build_parser().parse_args(list(argv))
    return args.func(args)


def test_send_is_refused_while_a_turn_runs_and_steer_joins_that_turn(
        tmp_path, monkeypatch, capsys):
    """A second `send` used to open a second turn on the same thread from a
    second app-server while the first ran. Now it is refused, and `steer`
    reaches the running turn through the process that owns it: one
    app-server, one `turn/steer` naming the active turn, its text in that
    turn's answer (the stand-in quotes what it was steered with)."""
    worker, box = _start_steered_turn(tmp_path, monkeypatch, "steer")
    lock = re.escape(str(AgentStore("w").lock_path))
    with pytest.raises(SystemExit, match=rf"turn running since .*holds {lock}"
                                         rf".*use `steer w"):
        _cli(capsys, "send", "w", "a second task")
    with pytest.raises(SystemExit, match="use `steer w"):
        _cli(capsys, "spawn", "w", "replace it", "--cwd", str(tmp_path),
             "--sandbox", "read-only")
    assert "RUNNING since" in _cli(capsys, "status", "--running")
    printed = _steer(capsys, "also check the README")
    assert printed[0] == 0 and "accepted into turn t-steer" in printed[1]
    worker.join(30.0)
    outcome = box["outcome"]
    assert (outcome.status, outcome.error) == ("completed", "")
    assert outcome.text == "heard: also check the README"
    assert outcome.steer_left == []
    sent = wire.received(tmp_path)
    assert [m["method"] for m in sent if m.get("method") in (
        "initialize", "turn/start")] == ["initialize", "turn/start"]
    steers = wire.turn_steers(tmp_path)
    assert len(steers) == 1
    assert (steers[0]["threadId"], steers[0]["expectedTurnId"]) == (
        "th-fake", "t-steer")
    assert steers[0]["input"] == [{"type": "text",
                                   "text": "also check the README"}]
    assert steers[0]["clientUserMessageId"]
    assert steer.SteerInbox("w").pending() == []
    logs = _cli(capsys, "logs", "w")
    assert "--- steer accepted by turn t-steer: also check the README" in logs
    assert "--- steer read by turn t-steer: also check the README" in logs
    # Once the turn is over, `send` runs again.
    assert _cli(capsys, "send", "w", "next", "--quiet").strip() == "fake answer"


# `steer --wait` in these tests: each whole test, its `steer` and fate
# included, ran in 0.30-0.73 s (measured 2026-12-01, 0.1 s polls); 10 s is
# over ten times that, and only a broken delivery ever waits it out.
STEER_TEST_WAIT = "10"


def _steer(capsys, text):
    """`steer w <text>` as the CLI runs it: (exit code, what it printed)."""
    capsys.readouterr()
    code = _cli_code("steer", "w", text, "--wait", STEER_TEST_WAIT)
    return code, capsys.readouterr().out


@pytest.mark.parametrize("scenario", ["steer-no-started", "steer-started-only"])
def test_steer_finds_the_active_turn_from_either_source(
        tmp_path, monkeypatch, capsys, scenario):
    """The active turn's id comes from `turn/started` — or, when that is late
    or missing, from the `turn/start` reply (`TurnRunner.turn_start_answered`,
    which the turn about sub-agents shares through `SteeringServer.request`).
    The stand-in gives the id through ONE of the two."""
    worker, box = _start_steered_turn(tmp_path, monkeypatch, scenario)
    code, printed = _steer(capsys, "use the other API")
    assert code == 0, printed
    worker.join(30.0)
    assert box["outcome"].text == "heard: use the other API"


def test_the_turn_start_reply_names_the_turn_the_wrapper_sends_about_children():
    """`subagent_wait._sub_agent_turn` discards its `turn/start` reply; sent
    through the steering wrapper, the reply still names the active turn."""
    class Stub:
        finished = False

        def request(self, method, params, timeout=0, on_event=None, on_poll=None):
            return {"turn": {"id": "t-wrap"}}

    runner = TurnRunner()
    steering = steer.SteeringServer(Stub(), steer.SteerInbox("unused"),
                                    runner, lambda _m: None)
    steering.request(protocol.M_TURN_START, {})
    assert runner.active_turn == "t-wrap"


def test_a_later_start_left_unanswered_is_not_answered_by_another_turn():
    """The turn about the children, on a server that has run a main turn: one
    the main thread ran by itself meanwhile was taken for it."""
    class Stub:
        finished = False
        starts = 0

        def request(self, method, params, timeout=0, on_event=None, on_poll=None):
            self.starts += 1
            turn_id = f"t-{self.starts}"
            for name in (protocol.N_TURN_STARTED, protocol.N_TURN_COMPLETED):
                on_event(_event(name, {"turn": {"id": turn_id}}))
            raise TimeoutError("no reply")

    runner = TurnRunner()
    steering = steer.SteeringServer(Stub(), steer.SteerInbox("unused"),
                                    runner, lambda _m: None)
    assert steering.request(protocol.M_TURN_START, {}, on_event=runner.on_event) == {
        "turn": {"id": "t-1"}}
    assert runner.done
    with pytest.raises(TimeoutError):
        steering.request(protocol.M_TURN_START, {}, on_event=runner.on_event)
    assert not runner.done


def test_a_steer_naming_another_turn_is_refused_and_kept(
        tmp_path, monkeypatch, capsys):
    """The server checks `expectedTurnId` against its active turn; on a
    mismatch it refuses, and the note stays queued for the next turn."""
    worker, box = _start_steered_turn(tmp_path, monkeypatch, "steer-mismatch")
    code, printed = _steer(capsys, "mind the cache")
    assert code == 1
    assert "refused by turn t-steer" in printed
    assert "expected active turn id `t-steer` but found `t-other`" in printed
    worker.join(30.0)
    assert [note.text for note in steer.SteerInbox("w").pending()] == [
        "mind the cache"]


def test_a_turn_that_ends_before_the_steer_reply_is_not_waited_past(
        tmp_path, monkeypatch, capsys):
    """The turn completed while the wrapper awaited the steer's reply; the
    completion was dispatched inside that request, and the pump used to wait
    for one MORE message — on a silent server, until the turn's deadline,
    reporting the completed answer as a timeout."""
    worker, box = _start_steered_turn(tmp_path, monkeypatch,
                                      "steer-complete-first")
    began = time.monotonic()
    code, _printed = _steer(capsys, "one more thing")
    assert code == 0
    worker.join(30.0)
    outcome = box["outcome"]
    assert (outcome.status, outcome.error) == ("completed", "")
    assert outcome.text == "heard: one more thing"
    # The turn's own bound is 20 s (`_start_steered_turn`).
    assert time.monotonic() - began < 10.0


def test_an_unanswered_steer_does_not_block_the_next_and_returns_as_a_repeat(
        tmp_path, monkeypatch, capsys):
    """A reply that never comes is not a refusal: the server may hold the
    note. The next note is still sent, and the unanswered one is carried
    into the next turn under `REPEAT_PREFIX` — at least once, never claimed
    exactly once."""
    monkeypatch.setattr(steer, "STEER_REPLY_TIMEOUT_S", 0.3)
    worker, box = _start_steered_turn(tmp_path, monkeypatch, "steer-slow-reply")
    # A coarse Windows clock can give both notes the same timestamp. Force
    # that tie and UUIDs that would sort the second note before the first.
    note_ids = iter((uuid.UUID(int=2), uuid.UUID(int=1)))
    with monkeypatch.context() as clock:
        clock.setattr(steer, "uuid", SimpleNamespace(uuid4=lambda: next(note_ids)))
        clock.setattr(steer.time, "time_ns", lambda: 1_000_000_000)
        first = steer.SteerInbox("w").put("first")
        second = steer.SteerInbox("w").put("second")
    assert first.path.name < second.path.name
    worker.join(30.0)
    outcome = box["outcome"]
    assert outcome.text == "heard: second"
    assert outcome.steer_left == [first.path.name]
    logs = _cli(capsys, "logs", "w")
    assert "--- steer unanswered, kept, by turn t-steer" in logs
    assert "--- steer read by turn t-steer: second" in logs
    _cli(capsys, "send", "w", "next", "--quiet")
    assert wire.turn_starts(tmp_path)[-1]["params"]["input"] == [
        {"type": "text", "text": "next"},
        {"type": "text", "text": steer.REPEAT_PREFIX + "first"}]
    assert "carried, marked as a possible repeat" in _cli(capsys, "logs", "w")


def test_steer_reports_when_the_note_could_not_be_queued(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    monkeypatch.setattr(steer, "STEER_QUEUE_LOCK_S", 0)
    monkeypatch.setattr(AgentStore, "turn_running", lambda self: True)
    Registry().put(AgentRecord(name="w", thread_id="th-fake"))
    inbox = steer.SteerInbox("w")
    with steer.owned(inbox.lock_path) as acquired:
        assert acquired
        assert _cli_code("steer", "w", "keep me") == 2
    assert "steer note was not queued" in capsys.readouterr().err
    assert inbox.pending() == []


def test_a_steer_the_turn_refuses_is_kept_and_carried_into_the_next_turn(
        tmp_path, monkeypatch, capsys):
    """The server refuses a note when the turn ended just before it ("no
    active turn to steer"). Dropping it would lose the caller's words: it
    stays queued, the summary says so, and the next `send` carries it as
    input after the prompt."""
    worker, box = _start_steered_turn(tmp_path, monkeypatch, "steer-refuse")
    code, printed = _steer(capsys, "late note")
    assert code == 1
    assert "refused by turn t-steer (no active turn to steer)" in printed
    worker.join(30.0)
    outcome = box["outcome"]
    assert outcome.text == "## Findings\nended before the note"
    left = steer.SteerInbox("w").pending()
    assert [note.text for note in left] == ["late note"]
    assert outcome.steer_left == [left[0].path.name]
    capsys.readouterr()
    cli.print_outcome("w", outcome, quiet=True)
    assert (f"1 `steer` message(s) not seen read by this turn (refused, "
            f"unanswered, or queued too late): {left[0].path.name}"
            in capsys.readouterr().out)
    assert ("--- steer refused, kept queued, by turn t-steer (no active turn "
            "to steer): late note" in _cli(capsys, "logs", "w"))
    with pytest.raises(SystemExit, match="has no turn running"):
        _cli(capsys, "steer", "w", "too late")
    _cli(capsys, "send", "w", "next", "--quiet")
    assert wire.turn_starts(tmp_path)[-1]["params"]["input"] == [
        {"type": "text", "text": "next"}, {"type": "text", "text": "late note"}]
    assert steer.SteerInbox("w").pending() == []
    assert ("--- steer carried as input of turn t1: late note"
            in _cli(capsys, "logs", "w"))


def test_drop_then_spawn_does_not_inherit_the_old_agents_queue(
        tmp_path, monkeypatch, capsys):
    """`drop` forgets the thread, so the next `spawn` of the name displaces
    none — and used to skip the archive, handing the new agent the old one's
    queued note as its first turn's input."""
    worker, _box = _start_steered_turn(tmp_path, monkeypatch, "steer-refuse")
    assert _steer(capsys, "for the old agent")[0] == 1
    worker.join(30.0)
    _cli(capsys, "drop", "w")
    _cli(capsys, "spawn", "w", "fresh task", "--cwd", str(tmp_path),
         "--sandbox", "read-only", "--quiet")
    assert wire.turn_starts(tmp_path)[-1]["params"]["input"] == [
        {"type": "text", "text": "fresh task"}]
    assert steer.SteerInbox("w").pending() == []
    archived = list((tmp_path / "w").glob("steer.*"))
    assert len(archived) == 1 and len(list(archived[0].glob("*.json"))) == 1


def test_a_killed_turn_releases_the_agent_at_once(tmp_path, monkeypatch, capsys):
    """The turn lock is the OS's: a holder killed hard frees it, so the
    agent is not blocked until its log ages out (32-47 min by the silence
    rule), and `status` calls the open turn killed the same moment."""
    record = _agent_w(tmp_path, monkeypatch)
    record.touched = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() - 30 * 86400))
    Registry().put(record)
    AgentStore("w").append_events([{"_meta": events.TURN_META, "name": "w",
                                     "at": "2026-12-01 10:00:00",
                                     "timeout": 1800.0, "owned": True}])
    holder = subprocess.Popen(
        [DIRECT_PYTHON, "-c",
         "import os, sys, time\n"
         f"sys.path.insert(0, {str(SRC)!r})\n"
         "from llm_agents.codex.store import AgentStore\n"
         "with AgentStore('w').turn_lock() as held:\n"
         "    print(held, os.getpid(), flush=True)\n"
         "    time.sleep(600)\n"],
        stdout=subprocess.PIPE, text=True,
        env={**os.environ, paths.STATE_DIR_ENV: str(tmp_path)})
    try:
        assert holder.stdout.readline().strip() == f"True {holder.pid}"
        assert AgentStore("w").turn_running()
        assert "w: thread" in _cli(capsys, "status", "--running")
        assert "RUNNING since 2026-12-01 10:00:00" in _cli(capsys, "status", "w")
        with pytest.raises(SystemExit, match="holds"):
            _cli(capsys, "send", "w", "more")
    finally:
        holder.kill()
        holder.wait(30)
    assert not AgentStore("w").turn_running()
    plain = _cli(capsys, "status")
    assert "w:" not in plain and "1 agent(s) idle for over" in plain
    assert "1 agent(s) idle for over" in _cli(capsys, "status", "--running")
    assert "never ended" in _cli(capsys, "status", "w")


def test_the_lock_decides_when_two_sends_pass_the_check_together(
        tmp_path, monkeypatch):
    """Two `send`s can both find the agent idle (the check, then reading a
    prompt from stdin, then the turn); the lock taken after that is what
    lets only one through — in `cli` and again in `run_turn` itself."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    # Harmless if a mutant lets the turn run: never the real CLI.
    wire.install_fake_server(monkeypatch, tmp_path, "ok")
    monkeypatch.setattr(cli, "_busy_note", lambda name: "")
    held, release = threading.Event(), threading.Event()

    def hold():
        with AgentStore("w").turn_lock() as owned:
            assert owned
            held.set()
            release.wait(30.0)

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    assert held.wait(30.0)
    try:
        with pytest.raises(SystemExit, match="turn running"):
            with cli._owning("w"):
                pass
        with pytest.raises(SystemExit, match="another process is running"):
            turn.run_turn(record=AgentRecord(name="w", cwd=str(tmp_path),
                                             sandbox="read-only"),
                          prompt="p", resume=False, timeout=30.0)
    finally:
        release.set()
        holder.join(30.0)


def test_send_refuses_an_agent_replaced_while_its_prompt_was_read(
        tmp_path, monkeypatch, capsys):
    """The prompt may wait on stdin for minutes; a `spawn` replacing the
    agent meanwhile used to be undone by the waiting `send` (the old record
    written back, the old thread resumed)."""
    _agent_w(tmp_path, monkeypatch, "th-old")
    wire.install_fake_server(monkeypatch, tmp_path, "ok")
    original = cli._read_prompt

    def replaced_meanwhile(args):
        _agent_w(tmp_path, monkeypatch, "th-new")
        return original(args)

    monkeypatch.setattr(cli, "_read_prompt", replaced_meanwhile)
    with pytest.raises(SystemExit, match="replaced while the prompt was read"):
        _cli(capsys, "send", "w", "more")
    assert Registry().get("w").thread_id == "th-new"
    assert wire.turn_starts(tmp_path) == []


@pytest.mark.parametrize("scenario", ["start-reply-withheld", "start-reply-lost"])
def test_a_turn_completed_before_its_start_reply_is_not_a_failure(
        tmp_path, monkeypatch, scenario):
    """The server ran the turn to completion and its `turn/start` reply never
    came: the completion was seen inside the request, and no other turn can
    have run on a server just started, so the outcome is the answer, not the
    request's timeout or the server's end. The turn had the note."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    steer.SteerInbox("w").put("mind the cache")
    # turn/start's reply bound, 60 s in production, cut to 1 s here.
    monkeypatch.setattr(protocol.AppServer.request, "__defaults__",
                        (1.0, None, None))
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, scenario)
    assert (outcome.status, outcome.error) == ("completed", "")
    assert outcome.text == "done before the reply"
    assert outcome.steer_left == []
    assert [(line["phase"], line["turn"]) for line in AgentStore("w").events()
            if line.get("_meta") == events.STEER_META] == [(events.STEER_CARRIED, "t1")]


def test_a_note_for_a_replaced_agent_is_set_aside_not_delivered(
        tmp_path, monkeypatch, capsys):
    """A note names the thread `steer` saw running. One left for an agent
    this name no longer is — another thread — is moved to `stale/`, never
    sent into the new agent's turn."""
    worker, box = _start_steered_turn(tmp_path, monkeypatch, "steer")
    stale = steer.SteerInbox("w").put("for the old agent", "th-old")
    assert _steer(capsys, "for this one")[0] == 0
    worker.join(30.0)
    assert box["outcome"].text == "heard: for this one"
    assert [s["input"][0]["text"] for s in wire.turn_steers(tmp_path)] == [
        "for this one"]
    assert (tmp_path / "w" / "steer" / "stale" / stale.path.name).exists()
    assert "--- steer set aside, addressed elsewhere" in _cli(capsys, "logs", "w")


def test_a_published_note_is_reported_not_withdrawn_when_the_agent_changes(
        tmp_path, monkeypatch, capsys):
    """Once written, a note is the worker's: it may be delivered before the
    caller's re-check sees the agent changed. The caller used to delete it
    and say "not queued — send again", asking for a resend of a note the
    turn had already read. It reports the recorded fate instead."""
    worker, box = _start_steered_turn(tmp_path, monkeypatch, "steer")

    class DeliveredThenReplaced(steer.SteerInbox):
        def put(self, text, thread=""):
            note = super().put(text, thread)
            deadline = time.monotonic() + 20.0
            while note.path.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            _agent_w(tmp_path, monkeypatch, "th-new")
            return note

    monkeypatch.setattr(steer, "SteerInbox", DeliveredThenReplaced)
    code, printed = _steer(capsys, "already read")
    assert code == 0, printed
    assert "turn t-steer" in printed
    worker.join(30.0)
    assert box["outcome"].text == "heard: already read"


def test_every_steer_phase_has_its_wording():
    """A phase `steer.WORDING` lacks reads as "?" in `logs`."""
    phases = {value for name, value in vars(events).items()
              if name.startswith("STEER_") and name != "STEER_META"}
    assert phases == set(steer.WORDING)


def test_setting_aside_a_note_that_vanished_meanwhile_is_not_an_error(
        tmp_path, monkeypatch):
    """A note listed for the stale folder may be gone by the move (taken
    by another reader of the inbox); the turn goes on."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    inbox = steer.SteerInbox("w")
    note = inbox.put("for another thread", "th-old")
    real_replace = os.replace

    def vanished(source, target):
        if Path(source) == note.path:
            note.path.unlink()
            raise FileNotFoundError(source)
        return real_replace(source, target)

    monkeypatch.setattr(steer.os, "replace", vanished)
    lines = []
    assert inbox.for_thread("th-fake", lines.append) == []
    assert lines == []


@pytest.mark.parametrize("value", ["inf", "nan", "-1"])
def test_a_timeout_must_be_a_finite_number_of_seconds(value):
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["send", "w", "x", "--timeout", value])


def test_a_textless_turn_does_not_erase_the_previous_answer(tmp_path, monkeypatch):
    """A turn that hit a usage limit says nothing; writing its empty text over
    `last.md` loses a good report and makes `result` print nothing at all."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    AgentStore("w").write_answer("previous answer")
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "silent")
    assert outcome.text == ""
    assert AgentStore("w").read_answer() == "previous answer"


# --- a turn the service dropped -------------------------------------------

# Every other member of `CodexErrorInfo`. None of these may cost a resend: the
# thread goes over the wire whole, 1.2-1.7M input tokens on a worker, and an
# account limit or a policy refusal answers identically a minute later.
NOT_THE_SERVICES_FAULT = [
    "contextWindowExceeded", "sessionBudgetExceeded", "usageLimitExceeded",
    "rateLimitExceeded", "cyberPolicy", "misalignmentPolicyViolation",
    "unauthorized", "badRequest", "threadRollbackFailed", "sandboxError",
    "activeTurnNotSteerable", "other", "",
]

# ...and the whole enum, as `codex app-server generate-json-schema --out <dir>`
# printed it on 2026-09-13 (`CodexErrorInfo`, thirteen bare strings and five
# single-key objects). The sentinel: a member added upstream belongs to neither
# list, so this is the one place that turns red instead of the new failure
# quietly joining "not ours to retry" — which is how a real outage would stop
# being retried with nobody told (docs/agents/enum-sentinel.md).
CODEX_ERROR_INFO_MEMBERS = frozenset({
    "contextWindowExceeded", "sessionBudgetExceeded", "usageLimitExceeded",
    "rateLimitExceeded", "serverOverloaded", "cyberPolicy",
    "misalignmentPolicyViolation", "internalServerError", "unauthorized",
    "badRequest", "threadRollbackFailed", "sandboxError", "other",
    "httpConnectionFailed", "responseStreamConnectionFailed",
    "responseStreamDisconnected", "responseTooManyFailedAttempts",
    "activeTurnNotSteerable",
})


def test_the_drop_predicate_is_pinned_to_the_outage_it_was_written_for():
    """`codexErrorInfo` arrives in two spellings and the terminal one is the
    catch-all: while reconnecting, the server names
    `responseStreamDisconnected`; the error that actually fails the turn
    degrades to `"other"` and only the message still says what happened. Read
    the kind alone and the outage is invisible; read the message alone and
    every unrelated `other` becomes retryable."""
    dropped = LOGGED_DROP["params"]["error"]
    assert service.error_kind(dropped) == "other"
    assert service.is_service_failure("other", dropped["message"])
    reconnecting = LOGGED_RECONNECT["params"]["error"]
    assert service.error_kind(reconnecting) == "responseStreamDisconnected"
    assert service.is_service_failure(
        service.error_kind(reconnecting), reconnecting["message"])
    overloaded = LOGGED_OVERLOAD["params"]["error"]
    assert service.error_kind(overloaded) == "serverOverloaded"
    assert service.is_service_failure(
        service.error_kind(overloaded), overloaded["message"])

    for kind in NOT_THE_SERVICES_FAULT:
        assert not service.is_service_failure(kind, "You've hit your usage limit.")
    assert service.error_kind({"message": "x"}) == ""
    assert service.error_kind("not a payload at all") == ""
    # Every member of the enum is classified by one list or the other, so an
    # upstream addition cannot slip into "not ours to retry" unnoticed.
    assert (service.SERVICE_FAILURE_KINDS | set(NOT_THE_SERVICES_FAULT)
            ) - {""} == CODEX_ERROR_INFO_MEMBERS
    assert not service.SERVICE_FAILURE_KINDS & set(NOT_THE_SERVICES_FAULT)

    # ...and the same line, read the way a turn reads it: the retryable
    # `willRetry` reconnect must not become the verdict, and the verdict's own
    # kind is what the retry decision sees.
    runner = TurnRunner()
    runner.turn_start_answered(LOGGED_DROP["params"]["turnId"])
    runner.on_event(LOGGED_RECONNECT)
    runner.on_event(LOGGED_DROP)
    runner.on_event(_event("turn/completed", {"turn": {
        "status": "failed", "error": LOGGED_DROP["params"]["error"]}}))
    assert runner.outcome.error_kind == "other"
    assert turn._service_drop(runner.outcome) == "other"
    # A local failure the server never explained carries no kind, so there is
    # nothing to forgive it by — note that the message alone does not qualify
    # it either, which is what makes the kind load-bearing here.
    assert turn._service_drop(TurnOutcome(
        status="failed", error="codex app-server closed the connection")) == ""
    assert turn._service_drop(TurnOutcome(
        status="failed", error=dropped["message"])) == ""
    # ...but a local death that FOLLOWS a service error keeps that error's kind
    # and IS resent: the stream had already broken for the reason this exists
    # for, and `_run_turn_logged` preserves both fields when it catches.
    assert turn._service_drop(TurnOutcome(
        status="failed", error_kind="other",
        error=dropped["message"])) == "other"
    # A timeout is our own bound expiring, whatever the server said before it.
    assert turn._service_drop(TurnOutcome(
        status="timeout", error_kind="serverOverloaded")) == ""


def test_a_dropped_turn_is_resent_on_the_same_thread_after_a_pause(
        tmp_path, monkeypatch, capsys):
    """The 2026-09-13 recovery, automatic: pause, check, resume the SAME
    thread with the continuation message — the thread and the edits in the tree
    survive the drop, so starting over would throw away both."""
    slept, checked, during = [], [], []

    def wait(pause):
        # Read the log from INSIDE the pause: this is the minutes-long window
        # in which the dropped attempt's failed `turn/completed` is the last
        # word, and an operator asking `status` must still be told the turn is
        # alive rather than sent looking for a finished one.
        slept.append(pause)
        trace = AgentStore("w").last_turn()
        during.append((trace.ended, trace.status, trace.retries))

    def alive():
        checked.append(True)
        return True

    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "drop-once",
                             sleep=wait, reachable=alive)

    assert during == [(False, "", 0)]

    assert outcome.status == "completed"
    assert outcome.text == "picked up after the drop"
    assert outcome.service_retries == 1
    assert slept == [turn.SERVICE_RETRY_PAUSES_S[0]]
    assert len(checked) == 1
    # The same thread, resumed — not a second `thread/start`, which would be a
    # fresh agent answering with none of the history it is asked to continue.
    sent = wire.received(tmp_path)
    assert len([m for m in sent if m.get("method") == "thread/start"]) == 1
    resumed = [m for m in sent if m.get("method") == "thread/resume"]
    assert len(resumed) == 1 and resumed[0]["params"]["threadId"] == "th-fake"
    starts = wire.turn_starts(tmp_path)
    assert len(starts) == 2
    assert starts[0]["params"]["input"][0]["text"] == "do the thing"
    assert starts[1]["params"]["input"][0]["text"] == turn.SERVICE_RETRY_PROMPT
    assert "git diff --stat" in turn.SERVICE_RETRY_PROMPT
    # The dropped attempt's work was really done, so it is kept...
    assert (outcome.commands, outcome.file_changes) == (1, 1)
    # ...but the token totals are the SERVER's running count over the thread,
    # not ours to add up: these two readings are the real ones from either side
    # of the outage's resume, and summing them would report 868k of input on an
    # account that was charged 468k.
    assert outcome.input_tokens == 467645
    assert outcome.cached_input_tokens == 415232
    assert outcome.output_tokens == 3075
    assert outcome.context_tokens == 67273
    # A rescued turn is a SUCCESSFUL turn: nothing may be left in `error`,
    # which `print_outcome` reads as the definition of failure.
    assert outcome.error == ""
    assert cli.print_outcome("w", outcome, quiet=True) == 0

    # And it is visible afterwards: one line in the log, which `logs` renders
    # and `status` counts, with the turn still ending once.
    trace = AgentStore("w").last_turn()
    assert trace is not None
    assert trace.ended and trace.status == "completed" and trace.retries == 1
    capsys.readouterr()
    cli.cmd_logs(cli.build_parser().parse_args(["logs", "w"]))
    printed = capsys.readouterr().out
    assert "--- retry 1/2 after a service drop (other): waiting 60.0s" in printed
    assert ("--- retry 1/2 after a service drop (other): paused 60.0s, api "
            "reachable" in printed)


# --- ... while its sub-agents still run -------------------------------------

class _Clock:
    """The real clock plus what a test skipped, for every module that compares
    deadlines. Production windows are then waited out in no time, and no test
    depends on how fast the machine is. Past `HANG_S` of real time every
    deadline has passed, and `held_turn` fails the test: the slowest one took
    1.3 s (measured 2026-12-22)."""
    HANG_S = 60.0

    def __init__(self):
        self.began, self.skipped = time.monotonic(), 0.0

    @property
    def hung(self):
        return time.monotonic() > self.began + self.HANG_S

    def monotonic(self):
        return time.monotonic() + self.skipped + (1e6 if self.hung else 0)

    def skip(self, seconds):
        self.skipped += seconds

    def __getattr__(self, name):
        return getattr(time, name)


@pytest.fixture
def held_turn(tmp_path, monkeypatch, servers):
    """Runs a "held-*" scenario of the stand-in under a `_Clock` (`run.clock`).

    `arrives`: accepts a message that has to have reached this process before
    a reachability check ends — the pauses are 0 s, so that is what is read
    between a drop and its resend. `run.when(event, act)`: calls `act` once,
    when the attempt running has handled a message `event` accepts."""
    clock = _Clock()
    for module in (turn, appserver, subagent_wait, steer):
        monkeypatch.setattr(module, "time", clock)
    connections, acts = [], []
    real_init, real_event = appserver.Connection.__init__, TurnRunner.on_event

    def init(connection, *args, **kwargs):
        connections.append(connection)
        real_init(connection, *args, **kwargs)

    def on_event(runner, message):
        real_event(runner, message)
        for act in [act for act in acts if act[0](message)]:
            acts.remove(act)
            act[1]()

    monkeypatch.setattr(appserver.Connection, "__init__", init)
    monkeypatch.setattr(TurnRunner, "on_event", on_event)

    def arrived(event):
        waiting = [message for connection in connections
                   for message in list(connection._inbox.queue)
                   if isinstance(message, dict)]
        return any(map(event, waiting + list(AgentStore("w").events())))

    def run(scenario, *, pauses=(0.0, 0.0), arrives=None, reachable=lambda: True,
            **kwargs):
        def check():
            while arrives is not None and not arrived(arrives):
                assert not clock.hung, "never arrived"
                time.sleep(0.005)
            return reachable()

        monkeypatch.setattr(turn, "SERVICE_RETRY_PAUSES_S", pauses)
        kwargs.setdefault("sleep", clock.skip)
        return wire.run_fake_turn(tmp_path, monkeypatch, scenario,
                                  timeout=turn.DEFAULT_TURN_TIMEOUT_S,
                                  reachable=check, **kwargs)

    run.clock, run.servers = clock, servers
    run.when = lambda event, act: acts.append((event, act))
    yield run
    assert not clock.hung, "waited for something that never came"


def _turn_event(method, turn_id):
    """Accepts the `method` notification of turn `turn_id`."""
    return lambda message: (message.get("method") == method and (
        message["params"].get("turn") or {}).get("id") == turn_id)


def _sent(tmp_path, method):
    return [message for message in wire.received(tmp_path)
            if message.get("method") == method]


KID_ENDED = _turn_event(protocol.N_TURN_COMPLETED, "t-kid")
KID_INTERRUPTED = [{"threadId": "th-kid", "turnId": "t-kid"}]


def test_a_dropped_turn_keeps_its_server_and_child_for_the_resend(
        tmp_path, held_turn, capsys):
    """The service drops the main turn with a child running: the child's
    result, finished inside the pause, reaches the main thread in the text of
    the resend, a `turn/start` on the SAME server. Stopping the server at the
    drop killed the child and lost its findings."""
    pauses = turn.SERVICE_RETRY_PAUSES_S
    held_turn.when(KID_ENDED, lambda: held_turn.clock.skip(pauses[0]))
    outcome = held_turn("held-done", pauses=pauses)
    assert (outcome.status, outcome.error) == ("completed", "")
    assert outcome.service_retries == 1
    assert len(held_turn.servers) == 1
    assert _sent(tmp_path, "thread/resume") == []
    starts = wire.turn_starts(tmp_path)
    assert len(starts) == 2 and starts[1]["params"]["threadId"] == "th-fake"
    asked = _asked(starts[1])
    assert asked.startswith(turn.SERVICE_RETRY_PROMPT)
    assert "the kid's result" in asked and "still running" not in asked
    assert outcome.message_text == "## Findings\nsaw: the kid's result, kid.py, restart it"
    assert _interrupts(tmp_path) == []
    assert _fates(outcome) == [("/root/kid", "finished", ["kid.py"], True)]
    assert outcome.file_changes == 1
    assert outcome.sub_agents.turn == ""
    # Differences of clock readings round in the last digits.
    assert outcome.sub_agents.wait_s >= pauses[0] - 1e-6
    assert ("- /root/kid: finished after a main turn had ended; its result was "
            "passed to the main thread; touched kid.py.") in outcome.text
    lines = _sub_agent_lines()
    assert [line["phase"] for line in lines] == [
        events.SUB_AGENTS_WAITING, events.SUB_AGENTS_FOLLOW_UP,
        events.SUB_AGENTS_END]
    assert (lines[1]["kind"], lines[1]["finished"], lines[1]["open"]) == (
        subagents.RETRY_TURN, ["/root/kid"], [])
    trace = AgentStore("w").last_turn()
    assert trace.ended and trace.status == "completed" and trace.retries == 1
    printed = _cli(capsys, "logs", "w", "--tail", "0")
    assert "running after the service dropped the main turn: /root/kid" in printed
    assert ("--- resending the dropped turn with its sub-agents: finished "
            "/root/kid; interrupted none; running none") in printed


def test_a_child_ending_during_the_reachability_check_is_in_the_resend(
        tmp_path, held_turn):
    """The check reads nothing from the server; what arrived meanwhile is read
    before the resend is written."""
    def arrives(message):
        (tmp_path / "checking").touch()  # the child ends only now
        return KID_ENDED(message)

    outcome = held_turn("held-check", arrives=arrives)
    asked = _asked(wire.turn_starts(tmp_path)[1])
    assert "the kid's result" in asked and "still running" not in asked
    assert _fates(outcome) == [("/root/kid", "finished", ["kid.py"], True)]


def test_a_child_running_past_the_resend_keeps_the_one_window(
        tmp_path, held_turn):
    """The resend names the child as still running, and once it is answered
    the child is waited for on what is LEFT of the window opened at the drop;
    then the one turn about it is sent as after any answer."""
    held_turn.when(_turn_event(protocol.N_TURN_STARTED, "t-wrap2"),
                   lambda: held_turn.clock.skip(100.0))
    outcome = held_turn("held-open")
    assert outcome.status == "completed" and len(held_turn.servers) == 1
    starts = wire.turn_starts(tmp_path)
    assert len(starts) == 3
    asked = _asked(starts[1])
    left = re.search(r"still running: /root/kid \(about (\d+) s left\)\. Do not start",
                     asked)
    # The clock also runs by itself, for less than `HANG_S`.
    assert 600 - held_turn.clock.HANG_S <= int(left[1]) <= 600
    assert "ended before this message" not in asked
    assert "the kid's result" in _asked(starts[2])
    assert outcome.sub_agents.turn == subagents.DONE_TURN
    assert _fates(outcome) == [("/root/kid", "finished", ["kid.py"], True)]
    waits = [line["grace_s"] for line in _sub_agent_lines()
             if line["phase"] == events.SUB_AGENTS_WAITING]
    assert len(waits) == 2 and waits[0] == 600.0 and 0 < waits[1] <= 500.0


def test_a_child_ending_inside_a_completed_resend_is_not_called_unread(
        tmp_path, held_turn, capsys):
    """The resend told the main thread to wait for the child, and it did: the
    account said "finished after the main answer, UNREAD". The wrapper does
    not see what `wait_agent` returned, so it says what it knows; the answer
    stays quoted in case it was not read."""
    outcome = held_turn("held-ends-in-resend")
    assert outcome.message_text == "## Findings\nwaited for the kid"
    assert len(wire.turn_starts(tmp_path)) == 2
    assert _fates(outcome) == [("/root/kid", "finished", ["kid.py"], False)]
    printed = _cli(capsys, "logs", "w", "--tail", "0")
    for said in (outcome.text, AgentStore("w").read_answer(), printed):
        assert ("/root/kid" in said and "ended inside a later main turn, which "
                "may have read its result") in said
        assert "UNREAD" not in said and "after the main answer" not in said
    assert "> the kid's result" in outcome.text


@pytest.mark.parametrize("scenario, child, servers_used, arrives, fate", [
    ("held-ends-in-dropped", "the kid's result", 2, None,
     ("/root/kid", "finished", ["kid.py"], True)),
    ("held-ended-first", "A's result", 1,
     _turn_event(protocol.N_TURN_COMPLETED, "t-b"),
     ("/root/b", "finished", ["b.py"], True)),
])
def test_a_result_that_only_a_dropped_turn_saw_reaches_the_next_prompt(
        tmp_path, held_turn, scenario, child, servers_used, arrives, fate):
    """A child that ended inside a main turn counts as read by it only if that
    turn completed. One that ended inside a resend dropped too was in no later
    prompt, nor was one that ended inside the first dropped turn. With no
    child left to run there is nothing to hold a server for: the text carries
    the result to a fresh one."""
    outcome = held_turn(scenario, arrives=arrives)
    assert (outcome.status, outcome.error) == ("completed", "")
    starts = wire.turn_starts(tmp_path)
    assert child in _asked(starts[-1])
    assert len(starts) == outcome.service_retries + 1
    assert len(held_turn.servers) == servers_used
    assert _fates(outcome) == [fate]


def test_a_held_child_is_cut_when_the_window_ends_inside_the_pause(
        tmp_path, monkeypatch, held_turn):
    """The window is not extended to the end of the pause; the resend says
    whose work was cut, so no second turn about it is sent."""
    real_pause = turn.pump_pause

    def pause(*args):
        held_turn.clock.skip(subagents.SUB_AGENT_GRACE_S)
        real_pause(*args)

    monkeypatch.setattr(turn, "pump_pause", pause)
    # The pause ends once the interrupted child has answered.
    held_turn.when(KID_ENDED, lambda: held_turn.clock.skip(1000.0))
    outcome = held_turn("held-stuck", pauses=(1000.0, 1000.0))
    assert outcome.status == "completed" and len(held_turn.servers) == 1
    assert _interrupts(tmp_path) == KID_INTERRUPTED
    starts = wire.turn_starts(tmp_path)
    assert len(starts) == 2
    assert "### Interrupted: /root/kid" in _asked(starts[1])
    assert _fates(outcome) == [("/root/kid", "cut", ["kid.py"], True)]


def test_a_window_ending_during_the_reachability_check_is_enforced_before_the_text(
        tmp_path, held_turn):
    """The check may take longer than the window has left: the child was named
    as running, about to be interrupted in 0 s."""
    def slow_check():
        held_turn.clock.skip(subagents.SUB_AGENT_GRACE_S)
        return True

    outcome = held_turn("held-stuck", reachable=slow_check)
    assert outcome.status == "completed" and len(held_turn.servers) == 1
    assert _interrupts(tmp_path) == KID_INTERRUPTED
    asked = _asked(wire.turn_starts(tmp_path)[1])
    assert "### Interrupted: /root/kid" in asked and "still running" not in asked


def test_a_window_ending_while_the_resend_awaits_its_reply_is_enforced(
        tmp_path, monkeypatch, held_turn):
    """`turn/start` may take up to a minute to be answered; the stand-in
    answers it only once the child is interrupted. The main turn it starts
    did not hear of the cut from its text, so the restart turn follows."""
    left = protocol.STARTUP_TIMEOUT_S / 2
    real, waited = turn.enforce_deadlines, []

    def poll(*args):
        if len(wire.turn_starts(tmp_path)) == 2 and not waited:
            waited.append(held_turn.clock.skip(left))
        real(*args)

    def slow_check():
        held_turn.clock.skip(subagents.SUB_AGENT_GRACE_S - left)
        return True

    monkeypatch.setattr(turn, "enforce_deadlines", poll)
    outcome = held_turn("held-slow-start", reachable=slow_check)
    assert outcome.status == "completed" and len(held_turn.servers) == 1
    assert _interrupts(tmp_path) == KID_INTERRUPTED
    assert outcome.sub_agents.turn == subagents.RESTART_TURN


def test_a_window_ending_inside_the_resend_is_followed_by_the_restart_turn(
        tmp_path, held_turn):
    """The resend named the child as running; its deadline passes while the
    resend works. It is interrupted then, and once the resend is answered the
    main thread is told, in the one turn about the children."""
    held_turn.when(_turn_event(protocol.N_TURN_STARTED, "t-main2"),
                   lambda: held_turn.clock.skip(subagents.SUB_AGENT_GRACE_S))
    outcome = held_turn("held-overdue")
    assert outcome.status == "completed" and len(held_turn.servers) == 1
    assert _interrupts(tmp_path) == KID_INTERRUPTED
    starts = wire.turn_starts(tmp_path)
    assert len(starts) == 3
    assert "still running: /root/kid" in _asked(starts[1])
    assert "### Interrupted: /root/kid" in _asked(starts[2])
    assert outcome.sub_agents.turn == subagents.RESTART_TURN
    assert _fates(outcome) == [("/root/kid", "cut", ["kid.py"], True)]


def test_a_child_the_resend_starts_gets_a_window_of_its_own(tmp_path, held_turn):
    """The window opened at the drop binds the children alive then. The resend
    works past it, starts a child and answers: that child had 0 s."""
    held_turn.when(_turn_event(protocol.N_TURN_STARTED, "t-main2"),
                   lambda: held_turn.clock.skip(subagents.SUB_AGENT_GRACE_S))
    outcome = held_turn("held-new-child", arrives=KID_ENDED)
    assert outcome.status == "completed" and _interrupts(tmp_path) == []
    waits = [(line["open"], line["grace_s"]) for line in _sub_agent_lines()
             if line["phase"] == events.SUB_AGENTS_WAITING]
    assert waits == [(["/root/kid"], 600.0), (["/root/new"], 600.0)]
    assert "the new one's result" in _asked(wire.turn_starts(tmp_path)[2])
    assert _fates(outcome) == [("/root/kid", "finished", ["kid.py"], True),
                               ("/root/new", "finished", [], True)]


def test_each_child_keeps_the_deadline_of_the_window_it_became_late_in():
    tracker = subagents.SubAgentTracker()
    tracker.main_started()
    tracker.on_turn_started("held", "t-held")
    tracker.main_completed()
    tracker.open_window(100.0)
    tracker.on_turn_started("grandchild", "t-grand")  # spawned in the pause
    tracker.window = None  # the resend
    tracker.main_started()
    tracker.on_turn_started("new", "t-new")
    assert tracker.next_due() == 100.0
    assert tracker.interrupt_overdue(99.0, 109.0) == {}
    tracker.main_completed()
    tracker.open_window(700.0)
    assert [tracker.time_left(thread, 0.0) for thread in tracker.open_threads()] == [
        100.0, 100.0, 700.0]
    assert tracker.interrupt_overdue(100.0, 110.0) == {
        "held": "t-held", "grandchild": "t-grand"}
    tracker.on_turn_completed("held", {"id": "t-held", "status": "completed"})
    assert tracker.next_due() == 110.0
    tracker.write_off(110.0)
    assert [(fate.thread_id, fate.state) for fate in tracker.fates()] == [
        ("held", "finished"), ("grandchild", "cut")]
    assert tracker.open_threads() == {"new": "t-new"}


def _says(text):
    return {"items": [{"type": "agentMessage", "phase": "final_answer", "text": text}]}


def _ended(tracker, turn_id, text, status="completed"):
    tracker.on_turn_completed("kid", {"id": turn_id, "status": status, **_says(text)})


def _cut_kid():
    """A child written off with no verdict, its cut still owed."""
    tracker = subagents.SubAgentTracker()
    tracker.main_started()
    tracker.on_turn_started("kid", "t-1")
    tracker.main_completed()
    tracker.interrupt_open(10.0)
    tracker.write_off(10.0)
    return tracker


def test_only_the_results_a_prompt_carried_are_told_when_it_is_answered():
    """The child got another turn and ended it while the prompt with its first
    result was being answered: the second result was marked as told too."""
    tracker = subagents.SubAgentTracker()
    tracker.on_turn_started("kid", "t-1")
    _ended(tracker, "t-1", "first result")
    assert "first result" in tracker.retry_prompt("", "w", 0.0).text
    tracker.main_started()
    tracker.on_turn_started("kid", "t-2")
    tracker.main_completed()
    _ended(tracker, "t-2", "second result")  # before the answer is judged
    tracker.main_answered()
    text = tracker.turn_prompt("", "w").text
    assert "second result" in text and "first result" not in text
    assert [(fate.told, fate.answer) for fate in tracker.fates()] == [
        (False, "second result")]


def test_a_result_is_owed_whatever_its_child_does_next():
    """Nobody was told of the first turn's result; the child is running again,
    which the prompt says, and then cut. The caller gets both."""
    tracker = subagents.SubAgentTracker()
    tracker.on_turn_started("kid", "t-1")
    _ended(tracker, "t-1", "first result")
    tracker.on_turn_started("kid", "t-2")
    text = tracker.retry_prompt("", "w", 0.0).text
    assert "### Finished: ? (it was given another turn since)" in text
    assert "first result" in text and "still running: ?" in text
    tracker.interrupt_open(10.0)
    tracker.write_off(10.0)
    assert [(fate.state, fate.told, fate.answer) for fate in tracker.fates()] == [
        ("finished", False, "first result"), ("cut", False, "")]


@pytest.mark.parametrize("restarted", [False, True])
def test_a_child_that_completes_after_its_write_off_is_finished(restarted):
    """Its verdict came between the write-off and the prompt, which still said
    "interrupted" and asked for the work to be done again."""
    tracker = _cut_kid()
    if restarted:
        tracker.on_turn_started("kid", "t-2")
    _ended(tracker, "t-1", "done after all")
    prompt = tracker.retry_prompt("", "w", 0.0)
    assert (prompt.finished, prompt.cut) == (["?"], [])
    assert "### Finished: ?" in prompt.text and "done after all" in prompt.text
    assert "### Interrupted" not in prompt.text


def _main_turn(tracker, answers=True):
    tracker.main_started()
    tracker.main_completed()
    if answers:
        tracker.main_answered()


@pytest.mark.parametrize("status, words, owed", [
    ("completed", "", True),
    ("completed", "its words", True),
    ("interrupted", "its words", True),
    ("interrupted", "", False),
])
def test_a_verdict_after_the_cut_was_told_is_owed_only_if_it_changes_it(
        status, words, owed):
    """The prompt in flight tells of the cut, with no message. What the child's
    verdict adds is owed: that it completed, or words the prompt did not have —
    those of an interrupted one without asking for its restart again. A bare
    confirmation of the cut adds nothing."""
    tracker = _cut_kid()
    assert tracker.retry_prompt("", "w", 0.0).cut == ["?"]
    tracker.main_started()
    tracker.main_completed()
    _ended(tracker, "t-1", words, status)
    tracker.main_answered()
    assert [(fate.told, fate.answer) for fate in tracker.fates()] == [
        (status == "interrupted", words)]
    if words and status == "interrupted":
        block = subagents.render_block(tracker.fates(), "", "w")
        assert "which the main thread was not sent:\n  > its words" in block
    prompt = tracker.turn_prompt("", "w")
    assert (prompt is not None) == owed
    if owed:
        assert prompt.kind == subagents.DONE_TURN and words in prompt.text
        assert ("you were told of this" in prompt.text) == (status == "interrupted")
        _main_turn(tracker)
        assert tracker.turn_prompt("", "w") is None
        assert [(fate.told, fate.answer) for fate in tracker.fates()] == [(True, "")]


def test_a_prompt_quotes_the_children_in_the_order_they_ended():
    tracker = subagents.SubAgentTracker()
    tracker.main_started()
    for kid in ("first", "second"):
        tracker.on_turn_started(kid, f"t-{kid}")
    for kid in ("second", "first"):
        tracker.on_turn_completed(kid, {
            "id": f"t-{kid}", "status": "completed", **_says(f"from the {kid}")})
    tracker.main_completed()
    text = tracker.retry_prompt("", "w", 0.0).text
    assert 0 < text.index("from the second") < text.index("from the first")


def test_a_partial_text_after_the_write_off_survives_a_dropped_resend():
    """The verdict brought the findings while the resend that told of the cut
    ran; they were discarded because the cut was in that prompt, and then the
    resend was dropped."""
    tracker = _cut_kid()
    assert "(no message)" in tracker.retry_prompt("", "w", 0.0).text
    tracker.main_started()
    _ended(tracker, "t-1", "late findings", "interrupted")
    tracker.main_completed()
    prompt = tracker.retry_prompt("", "w", 0.0)
    assert prompt.cut == ["?"] and "late findings" in prompt.text
    assert "you were told of this" not in prompt.text  # by a dropped turn


@pytest.mark.parametrize("restarted", [False, True])
@pytest.mark.parametrize("tag", ["t-1", ""])
def test_a_message_after_the_write_off_is_quoted_without_a_verdict(restarted, tag):
    """A final message with no completion after it: the text was the one at the
    write-off. A prompt already sent is still taken for what it said."""
    tracker = _cut_kid()
    if restarted:
        tracker.on_turn_started("kid", "t-2")
        tag = "t-1"  # an untagged message would be the running turn's
    tracker.on_item("kid", tag, _says("first part")["items"][0])
    assert "first part" in tracker.retry_prompt("", "w", 0.0).text
    tracker.on_item("kid", tag, _says("second part")["items"][0])
    _main_turn(tracker)
    assert "second part" in tracker.turn_prompt("", "w").text
    assert tracker.fates()[0].answer == "first part\n\nsecond part"
    if restarted:
        _ended(tracker, "t-2", "its own")
        assert tracker.fates()[-1].answer == "its own"


@pytest.mark.parametrize("answers", [True, False])
@pytest.mark.parametrize("told", [True, False])
def test_a_cut_the_answered_main_turn_restarted_is_dealt_with(answers, told):
    """The child was cut inside the main turn, which gave it another turn,
    waited and answered: it was asked to restart it once more, and the caller
    was told of a cut. A main turn that was dropped settles nothing."""
    tracker = subagents.SubAgentTracker()
    tracker.main_started()
    tracker.on_turn_started("kid", "t-1")
    tracker.on_item("kid", "t-1", _says("half")["items"][0])
    tracker.interrupt_open(10.0)
    tracker.write_off(10.0)
    if told:
        tracker.main_completed()
        tracker.retry_prompt("", "w", 0.0)
        tracker.main_started()
    tracker.on_turn_started("kid", "t-2")
    _ended(tracker, "t-2", "whole")
    tracker.main_completed()
    if answers:
        tracker.main_answered()
        # Even a late word of the cut turn: its child went on from there.
        _ended(tracker, "t-1", "half and a bit", "interrupted")
        assert tracker.turn_prompt("", "w") is None
        assert [(fate.state, fate.restarted, fate.answer)
                for fate in tracker.fates()] == [("finished", True, "whole")]
    else:
        assert tracker.turn_prompt("", "w").kind == subagents.RESTART_TURN
        assert [fate.state for fate in tracker.fates()] == ["cut", "finished"]


def test_a_restarted_child_cut_again_is_owed_and_so_is_a_late_completion():
    """Only the cut BEFORE the restart is settled by it, and only as a cut."""
    tracker = _cut_kid()
    tracker.main_started()
    tracker.on_turn_started("kid", "t-2")
    tracker.interrupt_open(20.0)
    tracker.write_off(20.0)
    tracker.main_completed()
    tracker.main_answered()
    prompt = tracker.turn_prompt("", "w")
    assert prompt.kind == subagents.RESTART_TURN and prompt.cut == ["?"]
    _main_turn(tracker)
    assert tracker.turn_prompt("", "w") is None
    _ended(tracker, "t-1", "done after all")
    assert "done after all" in tracker.turn_prompt("", "w").text


def test_a_new_turn_of_a_child_being_cut_is_not_cut_for_the_old_one():
    """The old turn's end was never announced: the new one inherited its
    interrupt, was written off without one of its own, and the cut was lost."""
    tracker = subagents.SubAgentTracker()
    tracker.on_turn_started("kid", "t-1")
    tracker.on_item("kid", "t-1", _says("half")["items"][0])
    tracker.interrupt_open(10.0)
    tracker.on_turn_started("kid", "t-2")
    tracker.write_off(10.0)
    assert tracker.open_threads() == {"kid": "t-2"}
    prompt = tracker.retry_prompt("", "w", 0.0)
    assert prompt.cut == ["?"] and "half" in prompt.text


def test_a_repeated_start_of_a_written_off_turn_opens_nothing():
    tracker = _cut_kid()
    tracker.on_turn_started("kid", "t-1")
    assert tracker.open_threads() == {}
    assert [(fate.state, fate.restarted) for fate in tracker.fates()] == [("cut", False)]


def test_results_of_turns_without_ids_do_not_replace_each_other():
    tracker = subagents.SubAgentTracker()
    for text in ("first result", "second result"):
        tracker.on_turn_started("kid", "")
        tracker.on_turn_completed("kid", _says(text))
    assert [fate.answer for fate in tracker.fates()] == ["first result", "second result"]


@pytest.mark.parametrize("cut", [False, True])
def test_a_result_left_out_of_a_full_prompt_is_the_callers(cut):
    """The children ended inside a dropped main turn, so none was ever late;
    the resend had no room for the last ones, and the caller's account did not
    list them. Of a cut the news went without its message."""
    tracker = subagents.SubAgentTracker()
    tracker.main_started()
    count = subagents.PROMPT_CHARS // subagents.ANSWER_CHARS + 2
    for n in range(count):
        tracker.on_turn_started(f"th-{n}", f"t-{n}")
        said = _says(f"result {n} " + "x" * subagents.ANSWER_CHARS)
        if cut:
            tracker.on_item(f"th-{n}", f"t-{n}", said["items"][0])
        else:
            tracker.on_turn_completed(f"th-{n}", {"id": f"t-{n}", **said})
    if cut:
        tracker.interrupt_open(10.0)
        tracker.write_off(10.0)
    tracker.main_completed()
    prompt = tracker.retry_prompt("", "w", 0.0)
    omitted = prompt.text.count("(omitted: one prompt quotes at most")
    assert omitted >= 2
    _main_turn(tracker)
    unread = [fate for fate in tracker.fates() if fate.answer]
    assert [fate.thread_id for fate in unread] == [
        f"th-{n}" for n in range(count - omitted, count)]
    assert all((fate.told, fate.told_part, fate.late) == (cut, cut, False)
               for fate in unread)
    block = subagents.render_block(tracker.fates(), "", "w")
    assert block.count("  > result ") == omitted
    assert block.count("which the main thread was not sent:" if cut else
                       "ended inside an earlier main turn, UNREAD"
                       ) == omitted
    assert tracker.turn_prompt("", "w").kind == subagents.DONE_TURN


def test_a_child_written_off_before_its_first_turn_was_announced_is_not_cut_twice():
    tracker = subagents.SubAgentTracker()
    tracker.on_record({"type": "subAgentActivity", "kind": "started",
                       "agentThreadId": "kid", "agentPath": "/root/kid"})
    tracker.interrupt_open(10.0)
    tracker.write_off(10.0)
    assert tracker.retry_prompt("", "w", 0.0).cut == ["/root/kid"]
    tracker.on_turn_started("kid", "t-1")
    prompt = tracker.retry_prompt("", "w", 0.0)
    assert prompt.cut == [] and "still running: /root/kid" in prompt.text


def test_a_child_late_after_the_windows_drain_gets_a_drain_of_its_own():
    """A later main turn left it running past the window: it inherited the end
    of the drain before it, and was written off before its interrupt was sent.
    What it spawns shares its drain, also when that has passed."""
    tracker = subagents.SubAgentTracker()
    tracker.main_started()
    tracker.on_turn_started("kid", "t-1")
    tracker.main_completed()
    tracker.open_window(100.0)
    assert tracker.interrupt_overdue(100.0, 110.0) == {"kid": "t-1"}
    tracker.write_off(110.0)
    tracker.main_started()
    tracker.on_turn_started("new", "t-2")
    tracker.main_completed()
    assert tracker.interrupt_overdue(200.0, 210.0) == {"new": "t-2"}
    tracker.write_off(200.0)
    assert tracker.open_threads() == {"new": "t-2"} and tracker.next_due() == 210.0
    for now, name in ((205.0, "grand"), (212.0, "last")):
        tracker.on_turn_started(name, f"t-{name}")
        assert tracker.interrupt_overdue(now, now + 10.0) == {name: f"t-{name}"}
        assert tracker.next_due() == 210.0
    tracker.write_off(212.0)
    assert tracker.open_threads() == {}


class _SpawningServer:
    """Every message is one more child, `step` seconds after the last: each
    interrupted child leaves another behind."""
    finished = False

    def __init__(self, clock, step):
        self.clock, self.step, self.late, self.interrupts = clock, step, [], 0

    def pump(self, deadline, on_event):
        if deadline < self.clock.now:
            self.late.append(deadline)
        self.clock.now += self.step
        assert self.clock.now < 10_000, "the drain has no end"
        on_event({"method": protocol.N_TURN_STARTED, "params": {
            "threadId": f"th-{self.clock.now}", "turn": {"id": f"t-{self.clock.now}"}}})

    def send_request(self, method, params=None):
        self.interrupts += 1


@pytest.fixture
def frozen(monkeypatch):
    """`subagent_wait`'s clock, moved by the test alone."""
    clock = SimpleNamespace(now=1000.0, strftime=time.strftime)
    clock.monotonic = lambda: clock.now
    monkeypatch.setattr(subagent_wait, "time", clock)
    return clock


def _late_child(window):
    runner = TurnRunner()
    runner.outcome.thread_id = "th-main"
    runner.subs.on_turn_started("th-kid", "t-kid")
    runner.subs.open_window(window)
    runner.done = True
    return runner, subagent_wait.SubAgentWait(log=lambda message: None, name="w")


@pytest.mark.parametrize("wait_for_it", ["idle", "held", "settle"])
def test_an_interrupt_drain_has_one_ceiling_whatever_its_children_spawn(
        frozen, wait_for_it):
    """Each child seen past the deadline got `SUB_AGENT_INTERRUPT_S` of its
    own, so children spawning children kept the drain open without end. In
    "settle" they never did (`_cut_open` has one end for them all): an
    invariant, held beside the two that broke."""
    runner, wait = _late_child(frozen.now)
    server = _SpawningServer(frozen, 3.0)
    if wait_for_it == "idle":
        assert subagent_wait._pump_idle_main(server, runner, wait)
    elif wait_for_it == "held":
        # The drain, then `DRAIN_QUEUED_S` of reading: one message here.
        assert subagent_wait.ready_for_resend(server, runner, wait, 1800.0)
    else:
        subagent_wait.settle_sub_agents(server, runner, wait)
    spent = frozen.now - 1000.0
    assert spent <= subagents.SUB_AGENT_INTERRUPT_S + 2 * server.step
    assert server.late == []  # nothing was waited for past its end
    assert runner.subs.open_threads() == {}
    # Every child but one opened by the very last message was told to stop.
    assert server.interrupts >= spent / server.step


def test_only_a_running_main_turn_is_bounded_by_the_turns_timeout(frozen):
    """With nothing but an interrupt to wait for, the wait polled a deadline
    already past until the child was written off: a busy loop."""
    runner, wait = _late_child(frozen.now)
    asked = []

    class Silent:
        finished = False

        def pump(self, deadline, on_event):
            asked.append(deadline - frozen.now)
            frozen.now = max(frozen.now, deadline) + 0.001
            raise TimeoutError

        def send_request(self, method, params=None):
            pass

    assert subagent_wait.ready_for_resend(Silent(), runner, wait, 1.0)
    assert asked[0] == pytest.approx(subagents.SUB_AGENT_INTERRUPT_S)
    assert len(asked) == 2  # that wait, and the look at what is queued


@pytest.mark.parametrize("dead", [True, False])
def test_a_log_that_cannot_be_written_leaves_no_child_marked_as_running(
        frozen, dead):
    """The line about the interrupts came before the marks and the interrupts
    themselves; when it failed, the next prompt named a dead server's
    children as running."""
    runner, wait = _late_child(frozen.now + 600.0)
    sent = []

    def full(message):
        raise OSError("no space left on device")

    wait.log = full
    server = SimpleNamespace(finished=dead, send_request=lambda *args: sent.append(args))
    subagent_wait.settle_sub_agents(server, runner, wait)
    assert len(sent) == (0 if dead else 1)
    assert [fate.state for fate in runner.sub_agents.late] == ["cut"]
    text = runner.subs.retry_prompt("", "w", frozen.now).text
    assert "### Interrupted" in text and "still running" not in text


def test_a_childs_result_is_repeated_until_a_resend_completes(
        tmp_path, held_turn):
    """The resend that carried the result is dropped too: whether the main
    thread read it is unknown, so the next one carries it again."""
    outcome = held_turn("held-twice", arrives=KID_ENDED)
    assert outcome.status == "completed" and outcome.service_retries == 2
    starts = wire.turn_starts(tmp_path)
    assert len(starts) == 3
    assert all("the kid's result" in _asked(start) for start in starts[1:])
    assert _fates(outcome) == [("/root/kid", "finished", ["kid.py"], True)]


def test_a_quoted_result_survives_its_childs_next_turn_and_another_drop(
        tmp_path, held_turn):
    """Finished, quoted, restarted, dropped again: the child's new turn erased
    the result no completed turn had read. The resend after it quotes it once
    more, beside the child running again; the turn about the child then
    carries the second result alone."""
    outcome = held_turn("held-again", arrives=KID_ENDED)
    assert (outcome.status, outcome.error) == ("completed", "")
    assert outcome.service_retries == 2 and len(held_turn.servers) == 1
    starts = [_asked(start) for start in wire.turn_starts(tmp_path)]
    assert len(starts) == 4
    assert "the kid's result" in starts[1] and "still running" not in starts[1]
    assert "### Finished: /root/kid (it was given another turn since)" in starts[2]
    assert "the kid's result" in starts[2]
    assert "still running: /root/kid" in starts[2]
    assert "a second result" in starts[3] and "the kid's result" not in starts[3]
    assert _interrupts(tmp_path) == []
    assert _fates(outcome) == [("/root/kid", "finished", ["kid.py"], True)]


def test_a_child_ending_inside_a_main_turn_of_its_own_is_owed(tmp_path, held_turn):
    """The main thread woke by itself in the pause, and the child ended inside
    that turn. It completed, so the result was taken as read, though what
    answers the task is the resend, and its text said nothing of the child."""
    outcome = held_turn("held-wakes-first", arrives=_turn_event(
        protocol.N_TURN_COMPLETED, "t-self"))
    assert outcome.status == "completed" and len(held_turn.servers) == 1
    starts = wire.turn_starts(tmp_path)
    assert len(starts) == 2 and "the kid's result" in _asked(starts[1])
    assert _fates(outcome) == [("/root/kid", "finished", ["kid.py"], True)]


def test_a_failed_log_line_does_not_name_a_dead_servers_child_as_running(
        tmp_path, monkeypatch, held_turn):
    real = subagent_wait.SubAgentWait.log_line

    def log_line(wait, phase, **fields):
        if phase == events.SUB_AGENTS_CUT:
            raise OSError("no space left on device")
        real(wait, phase, **fields)

    monkeypatch.setattr(subagent_wait.SubAgentWait, "log_line", log_line)
    outcome = held_turn("held-die")
    assert outcome.status == "completed" and len(held_turn.servers) == 2
    asked = _asked(wire.turn_starts(tmp_path)[1])
    assert "### Interrupted: /root/b" in asked and "still running" not in asked


def test_the_last_failed_resend_cuts_the_held_child(tmp_path, held_turn):
    """Every resend is dropped: the retry limit holds on the held server too,
    and nothing is held after the last one."""
    outcome = held_turn("held-always")
    assert outcome.status == "failed" and "stream disconnected" in outcome.error
    assert outcome.service_retries == turn.MAX_SERVICE_RETRIES
    assert service.retried_note(turn.MAX_SERVICE_RETRIES) in outcome.error
    assert len(wire.turn_starts(tmp_path)) == turn.MAX_SERVICE_RETRIES + 1
    assert len(held_turn.servers) == 1
    assert _interrupts(tmp_path) == KID_INTERRUPTED
    assert _fates(outcome) == [("/root/kid", "cut", ["kid.py"], False)]


def test_a_resend_refused_for_good_cuts_the_held_child_at_once(
        tmp_path, held_turn):
    """A usage limit on the resend will not be retried: no second pause."""
    outcome = held_turn("held-limit")
    assert outcome.error_kind == "usageLimitExceeded"
    assert outcome.service_retries == 1 and len(wire.turn_starts(tmp_path)) == 2
    assert len(held_turn.servers) == 1
    assert _interrupts(tmp_path) == KID_INTERRUPTED
    assert [fate.path for fate in outcome.sub_agents.cut] == ["/root/kid"]


def test_an_unreachable_api_gives_up_the_held_server(tmp_path, held_turn):
    """The reachability check applies to the held server as well: both slots
    are spent on it, nothing is resent, and the child is cut and named."""
    checked = []
    outcome = held_turn("held-always",
                        reachable=lambda: checked.append(True))
    assert len(checked) == turn.MAX_SERVICE_RETRIES
    assert outcome.status == "failed" and outcome.service_retries == 0
    assert len(wire.turn_starts(tmp_path)) == 1 and len(held_turn.servers) == 1
    assert _interrupts(tmp_path) == KID_INTERRUPTED
    assert _fates(outcome) == [("/root/kid", "cut", ["kid.py"], False)]


def test_a_held_server_that_dies_leaves_the_resend_to_a_fresh_one(
        tmp_path, held_turn):
    """The rest of the pause is slept, the thread is resumed on a fresh server
    as for any drop, and the resend still says what the children came to: one
    had finished, the other died with the server."""
    slept = []
    outcome = held_turn("held-die", pauses=(60.0, 180.0), sleep=slept.append)
    assert outcome.status == "completed" and outcome.service_retries == 1
    assert len(slept) == 1 and 0 < slept[0] <= 60.0 + 1e-6
    assert len(held_turn.servers) == 2
    resumed = _sent(tmp_path, "thread/resume")
    assert [message["params"]["threadId"] for message in resumed] == ["th-fake"]
    asked = _asked(wire.turn_starts(tmp_path)[1])
    assert "A's result" in asked and "### Interrupted: /root/b" in asked
    assert _interrupts(tmp_path) == []
    assert _fates(outcome) == [("/root/a", "finished", ["a.py"], True),
                               ("/root/b", "cut", ["b.py"], True)]


def _second_start_fails(monkeypatch, error):
    """From here on only the first app-server can be started."""
    real, starts = appserver.spawn, []

    def spawn(*args, **kwargs):
        starts.append(1)
        if len(starts) > 1:
            raise error
        return real(*args, **kwargs)

    monkeypatch.setattr(appserver, "spawn", spawn)


@pytest.mark.parametrize("error", [
    OSError("no more processes"), SystemExit("codex CLI not found on PATH")])
def test_a_resend_whose_server_does_not_start_still_hands_over_the_children(
        tmp_path, monkeypatch, held_turn, error):
    """The exception left the whole call: the caller got no result at all, and
    what the children had found was gone."""
    _second_start_fails(monkeypatch, error)
    outcome = held_turn("held-die")
    assert outcome.status == "failed" and str(error) in outcome.error
    assert outcome.thread_id == "th-fake" and len(held_turn.servers) == 1
    assert _fates(outcome) == [("/root/a", "finished", ["a.py"], False),
                               ("/root/b", "cut", ["b.py"], False)]
    # The main thread never answered, so the account is not under an answer.
    assert "> A's result" in outcome.sub_agents.block and outcome.text == ""
    assert outcome.file_changes == 2
    trace = AgentStore("w").last_turn()
    assert trace.ended and trace.status == "failed"
    assert trace.cut_sub_agents == ("/root/b",)


def test_a_follow_up_whose_server_does_not_start_keeps_the_first_answer(
        tmp_path, monkeypatch, servers):
    _second_start_fails(monkeypatch, OSError("no more processes"))
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "partial",
                                 expect="^## Coverage")
    assert "no more processes" in outcome.error
    assert "## Findings\n1. one thing" in outcome.text


def test_a_first_server_that_does_not_start_is_raised(tmp_path, monkeypatch):
    """No earlier attempt, nothing to hand over: the caller hears the cause."""
    def refuse(*args, **kwargs):
        raise OSError("no more processes")

    monkeypatch.setattr(appserver, "spawn", refuse)
    with pytest.raises(OSError, match="no more processes"):
        wire.run_fake_turn(tmp_path, monkeypatch, "ok")


@pytest.mark.parametrize("scenario", ["held-refuse", "held-exit", "held-silent"])
def test_a_held_server_that_does_not_take_the_resend_is_replaced(
        tmp_path, monkeypatch, held_turn, scenario):
    """Rejected, dead after the last look at it, or silent for the request's
    whole bound: the turn failed for good though a fresh server would have
    taken it. The held server is stopped BEFORE the thread is resumed on the
    fresh one — a silent one may have taken the turn. No retry slot is spent."""
    real_poll, real_spawn = turn.enforce_deadlines, appserver.spawn
    alive = []

    def poll(*args):
        if (scenario == "held-silent" and not held_turn.clock.skipped
                and len(wire.turn_starts(tmp_path)) == 2):
            held_turn.clock.skip(protocol.STARTUP_TIMEOUT_S)
        real_poll(*args)

    def spawn(*args, **kwargs):
        alive.append([server.poll() is None for server in held_turn.servers])
        return real_spawn(*args, **kwargs)

    monkeypatch.setattr(turn, "enforce_deadlines", poll)
    monkeypatch.setattr(appserver, "spawn", spawn)
    outcome = held_turn(scenario)
    assert (outcome.status, outcome.error) == ("completed", "")
    assert outcome.service_retries == 1
    assert alive == [[], [False]]
    starts = wire.turn_starts(tmp_path)
    assert len(starts) == 3 and len(_sent(tmp_path, "thread/resume")) == 1
    assert "still running: /root/kid" in _asked(starts[1])
    asked = _asked(starts[2])
    assert asked.startswith(turn.SERVICE_RETRY_PROMPT)
    assert "### Interrupted: /root/kid" in asked and "still running" not in asked
    assert _fates(outcome) == [("/root/kid", "cut", ["kid.py"], True)]
    assert AgentStore("w").last_turn().cut_sub_agents == ("/root/kid",)


def test_a_main_turn_that_starts_by_itself_is_waited_out_before_the_resend(
        tmp_path, monkeypatch, held_turn):
    """The child's end wakes the main thread, whose turn is still open when
    the reachability check is over. It was dropped unread, and the resend sent
    a second `turn/start` into it. The stand-in ends that turn only once the
    wrapper is seen waiting for it."""
    real = subagent_wait._pump_held

    def pump(server, attempt, deadline):
        if attempt.subs.main_running and deadline > held_turn.clock.monotonic():
            assert len(wire.turn_starts(tmp_path)) == 1
            (tmp_path / "checked").touch()
        return real(server, attempt, deadline)

    monkeypatch.setattr(subagent_wait, "_pump_held", pump)
    outcome = held_turn("held-wakes", arrives=_turn_event(
        protocol.N_TURN_STARTED, "t-self"))
    assert (tmp_path / "checked").exists()
    assert outcome.status == "completed" and len(held_turn.servers) == 1
    starts = wire.turn_starts(tmp_path)
    assert len(starts) == 2
    # Still the resend: "noted" answers the child, not the task; and the child
    # ended before that turn, so nothing says it was read.
    assert _asked(starts[1]).startswith(turn.SERVICE_RETRY_PROMPT)
    assert "the kid's result" in _asked(starts[1])
    assert outcome.message_text.startswith("## Findings\nsaw: ")


def test_a_main_turn_in_the_pause_is_tracked_but_the_verdict_stays_the_drop():
    """Its answer is kept for a resend that says nothing, but as the attempt's
    verdict it would end the retries with half a task."""
    runner = TurnRunner()
    runner.outcome.thread_id = "th-main"

    def main_turn(turn_id, text, status, **fields):
        yield _event(protocol.N_TURN_STARTED, {"threadId": "th-main", "turn": {"id": turn_id}})
        yield _event(protocol.N_ITEM_COMPLETED, {
            "threadId": "th-main", "turnId": turn_id,
            "item": {"type": "agentMessage", "phase": "final_answer", "text": text}})
        yield _event(protocol.N_TURN_COMPLETED, {"threadId": "th-main", "turn": {
            "id": turn_id, "status": status, **fields}})

    for message in main_turn("t-1", "half", "failed", error=LOGGED_DROP["params"]["error"]):
        runner.on_event(message)
    verdict = runner.main_verdict()
    assert turn._service_drop(runner.outcome) and not runner.subs.main_running
    running = []
    for message in main_turn("t-2", "noted", "completed"):
        runner.on_held_event(message)
        running.append(runner.subs.main_running)
        assert runner.main_verdict() == verdict and turn._service_drop(runner.outcome)
    assert running == [True, True, False] and runner.outcome.text == "noted"


def test_a_main_turn_of_its_own_that_never_ends_gives_up_the_held_server(
        tmp_path, monkeypatch, held_turn):
    real = subagent_wait._pump_held

    def pump(server, attempt, deadline):
        if attempt.subs.main_running and deadline > held_turn.clock.monotonic():
            held_turn.clock.skip(turn.DEFAULT_TURN_TIMEOUT_S)
        return real(server, attempt, deadline)

    monkeypatch.setattr(subagent_wait, "_pump_held", pump)
    outcome = held_turn("held-wakes-stuck", arrives=_turn_event(
        protocol.N_TURN_STARTED, "t-self"))
    assert outcome.status == "completed" and len(held_turn.servers) == 2
    starts = wire.turn_starts(tmp_path)
    assert len(starts) == 2 and "### Interrupted: /root/kid" in _asked(starts[1])


def test_late_events_of_the_dropped_turn_neither_start_nor_end_another(
        tmp_path, held_turn):
    """The dropped turn's own `turn/started` and `turn/completed` arrive again
    in the pause, before the reply to the resend and after it: read as a new
    turn, they were waited for, and then ended the resend."""
    outcome = held_turn("held-delayed", arrives=KID_ENDED)
    assert (outcome.status, outcome.error) == ("completed", "")
    assert outcome.message_text == "## Findings\nthe resend's own answer"
    assert outcome.service_retries == 1 and len(held_turn.servers) == 1


@pytest.mark.parametrize("scenario", [
    # Its end is read before the reply to `turn/start`, with ours announced or
    # not; after the reply; and it runs on when ours ends, before the reply or
    # after it.
    "held-self-done", "held-self-fail", "held-self-late", "held-self-late-fail",
    "held-self-between", "held-self-after"])
def test_only_the_turn_the_reply_names_answers_the_resend(tmp_path, held_turn, scenario):
    """The main thread started a turn by itself after the last look at the
    server: its answer, or its failure, was taken for the resend's, or the end
    of ours was missed."""
    outcome = held_turn(scenario, arrives=KID_ENDED)
    assert (outcome.status, outcome.error) == ("completed", "")
    assert outcome.message_text == "## Findings\nthe resend's own answer"
    assert outcome.service_retries == 1 and len(held_turn.servers) == 1
    assert len(wire.turn_starts(tmp_path)) == 2
    assert _fates(outcome) == [("/root/kid", "finished", ["kid.py"], True)]


def test_a_network_timeout_with_a_live_child_goes_to_a_fresh_server(
        tmp_path, monkeypatch, network_clock, servers):
    """Its main turn is still open on the server, so the server is not held:
    the child is cut and named to the caller — and to the main thread, in the
    resend's text, which said nothing of it."""
    outcome = wire.run_fake_turn(
        tmp_path, monkeypatch, "network-live-child", timeout=100,
        reachable=lambda: True, sleep=lambda _: None)
    assert outcome.status == "completed" and outcome.service_retries == 1
    assert len(servers) == 2 and len(_sent(tmp_path, "thread/resume")) == 1
    assert _interrupts(tmp_path) == KID_INTERRUPTED
    asked = _asked(wire.turn_starts(tmp_path)[1])
    assert asked.startswith(turn.NETWORK_RETRY_PROMPT)
    assert "### Interrupted: /root/kid" in asked
    assert _fates(outcome) == [("/root/kid", "cut", ["kid.py"], True)]


def test_a_steer_note_queued_in_the_held_pause_goes_out_with_the_resend(
        tmp_path, monkeypatch, held_turn):
    """No main turn is active in the pause, so there is nothing to steer: the
    note stays queued and is the resend's input, once and unmarked."""
    real_pause = turn.pump_pause

    def pause(*args):
        steer.SteerInbox("w").put("mind the cache", "th-fake")
        real_pause(*args)

    monkeypatch.setattr(turn, "pump_pause", pause)
    outcome = held_turn("held-done", arrives=KID_ENDED)
    assert outcome.status == "completed" and outcome.steer_left == []
    assert wire.turn_steers(tmp_path) == []
    assert wire.turn_starts(tmp_path)[1]["params"]["input"][1:] == [
        {"type": "text", "text": "mind the cache"}]


@pytest.mark.parametrize("scenario, repeated", [
    ("held-silent", True), ("held-exit", True), ("held-refuse", False),
    ("held-self-silent", True), ("held-self-exit", True), ("held-self-refused", False)])
def test_a_steer_note_of_a_start_that_was_not_answered_goes_out_marked(
        tmp_path, monkeypatch, held_turn, scenario, repeated):
    """The server may have read it: only its refusal says that it did not. A
    turn the main thread ran by itself meanwhile ("-self-") is no answer to
    the start: taken for one, it ended the resend and the note was deleted."""
    real_pause, real_poll = turn.pump_pause, turn.enforce_deadlines

    def pause(*args):
        steer.SteerInbox("w").put("mind the cache", "th-fake")
        real_pause(*args)

    def poll(*args):
        if (scenario == "held-silent" and not held_turn.clock.skipped
                and len(wire.turn_starts(tmp_path)) == 2):
            held_turn.clock.skip(protocol.STARTUP_TIMEOUT_S)
        real_poll(*args)

    monkeypatch.setattr(turn, "pump_pause", pause)
    monkeypatch.setattr(turn, "enforce_deadlines", poll)
    if scenario == "held-self-silent":
        held_turn.when(_turn_event(protocol.N_TURN_COMPLETED, "t-self"),
                       lambda: held_turn.clock.skip(protocol.STARTUP_TIMEOUT_S))
    outcome = held_turn(scenario, arrives=KID_ENDED if "-self-" in scenario else None)
    assert outcome.status == "completed" and outcome.steer_left == []
    assert outcome.message_text.startswith("## Findings\nsaw: ")
    assert outcome.service_retries == 1 and len(held_turn.servers) == 2
    sent = [start["params"]["input"][1:] for start in wire.turn_starts(tmp_path)]
    again = (steer.REPEAT_PREFIX if repeated else "") + "mind the cache"
    assert sent == [[], [{"type": "text", "text": "mind the cache"}],
                    [{"type": "text", "text": again}]]
    phases = [(line["phase"], line.get("repeat", False)) for line in AgentStore("w").events()
              if line.get("_meta") == events.STEER_META]
    assert phases == ([(events.STEER_UNKNOWN, False)] if repeated else []) + [
        (events.STEER_CARRIED, repeated)]


@pytest.mark.parametrize("error, sent", [
    (appserver.RpcError("turn/start", "no"), ("", "t-old")),
    (TimeoutError("late"), (steer.UNNAMED_TURN, "t-old"))])
def test_a_refused_start_gives_its_notes_their_earlier_marking_back(
        tmp_path, monkeypatch, error, sent):
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    inbox = steer.SteerInbox("w")
    inbox.put("new")
    inbox.put("sent before").write("t-old")
    notes = inbox.pending()
    steer.mark_sending(notes)
    assert [note.sent for note in inbox.pending()] == [steer.UNNAMED_TURN, "t-old"]
    steer.mark_not_carried(notes, error, lambda _line: None)
    assert tuple(note.sent for note in inbox.pending()) == sent


def test_a_main_turn_that_runs_on_after_ours_is_still_running():
    """Ours ended while a turn of the main thread's own was under way: its end
    is ours to report, and the main thread is not idle for a next `turn/start`.
    What the other says later changes nothing."""
    runner = TurnRunner()
    runner.outcome.thread_id = "th-main"

    def tell(method, turn_id, **fields):
        runner.on_event(_event(method, {"threadId": "th-main", "turn": {
            "id": turn_id, **fields}}))

    runner.turn_start_sent()
    runner.turn_start_answered("t-ours")
    tell(protocol.N_TURN_STARTED, "t-own")
    assert not runner.done and runner.active_turn == "t-own"
    tell(protocol.N_TURN_COMPLETED, "t-ours", status="completed")
    assert runner.done and runner.outcome.status == "completed"
    assert runner.subs.main_running and runner.active_turn == "t-own"
    tell(protocol.N_TURN_COMPLETED, "t-own", status="failed", error={"message": "its own"})
    assert runner.done and (runner.outcome.status, runner.outcome.error) == ("completed", "")
    assert not runner.subs.main_running and runner.active_turn == ""


@pytest.mark.parametrize("module, name, calls_before", [
    (turn, "pump_pause", 0),
    (turn, "ready_for_resend", 0),
    # Between the dropped attempt and the one that takes the server over ...
    (turn, "resend_text", 0),
    # ... and in the new one before its request, the second such call.
    (turn, "carried_input", 1),
])
def test_an_operator_interrupt_anywhere_up_to_the_resend_stops_the_held_server(
        tmp_path, monkeypatch, held_turn, module, name, calls_before):
    """Ctrl+C: the child is interrupted and named, the server stopped by the
    wrapper (`servers` checks it), and the turn closes its log entry."""
    real, calls = getattr(module, name), []

    def interrupted(*args):
        calls.append(name)
        if len(calls) > calls_before:
            raise KeyboardInterrupt
        return real(*args)

    monkeypatch.setattr(module, name, interrupted)
    with pytest.raises(KeyboardInterrupt):
        held_turn("held-stuck")
    assert len(held_turn.servers) == 1
    assert _interrupts(tmp_path) == KID_INTERRUPTED
    lines = _sub_agent_lines()
    assert lines[-1]["phase"] == events.SUB_AGENTS_END
    assert [child["path"] for child in lines[-1]["cut"]] == ["/root/kid"]
    assert AgentStore("w").last_turn().ended


@pytest.mark.parametrize("scenario, expect, closes_before", [
    ("sub-agent-fail", "", 0),
    # A follow-up's server, stopped outside the guard over the first turn's.
    ("partial", "^## Coverage", 1),
])
def test_an_operator_interrupt_inside_the_close_does_not_leave_it_half_done(
        tmp_path, monkeypatch, servers, scenario, expect, closes_before):
    """Ctrl+C twice while the server's process is being ended: the guard around
    the turn settled the children and closed again, and a follow-up, outside
    it, was not closed at all. Now the close itself is started over until the
    process is gone (`servers`), and the children are settled once."""
    real, calls = appserver.end_unless_exited, []

    def interrupted(proc):
        calls.append(proc)
        if closes_before < len(calls) <= closes_before + 2:
            raise KeyboardInterrupt
        real(proc)

    monkeypatch.setattr(appserver, "end_unless_exited", interrupted)
    with pytest.raises(KeyboardInterrupt):
        wire.run_fake_turn(tmp_path, monkeypatch, scenario, expect=expect)
    assert len(servers) == closes_before + 1
    assert calls == servers[:-1] + [servers[-1]] * 3
    ends = [line for line in _sub_agent_lines()
            if line["phase"] == events.SUB_AGENTS_END]
    assert len(ends) == (1 if scenario == "sub-agent-fail" else 0)
    assert AgentStore("w").last_turn().ended


@pytest.mark.parametrize("before, errors, raised", [
    ("", [OSError], OSError),
    ("", [KeyboardInterrupt, OSError], KeyboardInterrupt),
    ("the turn", [OSError], KeyboardInterrupt),
    ("the drain", [OSError], KeyboardInterrupt),
])
def test_a_close_that_fails_is_tried_again_and_does_not_hide_a_ctrl_c(
        tmp_path, monkeypatch, servers, before, errors, raised):
    """The session was given up with the server still running (`servers` checks
    that it is not), and the error replaced a Ctrl+C from inside the close,
    or from the turn or the drain `before` it."""
    real, left = turn.AppServer.close, list(errors)

    def close(server):
        if left:
            raise left.pop(0)("the close failed")
        real(server)

    def interrupted(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(turn.AppServer, "close", close)
    if before == "the turn":
        monkeypatch.setattr(turn, "await_main_and_sub_agents", interrupted)
    elif before == "the drain":
        monkeypatch.setattr(TurnRunner, "on_sub_agent_event", interrupted)
    with pytest.raises(raised):
        wire.run_fake_turn(tmp_path, monkeypatch, "sub-agent-fail")
    assert left == [] and len(servers) == 1
    assert AgentStore("w").last_turn().ended


def test_a_follow_up_s_close_that_fails_is_tried_again(tmp_path, monkeypatch, servers):
    """Its server was outside the guard over the first turn's: one failed close
    left it running (`servers` checks that it is not)."""
    real, calls = turn.AppServer.close, []

    def close(server):
        calls.append(server)
        if len(calls) == 2:
            raise OSError("the close failed")
        real(server)

    monkeypatch.setattr(turn.AppServer, "close", close)
    with pytest.raises(OSError, match="the close failed"):
        wire.run_fake_turn(tmp_path, monkeypatch, "partial", expect="^## Coverage")
    assert len(servers) == 2 and calls[1] is calls[2] and len(calls) == 3
    assert AgentStore("w").last_turn().ended


def test_an_operator_interrupt_in_the_drain_still_names_the_child(
        tmp_path, monkeypatch, servers):
    """The second Ctrl+C lands while the interrupted child is waited for."""
    def interrupted(runner, message):
        raise KeyboardInterrupt

    monkeypatch.setattr(TurnRunner, "on_sub_agent_event", interrupted)
    with pytest.raises(KeyboardInterrupt):
        wire.run_fake_turn(tmp_path, monkeypatch, "sub-agent-fail")
    line = _sub_agent_lines()[-1]
    assert line["phase"] == events.SUB_AGENTS_END
    assert [child["path"] for child in line["cut"]] == ["/root/kid"]


def test_a_marker_the_stand_in_waits_for_in_vain_fails_the_test(
        tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_MARKER_WAIT_S", "0")  # expired from the start
    monkeypatch.setattr(turn, "SERVICE_RETRY_PAUSES_S", (0.0, 0.0))
    with pytest.raises(AssertionError, match="in vain for the marker 'checking'"):
        # The check returns once the stand-in has given up.
        wire.run_fake_turn(
            tmp_path, monkeypatch, "held-check",
            reachable=lambda: _until((tmp_path / "marker_never_came.txt").exists))


def _until(condition):
    deadline = time.monotonic() + 30.0
    while not condition():
        assert time.monotonic() < deadline, "never happened"
        time.sleep(0.005)
    return True


def test_an_unreachable_api_spends_the_slot_without_resending(tmp_path,
                                                              monkeypatch):
    """With no route to OpenAI the attempt is not made at all (user decision
    2026-09-13): the pauses still pass and the checks still happen, but the
    turn is never resent and the refusal says why."""
    slept, checked = [], []

    def down():
        checked.append(False)
        return False

    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "drop-always",
                             sleep=slept.append, reachable=down)

    assert outcome.status == "failed"
    assert outcome.service_retries == 0
    assert len(wire.turn_starts(tmp_path)) == 1
    assert slept == list(turn.SERVICE_RETRY_PAUSES_S)
    assert len(checked) == turn.MAX_SERVICE_RETRIES
    assert "stream disconnected" in outcome.error
    assert f"service unreachable after {turn.MAX_SERVICE_RETRIES} check(s)" \
        in outcome.error
    trace = AgentStore("w").last_turn()
    assert trace is not None and trace.ended and trace.retries == 0


def test_a_service_that_keeps_dropping_stops_at_the_limit(tmp_path, monkeypatch):
    """Two retries and no more: each one resends the whole thread (1.2-1.7M
    input tokens on a worker), so an outage outliving them has to reach the
    operator as the failure it is."""
    slept = []
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "drop-always",
                             sleep=slept.append, reachable=lambda: True)

    assert outcome.status == "failed"
    assert outcome.service_retries == turn.MAX_SERVICE_RETRIES == 2
    assert len(wire.turn_starts(tmp_path)) == turn.MAX_SERVICE_RETRIES + 1
    assert slept == list(turn.SERVICE_RETRY_PAUSES_S)
    assert service.retried_note(turn.MAX_SERVICE_RETRIES) in outcome.error
    # Each attempt ran the same command and made the same edit, and the caller
    # is owed the whole of what its agent did...
    assert outcome.commands == turn.MAX_SERVICE_RETRIES + 1
    assert outcome.file_changes == turn.MAX_SERVICE_RETRIES + 1
    # ...but not three times the bill: every attempt reported the same running
    # thread total, because that is what the number means.
    assert outcome.input_tokens == 400578
    assert outcome.output_tokens == 2869


def test_a_resend_that_fails_for_another_reason_still_names_the_retry(
        tmp_path, monkeypatch):
    """The error message is the half of the outcome that gets pasted into a
    report. A turn dropped, resent, and then refused for an unrelated reason
    has spent minutes and a whole thread on the wire, and the first draft said
    so only when the SECOND failure happened to be a drop too."""
    slept = []
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "drop-then-refuse",
                             sleep=slept.append, reachable=lambda: True)

    assert outcome.status == "failed"
    assert outcome.error_kind == "usageLimitExceeded"
    assert "usage limit" in outcome.error
    assert service.retried_note(1) in outcome.error
    assert outcome.service_retries == 1
    # And the second failure is not a drop, so the second slot goes unused.
    assert len(wire.turn_starts(tmp_path)) == 2
    assert slept == [turn.SERVICE_RETRY_PAUSES_S[0]]


def test_a_failure_that_is_not_the_services_is_never_resent(tmp_path, monkeypatch):
    """A usage limit is the loudest of these: it fails a turn exactly like an
    outage does, answers identically a minute later, and a resend of the thread
    is the most expensive thing this script can do."""
    slept, checked = [], []
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "refuse",
                             sleep=slept.append,
                             reachable=lambda: checked.append(True) or True)

    assert outcome.status == "failed"
    assert outcome.error_kind == "usageLimitExceeded"
    assert outcome.service_retries == 0
    assert (slept, checked) == ([], [])
    assert len(wire.turn_starts(tmp_path)) == 1
    # Nothing was appended to the message either: a turn nobody retried must
    # not be explained as one that was.
    assert "retried" not in outcome.error and "unreachable" not in outcome.error


def test_the_summary_line_owns_up_to_a_retried_turn(capsys):
    """The caller sees one summary line and the answer. Without this the retry
    is invisible from there: minutes of wall-clock and a second attempt's
    numbers, reported as an ordinary turn that simply took longer."""
    cli.print_outcome("w", TurnOutcome(status="completed", text="done",
                                       service_retries=2), quiet=False)
    assert service.retried_note(2) in capsys.readouterr().out
    cli.print_outcome("w", TurnOutcome(status="completed", text="done"),
                      quiet=False)
    assert "retried" not in capsys.readouterr().out


def test_a_turn_waiting_between_attempts_is_still_running(tmp_path, monkeypatch,
                                                          capsys):
    """A dropped attempt writes its own failed `turn/completed`, and the log is
    then silent for the length of the pause. Left standing, that verdict would
    have `status` report the turn as finished-and-failed while its next attempt
    was running — and the closing line, the one thing that really ends a turn,
    is written once, after the last attempt."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    Registry().put(AgentRecord(name="busy", thread_id="th-1",
                               sandbox="workspace-write"))
    lines = [
        {"_meta": events.TURN_META, "name": "busy", "prompt": "p",
         "at": "2026-09-13 10:00:00", "timeout": 600.0},
        {"method": protocol.N_ITEM_COMPLETED, "params": {"item": {
            "type": "commandExecution", "command": "git diff --stat"}}},
        LOGGED_DROP,
        _event(protocol.N_TURN_COMPLETED, {"turn": {
            "status": "failed", "error": LOGGED_DROP["params"]["error"]}}),
        {"_meta": events.RETRY_META, "name": "busy", "attempt": 1, "of": 2,
         "reason": "other", "paused_s": 60.0, "waiting": True,
         "at": "2026-09-13 10:00:30"},
        {"_meta": events.RETRY_META, "name": "busy", "attempt": 1, "of": 2,
         "reason": "other", "paused_s": 60.0, "reachable": True,
         "at": "2026-09-13 10:01:30"},
    ]
    busy = AgentStore("busy")
    busy.append_events(lines)

    trace = busy.last_turn()
    assert trace is not None
    assert not trace.ended and trace.retries == 1
    cli.cmd_status(cli.build_parser().parse_args(["status", "busy"]))
    printed = capsys.readouterr().out
    assert "RUNNING since 2026-09-13 10:00:00" in printed
    assert service.retried_note(1) in printed

    # The variants below each get a log of their own: appended to the one
    # above, they would be judged as part of the same turn.
    #
    # The waiting line alone — the state that lasts for minutes — already
    # reopens the turn, and counts no resend because none has been made.
    waiting_only = AgentStore("waiting-only")
    waiting_only.append_events(lines[:-1])
    trace = waiting_only.last_turn()
    assert not trace.ended and trace.retries == 0

    # A slot the reachability check refused is not a resend either: nothing was
    # sent and the agent redid no work.
    refused = AgentStore("refused")
    refused.append_events(lines[:-1] + [{**lines[-1], "reachable": False}])
    assert refused.last_turn().retries == 0


def test_the_reachability_probe_believes_any_http_answer(monkeypatch):
    """Unauthenticated on purpose: a 401 or a 405 proves the machine can reach
    OpenAI, which is the whole question — whether this account may run the
    model is what the resent turn itself is about to find out. A 5xx is the one
    status that means "cannot serve", and everything below HTTP is a plain no."""

    class _Reply:
        def __init__(self, status):
            self.status = status

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def answering(status):
        return lambda request, timeout=None: _Reply(status)

    def refusing(error):
        def open_it(request, timeout=None):
            raise error
        return open_it

    for status in (200, 401, 405):
        monkeypatch.setattr(service.urllib.request, "urlopen", answering(status))
        assert service.api_reachable() is True
    monkeypatch.setattr(service.urllib.request, "urlopen", answering(503))
    assert service.api_reachable() is False
    for code in (401, 405):
        monkeypatch.setattr(service.urllib.request, "urlopen", refusing(
            urllib.error.HTTPError(service.API_PROBE_URL, code, "no", {}, None)))
        assert service.api_reachable() is True
    monkeypatch.setattr(service.urllib.request, "urlopen", refusing(
        urllib.error.HTTPError(service.API_PROBE_URL, 502, "no", {}, None)))
    assert service.api_reachable() is False
    for broken in (urllib.error.URLError("name resolution failed"),
                   TimeoutError("timed out"), OSError("connection refused"),
                   http.client.BadStatusLine("not HTTP")):
        monkeypatch.setattr(service.urllib.request, "urlopen", refusing(broken))
        assert service.api_reachable() is False


def test_a_probe_that_outlasts_its_timeout_is_a_no(monkeypatch):
    """`urlopen` does answer, only later: the "no" can come from the probe's
    own bound alone."""
    entered, release, answered = (threading.Event() for _ in range(3))

    def urlopen(request, timeout=None):
        entered.set()
        release.wait(60)
        answered.set()
        raise urllib.error.HTTPError(service.API_PROBE_URL, 405, "no", {}, None)

    monkeypatch.setattr(service.urllib.request, "urlopen", urlopen)
    try:
        assert service.api_reachable(timeout=0.5) is False
        assert entered.wait(30) and not answered.is_set()
    finally:
        release.set()
    assert answered.wait(30)
    assert service.api_reachable(timeout=30) is True


def test_a_probe_that_cannot_be_started_is_a_no(monkeypatch):
    """The exception left the retry loop, and with it went the outcome."""
    class NoThread(threading.Thread):
        def start(self):
            raise RuntimeError("can't start new thread")

    monkeypatch.setattr(service, "threading", SimpleNamespace(Thread=NoThread))
    assert service.api_reachable() is False


def test_the_reachability_probe_is_bounded_on_a_real_socket(monkeypatch):
    """A server that drips a header answers every read in time, so a timeout
    per socket operation never passes. The probe's clock runs out once the
    drips are seen to come, however late that is; each read has 30 s."""
    monkeypatch.setenv("no_proxy", "*")
    DRIPS = 200
    stop, dripped, asked = threading.Event(), [], []
    monkeypatch.setattr(service, "time", SimpleNamespace(
        monotonic=lambda: 1000.0 if len(dripped) >= 3 else 0.0))
    listener = socket.create_server(("127.0.0.1", 0))

    def drip():
        client, _ = listener.accept()
        with client:
            try:
                asked.append(client.recv(65536))
                client.sendall(b"HTTP/1.1 200 OK\r\nX-Slow: ")
                for _ in range(DRIPS):  # 20 s, then the answer is complete
                    client.sendall(b"x")
                    dripped.append(1)
                    if stop.wait(0.1):
                        return
                client.sendall(b"\r\nContent-Length: 0\r\n\r\n")
            except OSError:
                pass

    server = threading.Thread(target=drip, daemon=True)
    server.start()
    try:
        url = f"http://127.0.0.1:{listener.getsockname()[1]}/"
        assert service.api_reachable(url, timeout=30.0) is False
        assert asked[0].startswith(b"GET / ") and 3 <= len(dripped) < DRIPS
    finally:
        stop.set()
        listener.close()
        server.join(10)


# --- registry -------------------------------------------------------------


def _write_one(index: int) -> None:
    """One registry writer, at module level so `spawn` can pickle it.

    `cwd` carries the CHILD's view of `state_dir()`, which is the only way the
    parent can tell an honoured environment override from a lucky one.
    """
    Registry().put(AgentRecord(name=f"racer{index}", thread_id=f"t{index}",
                               cwd=str(paths.state_dir())))


def test_parallel_writers_all_survive_in_the_registry(tmp_path, monkeypatch):
    """Running agents in parallel is the point, and they all finish by writing
    here; an unlocked read-modify-write silently drops all but one of them."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    context = mp.get_context("spawn")
    workers = [context.Process(target=_write_one, args=(i,)) for i in range(WRITERS)]
    try:
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=60)
    finally:
        # Non-daemon children: a writer left alive would hang the interpreter
        # at exit long after this test reported its failure.
        for worker in workers:
            if worker.is_alive():
                worker.terminate()

    assert [worker.exitcode for worker in workers] == [0] * WRITERS
    stored = Registry().load()
    assert sorted(stored) == sorted(f"racer{i}" for i in range(WRITERS))
    assert all(stored[f"racer{i}"].thread_id == f"t{i}" for i in range(WRITERS))
    assert all(record.cwd == str(tmp_path) for record in stored.values())


def test_the_environment_override_reaches_a_spawned_child(tmp_path, monkeypatch):
    """A fresh interpreter must resolve the state directory the same way, or
    the parallel test above would be writing to the real registry while
    claiming to be isolated."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    worker = mp.get_context("spawn").Process(target=_write_one, args=(0,))
    try:
        worker.start()
        worker.join(timeout=60)
    finally:
        if worker.is_alive():
            worker.terminate()
    assert worker.exitcode == 0
    stored = Registry().load()
    assert stored["racer0"].cwd == str(tmp_path)


def test_registry_round_trips_a_record(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    registry = Registry()
    registry.put(AgentRecord(name="rev", thread_id="abc", sandbox="read-only",
                             turns=3))
    stored = registry.get("rev")
    assert stored is not None
    assert (stored.thread_id, stored.sandbox, stored.turns) == ("abc", "read-only", 3)
    assert registry.drop("rev") is True
    assert registry.get("rev") is None


def test_an_unreadable_registry_is_an_error_not_an_empty_one(tmp_path, monkeypatch):
    """"Missing" and "unreadable" as one answer meant silent mass deletion: the
    failed read returned {}, the caller added its own record and wrote back a
    registry containing only itself."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    registry = Registry()
    registry.path.parent.mkdir(parents=True, exist_ok=True)
    registry.path.write_text('{"keeper": {"threadId": "keep", }', encoding="utf-8")

    with pytest.raises(RegistryError):
        registry.load()
    with pytest.raises(RegistryError):
        registry.put(AgentRecord(name="newcomer", thread_id="n1"))
    assert "keep" in registry.path.read_text(encoding="utf-8")

    registry.path.write_text('["not", "an", "object"]', encoding="utf-8")
    with pytest.raises(RegistryError):
        registry.load()


def test_registry_put_retries_a_transient_read_permission_error(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    registry = Registry()
    registry.put(AgentRecord(name="keeper", thread_id="keep"))
    read_text = Path.read_text

    def denied_read(path, *args, **kwargs):
        if path == registry.path:
            monkeypatch.setattr(Path, "read_text", read_text)
            raise PermissionError("transient sharing conflict")
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", denied_read)
    registry.put(AgentRecord(name="newcomer", thread_id="n1"))
    assert sorted(registry.load()) == ["keeper", "newcomer"]


@pytest.mark.parametrize("contents", ["", "dead pid"])
def test_registry_reuses_a_stale_lock_file(tmp_path, monkeypatch, contents):
    """The file alone, including one left by an older writer, is not a lock."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    monkeypatch.setattr(registry_module, "LOCK_WAIT_S", 0)
    registry = Registry()
    registry.lock_path.write_text(contents, encoding="utf-8")

    registry.put(AgentRecord(name="rev", thread_id="abc"))

    assert registry.get("rev").thread_id == "abc"
    assert registry.lock_path.exists()
    assert not ownership_lock.is_held(registry.lock_path)


def test_registry_never_breaks_a_live_lock_at_the_deadline(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    monkeypatch.setattr(registry_module, "LOCK_WAIT_S", 0)
    registry = Registry()
    registry.put(AgentRecord(name="keeper"))
    # Hold the OS lock outside this interpreter's in-process map. Closing
    # stdin releases the child even if an assertion fails.
    with subprocess.Popen(
            [DIRECT_PYTHON, "-c",
             "import os, sys\n"
             f"sys.path.insert(0, {str(SRC)!r})\n"
             "from llm_agents.ownership_lock import owned\n"
             f"with owned({str(registry.lock_path)!r}) as held:\n"
             "    print(held, os.getpid(), flush=True)\n"
             "    sys.stdin.readline()\n"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as holder:
        assert holder.stdout.readline().strip() == f"True {holder.pid}"
        with pytest.raises(RegistryError, match="registry.lock"):
            registry.drop("keeper")
        assert registry.lock_path.exists()
        assert ownership_lock.is_held(registry.lock_path)
    assert holder.returncode == 0
    assert registry.drop("keeper")


@pytest.mark.parametrize("expired", [False, True])
def test_registry_retries_a_denied_lock_before_reading(tmp_path, monkeypatch, expired):
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    registry = Registry()
    original_open = Path.open
    denied = False

    def deny_once(path, *args, **kwargs):
        nonlocal denied
        if path == registry.lock_path and not denied:
            denied = True
            raise PermissionError("transient sharing conflict")
        if path == registry.path:
            assert ownership_lock.is_held(registry.lock_path)
        return original_open(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", deny_once)
        if expired:
            patch.setattr(registry_module, "LOCK_WAIT_S", 0)
            with pytest.raises(RegistryError, match="transient sharing conflict"):
                registry.put(AgentRecord(name="rev"))
        else:
            registry.put(AgentRecord(name="rev"))
    assert denied
    assert (registry.get("rev") is None) == expired


def test_registry_fails_closed_when_the_lock_cannot_be_opened(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    monkeypatch.setattr(registry_module, "LOCK_WAIT_S", 0)
    registry = Registry()
    registry.lock_path.mkdir()
    with pytest.raises(RegistryError, match="registry.lock"):
        registry.reserve(AgentRecord(name="rev"), replace=False)
    assert not registry.path.exists()


def test_reserve_refuses_a_name_that_is_already_taken(tmp_path, monkeypatch):
    """Claiming happens before the turn, which is minutes long: two spawns that
    both passed a separate check both ran, and the loser's thread ended up with
    no registry entry at all."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    registry = Registry()
    registry.reserve(AgentRecord(name="rev", thread_id="first"), replace=False)

    with pytest.raises(SystemExit):
        registry.reserve(AgentRecord(name="rev", thread_id="second"), replace=False)
    assert registry.get("rev").thread_id == "first"

    registry.reserve(AgentRecord(name="rev", thread_id="third"), replace=True)
    assert registry.get("rev").thread_id == "third"


def test_reserve_refuses_a_name_that_differs_only_in_case(tmp_path, monkeypatch):
    """Windows paths are case-insensitive while dict keys are not, so `review`
    and `Review` would be two records sharing one state directory and one
    `last.md`."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    registry = Registry()
    registry.reserve(AgentRecord(name="review", thread_id="first"), replace=False)

    for replace in (False, True):
        with pytest.raises(SystemExit):
            registry.reserve(AgentRecord(name="Review", thread_id="clash"),
                             replace=replace)
    assert sorted(registry.load()) == ["review"]


def test_a_busy_registry_file_is_retried_not_lost(tmp_path, monkeypatch):
    """On Windows `os.replace` FAILS while a reader holds the target, and an
    unhandled failure costs the caller the answer a finished turn already paid
    for."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    real_replace = Path.replace
    refusals = []

    def flaky_replace(self, target):
        if len(refusals) < 2:
            refusals.append(str(target))
            raise PermissionError(5, "WinError 5: another process holds it")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", flaky_replace)
    Registry().put(AgentRecord(name="rev", thread_id="abc"))

    monkeypatch.setattr(Path, "replace", real_replace)
    assert len(refusals) == 2
    assert Registry().get("rev").thread_id == "abc"


# --- bookkeeping ----------------------------------------------------------


def test_a_completed_turn_is_counted_and_stamped(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    registry = Registry()
    record = AgentRecord(name="rev", thread_id="", turns=2,
                         last_turn="2000-01-01 00:00:00")
    registry.put(record)

    cli._remember_turn(registry, record, TurnOutcome(
        thread_id="th-9", status="completed", text="done"))

    stored = registry.get("rev")
    assert stored.turns == 3
    assert stored.last_turn != "2000-01-01 00:00:00"
    assert stored.thread_id == "th-9"


def test_a_failed_turn_is_not_counted_but_its_thread_is_kept(tmp_path, monkeypatch):
    """A turn that never started is not a turn: counting it made `status` claim
    work that produced no answer. The thread id still has to be stored, or the
    agent becomes unresumable."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    registry = Registry()
    record = AgentRecord(name="rev", thread_id="", turns=2,
                         last_turn="2000-01-01 00:00:00")
    registry.put(record)

    cli._remember_turn(registry, record, TurnOutcome(
        thread_id="th-9", status="failed", error="usage limit reached"))

    stored = registry.get("rev")
    assert stored.turns == 2
    assert stored.last_turn == "2000-01-01 00:00:00"
    assert stored.thread_id == "th-9"


def test_send_refuses_a_record_whose_thread_was_never_stored(tmp_path, monkeypatch):
    """Without the guard `send` fell through to `thread/start`: a brand new
    thread with none of the agent's history, answering as if it had context."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    Registry().put(AgentRecord(name="ghost", thread_id=""))
    turns = []

    def spy(**kwargs):
        turns.append(kwargs)
        return TurnOutcome(thread_id="th-new", status="completed", text="hi")

    monkeypatch.setattr(cli, "run_turn", spy)
    args = cli.build_parser().parse_args(["send", "ghost", "hello"])
    with pytest.raises(SystemExit, match="no thread ID recorded.*spawn ghost"):
        cli.cmd_send(args)
    assert turns == []


def test_send_resumes_the_recorded_thread(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    Registry().put(AgentRecord(name="rev", thread_id="th-1"))
    turns = []

    def spy(**kwargs):
        turns.append(kwargs)
        return TurnOutcome(thread_id="th-1", status="completed", text="hi")

    monkeypatch.setattr(cli, "run_turn", spy)
    args = cli.build_parser().parse_args(["send", "rev", "hello", "there"])
    assert cli.cmd_send(args) == 0
    assert len(turns) == 1
    assert turns[0]["resume"] is True
    assert turns[0]["prompt"] == "hello there"
    assert turns[0]["record"].thread_id == "th-1"


def test_result_and_logs_read_exactly_what_the_turn_wrote(tmp_path, monkeypatch,
                                                          capsys):
    """`turn` writes the two per-agent files and four `cli` commands read, move
    and print them, so their names are a contract between two modules (kept in
    `paths`). Spell either side differently and nothing raises: `result` and
    `logs` just report an agent that has never run."""
    assert wire.run_fake_turn(tmp_path, monkeypatch, "plain").text == "fake answer"
    capsys.readouterr()

    cli.cmd_result(cli.build_parser().parse_args(["result", "w"]))
    assert "fake answer" in capsys.readouterr().out

    cli.cmd_logs(cli.build_parser().parse_args(["logs", "w"]))
    printed = capsys.readouterr().out
    assert "$ git status" in printed
    assert "~ update a.py" in printed


def test_status_shows_the_sandbox_the_turn_will_actually_use(tmp_path, monkeypatch,
                                                             capsys):
    """`status` printing its own default told the operator an agent could edit
    files while its turns ran read-only and refused every write. Both sides now
    read `AgentRecord.effective_sandbox`, and this is the pin that they do."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    registry = Registry()
    registry.put(AgentRecord(name="old", thread_id="t1"))  # written before the field
    registry.put(AgentRecord(name="rw", thread_id="t2", sandbox="workspace-write"))

    cli.cmd_status(cli.build_parser().parse_args(["status"]))
    printed = capsys.readouterr().out

    assert "read-only" in printed.splitlines()[0]
    assert "workspace-write" in printed.splitlines()[1]
    assert sandbox.thread_params(registry.get("old"))["sandbox"] == "read-only"
    assert sandbox.thread_params(registry.get("rw"))["sandbox"] == "workspace-write"


def test_a_reviewer_prompt_with_numbered_questions_expects_every_number():
    """`rev_lotrules` (2026-09-13) answered questions 4 and 5, listed exactly
    those under `## Coverage`, and the bare heading let it through. The
    default now names each question in order; a prompt without numbered
    lines (a `send` follow-up) keeps the bare heading, and an explicit
    `--expect` still wins."""
    from llm_agents.codex.roles import expected_answer
    from llm_agents.answer_contract import coverage_expect
    prompt = "Review X.\n\n1. **A.** why\n2. **B.** how\n\n3. C\nnot 4. a question"
    pattern = coverage_expect(prompt)
    assert pattern == "(?ms)^## Coverage.*^1:.*^2:.*^3:"
    import re
    full = "## Findings\nnone\n## Coverage\n1: answered\n2: nothing found\n3: answered\n"
    assert re.search(pattern, full, re.MULTILINE)
    partial = "## Coverage\n4: answered\n5: answered\n"
    assert not re.search(pattern, partial, re.MULTILINE)
    assert not re.search(pattern, "## Coverage\n2: answered\n1: answered\n3: x",
                         re.MULTILINE)
    assert coverage_expect("continue where you stopped") == "^## Coverage"
    assert expected_answer("reviewer", None, prompt) == pattern
    assert expected_answer("reviewer", "^## Verdict", prompt) == "^## Verdict"
    assert expected_answer("worker", None, prompt) == "^### Not done"


def test_the_reviewer_briefing_is_the_one_claude_agent_reviews_with():
    """The orchestrator merges a Codex and a Claude review of one commit; the
    two briefings are one text (`llm_agents.answer_contract`), so neither
    wrapper can drift the skeleton alone."""
    from llm_agents.codex.roles import role_briefing
    from llm_agents.answer_contract import REVIEWER_BRIEFING
    from llm_agents.claude.protocol import review_instructions
    assert role_briefing("reviewer") == REVIEWER_BRIEFING
    assert review_instructions().endswith(REVIEWER_BRIEFING)


@pytest.mark.parametrize("role,default", [
    ("", ""), ("worker", "^### Not done"), ("reviewer", "^## Coverage"),
])
@pytest.mark.parametrize("explicit", [None, "^## Coverage", ""])
def test_spawn_and_send_resolve_expect_from_the_persisted_role(
        tmp_path, monkeypatch, role, default, explicit):
    """Exercise both CLI consumers: a send has no --role flag of its own."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path / "state"))
    turns = []

    def capture(**kwargs):
        turns.append(kwargs)
        return TurnOutcome(thread_id="th-role", status="completed", text="ok")

    monkeypatch.setattr(cli, "run_turn", capture)
    options = [] if explicit is None else [f"--expect={explicit}"]
    args = cli.build_parser().parse_args([
        "spawn", "role", "task", "--cwd", str(tmp_path), "--quiet",
        *(["--role", role] if role else []), *options,
    ])
    assert cli.cmd_spawn(args) == 0
    stored = Registry().get("role")
    assert stored.role == role
    assert stored.thread_id == "th-role"
    assert cli.cmd_send(cli.build_parser().parse_args([
        "send", "role", "continue", "--quiet", *options])) == 0
    assert [call["expect"] for call in turns] == [
        default if explicit is None else explicit] * 2
    assert [call["resume"] for call in turns] == [False, True]
    assert [call["record"].role for call in turns] == [role, role]
    # An explicit override affects only that invocation, not the role's next turn.
    assert cli.cmd_send(cli.build_parser().parse_args([
        "send", "role", "continue again", "--quiet"])) == 0
    assert turns[-1]["expect"] == default


@pytest.mark.parametrize("policy", ["read-only", "scratch-write"])
@pytest.mark.parametrize("existing", [False, True])
def test_worker_refusal_preserves_the_registry_and_previous_answer(
        tmp_path, monkeypatch, policy, existing):
    """Reject before reserve, including reuse of a name with an answer to lose."""
    state = tmp_path / "state"
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(state))
    registry = Registry()
    registry.put(AgentRecord(name="other", thread_id="th-other"))
    if existing:
        registry.put(AgentRecord(name="worker", thread_id="th-old", turns=3))
        AgentStore("worker").write_answer("old answer")
    before = registry.path.read_bytes()

    def never(*args, **kwargs):
        raise AssertionError("the name must not be reserved and the turn must not start")

    monkeypatch.setattr(Registry, "reserve", never)
    monkeypatch.setattr(cli, "run_turn", never)
    args = cli.build_parser().parse_args([
        "spawn", "worker", "task", "--cwd", str(tmp_path),
        "--role", "worker", "--sandbox", policy,
    ])
    with pytest.raises(SystemExit, match="--role worker needs workspace-write or danger-full-access"):
        cli.cmd_spawn(args)
    assert registry.path.read_bytes() == before
    if existing:
        assert AgentStore("worker").read_answer() == "old answer"
        assert AgentStore("worker").archived() == []
    else:
        assert registry.get("worker") is None


@pytest.mark.parametrize("command", ["spawn", "send"])
def test_an_invalid_expect_regex_is_refused_before_the_turn(
        tmp_path, monkeypatch, command):
    """`--expect` is compiled at the CLI boundary, as `claude_agent` does: an
    invalid regex used to surface as `re.error` from `answers` only after the
    first turn had been paid for. Nothing is reserved,
    touched or sent."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path / "state"))
    registry = Registry()
    registry.put(AgentRecord(name="rev", thread_id="th-old", cwd=str(tmp_path),
                             role="reviewer"))
    before = registry.path.read_bytes()

    def never(*args, **kwargs):
        raise AssertionError("the name must not be claimed and the turn must not start")

    monkeypatch.setattr(Registry, "reserve", never)
    monkeypatch.setattr(cli, "run_turn", never)
    argv = ([command, "rev", "task", "--expect", "("]
            + (["--cwd", str(tmp_path)] if command == "spawn" else []))
    with pytest.raises(SystemExit, match=r"Invalid --expect regex '\('"):
        core_main(argv)
    assert registry.path.read_bytes() == before


@pytest.mark.parametrize("policy", ["read-only", "scratch-write"])
def test_a_persisted_worker_under_an_unwritable_sandbox_is_refused_on_send(
        tmp_path, monkeypatch, policy):
    """The refusal is a rule of the TURN, not of `spawn`: a record written by
    an older version (or by hand) reaches `send` without passing `cmd_spawn`,
    and resumed it would be briefed to edit a tree it cannot write (found in
    review). `prepare_workspace` runs on every turn, so it is the gate."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path / "state"))
    record = AgentRecord(name="worker", thread_id="th-old", cwd=str(tmp_path),
                         sandbox=policy, role="worker")
    with pytest.raises(SystemExit, match="--role worker needs workspace-write"):
        sandbox.prepare_workspace(record)
    record.role = "reviewer"
    sandbox.prepare_workspace(record)  # a reviewer is fine under every mode


@pytest.mark.parametrize("role,policy", [
    ("reviewer", "read-only"), ("reviewer", "scratch-write"),
    ("reviewer", "workspace-write"), ("reviewer", "danger-full-access"),
    ("worker", "workspace-write"), ("worker", "danger-full-access"),
])
def test_spawn_accepts_each_allowed_role_sandbox_pair(
        tmp_path, monkeypatch, role, policy):
    """Reviewers need no project writes; workers need them even before a turn."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path / "state"))
    turns = []

    def capture(**kwargs):
        turns.append(sandbox.thread_params(kwargs["record"]))
        return TurnOutcome(thread_id="th-accepted", status="completed", text="ok")

    monkeypatch.setattr(cli, "run_turn", capture)
    args = cli.build_parser().parse_args([
        "spawn", "accepted", "task", "--cwd", str(tmp_path), "--quiet",
        "--role", role, "--sandbox", policy,
    ])
    assert cli.cmd_spawn(args) == 0
    assert len(turns) == 1
    stored = Registry().get("accepted")
    assert (stored.role, stored.sandbox, stored.thread_id) == (role, policy, "th-accepted")


def test_registry_round_trips_roles_and_status_keeps_old_records_unchanged(
        tmp_path, monkeypatch, capsys):
    """Load an actual old JSON entry lacking role, not a new empty-role record."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    registry = Registry()
    registry.path.write_text(json.dumps({"old": {"threadId": "t-old"}}),
                             encoding="utf-8")
    assert registry.get("old").role == ""
    for role in ("worker", "reviewer"):
        registry.put(AgentRecord(name=role, thread_id=f"t-{role}",
                                 sandbox="workspace-write", role=role))
        assert Registry().get(role).role == role
    assert Registry().get("old").role == ""
    cli.cmd_status(cli.build_parser().parse_args(["status"]))
    assert capsys.readouterr().out.splitlines() == [
        "old: thread t-old · 0 turns · read-only · last -",
        "reviewer: thread t-reviewer · 0 turns · workspace-write · role reviewer · last -",
        "worker: thread t-worker · 0 turns · workspace-write · role worker · last -"
        f" · report={sandbox.report_path(registry.get('worker'))}",
    ]


# (command line, prompt it parses to — or the error text it must print).
# Every row holds on 3.9-3.13 alike; the rules are `cli._PromptParser`'s.
_PROMPT_COMMAND_LINES = [
    ("spawn w a b", ["a", "b"]),
    ("send w a b", ["a", "b"]),
    ("send w", []),
    ("spawn w --quiet a b", ["a", "b"]),
    ("spawn --quiet w a", ["a"]),
    ("spawn w a --quiet b", ["a", "b"]),
    ("spawn w a --quiet b --effort high c", ["a", "b", "c"]),
    ("spawn w a b --timeout 5 c", ["a", "b", "c"]),
    ("spawn w --sandbox read-only a --keep b", ["a", "b"]),
    ("spawn w --cwd X hello", ["hello"]),
    ("send w --timeout 5 -", ["-"]),
    ("spawn w a --quiet -", ["a", "-"]),
    ("spawn w --quiet -- -x", ["-x"]),
    ("spawn w a -- --quiet -- b", ["a", "--quiet", "--", "b"]),
    ("send w -- -", ["-"]),
    ("spawn w --quiet a -5", "unrecognized arguments: -5"),
    ("spawn w --quiet -x", "unrecognized arguments: -x"),
    ("spawn w a --bogus b", "unrecognized arguments: --bogus b"),
    ("send w a --bogus b -- c", "unrecognized arguments: --bogus b"),
    ("spawn w a --qiet b", "unrecognized arguments: --qiet b"),
    ("spawn w --prompt x", ["x"]),
    ("send w --prompt x", ["x"]),
    # Only full option names select a prompt source.
    ("spawn w --prom x", "unrecognized arguments: --prom x"),
    ("send w --prompt-f x", "unrecognized arguments: --prompt-f x"),
    ("send w --prompt x y", "cannot combine --prompt with positional prompt text"),
    ("spawn w --prompt x -- y", "cannot combine --prompt with positional prompt text"),
    ("spawn w extra --prompt-file f", "cannot combine --prompt-file with positional prompt text"),
    ("send w --prompt-file f extra", "cannot combine --prompt-file with positional prompt text"),
    ("steer w --prompt-file f -- -x", "cannot combine --prompt-file with positional prompt text"),
    ("spawn w a --tim 5 b", "unrecognized arguments: --tim 5 b"),
    ("spawn w --e high a", "unrecognized arguments: --e high a"),
]


@pytest.mark.parametrize("line,expected", _PROMPT_COMMAND_LINES,
                         ids=[line for line, _ in _PROMPT_COMMAND_LINES])
def test_prompt_command_lines_parse_alike(line, expected, capsys):
    """`spawn` and `send` read their prompt words by `cli._PromptParser`'s
    rules, not argparse's, which changed between versions: options anywhere
    before `--`, everything after it prompt text, and an unknown option an
    error naming it and the words after it rather than prompt text."""
    argv = line.split()
    parse = cli.build_parser().parse_args
    if isinstance(expected, list):
        args = parse(argv)
        assert args.prompt == expected
        assert args.name == "w"
        return
    with pytest.raises(SystemExit):
        parse(argv)
    err = capsys.readouterr().err
    assert expected in err
    # The error names the words from the first unknown one on, and nothing else.
    if expected.startswith("unrecognized"):
        assert err.rstrip().endswith(expected)


def test_prompt_option_values_still_parse():
    """The options themselves are argparse's: values, `--opt=value`."""
    args = cli.build_parser().parse_args(
        "spawn w a --timeout=5 --effort high --sandbox read-only b".split())
    assert (args.timeout, args.effort, args.sandbox) == (5.0, "high", "read-only")
    assert cli.build_parser().parse_args(["send", "w", "--expect="]).expect == ""


def test_a_mistyped_cwd_is_refused_instead_of_created(tmp_path, monkeypatch):
    """`run_turn` used to create whatever workspace it was handed, so
    `spawn rev --sandbox read-only --cwd <repo>/revieww` put a stray directory
    INTO the project — under the one mode that exists to touch nothing."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    project = tmp_path / "project"
    project.mkdir()
    typo = project / "revieww"

    def never(**kwargs):
        raise AssertionError("the turn must not start")

    monkeypatch.setattr(cli, "run_turn", never)
    args = cli.build_parser().parse_args(
        ["spawn", "rev", "--sandbox", "read-only", "--cwd", str(typo), "hello"])
    with pytest.raises(SystemExit):
        cli.cmd_spawn(args)

    assert not typo.exists()
    assert Registry().get("rev") is None  # nor was the name claimed


def test_a_spawn_that_cannot_read_its_prompt_destroys_nothing(tmp_path, monkeypatch):
    """Everything `spawn` does before the turn is destructive — `reserve`
    overwrites the record, the archive moves `last.md` aside — so a typo in
    `--prompt-file` used to cost a working agent for a turn that never ran:
    thread id gone, answer archived, `send` refusing it as "no thread
    recorded"."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    registry = Registry()
    registry.put(AgentRecord(name="rev", thread_id="th-old", turns=3))
    AgentStore("rev").write_answer("old answer")

    def never(**kwargs):
        raise AssertionError("the turn must not start without a prompt")

    monkeypatch.setattr(cli, "run_turn", never)
    args = cli.build_parser().parse_args(
        ["spawn", "rev", "--prompt-file", str(tmp_path / "typo.md")])
    with pytest.raises(OSError):
        cli.cmd_spawn(args)

    stored = registry.get("rev")
    assert (stored.thread_id, stored.turns) == ("th-old", 3)
    assert AgentStore("rev").read_answer() == "old answer"
    assert AgentStore("rev").archived() == []


# --- event parsing --------------------------------------------------------


def _event(method: str, params: dict) -> dict:
    return {"jsonrpc": "2.0", "method": method, "params": params}


def _completed_item(item: dict) -> dict:
    return _event("item/completed", {"item": item})


def test_completed_item_decoding_and_text_extraction_have_one_home():
    item = {"type": "agentMessage", "content": [
        {"type": "text", "text": "first"},
        {"type": "image", "text": "ignored"},
        {"type": "text", "text": "second"},
    ]}

    assert events.completed_item(_completed_item(item)) is item
    assert events.completed_item(_event("turn/completed", {})) is None
    assert events.text_of(item) == "first\nsecond"


def test_turn_runner_reads_the_final_message_and_counts_the_work():
    """`agentMessage` carries a FLAT `text` field; reading it as a content list
    (the shape used by user input) would report an empty answer for a turn that
    actually produced one."""
    runner = TurnRunner()
    runner.on_event(_event("thread/started", {"thread": {"id": "th-1"}}))
    runner.on_event(_completed_item({"type": "commandExecution", "command": "git log"}))
    runner.on_event(_completed_item({"type": "fileChange", "changes": [
        {"path": "a.py", "kind": {"type": "update"}},
        {"path": "b.py", "kind": {"type": "add"}}]}))
    runner.on_event(_completed_item({"type": "agentMessage", "text": "first"}))
    runner.on_event(_completed_item({"type": "agentMessage", "text": "final answer"}))
    runner.on_event(_event("thread/tokenUsage/updated", {"tokenUsage": {
        "last": {"inputTokens": 1, "cachedInputTokens": 0, "outputTokens": 2},
        "total": {"inputTokens": 100, "cachedInputTokens": 30, "outputTokens": 7}}}))
    runner.on_event(_event("turn/completed", {"turn": {"status": "completed"}}))

    assert runner.done is True
    assert runner.outcome.thread_id == "th-1"
    assert runner.outcome.text == "final answer"
    assert runner.outcome.commands == 1
    assert runner.outcome.file_changes == 2
    assert runner.outcome.input_tokens == 100
    assert runner.outcome.output_tokens == 7
    assert runner.outcome.error == ""


def test_a_live_turn_and_a_re_read_log_count_the_same_work(tmp_path, monkeypatch,
                                                           capsys):
    """The summary line reports what `TurnRunner` counted while the turn ran;
    `status` re-derives the same two numbers from the log afterwards, and
    `logs` prints a line per edit. A second spelling of "a fileChange is as
    many edits as it lists" would let one turn be `1 cmd, 3 edits` in one place
    and something else in the other, so all three read `events.item_work` —
    which the numbers alone cannot show (a copied branch counts the same), so
    the calls are counted too."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    stream = [
        _completed_item({"type": "commandExecution", "command": "git log"}),
        _completed_item({"type": "fileChange", "changes": [
            {"path": "a.py"}, {"path": "b.py"}]}),
        _completed_item({"type": "fileChange"}),   # the shape with no list
        _completed_item({"type": "agentMessage", "text": "done"}),
        _completed_item({"type": "mcpToolCall", "server": "s", "tool": "t"}),
    ]
    kinds = [message["params"]["item"]["type"] for message in stream]
    counted: list[str] = []
    real_item_work = events.item_work

    def spy(item):
        counted.append(str(item.get("type")))
        return real_item_work(item)

    # Patched on BOTH consumers because each holds its own binding; a consumer
    # that stopped calling it would keep the import and show up as silence.
    monkeypatch.setattr(events, "item_work", spy)
    monkeypatch.setattr(turn, "item_work", spy)

    runner = TurnRunner()
    for message in stream:
        runner.on_event(message)
    live, counted[:] = list(counted), []

    store = AgentStore("w")
    opened = {"_meta": events.TURN_META, "at": "2026-09-13 10:00:00",
              "timeout": 60.0}
    store.append_events([opened, *stream])
    trace = store.last_turn()
    replayed = counted[:]

    assert (runner.outcome.commands, runner.outcome.file_changes) == (1, 3)
    assert trace is not None
    assert (trace.commands, trace.file_changes) == (runner.outcome.commands,
                                                    runner.outcome.file_changes)
    assert live == kinds and replayed == kinds

    # The third reader of the same turn. A fileChange carrying no list is one
    # edit for the counters and used to be no line at all here, so `status`
    # said "3 edits" over a `logs` output that showed two.
    cli.cmd_logs(cli.build_parser().parse_args(["logs", "w"]))
    printed = capsys.readouterr().out
    edits = [line for line in printed.splitlines() if line.startswith("~")]
    assert len(edits) == trace.file_changes


def test_a_failed_turn_reports_the_servers_reason():
    runner = TurnRunner()
    runner.on_event(_event("turn/completed", {"turn": {
        "status": "failed", "error": {"message": "usage limit reached"}}}))
    assert runner.done is True
    assert runner.outcome.status == "failed"
    assert "usage limit" in runner.outcome.error


@pytest.mark.parametrize("tagged", [True, False])
def test_a_verdict_with_no_error_object_keeps_the_reason_already_given(tagged):
    """`turn/completed` may carry `status: failed` and no error at all, and
    the loose `error` notification before it is then the only thing that named
    the reason. Overwriting it with the word "failed" lost the message the
    caller is shown AND the kind's company — leaving a service drop that reads
    as an unexplained failure and is therefore never resent."""
    runner = TurnRunner()
    if tagged:
        runner.turn_start_answered(LOGGED_DROP["params"]["turnId"])
        runner.on_event(LOGGED_DROP)
    else:
        runner.on_event(_event("error", {"error": LOGGED_DROP["params"]["error"]}))
    runner.on_event(_event("turn/completed", {"turn": {"status": "failed"}}))
    assert runner.outcome.error == LOGGED_DROP["params"]["error"]["message"]
    assert turn._service_drop(runner.outcome) == "other"


def test_a_retryable_error_is_not_the_turns_verdict():
    """`willRetry` means the server is handling it; recording it would report a
    failure for a turn that then completes normally."""
    runner = TurnRunner()
    runner.on_event(_event("error", {"error": {"message": "stream dropped"},
                                     "willRetry": True}))
    runner.on_event(_event("turn/completed", {"turn": {"status": "completed"}}))
    assert runner.outcome.error == ""
    assert runner.outcome.status == "completed"


# --- options --------------------------------------------------------------


@pytest.mark.parametrize("bad", ["../escape", "sub/dir", "", "..", "a b"])
def test_agent_names_that_would_escape_the_state_directory_are_refused(bad):
    with pytest.raises(Exception):
        agent_name(bad)


@pytest.mark.parametrize("bad", ["rev.", "rev..", "CON", "nul.txt", "com1", "LPT9"])
def test_agent_names_that_collide_with_windows_path_rules_are_refused(bad):
    """The case clash `reserve` refuses, arriving by two other doors: Win32
    strips a trailing dot, so `rev.` is a second registry key over `rev`'s one
    directory and one `last.md`; and a device name is a directory that cannot be
    created at all, leaving a claimed record with nowhere to log."""
    with pytest.raises(Exception):
        agent_name(bad)


def test_ordinary_dotted_names_still_pass():
    """The guard above is about Windows path rules, not about dots: a name like
    `rev.2` is how a caller numbers a second run, and refusing it would push
    them into names that collide in worse ways."""
    assert agent_name("rev.2") == "rev.2"
    assert agent_name("console") == "console"


def test_status_hides_agents_nobody_will_resume(tmp_path, monkeypatch, capsys):
    """A registry of a hundred old review threads printed all of them on every
    `status`. The recent ones and the undated ones show; the rest are a count
    and one flag away."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    registry = Registry()
    old = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() - 30 * 86400))
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    registry.put(AgentRecord(name="ancient", thread_id="t1", last_turn=old))
    registry.put(AgentRecord(name="fresh", thread_id="t2", last_turn=now))
    registry.put(AgentRecord(name="undated", thread_id="t3"))

    cli.cmd_status(cli.build_parser().parse_args(["status"]))
    printed = capsys.readouterr().out
    assert "fresh:" in printed and "undated:" in printed
    assert "ancient:" not in printed
    assert "1 agent(s) idle" in printed and "--all" in printed

    cli.cmd_status(cli.build_parser().parse_args(["status", "--all"]))
    printed = capsys.readouterr().out
    assert "ancient:" in printed and "idle" not in printed

    # Asking for one agent by name is never filtered.
    cli.cmd_status(cli.build_parser().parse_args(["status", "ancient"]))
    assert "ancient:" in capsys.readouterr().out

    # A wider window is the flag's, not the constant's.
    cli.cmd_status(cli.build_parser().parse_args(["status", "--days", "60"]))
    assert "ancient:" in capsys.readouterr().out

    # Zero is "no window", not "nothing is recent enough" (review 2026-09-12).
    cli.cmd_status(cli.build_parser().parse_args(["status", "--days", "0"]))
    printed = capsys.readouterr().out
    assert "ancient:" in printed and "fresh:" in printed and "idle" not in printed


@pytest.mark.parametrize("age, window", [(30, []), (1, ["--days", "0.5"])])
def test_status_keeps_live_turns_past_the_window(tmp_path, monkeypatch, capsys, age, window):
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    old = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() - age * 86400))
    registry = Registry()
    for name in ("busy", "done", "legacy"):
        registry.put(AgentRecord(name=name, touched=old))

    # A released lock leaves its file behind. Older agents may have none.
    with AgentStore("done").turn_lock() as held:
        assert held
    last_turn = AgentStore.last_turn

    def read_live_only(store):
        assert store.name == "busy", "status scanned an old idle log"
        return last_turn(store)

    monkeypatch.setattr(AgentStore, "last_turn", read_live_only)
    busy = AgentStore("busy")
    with busy.turn_lock() as held:
        assert held
        if window:
            busy.append_events([{"_meta": events.TURN_META, "name": "busy",
                                 "prompt": "p", "at": old, "owned": True}])
        for flags in ([], ["--running"]):
            output = _cli(capsys, "status", *window, *flags)
            assert "busy:" in output and "RUNNING" in output
            assert "done:" not in output and "legacy:" not in output
            assert "(2 agent(s) idle for over" in output
    assert "(3 agent(s) idle for over" in _cli(capsys, "status", *window)
    assert not AgentStore("legacy").lock_path.exists()


def test_status_reports_inaccessible_lock_and_keeps_listing(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    registry = Registry()
    registry.put(AgentRecord(name="blocked", touched="2000-01-01 00:00:00"))
    registry.put(AgentRecord(name="worker"))
    blocked = AgentStore("blocked").lock_path
    original = Path.open

    def deny_lock(path, *args, **kwargs):
        if path == blocked:
            raise PermissionError("cannot open turn.lock")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", deny_lock)
    with AgentStore("worker").turn_lock() as held:
        assert held
        for flags in ([], ["--running"], ["--all"]):
            output = _cli(capsys, "status", *flags)
            assert "blocked: turn status unknown (cannot open turn.lock)" in output
            assert "worker: thread" in output and "RUNNING" in output
            assert "idle" not in output


def test_status_reports_lock_probe_io_error(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    Registry().put(AgentRecord(name="worker", touched="2000-01-01 00:00:00"))
    store = AgentStore("worker")
    with store.turn_lock() as held:
        assert held

    def fail_lock(*args):
        raise OSError(errno.EIO, "lock probe failed")

    monkeypatch.setattr("msvcrt.locking" if os.name == "nt" else "fcntl.flock", fail_lock)
    for flags in ([], ["worker"]):
        output = _cli(capsys, "status", *flags)
        assert "worker: turn status unknown" in output and "lock probe failed" in output
        assert "RUNNING" not in output
    # Non-status callers still treat a failed probe as busy.
    assert store.turn_running()
    with store.turn_lock() as held:
        assert not held


@pytest.mark.parametrize("released_lock", [False, True])
def test_status_checks_only_fresh_legacy_logs_past_window(
        tmp_path, monkeypatch, capsys, released_lock):
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    old = "2000-01-01 00:00:00"
    for name in ("busy", "done", "silent", "stale"):
        Registry().put(AgentRecord(name=name, touched=old))
        store = AgentStore(name)
        if released_lock:
            with store.turn_lock() as held:
                assert held
        store.append_events([{"_meta": events.TURN_META, "name": name, "at": old}])
        if name == "done":
            store.append_events([{"_meta": events.END_META, "name": name,
                                  "status": "completed", "at": old}])
        if name in ("silent", "stale"):
            stamp = time.time() - (1 if name == "silent" else 30) * 86400
            os.utime(store.events_path, (stamp, stamp))
    last_turn = AgentStore.last_turn

    def read_recent(store):
        assert store.name != "stale"
        return last_turn(store)

    monkeypatch.setattr(AgentStore, "last_turn", read_recent)
    for flags in ([], ["--running"]):
        output = _cli(capsys, "status", *flags)
        assert "busy: thread" in output and "RUNNING since" in output
        assert "3 agent(s) idle for over" in output


def test_status_counts_a_resumed_turn_as_activity_even_when_it_fails(
        tmp_path, monkeypatch, capsys):
    """`last_turn` is stamped only by a COMPLETED turn, so an agent whose
    `send` timed out a minute ago stayed filtered as weeks idle (review
    2026-09-12). The start of a turn is activity too, and it is recorded
    before the turn runs."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    registry = Registry()
    old = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() - 30 * 86400))
    registry.put(AgentRecord(name="rev", thread_id="t1", last_turn=old))

    def failed(**kwargs):
        return TurnOutcome(thread_id="t1", status="failed", error="timed out")

    monkeypatch.setattr(cli, "run_turn", failed)
    cli.cmd_send(cli.build_parser().parse_args(["send", "rev", "--quiet", "again"]))
    capsys.readouterr()

    cli.cmd_status(cli.build_parser().parse_args(["status"]))
    printed = capsys.readouterr().out
    assert "rev:" in printed
    # The completed-turn stamp is untouched: the turn produced no answer.
    assert Registry().get("rev").last_turn == old


def test_a_turn_closes_its_own_log_entry_whatever_the_outcome(tmp_path, monkeypatch):
    """`status` tells a running turn from a finished one by the closing line
    `run_turn` writes, so that line must follow a completed turn, a failed one
    AND an operator-typo abort — the last one used to raise before the server
    ever started, leaving the opening line alone and the agent 'running'."""
    wire.run_fake_turn(tmp_path, monkeypatch, "plain")
    trace = AgentStore("w").last_turn()
    assert trace is not None and trace.ended and trace.status == "completed"
    assert (trace.commands, trace.file_changes) == (1, 2)
    assert trace.timeout_s == 30.0

    wire.run_fake_turn(tmp_path, monkeypatch, "die")
    trace = AgentStore("w").last_turn()
    assert trace is not None and trace.ended and trace.status == "failed"

    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    record = AgentRecord(name="typo", cwd=str(tmp_path / "missing"),
                         sandbox="read-only")
    with pytest.raises(SystemExit):
        turn.run_turn(record=record, prompt="x", resume=False, timeout=5.0)
    trace = AgentStore("typo").last_turn()
    assert trace is not None and trace.ended and trace.status == "aborted"


def test_status_running_lists_only_turns_in_progress(tmp_path, monkeypatch, capsys):
    """Polling three workers printed 25 lines, 22 of them finished reviewers
    still inside the recent window (2026-09-13). `--running` keeps the
    in-progress ones — an open log with no closing line — and counts the rest
    in one line, so the poll costs what it is worth."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    registry = Registry()
    registry.put(AgentRecord(name="busy", thread_id="t1", last_turn=now))
    registry.put(AgentRecord(name="done", thread_id="t2", last_turn=now))
    registry.put(AgentRecord(name="quiet", thread_id="t3"))
    for name, ended in (("busy", False), ("done", True)):
        lines = [{"_meta": events.TURN_META, "name": name, "prompt": "p",
                  "at": "2026-09-13 10:00:00", "timeout": 600.0}]
        if ended:
            lines.append({"_meta": events.END_META, "name": name,
                          "status": "completed", "at": "2026-09-13 10:01:00"})
        AgentStore(name).append_events(lines)

    cli.cmd_status(cli.build_parser().parse_args(["status", "--running"]))
    printed = capsys.readouterr().out
    assert "busy: " in printed and "RUNNING since" in printed
    assert "done: " not in printed and "quiet: " not in printed
    assert "(2 idle agent(s) not listed; `status` shows them)" in printed

    # Without the flag the same three are all there, unchanged.
    cli.cmd_status(cli.build_parser().parse_args(["status"]))
    printed = capsys.readouterr().out
    assert "busy: " in printed and "done: " in printed and "quiet: " in printed
    assert "idle agent(s) not listed" not in printed


def test_turn_close_requires_a_complete_final_record(tmp_path):
    path = tmp_path / "events.jsonl"
    end = b'{"_meta": "end"}'
    path.write_bytes(end + b"\r\n")
    assert events.ends_with_turn_close(path)
    for tail in (end, b'{"_meta": "turn"', b'{"_meta": "turn"}\n',
                 b"\xff\n", b"x" * 8192 + end + b"\n"):
        path.write_bytes(end + b"\n" + tail)
        assert not events.ends_with_turn_close(path)


def test_running_skips_only_closed_unlocked_logs(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    registry = Registry()
    for name in ("done", "held", "killed", "legacy"):
        registry.put(AgentRecord(name=name))
        store = AgentStore(name)
        store.append_events([{"_meta": events.TURN_META, "owned": True},
                             {"payload": "x" * 8192},
                             {"_meta": events.SUB_AGENTS_META,
                              "phase": events.SUB_AGENTS_END,
                              "cut": [{"path": "/root/" + name + "/child"}]},
                             {"_meta": events.END_META, "status": "failed"}])
        if name in ("killed", "legacy"):
            store.append_events([{"_meta": events.TURN_META, "at": "today",
                                  "owned": name == "killed"}])
    parsed = []
    original = AgentStore.last_turn

    def track(store):
        parsed.append(store.name)
        return original(store)

    monkeypatch.setattr(AgentStore, "last_turn", track)
    with AgentStore("held").turn_lock() as acquired:
        assert acquired
        printed = _cli(capsys, "status", "--running")
    assert "held: " in printed and "wrapper holds the turn" in printed
    assert "held" in parsed
    assert "last turn cut 1 sub-agent(s): /root/held/child" in printed
    assert "killed: " in printed and "never ended" in printed
    assert "legacy: " in printed and "RUNNING since today" in printed
    assert "(1 idle agent(s)" in printed
    assert "done" not in parsed
    assert "done: " in _cli(capsys, "status")
    assert "done" in parsed


def test_status_allows_a_pending_thread_open_its_own_bound(
        tmp_path, monkeypatch, capsys):
    """`thread/start` and `thread/resume` may wait for required MCP servers up
    to `protocol.THREAD_OPEN_TIMEOUT_S`, far past the other openers' bound.
    Only while that request is pending — between its two `OPENER_META`
    lines — is the log entitled to the longer silence; once it is done, a
    silent log is judged by the short grace again, so a worker that dies
    mid-turn is not reported ten minutes late."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    Registry().put(AgentRecord(name="open", thread_id="t1", sandbox="read-only"))
    store = AgentStore("open")
    store.append_events([
        {"_meta": events.TURN_META, "name": "open", "prompt": "p",
         "at": "2026-11-08 10:00:00", "timeout": 60.0},
        {"_meta": events.OPENER_META, "phase": events.OPENER_THREAD_OPEN,
         "grace_s": turn.THREAD_OPEN_GRACE_S}])
    short = 60 + 4 * protocol.STARTUP_TIMEOUT_S

    def judged(silent_s):
        stamp = time.time() - silent_s
        os.utime(store.events_path, (stamp, stamp))
        printed = _cli(capsys, "status", "open")
        assert ("killed" in printed) is not ("RUNNING since" in printed), printed
        return "RUNNING since" in printed

    # Pending: past the short grace, still inside the thread's own bound.
    assert judged(short + 30)
    assert judged(short + protocol.THREAD_OPEN_TIMEOUT_S - 5)
    assert not judged(short + protocol.THREAD_OPEN_TIMEOUT_S + 30)

    # Done: the short grace again, as before the longer bound existed.
    store.append_events([{"_meta": events.OPENER_META,
                          "phase": events.OPENER_DONE}])
    assert judged(short - 5)
    assert not judged(short + 30)


def test_status_shows_a_turn_that_is_still_running(tmp_path, monkeypatch, capsys):
    """Three first-turn workers printed `0 turns · last -`, the line of an
    agent that never started (2026-09-13). The log's opening line without its
    closing line is a turn in progress; the same with a log silent for longer
    than that turn's timeout AND the silence the four openers are entitled to
    before the timeout is armed is a killed process, and says so."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    Registry().put(AgentRecord(name="busy", thread_id="t1", sandbox="workspace-write"))
    store = AgentStore("busy")
    log = store.events_path
    opened = {"_meta": events.TURN_META, "name": "busy", "prompt": "p",
              "at": "2026-09-13 10:00:00", "timeout": 600.0}
    ran = {"method": protocol.N_ITEM_COMPLETED, "params": {"item": {
        "type": "commandExecution", "command": "git status", "exitCode": 0}}}
    edited = {"method": protocol.N_ITEM_COMPLETED, "params": {"item": {
        "type": "fileChange", "changes": [{"path": "a.py"}, {"path": "b.py"}]}}}
    store.append_events([opened, ran, edited])

    cli.cmd_status(cli.build_parser().parse_args(["status", "busy"]))
    printed = capsys.readouterr().out
    assert "RUNNING since 2026-09-13 10:00:00 (1 cmd, 2 edits)" in printed

    # Past its own timeout, but still inside the silence a turn is entitled to
    # before that timeout is armed (`turn.TURN_STARTUP_GRACE_S`): the openers
    # log nothing, so this may be a live turn whose server is still starting.
    #
    # Measured against the four openers themselves rather than against the
    # constant: their four bounds are the whole point of the grace, and
    # reading the grace back out of `turn` pinned a turn that had waited out
    # one opener just as well as a turn that had waited out four. No thread
    # opener is pending on this log, so its longer bound is not among them
    # (`test_status_allows_a_pending_thread_open_its_own_bound`).
    four_openers = 4 * protocol.STARTUP_TIMEOUT_S
    for silent_s in (601, 601 + four_openers - 5):
        starting = time.time() - silent_s
        os.utime(log, (starting, starting))
        cli.cmd_status(cli.build_parser().parse_args(["status", "busy"]))
        printed = capsys.readouterr().out
        assert "RUNNING since 2026-09-13 10:00:00" in printed, silent_s
        assert "killed" not in printed, silent_s

    # Silent for longer than that too: nobody is running it any more.
    stale = time.time() - (601 + four_openers + 30)
    os.utime(log, (stale, stale))
    cli.cmd_status(cli.build_parser().parse_args(["status", "busy"]))
    printed = capsys.readouterr().out
    assert "never ended" in printed and "killed" in printed
    assert "RUNNING" not in printed

    # The closing line ends it, and `logs` renders both bookkeeping lines.
    store.append_events([{"_meta": events.END_META, "status": "timeout",
                          "at": "2026-09-13 10:10:00"}])
    cli.cmd_status(cli.build_parser().parse_args(["status", "busy"]))
    printed = capsys.readouterr().out
    assert "RUNNING" not in printed and "never ended" not in printed
    cli.cmd_logs(cli.build_parser().parse_args(["logs", "busy"]))
    printed = capsys.readouterr().out
    assert "--- turn: p" in printed and "--- end: timeout" in printed

    # A log from before the closing line existed ends at the server's own
    # `turn/completed`, so an old finished turn is not reported as running. It
    # gets a log of its own: the closing line above already ends `busy`'s turn.
    old = {"method": protocol.N_TURN_COMPLETED,
           "params": {"turn": {"status": "completed"}}}
    Registry().put(AgentRecord(name="legacy", thread_id="t2",
                               sandbox="workspace-write"))
    AgentStore("legacy").append_events([opened, ran, old])
    cli.cmd_status(cli.build_parser().parse_args(["status", "legacy"]))
    printed = capsys.readouterr().out
    assert "legacy: " in printed and "RUNNING" not in printed


def test_the_last_turn_is_found_without_reading_the_earlier_ones(tmp_path,
                                                                 monkeypatch):
    """`status` asks `last_turn_trace` once per listed agent, and a log holds
    every turn its agent ever ran, so the trace is read from the last opening
    line on. That offset has to be exact with the line SEVERAL chunks from the
    end (the reader widens its window until it finds one) and with the window
    cutting a line in half, which is the usual case."""
    log = tmp_path / "events.jsonl"
    filler = json.dumps({"method": protocol.N_ITEM_COMPLETED, "params": {"item": {
        "type": "commandExecution", "command": "x" * 197, "exitCode": 0}}})
    older = json.dumps({"_meta": events.TURN_META, "at": "2026-09-01 09:00:00",
                        "timeout": 60.0, "prompt": "первый ход"},
                       ensure_ascii=False)
    latest = json.dumps({"_meta": events.TURN_META, "at": "2026-09-13 10:00:00",
                         "timeout": 600.0, "prompt": "второй ход"},
                        ensure_ascii=False)
    head = "\n".join([older, filler, filler]) + "\n"
    # Enough traffic AFTER the opening line to push it past several windows,
    # and a filler line whose length is coprime with the window so the cut
    # lands inside a line rather than on a boundary.
    after = 3 * events._TAIL_CHUNK_BYTES // len(filler) + 1
    body = "\n".join([latest] + [filler] * after) + "\n"
    log.write_bytes((head + body).encode("utf-8"))

    offset = len(head.encode("utf-8"))
    assert events._last_turn_offset(log) == offset
    first = next(iter(events.iter_log(log, start=events._last_turn_offset(log))))
    assert first.get("at") == "2026-09-13 10:00:00"

    # That the offset is USED, and not merely computed: the trace itself cannot
    # show it (a full parse of this log ends on the same turn, because each
    # opening line replaces the trace before it), so the one observable
    # difference is the argument — dropping it costs 0.178 s per agent instead
    # of 0.0007 s and nothing turns red.
    started_at: list[int] = []
    real_iter_log = events.iter_log

    def spy(path, *, start=0):
        started_at.append(start)
        return real_iter_log(path, start=start)

    monkeypatch.setattr(events, "iter_log", spy)
    trace = events.last_turn_trace(log)
    monkeypatch.undo()
    assert started_at == [offset]
    assert trace is not None
    assert trace.started == "2026-09-13 10:00:00" and trace.commands == after

    # A log that has no opening line at all is read from the top, and says so
    # by having no trace rather than by inventing one. An empty one is the same
    # answer without a single window to widen.
    plain = tmp_path / "plain.jsonl"
    plain.write_text(filler + "\n", encoding="utf-8")
    assert events._last_turn_offset(plain) == 0
    assert events.last_turn_trace(plain) is None
    empty = tmp_path / "empty.jsonl"
    empty.write_bytes(b"")
    assert events._last_turn_offset(empty) == 0
    assert events.last_turn_trace(empty) is None
    assert events.last_turn_trace(tmp_path / "absent.jsonl") is None

    # An opening line LONGER than the window: the first windows hold no line
    # end at all, and each one must widen rather than conclude there is no turn
    # (a worker's prompt is routinely tens of kilobytes, and a resend carries
    # the whole task again).
    huge = tmp_path / "huge.jsonl"
    huge.write_bytes((json.dumps(
        {"_meta": events.TURN_META, "at": "2026-09-13 11:00:00", "timeout": 60.0,
         "prompt": "ход " * (events._TAIL_CHUNK_BYTES // 4)}, ensure_ascii=False)
        + "\n" + filler + "\n").encode("utf-8"))
    assert events._last_turn_offset(huge) == 0
    huge_trace = events.last_turn_trace(huge)
    assert huge_trace is not None
    assert huge_trace.started == "2026-09-13 11:00:00" and huge_trace.commands == 1

    # A reader that starts mid-character loses that one line and no more. The
    # decode is `errors="replace"` for exactly this, and the `except` below it
    # is narrow enough that a strict one would escape instead of being taken
    # for an unparseable line.
    mid_char = offset + body.encode("utf-8").index("ход".encode("utf-8")) + 1
    from_mid = list(events.iter_log(log, start=mid_char))
    assert len(from_mid) == after
    assert all(message.get("method") == protocol.N_ITEM_COMPLETED
               for message in from_mid)


def test_status_treats_an_unreadable_latest_stamp_as_unknown_not_old(
        tmp_path, monkeypatch, capsys):
    """The latest stamp decides alone: one in a format this cannot read must
    not fall through to an old creation date and hide the agent."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    old = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() - 30 * 86400))
    Registry().put(AgentRecord(name="odd", thread_id="t1", created=old,
                               last_turn="2026-09-12T23:00:00"))

    cli.cmd_status(cli.build_parser().parse_args(["status"]))
    assert "odd:" in capsys.readouterr().out


def test_two_registries_do_not_share_one_scratch_workspace(tmp_path, monkeypatch):
    """A name is unique inside ONE registry, so two checkouts both spawning
    `rev` would otherwise be handed the same writable directory — one agent's
    files inside another's workspace, in the mode whose point is isolation."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path / "here"))
    mine = paths.scratch_dir("rev")
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path / "elsewhere"))
    theirs = paths.scratch_dir("rev")

    assert mine != theirs
    assert mine.name.startswith("rev-") and theirs.name.startswith("rev-")


def test_a_fresh_scratch_agent_does_not_inherit_the_last_ones_workspace(
        tmp_path, monkeypatch):
    """The name is reusable by design, so without archiving, a new `rev` opens
    in the old `rev`'s working directory — and unlike a stale log, an agent
    reads and RUNS what it finds in its workspace."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    project = tmp_path / "project"
    project.mkdir()
    workspace = paths.scratch_dir("rev")
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "leftover.py").write_text("print('stale')", encoding="utf-8")
    monkeypatch.setattr(cli, "run_turn", lambda **kwargs: TurnOutcome(
        thread_id="th-1", status="completed", text="hi"))

    # Through `spawn`, not through the helper: a test that calls
    # `_archive_scratch` itself passes just as happily when nothing calls it.
    assert cli.cmd_spawn(cli.build_parser().parse_args(
        ["spawn", "rev", "--sandbox", sandbox.SCRATCH_WRITE, "--cwd", str(project),
         "--quiet", "hello"])) == 0

    assert not (workspace / "leftover.py").exists()
    archived = [path for path in workspace.parent.iterdir()
                if path.name.startswith(f"{workspace.name}.")]
    assert len(archived) == 1
    assert (archived[0] / "leftover.py").read_text(encoding="utf-8") == "print('stale')"
    shutil.rmtree(archived[0], ignore_errors=True)
    shutil.rmtree(workspace, ignore_errors=True)


def test_status_reports_the_policy_not_the_protocol_mode(tmp_path, monkeypatch,
                                                         capsys):
    """`scratch-write` reaches the server as `workspace-write`, and printing
    what goes on the wire would tell the operator their reviewer can edit the
    project — the exact misreport `effective_sandbox` exists to prevent."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    Registry().put(AgentRecord(name="rev", thread_id="t", sandbox=sandbox.SCRATCH_WRITE))

    cli.cmd_status(cli.build_parser().parse_args(["status"]))

    printed = capsys.readouterr().out
    assert "scratch-write" in printed
    # And NOT the wire value beside it: a line carrying both would satisfy a
    # bare `in` check while still telling the operator the project is writable.
    assert "workspace-write" not in printed.replace("scratch-write", "")


def test_state_directory_follows_its_environment_override(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    assert paths.state_dir() == tmp_path
    monkeypatch.delenv(paths.STATE_DIR_ENV)
    assert paths.state_dir().name == paths.STATE_DIR_NAME


def test_the_host_root_is_named_by_the_host_not_counted_from_this_file(
        tmp_path, monkeypatch):
    """The registry lives under the root the host's entry point installs, and
    nowhere this package's own depth would put it: moving the package must
    not move a `.codex-agents`. Without a host the caller's checkout stands
    in (`invocation_root`), which `announce_empty` says."""
    monkeypatch.delenv(paths.STATE_DIR_ENV, raising=False)
    host = tmp_path / "host"
    host.mkdir()
    with host_policy.installed(host_policy.EMPTY, host):
        assert paths.host_root() == host.resolve()
        assert paths.state_dir() == host.resolve() / paths.STATE_DIR_NAME
    plain = tmp_path / "plain"
    plain.mkdir()
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.resolve()))
    monkeypatch.chdir(plain)
    with host_policy.installed(host_policy.EMPTY):
        assert host_policy.root() is None
        assert paths.host_root() == plain.resolve()
        assert paths.state_dir() == plain.resolve() / paths.STATE_DIR_NAME


def test_spawn_defaults_to_the_callers_linked_worktree(tmp_path, monkeypatch):
    """An absolute command path must not pull spawn back to its checkout."""
    repository = tmp_path / "repository"
    repository.mkdir()
    subprocess.run(["git", "init", "-q", str(repository)], check=True)
    (repository / "tracked.txt").write_text("base\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repository), "add", "tracked.txt"],
                   check=True)
    subprocess.run([
        "git", "-C", str(repository), "-c", "user.name=Test",
        "-c", "user.email=test@example.invalid", "commit", "-q", "-m", "base",
    ], check=True)
    worktree = tmp_path / "другой-worktree"
    subprocess.run([
        "git", "-C", str(repository), "worktree", "add", "-q", "-b", "other",
        str(worktree),
    ], check=True)
    nested = worktree / "app" / "src"
    nested.mkdir(parents=True)
    monkeypatch.chdir(nested)
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path / "agent-state"))
    turns = []

    def capture(**kwargs):
        turns.append(kwargs)
        return TurnOutcome(thread_id="th-worktree", status="completed", text="ok")

    monkeypatch.setattr(cli, "run_turn", capture)
    args = cli.build_parser().parse_args([
        "spawn", "worktree-review", "--sandbox", "read-only", "--quiet", "review",
    ])

    assert cli.cmd_spawn(args) == 0
    assert Path(turns[0]["record"].cwd) == worktree.resolve()


def test_invocation_root_is_cwd_outside_git(tmp_path, monkeypatch):
    """The worker also supports plain directories, so Git is not mandatory."""
    plain = tmp_path / "plain"
    plain.mkdir()
    # --basetemp may live inside a checkout; keep this fixture outside Git.
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.resolve()))
    monkeypatch.chdir(plain)

    assert paths.invocation_root() == plain.resolve()


@pytest.mark.parametrize("how", ["directory", "module"])
def test_the_package_runs_as_the_command(tmp_path, how):
    """`python <src>/llm_agents/codex` reaches `__main__.py` with `src/` NOT
    on the path, so the package's imports resolve only because that file
    puts it there; `python -m` needs none of it. A subprocess is the only way
    to test either: in-process the path is already fixed. Without a host the
    one line on stderr is the empty policy's notice; nothing else may be there,
    since a model reads this output (the PEP 366 spelling of the path fix
    prints a DeprecationWarning per run)."""
    command = ([str(SRC / "llm_agents" / "codex")] if how == "directory"
               else ["-m", "llm_agents.codex"])
    env = {**os.environ, paths.STATE_DIR_ENV: str(tmp_path)}
    if how == "module":
        env["PYTHONPATH"] = str(SRC)
    done = subprocess.run([sys.executable, *command, "status"], cwd=tmp_path,
                          capture_output=True, text=True, timeout=60, env=env)
    assert done.returncode == 0, done.stderr
    assert "no codex agents" in done.stdout
    assert done.stderr.startswith("codex_agent: no host policy given: ")
    assert done.stderr.count("\n") == 1, done.stderr


def test_the_directory_run_prefers_its_own_src(tmp_path):
    """Another llm-loop reachable through PYTHONPATH (an older revision) must
    not shadow the one beside the package being run: an older one fails on
    new names, a different one silently swaps the stream rule."""
    fake = tmp_path / "elsewhere" / "llm_loop"
    fake.mkdir(parents=True)
    (fake / "__init__.py").write_text("", encoding="utf-8")
    (fake / "wire.py").write_text("raise ImportError('the other copy')\n",
                                  encoding="utf-8")
    done = subprocess.run(
        [sys.executable, str(SRC / "llm_agents" / "codex"), "--help"],
        capture_output=True, text=True, timeout=60, cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(fake.parent)})
    assert done.returncode == 0, done.stderr


# --- context window -------------------------------------------------------


def _usage(total: dict, last: dict, window: int) -> dict:
    return _event("thread/tokenUsage/updated", {"tokenUsage": {
        "total": total, "last": last, "modelContextWindow": window}})


def test_thread_occupancy_is_read_from_last_not_from_the_running_total():
    """The two numbers differ by an order of magnitude on a real turn (total
    1.10M against last 88.8k in a 258.4k window): `total` counts the thread once
    per request and answers "what did this cost", while `last` is what the
    thread OCCUPIES now. Reading occupancy off `total` would report a window
    overrun on a turn that was a third of the way in."""
    runner = TurnRunner()
    runner.on_event(_usage({"inputTokens": 1_082_097, "outputTokens": 20_340},
                           {"totalTokens": 88_764}, 258_400))
    assert runner.outcome.input_tokens == 1_082_097
    assert runner.outcome.context_tokens == 88_764
    assert runner.outcome.context_window == 258_400


def test_a_crowded_thread_is_told_to_start_a_new_agent():
    """Codex's window is about a quarter of this script's caller's, and a resume
    re-sends the whole thread — so the caller must hear about the ceiling before
    it pays for a `send` that starts from there."""
    crowded = TurnOutcome(context_tokens=200_000, context_window=258_400)
    assert "new `spawn`" in cli._context_pressure(crowded)
    roomy = TurnOutcome(context_tokens=20_000, context_window=258_400)
    assert cli._context_pressure(roomy) == ""
    # A server that reports no window must not produce a share of nothing.
    assert cli._context_pressure(TurnOutcome(context_tokens=200_000)) == ""
    assert "258.4k" in cli._context_share(crowded)


def test_a_malformed_registry_entry_is_an_error_not_a_silent_drop(tmp_path,
                                                                  monkeypatch):
    """An entry that is not an object used to be filtered out on read, so the
    next write deleted it — the same silent loss the file-level check exists to
    prevent, one level down."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    registry = Registry()
    registry.path.write_text('{"good": {"threadId": "t1"}, "broken": "oops"}',
                             encoding="utf-8")
    with pytest.raises(RegistryError):
        registry.load()


def test_reusing_a_name_reports_the_thread_it_displaced(tmp_path, monkeypatch):
    """Reuse is the default, so the id of the thread being left behind is the
    only way the caller can still find it (`codex agents` lists it); losing it
    silently would make reuse feel like deletion."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    registry = Registry()
    registry.reserve(AgentRecord(name="rev", thread_id="old-thread"), replace=True)
    displaced = registry.reserve(AgentRecord(name="rev"), replace=True)
    assert displaced == "old-thread"
    assert registry.reserve(AgentRecord(name="fresh"), replace=True) == ""


def test_a_reused_name_archives_the_previous_log_and_answer(tmp_path, monkeypatch):
    """Appending would make `logs`/`result` mix two unrelated threads under one
    name; deleting would throw away the findings that usually prompted the
    rerun."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    store = AgentStore("rev")
    store.append_events([{"_meta": events.TURN_META, "prompt": "old turn"}])
    store.write_answer("old answer")

    store.archive()

    assert not store.has_events()
    assert store.read_answer() is None
    archived_log, archived_answer = store.archived()
    assert [m.get("prompt") for m in events.iter_log(archived_log)] == ["old turn"]
    assert archived_answer.read_text(encoding="utf-8") == "old answer"
    # Nothing else in the directory: the archive moved, it did not copy.
    assert sorted(store.dir.iterdir()) == sorted(store.archived())


def test_two_archives_in_one_second_keep_both_runs(tmp_path, monkeypatch):
    """`Path.replace` overwrites a file target, so a second archive under the
    same second-resolution stamp (a `spawn` failing at once, then a scripted
    retry) used to replace the earlier run's log with the failed one's."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    monkeypatch.setattr(time, "strftime", lambda fmt, *args: "20261002-120000")
    store = AgentStore("rev")
    for run in ("first", "second", "third"):
        store.append_events([{"_meta": events.TURN_META, "prompt": run}])
        store.write_answer(f"{run} answer")
        store.archive()

    archived = store.archived()
    logs, answers = archived[:3], archived[3:]
    # Oldest first, though `<stamp>-2` sorts before `<stamp>` as a plain string.
    assert [[m.get("prompt") for m in events.iter_log(p)] for p in logs] == [
        ["first"], ["second"], ["third"]]
    assert [p.read_text(encoding="utf-8") for p in answers] == [
        "first answer", "second answer", "third answer"]
    # A log and its answer share the suffix, so they still pair by name.
    assert [p.name.split(".")[1] for p in logs] == [
        p.name.split(".")[1] for p in answers]


def test_two_scratch_archives_in_one_second_do_not_fail(tmp_path, monkeypatch):
    """`replace` onto an existing workspace archive raises, so a second
    scratch `spawn` of one name in one second used to fail."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    monkeypatch.setattr(time, "strftime", lambda fmt, *args: "20261002-120000")
    workspace = paths.scratch_dir("rev")
    try:
        for run in ("first", "second"):
            workspace.mkdir(parents=True, exist_ok=True)
            (workspace / "left.txt").write_text(run, encoding="utf-8")
            cli._archive_scratch("rev")
        archived = sorted(path for path in workspace.parent.iterdir()
                          if path.name.startswith(f"{workspace.name}."))
        assert sorted((p / "left.txt").read_text(encoding="utf-8")
                      for p in archived) == ["first", "second"]
    finally:
        for path in workspace.parent.glob(f"{workspace.name}*"):
            shutil.rmtree(path, ignore_errors=True)


def test_a_torn_last_line_does_not_swallow_the_next_turn(tmp_path, monkeypatch):
    """A writer killed mid-line leaves no final newline; the next opening line
    glued onto that fragment would be one unparseable line, and `status` would
    keep reporting the turn before it."""
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    store = AgentStore("w")
    store.append_events([{"_meta": events.TURN_META, "prompt": "old",
                          "at": "2026-09-13 10:00:00"}])
    with store.events_path.open("a", encoding="utf-8") as handle:
        handle.write('{"method": "item/comp')
    store.append_events([{"_meta": events.TURN_META, "prompt": "new",
                          "at": "2026-09-13 11:00:00"}])
    assert store.last_turn().started == "2026-09-13 11:00:00"


def test_a_registry_failure_is_not_reported_as_a_failed_turn():
    """`run_turn` catches RuntimeError to turn protocol trouble into an outcome.
    A RegistryError caught there would be announced as a failed turn — and the
    thread id, the one thing that must survive, would be dropped with it."""
    assert not issubclass(RegistryError, RuntimeError)


# --- the on-screen counter ------------------------------------------------

# The other half of these lives in `extras/agent-counter/`, and is pinned by
# `AgentCounter.exe --selftest`: the count, an abrupt client death, the start
# race. Only a built exe can serve a named pipe (the stdlib can connect to one
# but cannot create one), so the round trip below is the single place both
# halves are exercised together — and it is skipped rather than faked when the
# exe is absent, because a green test that proved nothing is worse than a skip.
# The counter is a Windows named pipe: off Windows `agent_counter.announce`
# yields an empty Beacon before it opens anything, so there is nothing to pin.
windows_counter = pytest.mark.skipif(os.name != "nt",
                                     reason="announce is a no-op off Windows")


@windows_counter
def test_a_turn_tells_the_counter_that_it_started(tmp_path, monkeypatch):
    """The one thing no other test here pins: the PLACE of the announcement.

    Every other beacon test calls `announce` itself, and the autouse fixture
    switches it off for the turn tests — so deleting the context manager from
    `run_turn` left this whole suite green while no production turn registered
    ever again."""
    monkeypatch.delenv(beacon.DISABLE_ENV, raising=False)
    sent = []
    closed = []

    class _Handle:
        def write(self, data):
            sent.append(data)

        def close(self):
            closed.append(True)

    monkeypatch.setattr(beacon, "_open_or_start", _Handle)
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "plain", name="w")

    assert outcome.status == "completed"
    assert json.loads(sent[0])["label"].startswith("w@")
    assert json.loads(sent[0])["agent_type"] == "codex"
    # Closing IS the decrement, so a turn that ends must let the handle go.
    assert closed


class _RecordingHandle:
    def __init__(self, sent):
        self.sent = sent

    def write(self, data):
        self.sent.append(json.loads(data))

    def close(self):
        pass


@windows_counter
def test_a_turn_tells_the_counter_its_weekly_remainder(tmp_path, monkeypatch, capsys):
    """The figure comes off the turn's own `account/rateLimits/updated`, as
    the remainder, once per change; a report with no weekly window keeps
    what is shown. Repeated reports must not become repeated writes."""
    monkeypatch.delenv(beacon.DISABLE_ENV, raising=False)
    monkeypatch.setattr(beacon, "_week_complained", set())
    sent = []
    monkeypatch.setattr(beacon, "_open_or_start", lambda: _RecordingHandle(sent))
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "rate-limits", name="w")

    assert outcome.status == "completed"
    assert [message.get("week_left") for message in sent] == [None, 17, 10]
    assert all(message["agent_type"] == "codex" for message in sent)
    assert "weekly-limit" not in capsys.readouterr().err


@windows_counter
def test_a_turn_without_a_weekly_figure_tells_the_counter_log_once(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv(beacon.DISABLE_ENV, raising=False)
    monkeypatch.setattr(beacon, "_week_complained", set())
    sent = []
    monkeypatch.setattr(beacon, "_open_or_start", lambda: _RecordingHandle(sent))
    wire.run_fake_turn(tmp_path, monkeypatch, "plain", name="w")

    assert all("week_left" not in message for message in sent)
    assert "agent_counter: no weekly-limit figure for codex" in capsys.readouterr().err


def test_a_resent_attempt_keeps_feeding_the_counter_weekly_figure():
    """`TurnRunner(earlier)` is how a service drop and a follow-up start their
    attempt, so the sink must travel with it or the badge goes stale."""
    reported = []
    first = turn.TurnRunner(week_used=lambda used, why: reported.append((used, why)))
    turn.TurnRunner(first).on_event({"method": "account/rateLimits/updated", "params": {
        "rateLimits": {"primary": {"usedPercent": 30, "windowDurationMins": 10080}}}})
    assert reported == [(30.0, "")]


def test_an_unreadable_rate_limit_report_does_not_break_the_turn():
    """The weekly figure is optional telemetry: a report the parser cannot
    read (`resetsAt` past datetime's range) is "no figure" with the reason,
    not an exception out of the turn's event pump."""
    reported = []
    runner = turn.TurnRunner(week_used=lambda used, why: reported.append((used, why)))
    runner.on_event({"method": "account/rateLimits/updated", "params": {
        "rateLimits": {"primary": {"usedPercent": 30, "windowDurationMins": 10080,
                                   "resetsAt": 1e20}}}})
    assert len(reported) == 1
    assert reported[0][0] is None
    assert "could not be read" in reported[0][1]


def test_the_kill_switch_keeps_a_gate_run_off_the_screen(monkeypatch):
    """With the switch off nothing may touch the wire — otherwise every test
    above this one puts a window on the operator's screen."""
    monkeypatch.setenv(beacon.DISABLE_ENV, "0")

    def explode():
        raise AssertionError("the beacon opened the pipe with the switch off")

    monkeypatch.setattr(beacon, "_open_or_start", explode)
    with beacon.announce("x"):
        pass


def test_codex_provider_counter_switch_survives_shared_client_extraction(monkeypatch):
    from llm_agents.codex import beacon as codex_beacon
    monkeypatch.setenv(beacon.DISABLE_ENV, "1")
    monkeypatch.setenv(codex_beacon.DISABLE_ENV, "0")

    def explode():
        raise AssertionError("Codex-specific switch did not suppress the shared counter")

    monkeypatch.setattr(beacon, "_open_or_start", explode)
    with codex_beacon.announce("codex-test"):
        pass


def test_an_absent_counter_costs_the_turn_nothing(monkeypatch, tmp_path):
    """The badge is a decoration, and a decoration that can fail a turn is worse
    than no decoration. An unbuilt exe must also not be started."""
    monkeypatch.delenv(beacon.DISABLE_ENV, raising=False)
    monkeypatch.setattr(beacon, "_complained", False)
    monkeypatch.setattr(beacon, "_connect", lambda: None)
    monkeypatch.setenv(beacon.EXE_ENV, str(tmp_path / "not-built.exe"))
    spawned = []
    monkeypatch.setattr(beacon, "_spawn", spawned.append)
    with beacon.announce("x"):
        pass
    assert spawned == []


def test_a_turn_holds_a_live_record_naming_its_tree_and_server(tmp_path, monkeypatch):
    """The worktree pool refuses a slot a live record names
    (`llm_agents.git.live_workers`): the record must exist for the whole turn,
    name the agent's cwd and its writable roots, count the app-server too
    (a wrapper killed alone leaves it running), and be gone afterwards."""
    from llm_agents.git import live_workers
    seen = []
    add = live_workers.LiveRecord.add_process

    def spy(record, pid):
        add(record, pid)
        found = live_workers.live_workers(tmp_path / "tree" / "sub", prune=False)
        seen.append((pid, found))
        active.append(live_workers.job_active_processes(found[0].job) if found else None)

    active = []

    monkeypatch.setattr(live_workers.LiveRecord, "add_process", spy)
    monkeypatch.setattr(wire, "AgentRecord", lambda **kw: AgentRecord(
        **kw, writable=[str(tmp_path / "extra")]))
    (tmp_path / "tree").mkdir()
    (tmp_path / "extra").mkdir()
    wire.run_fake_turn(tmp_path, monkeypatch, "plain", cwd=tmp_path / "tree",
                       sandbox="workspace-write")
    assert len(seen) == 1
    server, found = seen[0]
    assert [w.name for w in found] == ["w", "w"]
    assert [pid for w in found for pid, _ in w.processes] == [os.getpid(), server]
    wanted = {live_workers.canonical(tmp_path / "tree"), live_workers.canonical(tmp_path / "extra")}
    wanted |= {live_workers.canonical(p) for p in sandbox.sandbox_temp_dirs(
        AgentRecord(name="w", sandbox="workspace-write"))}
    assert wanted <= set(found[0].roots)
    if sys.platform == "win32":
        # The server runs in the turn's job, which the record names.
        assert found[0].job and found[0].job == found[1].job
        assert active[0] >= 1
    assert live_workers.live_workers(tmp_path / "tree") == []


@pytest.mark.parametrize("mode", ["workspace-write", sandbox.SCRATCH_WRITE])
def test_the_only_temp_folder_is_the_one_the_guard_holds(tmp_path, monkeypatch, mode):
    """Reviews of c390e64: Codex grants the COMMAND environment's TEMP/TMP
    and /tmp beside the roots, and the user's Codex config shapes that
    environment, so a TEMP of `C:\\g` would grant sibling slots unseen. The
    policy excludes both grants, and the app-server's TEMP names the scratch
    folder, which is a root and is in the guard."""
    from llm_agents.git import live_workers
    shared = tmp_path / "shared"
    (shared / "repo-wt1").mkdir(parents=True)
    (tmp_path / "tree").mkdir()
    for name in ("TEMP", "TMP", "TMPDIR"):
        monkeypatch.setenv(name, str(shared))
    held = []
    add = live_workers.LiveRecord.add_process

    def spy(record, pid):
        add(record, pid)
        try:
            live_workers.pool_guard(shared / "repo-wt1").release()
            held.append(False)
        except live_workers.Busy:
            held.append(True)

    monkeypatch.setattr(live_workers.LiveRecord, "add_process", spy)
    wire.run_fake_turn(tmp_path, monkeypatch, "plain", cwd=tmp_path / "tree", sandbox=mode)
    assert held == [False]
    policy = wire.first_request(tmp_path, "turn/start")["params"]["sandboxPolicy"]
    assert policy["excludeTmpdirEnvVar"] is True and policy["excludeSlashTmp"] is True
    record = AgentRecord(name="w", cwd=str(tmp_path / "tree"), sandbox=mode)
    scratch = str(paths.scratch_dir("w"))
    assert set(sandbox.temp_environment(record).values()) == {scratch}
    assert sandbox.sandbox_temp_dirs(record) == [Path(scratch)]


def test_a_turn_is_refused_while_a_pool_command_holds_its_tree(tmp_path, monkeypatch):
    from llm_agents.git import live_workers
    (tmp_path / "tree").mkdir()
    with live_workers.pool_guard(tmp_path / "tree"):
        with pytest.raises(SystemExit, match="a worktree pool command is acting"):
            wire.run_fake_turn(tmp_path, monkeypatch, "plain", cwd=tmp_path / "tree")


def test_a_turn_that_could_write_the_live_worker_folder_is_refused(tmp_path, monkeypatch):
    from llm_agents.git import live_workers
    (tmp_path / "tree").mkdir()
    monkeypatch.setenv(live_workers.LIVE_DIR_ENV, str(tmp_path / "tree" / "registry"))
    with pytest.raises(SystemExit, match="overlaps the live-worker folder"):
        wire.run_fake_turn(tmp_path, monkeypatch, "plain", cwd=tmp_path / "tree",
                           sandbox="workspace-write")


def test_a_wire_that_breaks_mid_announcement_is_swallowed(monkeypatch):
    """Every OSError on this path is one the turn must survive: the counter can
    be killed between the connect and the hello."""
    monkeypatch.delenv(beacon.DISABLE_ENV, raising=False)
    monkeypatch.setattr(beacon, "_complained", False)

    def die():
        raise OSError("the pipe went away")

    monkeypatch.setattr(beacon, "_open_or_start", die)
    with beacon.announce("x"):
        pass


    # Other Codex/Claude workers can start or finish during this probe, so their
    # contributions must not turn our successful close into a failing count.
