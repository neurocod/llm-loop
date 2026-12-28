"""A dropped Codex turn keeps its server while its children run."""

import json
import os
import re
import time
from contextlib import contextmanager

import pytest

from llm_agents.codex import (
    cli, events, held_report, paths, protocol, report_snapshots, service, steer, subagent_wait,
    subagents, turn,
)
from llm_agents.codex.store import AgentStore
from llm_agents.codex.registry import Registry
from llm_agents.codex.testing import wire
from llm_agents.codex.testing.fixtures import no_badge, worker_report  # noqa: F401
from llm_agents.codex.testing.wire import LOGGED_DROP
from llm_agents.codex.turn import TurnRunner
from llm_loop import appserver
from codex_wire_support import (
    _asked, _cli, _event, _fates, _interrupts, _sub_agent_lines,
)
from codex_wire_support import network_clock, network_clock_base, servers  # noqa: F401
from core_policy import core_main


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

    def wait_for(arrives, reachable=lambda: True):
        def check():
            while arrives is not None and not arrived(arrives):
                assert not clock.hung, "never arrived"
                time.sleep(0.005)
            return reachable()
        return check

    def run(scenario, *, pauses=(0.0, 0.0), arrives=None, reachable=lambda: True,
            **kwargs):
        monkeypatch.setattr(turn, "SERVICE_RETRY_PAUSES_S", pauses)
        kwargs.setdefault("sleep", clock.skip)
        return wire.run_fake_turn(tmp_path, monkeypatch, scenario,
                                  timeout=turn.DEFAULT_TURN_TIMEOUT_S,
                                  reachable=wait_for(arrives, reachable), **kwargs)

    run.wait_for = wait_for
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
    # The fresh server replayed A's edit and bill before replying to resume.
    trace = AgentStore("w").last_turn()
    assert trace.file_changes == outcome.file_changes == 2
    assert outcome.input_tokens == 100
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


def test_context_of_held_turn_spanning_reachability(tmp_path, monkeypatch, held_turn):
    def pause(server, attempt, wait, seconds, sleep):
        deadline = held_turn.clock.monotonic() + held_turn.clock.HANG_S
        while not server.finished and not attempt.subs.main_running:
            assert subagent_wait._pump_held(server, attempt, deadline)
        assert attempt.active_turn == "t-self"

    def reachable():
        (tmp_path / "checked").touch()
        return True

    monkeypatch.setattr(turn, "pump_pause", pause)
    outcome = held_turn("held-wakes", reachable=reachable)
    assert outcome.service_retries == 1
    assert AgentStore("w").last_turn().context_tokens == outcome.context_tokens == 145000


@pytest.mark.parametrize("reply", ["noted", ""])
@pytest.mark.parametrize("draft", [None, "failed", "unfinished"])
@pytest.mark.parametrize("silent_successor", [False, True])
def test_a_main_turn_in_the_pause_is_tracked_but_the_verdict_stays_the_drop(
        reply, draft, silent_successor):
    """Its answer is kept for a resend that says nothing, but as the attempt's
    verdict it would end the retries with half a task."""
    runner = TurnRunner()
    runner.outcome.thread_id = "th-main"

    def main_turn(turn_id, text, status, **fields):
        yield _event(protocol.N_TURN_STARTED, {"threadId": "th-main", "turn": {"id": turn_id}})
        if text:
            yield _event(protocol.N_ITEM_COMPLETED, {
                "threadId": "th-main", "turnId": turn_id,
                "item": {"type": "agentMessage", "phase": "final_answer", "text": text}})
        if status:
            yield _event(protocol.N_TURN_COMPLETED, {"threadId": "th-main", "turn": {
                "id": turn_id, "status": status, **fields}})

    for message in main_turn("t-1", "half", "failed", error=LOGGED_DROP["params"]["error"]):
        runner.on_event(message)
    verdict = runner.main_verdict()
    assert turn._service_drop(runner.outcome) and not runner.subs.main_running
    running = []
    for message in main_turn("t-2", reply, "completed"):
        runner.on_held_event(message)
        running.append(runner.subs.main_running)
        assert runner.main_verdict() == verdict and turn._service_drop(runner.outcome)
    assert running == ([True, True, False] if reply else [True, False])
    if draft:
        for message in main_turn("t-3", "discard me", "failed" if draft == "failed" else None):
            runner.on_held_event(message)
    if silent_successor:
        for message in main_turn("t-4", "", "completed"):
            runner.on_held_event(message)
    assert runner.subs.main_running == (draft == "unfinished")
    assert runner.main_verdict() == verdict and turn._service_drop(runner.outcome)
    assert runner.outcome.text == runner.outcome.message_text == (reply or "half")
    assert runner._held_answer == ("half", "half")
    resent = TurnRunner()
    turn._carry_over(runner, resent)
    assert resent.outcome.text == (reply or "half")


@pytest.mark.parametrize("stop", ["failed", "unfinished"])
def test_silent_resend_after_held_draft(tmp_path, held_turn, stop):
    outcome = held_turn(f"held-draft-{stop}", arrives=KID_ENDED)
    assert outcome.status == "completed" and outcome.service_retries == 1
    assert len(held_turn.servers) == (2 if stop == "unfinished" else 1)
    assert len(wire.turn_starts(tmp_path)) == 2
    for answer in (outcome.text, AgentStore("w").read_answer()):
        assert answer.startswith("partial report") and "discard me" not in answer


@pytest.mark.parametrize("scenario", ["held-die", "held-die-failed"])
def test_held_server_without_automatic_turn_keeps_child_file(held_turn, worker_report, scenario):
    record, report = worker_report
    ended = _turn_event(protocol.N_TURN_COMPLETED, "t-a")
    held_turn.when(ended, lambda: report.write_bytes(b"child file"))
    held_turn(scenario, arrives=ended, sandbox=record.sandbox, role=record.role)
    assert report.read_bytes() == b"child file"


@pytest.fixture
def write_on_start(held_turn, worker_report):
    _, report = worker_report

    def write(name, data):
        held_turn.when(_turn_event(protocol.N_TURN_STARTED, name),
                       lambda: report.write_bytes(data))

    return write


@pytest.fixture(params=[None, b"partial"])
def held_draft(request, write_on_start):
    if request.param:
        write_on_start("t-main1", request.param)
    write_on_start("t-self", b"draft")
    return request.param


def _check_report(outcome, report, expected, retries=1):
    assert outcome.status == "completed" and outcome.service_retries == retries
    if expected is None:
        assert not report.exists() and outcome.report_source == "message"
        assert outcome.text.startswith("partial report") and "discard me" not in outcome.text
        assert AgentStore("w").read_answer() == outcome.text
    else:
        assert report.read_bytes() == expected
        assert outcome.report_source == "file" and outcome.text.startswith(expected.decode())


def _check_partial_message(outcome, error):
    assert outcome.status == "completed" and outcome.service_retries == 1
    assert outcome.report_source == "message" and outcome.text.startswith("partial report")
    assert outcome.report_read_error == error
    assert AgentStore("w").read_answer() == outcome.text


@pytest.mark.parametrize("stop", ["failed", "unfinished"])
def test_held_child_before_draft(held_turn, worker_report, held_draft, stop):
    record, report = worker_report
    held_turn.when(lambda m: (events.completed_item(m) or {}).get("text") == "the kid's result",
                   lambda: report.write_bytes(b"child file"))
    outcome = held_turn("held-draft-child-first-" + stop,
                        arrives=_turn_event(protocol.N_TURN_STARTED, "t-self"),
                        sandbox=record.sandbox, role=record.role)
    _check_report(outcome, report, b"child file")


@pytest.mark.parametrize("mode", [
    "redrop-failed", "redrop-success", "redrop-rehold-failed", "redrop-rehold-success",
    "redrop-unchanged-failed", "child-first-redrop-unchanged-failed",
    "redrop-early-failed", "redrop-rehold-unchanged-failed"])
def test_held_redrop(held_turn, worker_report, held_draft, write_on_start, mode):
    record, report = worker_report
    arrivals = [_turn_event(protocol.N_TURN_COMPLETED, "t-self")
                if mode.startswith("child-first") else KID_ENDED]
    expected = held_draft
    if "unchanged" not in mode:
        expected = b"new partial"
        write_on_start("t-main2", expected)
    if "rehold" in mode:
        held_turn.when(_turn_event(protocol.N_TURN_STARTED, "t-main2"),
                       lambda: arrivals.append(_turn_event(protocol.N_TURN_COMPLETED, "t-kid2")))
        held_turn.when(lambda m: (events.completed_item(m) or {}).get("text") == "child finished",
                       lambda: report.write_bytes(b"child file"))
        expected = b"child file"
    outcome = held_turn("held-draft-" + mode, arrives=lambda m: arrivals[-1](m),
                        sandbox=record.sandbox, role=record.role)
    if mode == "redrop-unchanged-failed":
        assert outcome.status == "completed" and outcome.service_retries == 2
        assert report.read_bytes() == b"draft"
        assert outcome.report_read_error == "AmbiguousReportWriter"
        assert outcome.report_source == "message" and outcome.text.startswith("partial report")
    else:
        _check_report(outcome, report, expected, retries=2)


def test_held_network_timeout(held_turn, worker_report, held_draft, write_on_start):
    record, report = worker_report
    write_on_start("t-main2", b"network partial")
    held_turn.when(lambda m: m.get("method") == protocol.N_ERROR
                   and m["params"].get("turnId") == "t-main2",
                   lambda: held_turn.clock.skip(
                       turn.DEFAULT_TURN_TIMEOUT_S + service.NETWORK_WAIT_GAP_S + 1))
    outcome = held_turn("held-draft-network-failed", arrives=KID_ENDED,
                        sandbox=record.sandbox, role=record.role)
    assert len(held_turn.servers) == 2
    _check_report(outcome, report, b"network partial", retries=2)


def test_held_timeout(held_turn, worker_report, held_draft):
    record, report = worker_report

    def timeout():
        report.write_bytes(b"timed out partial")
        held_turn.clock.skip(turn.DEFAULT_TURN_TIMEOUT_S + 1)

    held_turn.when(_turn_event(protocol.N_TURN_STARTED, "t-main2"), timeout)
    outcome = held_turn("held-draft-timeout-failed", arrives=KID_ENDED,
                        sandbox=record.sandbox, role=record.role)
    assert outcome.status == "timeout" and report.read_bytes() == b"timed out partial"


@pytest.mark.parametrize("scenario", ["held-self-fail-file", "held-self-late-fail-file"])
@pytest.mark.parametrize("replace", [True, False])
def test_held_failure_around_reply(held_turn, worker_report, held_draft, write_on_start,
                                   scenario, replace):
    record, report = worker_report
    if replace:
        write_on_start("t-main2", b"replacement")
    outcome = held_turn(scenario, arrives=KID_ENDED, sandbox=record.sandbox, role=record.role)
    _check_report(outcome, report, b"replacement" if replace else held_draft)


@pytest.mark.parametrize("scenario", [
    "held-limit-early",
    "held-child-resend-pending", "held-child-resend-late", "held-child-resend-write-late"])
@pytest.mark.parametrize("original", [None, b"partial"])
def test_file_before_sibling_failure(held_turn, worker_report, scenario, original):
    record, report = worker_report
    if original:
        held_turn.when(_turn_event(protocol.N_TURN_STARTED, "t-main1"),
                       lambda: report.write_bytes(original))
    child = scenario.startswith("held-child-")
    expected = b"child file" if child else b"resend file"
    if child:
        held_turn.when(lambda m: (events.completed_item(m) or {}).get("text") == "the kid's result",
                       lambda: report.write_bytes(expected))
    else:
        held_turn.when(_turn_event(protocol.N_TURN_STARTED, "t-main2"),
                       lambda: report.write_bytes(expected))
    if scenario == "held-child-resend-write-late":
        held_turn.when(_turn_event(protocol.N_TURN_STARTED, "t-self"),
                       lambda: report.write_bytes(b"draft"))
    outcome = held_turn(scenario, sandbox=record.sandbox, role=record.role)
    assert report.read_bytes() == expected
    if scenario == "held-limit-early":
        assert outcome.error_kind == "usageLimitExceeded"
    else:
        assert outcome.status == "completed" and outcome.report_source == "file"
        assert outcome.text.startswith(expected.decode())


@pytest.mark.parametrize("original", [None, b"partial"])
@pytest.mark.parametrize("automatic_first", [True, False])
@pytest.mark.parametrize("resend", [True, False])
@pytest.mark.parametrize("automatic", [True, False])
def test_overlapping_resend_file(held_turn, worker_report, write_on_start, original, automatic_first,
                                 resend, automatic):
    record, report = worker_report

    if original:
        write_on_start("t-main1", original)
    if resend:
        write_on_start("t-main2", b"replacement")
    if automatic:
        write_on_start("t-self", b"draft")
    scenario = "held-self-overlap-file" if automatic_first else "held-self-restored"
    outcome = held_turn(scenario, arrives=KID_ENDED, sandbox=record.sandbox, role=record.role)
    assert outcome.status == "completed"
    # Only writes visible before the second announcement have a sole author.
    ambiguous = resend if automatic_first else automatic
    expected = original if automatic_first else (b"replacement" if resend else original)
    if ambiguous:
        expected = b"replacement" if automatic_first else b"draft"
        assert outcome.report_read_error == "AmbiguousReportWriter"
    assert (report.read_bytes() if report.exists() else None) == expected
    if expected and not ambiguous:
        assert outcome.report_source == "file" and outcome.text.startswith(expected.decode())
    else:
        assert outcome.report_source == "message"
        assert outcome.text.startswith("partial report" if automatic_first else "## Findings")
    assert "draft" not in outcome.text
    assert AgentStore("w").read_answer() == outcome.text


@pytest.mark.parametrize("stop", ["failed", "unfinished"])
def test_child_finishing_inside_failed_automatic_turn(held_turn, worker_report, stop):
    record, report = worker_report
    held_turn.when(lambda m: (events.completed_item(m) or {}).get("text") == "the kid's result",
                   lambda: report.write_bytes(b"child file"))
    outcome = held_turn("held-draft-child-inside-" + stop, arrives=KID_ENDED,
                        sandbox=record.sandbox, role=record.role)
    assert report.read_bytes() == b"child file"
    assert outcome.report_read_error == "AmbiguousReportWriter"


def _reply_order(order, reply):
    return "p" + order if reply == "before" else order + "p"


@pytest.mark.parametrize("reply", ["before", "after"])
@pytest.mark.parametrize("stop, child_status", [
    ("failed", "completed"), ("both-failed", "failed"), ("unfinished", "completed"),
    ("success", "completed"), ("reverse", "completed"),
])
@pytest.mark.parametrize("file", [False, True])
def test_held_automatic_selection(
        held_turn, worker_report, write_on_start, stop, child_status, reply, file):
    record, report = worker_report
    if file:
        write_on_start("t-main1", b"partial file")
        write_on_start("t-a", b"older file")
        write_on_start("t-b", b"selected file")
    scenario = f"held-writers-overlap-{stop}-" + _reply_order("rR", reply)
    outcome = held_turn(scenario, arrives=_turn_event(protocol.N_TURN_COMPLETED, "t-a"),
                        sandbox=record.sandbox, role=record.role)
    assert len(held_turn.servers) == (2 if stop == "unfinished" else 1)
    assert [m["params"]["turn"]["status"] for m in AgentStore("w").events()
            if KID_ENDED(m)] == [child_status]
    # B superseded A at start. A cannot supply a fallback or replace B
    # by finishing last, even though its verdict is successful.
    selected = stop in ("success", "reverse")
    if file:
        _check_report(outcome, report, b"selected file" if selected else b"partial file")
        assert not outcome.report_read_error
    else:
        assert outcome.status == "completed" and outcome.service_retries == 1
        assert outcome.report_source == "message" and not report.exists()
        assert outcome.text.startswith("selected answer" if selected else "partial report")
        assert outcome.report_read_error == "FileNotFoundError"
    assert AgentStore("w").read_answer() == outcome.text


def _deny_reads(report, count):
    read = type(report).read_bytes
    failures = []

    def locked(path):
        if path == report and len(failures) < count:
            failures.append(path)
            raise PermissionError
        return read(path)

    return failures, locked


@pytest.mark.parametrize("reply", ["before", "after"])
@pytest.mark.parametrize("order, write, expected", [
    ("raAbBR", "b", None), ("arAbBR", "b", None),
    ("rabABR", "b", None), ("abrBAR", "b", None), ("rabBAR", "a", None),
    ("rabcABCR", "c", None),
    ("aAbBrR", "b", b"partial"), ("aAbBrR", "r", b"final"),
    ("rakRA", "", b"partial"), ("akrRA", "", b"partial"),
    ("aAkrR", "child", b"final"), ("aAkrR", "draft-child", b"final"),
    ("rkaRA", "child", b"final"), ("akrRA", "a", None),
    ("raAbBR", "r", b"final"), ("raAbBR", "empty", b""),
    ("rabABR", "late", b"final"),
    ("sSaAbBrR", "several", b"good"),
    ("abABcCrR", "after-dispute", b"partial"),
    ("rabABR", "recover", b"partial"),
])
def test_writer_boundaries(held_turn, worker_report, write_on_start, reply, order, write, expected):
    record, report = worker_report
    write_on_start("t-main1", b"partial")
    if write.endswith("child"):
        if write == "draft-child":
            write_on_start("t-a", b"draft")
        held_turn.when(lambda m: (events.completed_item(m) or {}).get("text") == "the kid's result",
                       lambda: report.write_bytes(b"final"))
    elif write == "several":
        write_on_start("t-s", b"good")
        write_on_start("t-a", b"first draft")
        write_on_start("t-b", b"second draft")
    elif write == "after-dispute":
        write_on_start("t-b", b"disputed")
        write_on_start("t-c", b"draft")
    elif write in ("late", "recover"):
        write_on_start("t-a", b"ambiguous")
        held_turn.when(_turn_event(protocol.N_TURN_COMPLETED, "t-b"),
                       lambda: report.write_bytes(expected))
    elif write in ("r", "empty"):
        write_on_start("t-main2", b"final" if write == "r" else b"")
    elif write:
        write_on_start("t-" + write, b"draft")
    outcome = held_turn("held-writers-" + _reply_order(order, reply),
                        arrives=None if "k" in order else KID_ENDED,
                        sandbox=record.sandbox, role=record.role)
    assert outcome.status == "completed"
    assert report.read_bytes() == (expected if expected is not None else b"draft")
    assert outcome.report_read_error == ("AmbiguousReportWriter" if expected is None else "")
    assert outcome.report_source == ("file" if expected else "message")
    assert outcome.text.startswith(expected.decode() if expected else "partial report")
    assert AgentStore("w").read_answer() == outcome.text


@pytest.mark.parametrize("locked", [True, False])
def test_completed_before_later_writers_and_reply(
        held_turn, worker_report, write_on_start, monkeypatch, locked):
    record, report = worker_report
    write_on_start("t-main2", b"confirmed")
    write_on_start("t-a", b"first draft")
    write_on_start("t-b", b"second draft")
    errors, lock = _deny_reads(report, 2)

    if locked:
        held_turn.when(_turn_event(protocol.N_TURN_STARTED, "t-a"),
                       lambda: monkeypatch.setattr(type(report), "read_bytes", lock))
    outcome = held_turn("held-writers-rRaAbBp", arrives=KID_ENDED,
                        sandbox=record.sandbox, role=record.role)
    assert len(errors) == (2 if locked else 0)
    _check_report(outcome, report, b"confirmed")
    assert AgentStore("w").read_answer() == outcome.text


@pytest.mark.parametrize("order", ["ra", "ar"])
@pytest.mark.parametrize("hold", [True, False])
def test_drop_with_sibling(held_turn, worker_report, write_on_start, order, hold):
    record, report = worker_report
    write_on_start("t-main1", b"partial")
    write_on_start("t-a", b"draft")
    scenario = "held-writers-p" + order + "D" + ("h" if hold else "")
    outcome = held_turn(scenario, arrives=None if hold else KID_ENDED,
                        sandbox=record.sandbox, role=record.role)
    assert outcome.status == "completed" and outcome.service_retries == 2
    assert "draft" not in outcome.text
    assert AgentStore("w").read_answer() == outcome.text
    if order == "ra" or hold:
        assert outcome.text.startswith("partial report")
        assert report.read_bytes() == b"draft"
        assert outcome.report_read_error == "AmbiguousReportWriter"
    else:
        _check_report(outcome, report, b"partial", retries=2)


@pytest.mark.parametrize("reply", ["before", "after"])
@pytest.mark.parametrize("paused", [True, False])
def test_known_draft_before_failed_child(held_turn, worker_report, write_on_start, reply, paused):
    record, report = worker_report
    write_on_start("t-main1", b"partial")
    write_on_start("t-a", b"draft")
    order = "rR" if paused else "ZrR"
    sequence = _reply_order(order, reply)
    prefix = "held-writers-known-paused-" if paused else "held-writers-known-"
    outcome = held_turn(prefix + sequence, arrives=_turn_event(protocol.N_TURN_COMPLETED, "t-b"),
                        sandbox=record.sandbox, role=record.role)
    _check_report(outcome, report, b"partial")
    assert not outcome.report_read_error


@pytest.mark.parametrize("reply", ["before", "after"])
@pytest.mark.parametrize("order", ["aAKrR", "raKAR", "unnamed-raKAR", "unnamed-raTKAR",
                                   "raXZAR", "rakYAR", "rUaYAR", "rR"])
def test_child_at_observation(held_turn, worker_report, write_on_start, reply, order):
    record, report = worker_report
    write_on_start("t-main1", b"partial")
    if order == "aAKrR":
        write_on_start("t-a", b"disputed")
        held_turn.when(lambda m: (events.completed_item(m) or {}).get("text") == "the kid's result",
                       lambda: report.write_bytes(b"partial"))
    elif order == "rR":
        # A write after the last verdict but before the resend starts
        # cannot be the resend's answer.
        held_turn.when(KID_ENDED, lambda: report.write_bytes(b"observed"))
    else:
        write_on_start("t-main2", b"observed")
    prefix, sep, steps = order.rpartition("-")
    scenario = "held-writers-" + prefix + sep + _reply_order(steps, reply)
    outcome = held_turn(scenario, arrives=None if set("kKU").intersection(steps) else KID_ENDED,
                        sandbox=record.sandbox, role=record.role)
    if steps in ("raKAR", "raTKAR", "rUaYAR", "rR"):
        assert report.read_bytes() == b"observed"
        assert outcome.status == "completed" and outcome.report_source == "message"
        assert outcome.report_read_error == "AmbiguousReportWriter"
        assert outcome.text.startswith("partial report")
    else:
        _check_report(outcome, report, b"partial" if order == "aAKrR" else b"observed")
        assert not outcome.report_read_error
    assert AgentStore("w").read_answer() == outcome.text


@pytest.mark.parametrize("reply", ["before", "after"])
@pytest.mark.parametrize("boundary", [protocol.N_TURN_STARTED, protocol.N_TURN_COMPLETED])
@pytest.mark.parametrize("order", ["bBrR", "sSaArR", "aAbBrR"])
def test_unchanged_after_locked_start(
        held_turn, worker_report, write_on_start, monkeypatch, reply, order, boundary):
    record, report = worker_report
    write_on_start("t-main1", b"partial")
    write_on_start("t-s", b"confirmed")
    failures, locked = _deny_reads(report, 2)

    target = "a" if boundary == protocol.N_TURN_STARTED and order.startswith("s") else order[0]
    if order == "aAbBrR":
        write_on_start("t-a", b"draft")
        target = "b"
    held_turn.when(_turn_event(boundary, "t-" + target),
                   lambda: monkeypatch.setattr(type(report), "read_bytes", locked))
    outcome = held_turn("held-writers-" + _reply_order(order, reply),
                        arrives=KID_ENDED, sandbox=record.sandbox, role=record.role)
    assert len(failures) == 2
    _check_report(outcome, report, b"confirmed" if order.startswith("s") else b"partial")
    assert not outcome.report_read_error


@pytest.mark.parametrize("reply", ["before", "after"])
@pytest.mark.parametrize("change, order, draft_reads", [
    ("start", "aArR", 1),
    ("locked-start", "aArR", 1),
    ("locked-start-silent", "aArR", 1),
    ("locked-start", "aArXRZ", 1),
    ("disputed", "abABrR", 2),
    ("disputed-silent", "abABrR", 2),
    ("disputed", "abABrXRZ", 2),
    ("disputed", "abABrkR", 2),
    ("disputed", "abABrkcCR", 2),
    ("disputed-after-child", "abABrckCR", 3),
    ("disputed", "abABrcCXZR", 2),
    ("after-dispute", "abABcCrR", 1),
    ("verdict", "aArcCR", 3),
    ("verdict-after-lock", "aArbBcCR", 4),
])
def test_reused_readable_draft(
        held_turn, worker_report, write_on_start, monkeypatch, change, order, draft_reads, reply):
    record, report = worker_report
    silent = change.endswith("-silent")
    child_inside = "k" in order
    after_child = change == "disputed-after-child"
    shared = "rX" in order
    change = change.removesuffix("-silent").removesuffix("-after-child")
    write_on_start("t-main1", b"partial")
    writer = "t-b" if change == "disputed" else "t-a"
    if change == "after-dispute":
        write_on_start("t-b", b"disputed")
        writer = "t-c"
    write_on_start(writer, b"draft")
    reads = []
    original = type(report).read_bytes

    def read(path):
        data = original(path)
        if path == report:
            reads.append(data)
        return data

    held_turn.when(_turn_event(protocol.N_TURN_STARTED, writer),
                   lambda: monkeypatch.setattr(type(report), "read_bytes", read))
    if change == "locked-start":
        failures, locked = _deny_reads(report, 2)
        held_turn.when(_turn_event(protocol.N_TURN_COMPLETED, "t-main1"),
                       lambda: monkeypatch.setattr(type(report), "read_bytes", locked))
    if change in ("start", "locked-start", "disputed", "after-dispute"):
        if not silent:
            if after_child:
                # C first observes R's change and sees it unchanged after
                # the child ends. An ownerless change would retire the dispute.
                write_on_start("t-main2", b"other")
                held_turn.when(_turn_event(protocol.N_TURN_COMPLETED, "t-c"),
                               lambda: report.write_bytes(b"draft"))
            else:
                held_turn.when(_turn_event(protocol.N_TURN_COMPLETED, writer),
                               lambda: report.write_bytes(b"other"))
                if child_inside:
                    held_turn.when(lambda m: (events.completed_item(m) or {}).get("text") == "the kid's result",
                                   lambda: report.write_bytes(b"draft"))
                else:
                    write_on_start("t-new" if shared else "t-main2", b"draft")
    else:
        # Only C sees the change. R then writes the old bytes as sole owner.
        if change == "verdict-after-lock":
            failures, locked = _deny_reads(report, 2)
            held_turn.when(_turn_event(protocol.N_TURN_STARTED, "t-b"),
                           lambda: monkeypatch.setattr(type(report), "read_bytes", locked))
            held_turn.when(_turn_event(protocol.N_TURN_COMPLETED, "t-b"),
                           lambda: monkeypatch.setattr(type(report), "read_bytes", read))
        write_on_start("t-c", b"other")
        held_turn.when(_turn_event(protocol.N_TURN_COMPLETED, "t-c"),
                       lambda: report.write_bytes(b"draft"))
    outcome = held_turn("held-writers-" + _reply_order(order, reply),
                        arrives=None if child_inside else KID_ENDED,
                        sandbox=record.sandbox, role=record.role)
    if change in ("locked-start", "verdict-after-lock"):
        assert len(failures) == 2
    baseline = b"draft" if silent else b"other"
    expected = [b"draft"] * draft_reads + [baseline] * (2 if after_child else 1) + [b"draft"]
    assert reads[:len(expected)] == expected
    if silent or shared or (child_inside and not after_child):
        assert report.read_bytes() == b"draft"
        error = "PermissionError" if change == "locked-start" else "AmbiguousReportWriter"
        _check_partial_message(outcome, error)
        return
    _check_report(outcome, report, b"draft")
    assert AgentStore("w").read_answer() == outcome.text
    assert not outcome.report_read_error


@pytest.mark.parametrize("reply", ["before", "after"])
@pytest.mark.parametrize("late, rewrite", [
    (None, False), ("completed", False), ("failed", False), (None, True)])
def test_reused_draft_after_write_off(held_turn, worker_report, write_on_start, monkeypatch,
                                      reply, late, rewrite):
    record, report = worker_report
    write_on_start("t-main1", b"partial")
    write_on_start("t-b", b"draft")
    original = TurnRunner.on_event
    clock = held_turn.clock
    cut = []
    if rewrite:
        # C observes R's change, then sees it unchanged after the write-off.
        # Only R is active when the disputed bytes reappear.
        order = "abABrckCR"
        write_on_start("t-main2", b"other")
        trigger = _turn_event(protocol.N_TURN_STARTED, "t-c")
        held_turn.when(_turn_event(protocol.N_TURN_COMPLETED, "t-c"),
                       lambda: report.write_bytes(b"draft"))
    elif late:
        # C observes the cut writer's bytes before its delayed verdict.
        order = "abABrckCR"
        held_turn.when(_turn_event(protocol.N_TURN_COMPLETED, "t-b"),
                       lambda: report.write_bytes(b"other"))
        trigger = _turn_event(protocol.N_TURN_STARTED, "t-main2")
    else:
        # C fails while the writer is open. Only R sees the rewrite.
        order = "abABrcCkR"
        write_on_start("t-main2", b"other")
        trigger = _turn_event(protocol.N_TURN_COMPLETED, "t-c")

    def deliver(runner, message):
        if KID_ENDED(message):
            assert cut
            if not late:
                return
            message["params"]["turn"]["status"] = late
        original(runner, message)
        if trigger(message):
            if not rewrite:
                report.write_bytes(b"draft")
            subs = runner.subs
            assert subs.open_writers()
            subs.interrupt_open(clock.monotonic() + subagents.SUB_AGENT_INTERRUPT_S)
            clock.skip(subagents.SUB_AGENT_INTERRUPT_S)
            subs.write_off(clock.monotonic())
            assert not subs.open_writers()
            cut.append(True)

    monkeypatch.setattr(TurnRunner, "on_event", deliver)
    outcome = held_turn("held-writers-" + _reply_order(order, reply),
                        sandbox=record.sandbox, role=record.role)
    assert cut and report.read_bytes() == b"draft"
    if rewrite:
        _check_report(outcome, report, b"draft")
        assert not outcome.report_read_error
        assert AgentStore("w").read_answer() == outcome.text
    else:
        _check_partial_message(outcome, "AmbiguousReportWriter")


@pytest.mark.parametrize("reply", ["before", "after"])
@pytest.mark.parametrize("mode", ["baseline", "start", "between", "verdict"])
def test_reused_draft_after_change(
        held_turn, worker_report, write_on_start, monkeypatch, mode, reply):
    record, report = worker_report
    write_on_start("t-main1", b"partial")
    write_on_start("t-a", b"draft")
    if mode != "between":
        write_on_start("t-b", b"other")
    write_on_start("t-main2", b"draft")
    count = 4 if mode == "start" else 2
    failures, locked = _deny_reads(report, count)
    reads = []

    def read(path):
        data = locked(path)
        if path == report:
            reads.append(data)
            if mode == "between" and len(reads) == 1:
                # The handoff still saw the draft. Only the start sees the change.
                report.write_bytes(b"other")
        return data

    held_turn.when(_turn_event(protocol.N_TURN_STARTED, "t-b"),
                   lambda: monkeypatch.setattr(type(report), "read_bytes", read))
    if mode == "verdict":
        scenario = "held-writers-" + _reply_order("aAbBrR", reply)
        arrives = KID_ENDED
    else:
        scenario = "held-writers-double-" + _reply_order("rR", reply)
        arrives = _turn_event(protocol.N_TURN_COMPLETED, "t-b")
    outcome = held_turn(scenario, arrives=arrives, sandbox=record.sandbox, role=record.role)
    assert len(failures) == count
    if mode == "between":
        assert reads[:2] == [b"draft", b"other"]
    _check_report(outcome, report, b"draft")
    assert not outcome.report_read_error


def test_known_draft_on_locked_redrop(held_turn, worker_report, write_on_start, monkeypatch):
    record, report = worker_report
    write_on_start("t-main1", b"partial")
    write_on_start("t-a", b"draft")
    failures, locked = _deny_reads(report, 2)
    arrivals = [KID_ENDED]
    held_turn.when(_turn_event(protocol.N_TURN_STARTED, "t-main2"),
                   lambda: arrivals.append(_turn_event(protocol.N_TURN_COMPLETED, "t-new")))
    held_turn.when(_turn_event(protocol.N_TURN_STARTED, "t-new"),
                   lambda: monkeypatch.setattr(type(report), "read_bytes", locked))
    outcome = held_turn("held-writers-paArXDZ", arrives=lambda m: arrivals[-1](m),
                        sandbox=record.sandbox, role=record.role)
    assert len(failures) == 2
    _check_report(outcome, report, b"partial", retries=2)


@pytest.mark.parametrize("mode", ["unanswered", "disputed", "pause", "success", "child"])
def test_recover_after_missed_read(
        held_turn, worker_report, write_on_start, monkeypatch, mode):
    record, report = worker_report
    write_on_start("t-main1", b"partial")
    failures, locked = _deny_reads(report, 2)
    arrives = None
    if mode == "child":
        scenario = "held-writers-prR"
        arrives = KID_ENDED

        def before(message):
            return (events.completed_item(message) or {}).get("text") == "the kid's result"
    else:
        write_on_start("t-a", b"draft")
        before = _turn_event(protocol.N_TURN_STARTED, "t-b")
        scenario = "held-writers-aAbBh" if mode == "disputed" else "held-writers-kaAbBh"
        if mode in ("pause", "success"):
            scenario = f"held-writers-double-{mode}-prR"
            arrives = _turn_event(protocol.N_TURN_COMPLETED, "t-b")
    held_turn.when(before, lambda: monkeypatch.setattr(type(report), "read_bytes", locked))
    outcome = held_turn(scenario, arrives=arrives, sandbox=record.sandbox, role=record.role)
    assert len(failures) == 2
    if mode == "disputed":
        # A's draft was disputed before B's locked verdict. Reading it
        # again after the unanswered RPC cannot resolve the missed read.
        assert report.read_bytes() == b"draft"
        _check_partial_message(outcome, "PermissionError")
        assert next(m for m in AgentStore("w").events()
                    if m.get("_meta") == events.REPORT_META)["read_error"] == "PermissionError"
        return
    _check_report(outcome, report, b"partial")
    assert not outcome.report_read_error


@pytest.mark.parametrize("reply", ["before", "after"])
@pytest.mark.parametrize("paused", [False, True])
def test_failed_writer_without_checkpoint(
        held_turn, worker_report, write_on_start, monkeypatch, paused, reply):
    record, report = worker_report
    write_on_start("t-main1", b"partial")
    failures, locked = _deny_reads(report, 2)
    held_turn.when(_turn_event(protocol.N_TURN_COMPLETED, "t-main1"),
                   lambda: monkeypatch.setattr(type(report), "read_bytes", locked))
    # The child's success supplies the first readable baseline. Neither
    # the failed writer nor a silent resend can turn it into a checkpoint.
    write_on_start("t-a", b"draft")
    if paused:
        scenario = "held-writers-double-" + _reply_order("rR", reply)
        arrives = _turn_event(protocol.N_TURN_COMPLETED, "t-b")
    else:
        scenario = "held-writers-" + _reply_order("aArR", reply)
        arrives = KID_ENDED
    outcome = held_turn(scenario, arrives=arrives, sandbox=record.sandbox, role=record.role)
    assert len(failures) == 2 and report.read_bytes() == b"draft"
    _check_partial_message(outcome, "PermissionError")


@pytest.mark.parametrize("scenario", [
    "held-draft-child-inside-failed", "held-writers-aAkrRp", "held-draft-failed-die"])
def test_locked_hold_then_deleted(held_turn, worker_report, write_on_start, monkeypatch, scenario):
    record, report = worker_report
    write_on_start("t-main1", b"partial")
    failures, locked = _deny_reads(report, 2)
    held_turn.when(_turn_event(protocol.N_TURN_COMPLETED, "t-main1"),
                   lambda: monkeypatch.setattr(type(report), "read_bytes", locked))
    paused = scenario.startswith("held-draft-")
    held_turn.when(_turn_event(protocol.N_TURN_STARTED, "t-self" if paused else "t-a"),
                   report.unlink)
    arrives = KID_ENDED if paused else None
    if scenario.endswith("-die"):
        arrives = _turn_event(protocol.N_TURN_COMPLETED, "t-self")
        held_turn.when(arrives, lambda: report.write_bytes(b"child file"))
    outcome = held_turn(scenario, arrives=arrives,
                        sandbox=record.sandbox, role=record.role)
    assert len(failures) == 2
    if scenario.endswith("-die"):
        assert report.read_bytes() == b"child file"
        assert "child file" not in outcome.text
        assert AgentStore("w").read_answer() == outcome.text
    assert outcome.status == "completed"
    assert outcome.report_read_error == "PermissionError"
    assert outcome.report_source == "message" and outcome.text.startswith("partial report")


@pytest.mark.parametrize("reply", ["before", "after"])
@pytest.mark.parametrize("replace", [False, True])
@pytest.mark.parametrize("kind, order", [
    ("failed", "rR"), ("failed", "aAkrR"), ("failed", "rkR"), ("error", "rKR"),
    ("pair-error", "rR"), ("pair-error", "aAKrR"),
])
def test_failed_child_writer(held_turn, worker_report, write_on_start, reply, replace, kind, order):
    record, report = worker_report
    write_on_start("t-main1", b"partial")
    held_turn.when(lambda m: (events.completed_item(m) or {}).get("text") == "the kid's result",
                   lambda: report.write_bytes(b"unconfirmed"))
    pair = kind.startswith("pair")
    overlap = order in ("rkR", "rKR")
    if replace:
        if overlap:
            held_turn.when(KID_ENDED, lambda: report.write_bytes(b"final"))
        else:
            write_on_start("t-main2", b"final")
    last = _turn_event(protocol.N_TURN_COMPLETED, "t-peer") if pair else KID_ENDED
    sequence = _reply_order(order, reply)
    outcome = held_turn(f"held-writers-{kind}-{sequence}", arrives=last if order == "rR" else None,
                        sandbox=record.sandbox, role=record.role)
    if not replace and (pair or overlap):
        assert report.read_bytes() == b"unconfirmed"
        assert outcome.report_read_error == "AmbiguousReportWriter"
        assert outcome.report_source == "message" and outcome.text.startswith("partial report")
    else:
        _check_report(outcome, report, b"final" if replace else b"partial")
        assert not outcome.report_read_error
    assert "unconfirmed" not in AgentStore("w").read_answer()


@pytest.mark.parametrize("reply", ["before", "after"])
@pytest.mark.parametrize("order", ["aAkrR", "pause", "inside"])
def test_shared_writer_before_child_end(held_turn, worker_report, write_on_start, reply, order):
    record, report = worker_report
    write_on_start("t-main1", b"partial")
    write_on_start("t-a", b"disputed")
    prefix = "held-writers-"
    if order != "aAkrR":
        prefix += order + "-"
        order = "rR"
    sequence = _reply_order(order, reply)
    outcome = held_turn(prefix + sequence, arrives=KID_ENDED if order == "rR" else None,
                        sandbox=record.sandbox, role=record.role)
    assert report.read_bytes() == b"disputed"
    assert outcome.status == "completed" and outcome.report_source == "message"
    assert outcome.text.startswith("partial report")
    assert outcome.report_read_error == "AmbiguousReportWriter"
    assert "disputed" not in AgentStore("w").read_answer()


@pytest.mark.parametrize("position", [0, 1, 11, None])
def test_many_versions_before_reply(held_turn, worker_report, write_on_start, position):
    record, report = worker_report
    write_on_start("t-main1", b"partial")
    if position is not None:
        write_on_start("t-main2", b"confirmed")
    sequence = []
    for name in "abcefijlmno":
        write_on_start("t-" + name, name.encode())
        sequence.append(name + name.upper())
    sequence.insert(position if position is not None else len(sequence), "rR")
    outcome = held_turn("held-writers-" + "".join(sequence) + "p", arrives=KID_ENDED,
                        sandbox=record.sandbox, role=record.role)
    _check_report(outcome, report, b"confirmed" if position is not None else b"partial")


def test_displaced_report_on_full_disk(held_turn, worker_report, write_on_start, monkeypatch):
    record, report = worker_report

    def full(**kwargs):
        raise OSError("no space")

    monkeypatch.setattr(held_report, "_PENDING_BYTES", 0)
    monkeypatch.setattr(held_report, "TemporaryFile", full)
    write_on_start("t-main1", b"partial")
    write_on_start("t-main2", b"selected")
    write_on_start("t-a", b"later draft")
    outcome = held_turn("held-writers-rRaAp", arrives=KID_ENDED,
                        sandbox=record.sandbox, role=record.role)
    assert outcome.report_read_error == "OSError"
    assert outcome.report_source == "message"
    assert report.read_bytes() == b"later draft"
    assert "later draft" not in AgentStore("w").read_answer()


@pytest.mark.parametrize("reply", ["before", "after"])
@pytest.mark.parametrize("replace", [False, True])
@pytest.mark.parametrize("pause", [True, False])
def test_idle_child_with_error(held_turn, worker_report, write_on_start, reply, replace, pause):
    record, report = worker_report
    write_on_start("t-main1", b"partial")
    held_turn.when(lambda m: (events.completed_item(m) or {}).get("text") == "the kid's result",
                   lambda: report.write_bytes(b"draft"))
    if replace:
        write_on_start("t-main2", b"final")
    order = "rR" if pause else "aAKrR"
    scenario = "held-writers-error-" if pause else "held-writers-"
    outcome = held_turn(scenario + _reply_order(order, reply),
                        arrives=KID_ENDED if pause else None,
                        sandbox=record.sandbox, role=record.role)
    _check_report(outcome, report, b"final" if replace else b"partial")
    assert not outcome.report_read_error
    assert "draft" not in AgentStore("w").read_answer()


@pytest.mark.parametrize("reply", ["before", "after"])
@pytest.mark.parametrize("mode", ["locked", "first", "repeated", "overlap", "start", "pause"])
@pytest.mark.parametrize("replace", [False, True])
def test_idle_child_recovery(
        held_turn, worker_report, write_on_start, monkeypatch, reply, mode, replace):
    record, report = worker_report
    write_on_start("t-main1", b"partial")
    if replace:
        write_on_start("t-main2", b"final")
    count = 4 if mode in ("repeated", "overlap", "pause") else 2
    failures, locked = _deny_reads(report, count)

    if mode in ("repeated", "overlap", "start"):
        write_on_start("t-b", b"first")
        write_on_start("t-a", b"draft")
        held_turn.when(_turn_event(protocol.N_TURN_COMPLETED, "t-b"),
                       lambda: monkeypatch.setattr(type(report), "read_bytes", locked))
        order = "bBaAkrR"
        if mode == "repeated":
            for name in "cefijl":
                write_on_start("t-" + name, name.encode())
            order = "bBaAkcCeEfFiIjJlLrR"
        elif mode == "overlap":
            write_on_start("t-f", b"x")
            write_on_start("t-i", b"i")
            order = "bBaAkefEFiIrR"
    else:
        order = {"first": "krR", "locked": "aAkrR", "pause": "rR"}[mode]

        def child_write():
            report.write_bytes(b"draft")
            monkeypatch.setattr(type(report), "read_bytes", locked)

        held_turn.when(lambda m: (events.completed_item(m) or {}).get("text") == "the kid's result",
                       child_write)
    outcome = held_turn("held-writers-" + _reply_order(order, reply),
                        arrives=KID_ENDED if mode == "pause" else None,
                        sandbox=record.sandbox, role=record.role)
    assert len(failures) == count
    if replace:
        _check_report(outcome, report, b"final")
        assert not outcome.report_read_error
    else:
        if mode in ("repeated", "overlap"):
            assert report.read_bytes() == (b"l" if mode == "repeated" else b"i")
            assert outcome.status == "completed" and outcome.service_retries == 1
        assert outcome.report_read_error == "PermissionError"
        assert outcome.report_source == "message" and outcome.text.startswith("partial report")
    assert "draft" not in AgentStore("w").read_answer()


@pytest.mark.parametrize("replace", [True, False])
def test_locked_rehold(monkeypatch, held_turn, worker_report, write_on_start, replace):
    record, report = worker_report
    failures, locked = _deny_reads(report, 2)

    write_on_start("t-main1", b"partial")
    held_turn.when(_turn_event(protocol.N_TURN_STARTED, "t-main1"),
                   lambda: monkeypatch.setattr(type(report), "read_bytes", locked))
    write_on_start("t-a", b"draft")
    if replace:
        write_on_start("t-main3", b"final")
    arrivals = [_turn_event(protocol.N_TURN_COMPLETED, "t-main1")]
    held_turn.when(_turn_event(protocol.N_TURN_STARTED, "t-main2"), lambda: arrivals.append(KID_ENDED))
    outcome = held_turn("held-locked-rehold", arrives=lambda m: arrivals[-1](m),
                        sandbox=record.sandbox, role=record.role)
    assert len(failures) == 2 and outcome.service_retries == 2
    assert outcome.text.startswith("final" if replace else "partial report")
    assert "draft" not in AgentStore("w").read_answer()
    assert outcome.report_read_error == ("" if replace else "PermissionError")


@pytest.mark.parametrize("early", [True, False])
@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("rewrite", [True, False])
def test_settle_overlap(held_turn, worker_report, held_draft, write_on_start, early, reverse, rewrite):
    record, report = worker_report
    if rewrite:
        write_on_start("t-main2", b"unattributed")
        first_end = "t-main2" if reverse else "t-self"
        held_turn.when(_turn_event(protocol.N_TURN_COMPLETED, first_end),
                       lambda: report.write_bytes(b"last writer"))
    scenario = "held-self-overlap-" + ("early-" if early else "") + ("reverse-" if reverse else "") + "file"
    outcome = held_turn(scenario, arrives=KID_ENDED, sandbox=record.sandbox, role=record.role)
    if rewrite and reverse:
        assert outcome.report_read_error == "AmbiguousReportWriter"
        assert outcome.text.startswith("partial report")
    else:
        _check_report(outcome, report, b"last writer" if rewrite else held_draft)
    assert "draft" not in outcome.text
    assert AgentStore("w").read_answer() == outcome.text


@pytest.mark.parametrize("early", [True, False])
def test_settle_resend_before_automatic(held_turn, worker_report, write_on_start, early):
    record, report = worker_report
    write_on_start("t-main2", b"confirmed resend")
    held_turn.when(_turn_event(protocol.N_TURN_COMPLETED, "t-main2"),
                   lambda: report.write_bytes(b"late draft"))
    scenario = "held-self-overlap-resend-first-reverse-" + ("early-" if early else "") + "file"
    outcome = held_turn(scenario, arrives=KID_ENDED, sandbox=record.sandbox, role=record.role)
    _check_report(outcome, report, b"confirmed resend")


def test_settle_unfinished_with_child(held_turn, worker_report, held_draft):
    record, report = worker_report
    outcome = held_turn("held-draft-unfinished", arrives=KID_ENDED,
                        sandbox=record.sandbox, role=record.role)
    assert report.read_bytes() == b"draft"
    assert outcome.report_read_error == "AmbiguousReportWriter"
    assert outcome.text.startswith("partial report") and "draft" not in outcome.text


def test_settle_fresh_replacement(held_turn, worker_report, held_draft, write_on_start):
    record, report = worker_report
    write_on_start("t-wrap3", b"fresh file")
    outcome = held_turn("held-self-unfinished-file", arrives=KID_ENDED,
                        sandbox=record.sandbox, role=record.role)
    assert len(held_turn.servers) == 2
    _check_report(outcome, report, b"fresh file")
    assert not outcome.report_read_error


def test_settle_refused(held_turn, worker_report, held_draft):
    record, report = worker_report
    outcome = held_turn("held-self-failed-refused", arrives=KID_ENDED,
                        sandbox=record.sandbox, role=record.role)
    assert len(held_turn.servers) == 2
    _check_report(outcome, report, held_draft)


@pytest.mark.parametrize("initial", [b"partial", None])
@pytest.mark.parametrize("child", [False, True])
def test_refused_without_automatic_turn(held_turn, worker_report, write_on_start, initial, child):
    record, report = worker_report
    if initial:
        write_on_start("t-main1", initial)
    scenario = "held-refuse-file"
    expected = initial
    if child:
        scenario += "-child"
        expected = b"child file"
        held_turn.when(lambda m: (events.completed_item(m) or {}).get("text") == "the kid's result",
                       lambda: report.write_bytes(expected))
    outcome = held_turn(scenario, sandbox=record.sandbox, role=record.role)
    assert len(held_turn.servers) == 2
    _check_report(outcome, report, expected)
    assert outcome.report_read_error == ("" if expected else "FileNotFoundError")


def test_refused_restored_checkpoint(held_turn, worker_report, write_on_start, monkeypatch):
    record, report = worker_report
    write_on_start("t-main1", b"checkpoint")
    write_on_start("t-self", b"disputed")
    on_event = TurnRunner.on_event

    def start_child(runner, message):
        on_event(runner, message)
        if _turn_event(protocol.N_TURN_STARTED, "t-self")(message):
            runner.on_sub_agent_event(_event(protocol.N_TURN_STARTED, {
                "threadId": "th-late", "turn": {"id": "t-late", "status": "inProgress"}}))

    monkeypatch.setattr(TurnRunner, "on_event", start_child)
    held_turn.when(_turn_event(protocol.N_TURN_COMPLETED, "t-self"),
                   lambda: report.write_bytes(b"checkpoint"))
    outcome = held_turn("held-self-failed-refused", arrives=KID_ENDED,
                        sandbox=record.sandbox, role=record.role)
    _check_report(outcome, report, b"checkpoint")
    assert not outcome.report_read_error


@pytest.mark.parametrize("child_only", [False, True])
def test_refused_write_between_reads(held_turn, worker_report, write_on_start, monkeypatch, child_only):
    record, report = worker_report
    write_on_start("t-main1", b"checkpoint")
    if child_only:
        scenario = "held-refuse-file-child"
        held_turn.when(lambda m: (events.completed_item(m) or {}).get("text") == "the kid's result",
                       lambda: report.write_bytes(b"child file"))
    else:
        scenario = "held-self-failed-refused"
        write_on_start("t-self", b"draft")

    read = report_snapshots.ReportSnapshots.read
    observed = []
    replacement = b"unconfirmed concurrent write"

    def replace_after_read(reports, path):
        current = read(reports, path)
        if path == report:
            observed.append(current)
            if len(observed) == 1:
                report.write_bytes(replacement)
        return current

    monkeypatch.setattr(report_snapshots.ReportSnapshots, "read", replace_after_read)
    outcome = held_turn(scenario, arrives=None if child_only else KID_ENDED,
                        sandbox=record.sandbox, role=record.role)
    assert observed[0] == (report, b"child file" if child_only else b"draft")
    assert (report, replacement) in observed[1:]
    assert report.read_bytes() == replacement
    _check_partial_message(outcome, "AmbiguousReportWriter")
    assert replacement.decode() not in outcome.text


@pytest.mark.parametrize("status", ["completed", "interrupted"])
@pytest.mark.parametrize("rewrite", [False, True, "unannounced"])
def test_late_child_before_silent_retry(
        held_turn, worker_report, write_on_start, monkeypatch, status, rewrite):
    record, report = worker_report
    write_on_start("t-main1", b"checkpoint")
    write_on_start("t-self", b"draft")
    settle = turn.settle_sub_agents
    open_server = turn._Servers.open
    observed = []

    def reopen(servers):
        if observed:
            observed.append(report.read_bytes())
        return open_server(servers)

    def drain(server, runner, wait):
        if runner.unstarted:
            observed.append(report.read_bytes())
            runner.on_sub_agent_event(_event(protocol.N_TURN_STARTED, {
                "threadId": "th-late", "turn": {"id": "t-late", "status": "inProgress"}}))
            if rewrite is True:
                report.write_bytes(b"late draft")
            runner.on_sub_agent_event(_event(protocol.N_TURN_COMPLETED, {
                "threadId": "th-late", "turn": {"id": "t-late", "status": status}}))
            observed.append(report.read_bytes())
        settle(server, runner, wait)
        if runner.unstarted and rewrite == "unannounced":
            # A second writer leaves bytes but no terminal notification.
            report.write_bytes(b"late draft")

    monkeypatch.setattr(turn, "settle_sub_agents", drain)
    monkeypatch.setattr(turn._Servers, "open", reopen)
    outcome = held_turn("held-self-failed-refused", arrives=KID_ENDED,
                        sandbox=record.sandbox, role=record.role)
    assert len(held_turn.servers) == 2
    assert observed == [b"draft", b"late draft" if rewrite is True else b"draft",
                        b"late draft" if rewrite else b"checkpoint"]
    if rewrite:
        assert report.read_bytes() == b"late draft"
        _check_partial_message(outcome, "AmbiguousReportWriter")
    else:
        _check_report(outcome, report, b"checkpoint")
        assert not outcome.report_read_error
    assert "draft" not in outcome.text
    assert "draft" not in AgentStore("w").read_answer()


def test_settle_interrupted_request(held_turn, worker_report, held_draft):
    record, report = worker_report

    def interrupt():
        raise KeyboardInterrupt

    held_turn.when(_turn_event(protocol.N_TURN_COMPLETED, "t-self"), interrupt)
    with pytest.raises(KeyboardInterrupt):
        held_turn("held-self-failed-refused", arrives=KID_ENDED,
                  sandbox=record.sandbox, role=record.role)
    assert (report.read_bytes() if report.exists() else None) == held_draft


def test_settle_child_then_success(held_turn, worker_report, write_on_start):
    record, report = worker_report
    write_on_start("t-self", b"confirmed")
    outcome = held_turn("held-draft-child-inside-then-fail-success",
                        arrives=_turn_event(protocol.N_TURN_COMPLETED, "t-next"),
                        sandbox=record.sandbox, role=record.role)
    _check_report(outcome, report, b"confirmed")


def test_interrupt_preserves_resend_partial(held_turn, worker_report):
    record, report = worker_report
    held_turn.when(_turn_event(protocol.N_TURN_STARTED, "t-self"),
                   lambda: report.write_bytes(b"draft"))

    def interrupt():
        report.write_bytes(b"replacement")
        raise KeyboardInterrupt

    held_turn.when(_turn_event(protocol.N_TURN_STARTED, "t-main2"), interrupt)
    with pytest.raises(KeyboardInterrupt):
        held_turn("held-draft-failed", arrives=KID_ENDED, sandbox=record.sandbox, role=record.role)
    assert report.read_bytes() == b"replacement"


def test_unanswered_resend_cannot_publish_an_unfinished_file(held_turn, worker_report):
    record, report = worker_report
    held_turn.when(_turn_event(protocol.N_TURN_STARTED, "t-self"),
                   lambda: report.write_bytes(b"unconfirmed"))
    outcome = held_turn("held-self-unfinished-file", arrives=KID_ENDED,
                        sandbox=record.sandbox, role=record.role)
    assert outcome.status == "completed" and len(held_turn.servers) == 2
    assert report.read_bytes() == b"unconfirmed"
    assert outcome.report_read_error == "AmbiguousReportWriter"
    assert "unconfirmed" not in outcome.text


@pytest.mark.parametrize("stop", ["failed", "unfinished"])
@pytest.mark.parametrize("original", [None, b"partial"])
@pytest.mark.parametrize("replacement", [False, True])
@pytest.mark.parametrize("transient", [True, False])
def test_child_refresh_error_before_unfinished_turn(
        monkeypatch, held_turn, worker_report, transient, original, stop, replacement, write_on_start):
    record, report = worker_report
    read = type(report).read_bytes
    failures = []

    def locked(path):
        if path == report and (not failures or not transient):
            failures.append(path)
            raise PermissionError
        return read(path)

    def start_draft():
        monkeypatch.setattr(type(report), "read_bytes", read)
        if transient:
            report.write_bytes(b"draft")

    def finish_child():
        report.write_bytes(b"child file")
        monkeypatch.setattr(type(report), "read_bytes", locked)

    if original:
        held_turn.when(_turn_event(protocol.N_TURN_STARTED, "t-main1"),
                       lambda: report.write_bytes(original))
    held_turn.when(lambda m: (events.completed_item(m) or {}).get("text") == "the kid's result",
                   finish_child)
    held_turn.when(_turn_event(protocol.N_TURN_STARTED, "t-self"), start_draft)
    if replacement:
        write_on_start("t-main2", b"final file")
    outcome = held_turn("held-draft-child-first-" + stop,
                        arrives=_turn_event(protocol.N_TURN_STARTED, "t-self"),
                        sandbox=record.sandbox, role=record.role)
    if replacement:
        assert failures and not outcome.report_read_error
        _check_report(outcome, report, b"final file")
        return
    assert failures and outcome.status == "completed"
    assert report.read_bytes() == b"child file"
    if transient:
        assert outcome.text.startswith("child file")
    else:
        assert outcome.report_read_error == "PermissionError"


@pytest.mark.parametrize("stop,author,answer", [
    ("failed", "t-prior", "successful message"),
    ("shared-failed", "t-prior", "successful message"),
    ("success", "t-self", "automatic answer"),
    ("replacement", "t-main2", "resend message"),
    ("early-replacement", "t-main2", "resend message"),
    ("redrop-failed", "t-prior", "successful message"),
])
def test_message_report_before_first_hold_observation(held_turn, worker_report, stop, author, answer):
    record, report = worker_report
    # The writer has run ahead of our reader, even before it sees the drop.
    held_turn.when(lambda m: (events.completed_item(m) or {}).get("text") == "partial report",
                   lambda: report.write_bytes(b"automatic file"))
    prefix = "child-first-" if stop == "failed" else ""
    outcome = held_turn("held-draft-tagged-" + prefix + "prior-" + stop,
                        arrives=_turn_event(protocol.N_TURN_COMPLETED, "t-self"),
                        report_contract="message-v2",
                        sandbox=record.sandbox, role=record.role)
    assert outcome.status == "completed" and not outcome.error
    assert outcome.service_retries == (2 if "redrop" in stop else 1)
    assert outcome.text.startswith(answer)
    store = AgentStore("w")
    assert store.read_answer() == outcome.text
    assert report.read_bytes() == answer.encode()
    assert outcome.report_read_error == "AmbiguousReportWriter"
    selection, = [m for m in store.events() if m.get("_meta") == events.REPORT_META]
    assert selection["source"] == outcome.report_source == "message"
    assert (selection["threadId"], selection["turnId"]) == ("th-fake", author)
    assert selection["path"] == str(report)
    assert selection["read_error"] == outcome.report_read_error
    archived, = [m for m in store.events() if m.get("_meta") == "report_disputed"]
    copy, = report.parent.glob("report.disputed.*.md")
    assert archived["path"] == str(copy) and copy.read_bytes() == b"automatic file"


@pytest.mark.parametrize("stop", ["failed", "shared-failed"])
def test_cli_worker_held_early_file(tmp_path, monkeypatch, capsys, held_turn, worker_report, stop):
    _, path = worker_report
    wire.install_fake_server(monkeypatch, tmp_path, "held-draft-tagged-prior-" + stop)
    held_turn.when(lambda m: (events.completed_item(m) or {}).get("text") == "partial report",
                   lambda: path.write_bytes(b"automatic file"))
    check = held_turn.wait_for(_turn_event(protocol.N_TURN_COMPLETED, "t-self"))

    def run(**kwargs):
        return turn.run_turn(**kwargs, sleep=held_turn.clock.skip, reachable=check)

    monkeypatch.setattr(cli, "run_turn", run)
    monkeypatch.setattr(turn, "SERVICE_RETRY_PAUSES_S", (0.0, 0.0))
    assert core_main(["spawn", "w", "task", "--cwd", str(tmp_path), "--role", "worker",
                      "--expect="]) == 0
    assert capsys.readouterr().out.count("successful message") == 1
    assert core_main(["result", "w"]) == 0
    store = AgentStore("w")
    answer = capsys.readouterr().out
    assert answer == store.read_answer() and answer.count("successful message") == 1
    assert "automatic file" not in answer and path.read_bytes() == b"successful message"
    copy, = path.parent.glob("report.disputed.*.md")
    assert copy.read_bytes() == b"automatic file"
    selection, = [e for e in store.events() if e.get("_meta") == events.REPORT_META]
    assert selection["turnId"] == "t-prior" and selection["read_error"] == "AmbiguousReportWriter"
    assert events.last_turn_trace(store.events_path).retries == 1


def test_message_report_interrupted_confirmation(held_turn, worker_report, monkeypatch):
    record, report = worker_report
    assign = TurnRunner.__setattr__
    stop = KeyboardInterrupt("during confirmation")

    def interrupt(runner, name, value):
        assign(runner, name, value)
        if name == "confirmed" and value and value.turn_id == "t-self":
            assert runner.outcome.text == "successful message"
            raise stop

    monkeypatch.setattr(TurnRunner, "__setattr__", interrupt)
    with pytest.raises(KeyboardInterrupt) as caught:
        held_turn("held-draft-tagged-prior-success",
                  arrives=_turn_event(protocol.N_TURN_COMPLETED, "t-self"),
                  sandbox=record.sandbox, role=record.role, report_contract="message-v2")
    assert caught.value is stop
    store = AgentStore("w")
    assert store.read_answer().startswith("automatic answer")
    assert report.read_bytes() == b"automatic answer"
    selection, end = list(store.events())[-2:]
    assert end["_meta"] == events.END_META and selection["_meta"] == events.REPORT_META
    assert (selection["threadId"], selection["turnId"]) == ("th-fake", "t-self")


@pytest.mark.parametrize("boundary", ["before-reply", "after-reply", "after-store"])
def test_message_report_interrupted_resend(held_turn, worker_report, monkeypatch, boundary):
    record, report = worker_report
    store = AgentStore("w")
    store.write_answer("previous call")
    held_turn.when(KID_ENDED, lambda: report.write_bytes(b"child file"))
    reply = TurnRunner.turn_start_answered
    write = AgentStore.write_answer
    writes = []

    def answer(runner, turn_id):
        if turn_id == "t-main2" and boundary == "before-reply":
            raise KeyboardInterrupt(boundary)
        return reply(runner, turn_id)

    def publish(self, text):
        write(self, text)
        writes.append(text)
        if len(writes) == 1 and boundary == "after-store":
            raise KeyboardInterrupt(boundary)

    def interrupt():
        raise KeyboardInterrupt(boundary)

    monkeypatch.setattr(TurnRunner, "turn_start_answered", answer)
    monkeypatch.setattr(AgentStore, "write_answer", publish)
    if boundary == "after-reply":
        held_turn.when(_turn_event(protocol.N_TURN_COMPLETED, "t-main2"), interrupt)
    with pytest.raises(KeyboardInterrupt, match=boundary):
        held_turn("held-draft-tagged-prior-replacement", arrives=KID_ENDED,
                  sandbox=record.sandbox, role=record.role, report_contract="message-v2")
    author, text = (("t-prior", "successful message") if boundary == "before-reply"
                    else ("t-main2", "resend message"))
    assert store.read_answer().startswith(text)
    assert report.read_bytes() == text.encode()
    copy, = report.parent.glob("report.disputed.*.md")
    assert copy.read_bytes() == b"child file"
    selection, end = list(store.events())[-2:]
    assert end["_meta"] == events.END_META and selection["_meta"] == events.REPORT_META
    assert selection["read_error"] == "AmbiguousReportWriter"
    assert (selection["threadId"], selection["turnId"]) == ("th-fake", author)


@pytest.mark.parametrize("tagged", [False, True])
def test_message_report_child_file_only(held_turn, worker_report, tagged):
    record, report = worker_report
    store = AgentStore("w")
    store.write_answer("previous call")
    held_turn.when(KID_ENDED, lambda: report.write_bytes(b"child file"))
    scenario = "held-draft-" + ("tagged-" if tagged else "prior-") + "failed"
    outcome = held_turn(scenario, arrives=KID_ENDED, sandbox=record.sandbox,
                        role=record.role, report_contract="message-v2")
    assert outcome.error == (
        "No confirmed final worker message. Expected a fresh turn ID from "
        "turn/start, a non-empty agentMessage with phase=final_answer "
        "and a turn/completed identifying the same thread and turn. "
        f"See logs w --tail 0 for message previews and {store.events_path} for raw events.")
    assert not outcome.text and store.read_answer() == "previous call"
    assert report.read_bytes() == b"child file"
    selection, = [m for m in store.events() if m.get("_meta") == events.REPORT_META]
    assert "turnId" not in selection and selection["read_error"] == "AmbiguousReportWriter"


@pytest.mark.parametrize("locked", [False, True, "once", "early"])
def test_message_report_late_writer(monkeypatch, held_turn, worker_report, locked):
    record, report = worker_report
    held_turn.when(KID_ENDED, lambda: report.write_bytes(b"early"))
    held_turn.when(_turn_event(protocol.N_TURN_COMPLETED, "t-main2"),
                   lambda: report.write_bytes(b"late"))
    if locked:
        archive = report_snapshots.ReportSnapshots.archive_dispute
        failures = []

        def blocked(copy):
            if (locked == "once" and failures) or (locked == "early" and copy.candidate[1] != b"early"):
                return archive(copy)
            failures.append(copy)
            return {"_meta": "report_disputed", "error": "PermissionError"}

        monkeypatch.setattr(report_snapshots.ReportSnapshots, "archive_dispute",
                            staticmethod(blocked))
    outcome = held_turn("held-draft-tagged-prior-replacement", arrives=KID_ENDED,
                        sandbox=record.sandbox, role=record.role, report_contract="message-v2")
    assert outcome.text.startswith("resend message")
    assert AgentStore("w").read_answer() == outcome.text
    if locked:
        assert outcome.report_read_error == "PermissionError"
        selection, end = list(AgentStore("w").events())[-2:]
        assert end["_meta"] == events.END_META and selection["turnId"] == "t-main2"
        assert selection["read_error"] == outcome.report_read_error
    assert report.read_bytes() == (b"late" if locked in (True, "early") else b"resend message")
    if locked == "early":
        assert len(failures) > 1
        copy, = report.parent.glob("report.disputed.*.md")
        assert copy.read_bytes() == b"late"
    elif locked is not True:
        assert sorted(p.read_bytes() for p in report.parent.glob("report.disputed.*.md")) == [
            b"early", b"late"]


@pytest.mark.parametrize("prior", ["absent", "partial", "success"])
@pytest.mark.parametrize("stop", [
    "failed", "unfinished", "silent", "success", "updated", "replacement",
    "shared-failed", "shared-silent"])
def test_worker_report_after_held_draft(held_turn, worker_report, write_on_start, prior, stop):
    record, report = worker_report

    if prior != "absent":
        write_on_start("t-main1", b"partial file")
    if prior == "success":
        write_on_start("t-prior", b"prior file")
    write_on_start("t-self", b"automatic file")
    if stop == "updated":
        write_on_start("t-silent", b"updated file")
    if stop == "replacement":
        write_on_start("t-main2", b"resend file")
    # For a known draft the child must have ended before the
    # automatic writer started. Otherwise either could own the shared file.
    prefix = "child-first-" if stop in ("unfinished", "failed", "silent") else ""
    scenario = "held-draft-" + prefix + ("prior-" if prior == "success" else "") + stop
    arrived = KID_ENDED
    if prefix:
        arrived = (_turn_event(protocol.N_TURN_STARTED, "t-self") if stop == "unfinished"
                   else _turn_event(protocol.N_TURN_COMPLETED, "t-silent" if stop == "silent" else "t-self"))
    outcome = held_turn(scenario, arrives=arrived, sandbox=record.sandbox, role=record.role)
    assert outcome.status == "completed" and outcome.service_retries == 1
    original = {"partial": b"partial file", "success": b"prior file"}.get(prior)
    if stop.startswith("shared-"):
        assert report.read_bytes() == b"automatic file"
        assert outcome.report_read_error == "AmbiguousReportWriter"
        assert outcome.report_source == "message"
        assert outcome.text.startswith("successful message" if prior == "success" else "partial report")
        assert AgentStore("w").read_answer() == outcome.text
        return
    expected = {"success": b"automatic file", "updated": b"updated file",
                "replacement": b"resend file"}.get(stop, original)
    if expected is None:
        assert not report.exists()
        assert outcome.report_source == "message"
    else:
        assert report.read_bytes() == expected
        assert outcome.report_source == "file"
    for answer in (outcome.text, AgentStore("w").read_answer()):
        assert answer.startswith(expected.decode() if expected else "partial report")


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
    trace = AgentStore("w").last_turn()
    assert trace.context_tokens == outcome.context_tokens == 180000
    assert trace.commands == outcome.commands == 2
    assert outcome.input_tokens == 30
    assert (outcome.status, outcome.error) == ("completed", "")
    assert outcome.message_text == "## Findings\nthe resend's own answer"
    assert outcome.service_retries == 1 and len(held_turn.servers) == 1


@pytest.mark.parametrize("scenario", [
    # Its end is read before the reply to `turn/start`, with ours announced or
    # not; after the reply; and it runs on when ours ends, before the reply or
    # after it.
    "held-self-done", "held-self-fail", "held-self-late", "held-self-late-fail",
    "held-self-between", "held-self-after", "held-self-restored"])
def test_only_the_turn_the_reply_names_answers_the_resend(tmp_path, held_turn, scenario):
    """The main thread started a turn by itself after the last look at the
    server: its answer, or its failure, was taken for the resend's, or the end
    of ours was missed."""
    readings = []
    if scenario == "held-self-restored":
        held_turn.when(_turn_event(protocol.N_TURN_COMPLETED, "t-self"),
                       lambda: readings.append(AgentStore("w").last_turn().context_tokens))
    outcome = held_turn(scenario, arrives=KID_ENDED)
    assert (outcome.status, outcome.error) == ("completed", "")
    assert outcome.message_text == "## Findings\nthe resend's own answer"
    if scenario == "held-self-restored":
        assert readings == [12000]
        assert AgentStore("w").last_turn().context_tokens == outcome.context_tokens == 180000
    if scenario in ("held-self-between", "held-self-after"):
        assert AgentStore("w").last_turn().context_tokens == outcome.context_tokens == 14000
    assert outcome.service_retries == 1 and len(held_turn.servers) == 1
    assert len(wire.turn_starts(tmp_path)) == 2
    assert _fates(outcome) == [("/root/kid", "finished", ["kid.py"], True)]


@pytest.mark.parametrize("mode", [
    "default", "explicit", "ctrl-c", "chain", "child", "expect", "file", "absent", "empty",
    "linked", "locked", "unreadable"])
def test_unfinished_sibling_after_answer(tmp_path, monkeypatch, held_turn, worker_report, mode):
    # Exercise run_turn's own default. run_fake_turn supplies a test timeout.
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    scenario = {"expect": "sibling-expect", "child": "child-open"}.get(mode, "sibling-open")
    wire.install_fake_server(monkeypatch, tmp_path, scenario)
    record = turn.AgentRecord(name="w", cwd=str(tmp_path), sandbox="read-only")
    report = None
    if mode in ("file", "absent", "empty", "linked", "locked", "unreadable"):
        record, report = worker_report
        if mode == "unreadable":
            read = type(report).read_bytes

            def sharing_violation(path):
                if path == report and read(path) == b"complete report":
                    raise PermissionError
                return read(path)

            monkeypatch.setattr(type(report), "read_bytes", sharing_violation)
        if mode != "absent":
            held_turn.when(_turn_event(protocol.N_TURN_STARTED, "t-self"),
                           lambda: report.write_bytes(b"" if mode == "empty" else b"complete report"))
    clock = held_turn.clock
    kwargs = {"timeout": subagents.SUB_AGENT_INTERRUPT_S} if mode == "explicit" else {}
    budget = kwargs.get("timeout", turn.DEFAULT_TURN_TIMEOUT_S)
    pump = steer.SteeringServer.pump
    interrupted = []

    def advance(server, deadline, on_event):
        if interrupted and not interrupted[0].subs.open_threads():
            assert clock.began + budget <= deadline <= clock.monotonic() - clock.skipped + budget
            clock.skip(deadline - clock.monotonic())
            raise TimeoutError

        def receive(message):
            on_event(message)
            if (events.completed_item(message) or {}).get("text") != "unfinished":
                return
            runner = server._main
            interrupted.append(runner)
            limit = min(budget, subagents.SUB_AGENT_GRACE_S)
            assert clock.began + limit <= deadline <= clock.monotonic() + limit
            if report is not None:
                report.write_bytes(b"half-written")
                if mode == "linked":
                    os.link(report, tmp_path / "other")
                if mode == "locked":
                    replace = type(report).replace

                    def locked(path, target):
                        if target == report:
                            raise PermissionError
                        return replace(path, target)
                    monkeypatch.setattr(type(report), "replace", locked)
            if mode == "chain":
                on_event({"method": "turn/started", "params": {
                    "threadId": "th-fake", "turn": {"id": "newer"}}})
            assert runner.done == (mode == "child")
            if mode not in ("default", "explicit", "file"):
                raise KeyboardInterrupt
            clock.skip(deadline - clock.monotonic())
            raise TimeoutError
        pump(server, deadline, receive)

    monkeypatch.setattr(steer.SteeringServer, "pump", advance)
    if mode not in ("default", "explicit", "file"):
        with pytest.raises(KeyboardInterrupt):
            turn.run_turn(record=record, prompt="test", resume=False,
                          expect="selected" if mode == "expect" else "")
        outcome = interrupted[0].outcome
    else:
        outcome = turn.run_turn(record=record, prompt="test", resume=False, **kwargs)
        assert outcome.sub_agents.failure
    result = AgentStore("w").read_answer()
    if mode == "expect":
        assert result.startswith("first part") and "selected answer" in result
    else:
        assert result.startswith("complete report" if mode in ("file", "linked", "locked")
                                 else "selected answer")
    assert "/root/kid: CUT" in result
    if mode == "linked":
        assert (tmp_path / "other").read_bytes() == b"half-written"
    if mode == "unreadable":
        assert outcome.report_read_error == "PermissionError"
        assert report.read_bytes() == b"half-written"
    elif report is not None and mode != "locked":
        assert (report.read_bytes() if report.exists() else None) == {
            "file": b"complete report", "linked": b"complete report",
            "absent": None, "empty": b""}[mode]
    assert outcome.message_text == "selected answer" and outcome.status == "completed"
    assert AgentStore("w").last_turn().ended
    assert _interrupts(tmp_path) == KID_INTERRUPTED


@pytest.mark.parametrize("before, after", [(b"complete", None), (None, None),
                                           (b"complete", b"replacement")])
@pytest.mark.parametrize("read_error, interrupt, sequence", [
    (stage, stop, "single") for stage in (None, "snapshot", "draft", "success")
    for stop in (True, False, "locked")
] + [("success", True, "during-read"), ("success", False, "again"),
     ("success", False, "child"), ("success", True, "again"),
     ("success", False, "wrapped"), ("refresh", False, "wrapped")])
def test_failed_chain_report(tmp_path, monkeypatch, held_turn, worker_report,
                             before, after, interrupt, read_error, sequence):
    record, report = worker_report
    read = type(report).read_bytes
    denied = []
    stage = "snapshot"

    def transient(path):
        if path == report and read_error == stage and len(denied) < (2 if sequence == "again" else 1):
            denied.append(path)
            if sequence == "during-read":
                raise KeyboardInterrupt
            raise PermissionError
        return read(path)

    monkeypatch.setattr(type(report), "read_bytes", transient)
    if interrupt == "locked":
        replace, unlink = type(report).replace, type(report).unlink

        def locked_replace(path, target):
            if target == report:
                raise PermissionError
            return replace(path, target)

        def locked_unlink(path, **kwargs):
            if path == report and path.exists():
                raise PermissionError
            return unlink(path, **kwargs)

        monkeypatch.setattr(type(report), "replace", locked_replace)
        monkeypatch.setattr(type(report), "unlink", locked_unlink)
    if before is not None:
        held_turn.when(_turn_event(protocol.N_TURN_STARTED, "t-self"),
                       lambda: report.write_bytes(before))
    pump = steer.SteeringServer.pump

    def inject(server, deadline, on_event):
        nonlocal stage

        def deliver(method, name, thread="th-fake", **fields):
            on_event(_event(method, {"threadId": thread, "turn": {"id": name, **fields}}))

        def receive(message):
            nonlocal stage
            on_event(message)
            if (events.completed_item(message) or {}).get("text") != "unfinished":
                return
            deliver(protocol.N_TURN_STARTED, "brief")
            # A successor can open the path and start writing before the
            # preceding failure reaches the reader.
            prefix = after[:4] if after else b"partial"
            stage = "draft"
            with report.open("wb") as writer:
                writer.write(prefix)
                writer.flush()
                deliver(protocol.N_TURN_COMPLETED, "brief", status="failed")
                assert read(report) == prefix
                if after is not None:
                    writer.write(after[len(prefix):])
            stage = "success"
            deliver(protocol.N_TURN_STARTED, "last")
            if read_error:
                on_event(_event(protocol.N_ITEM_COMPLETED, {
                    "threadId": "th-fake", "turnId": "last",
                    "item": {"type": "agentMessage", "text": "new answer"}}))
            if sequence in ("child", "wrapped"):
                deliver(protocol.N_TURN_COMPLETED, "t-self", status="completed")
            elif not interrupt:
                deliver(protocol.N_TURN_COMPLETED, "t-kid", "th-kid", status="completed")
            deliver(protocol.N_TURN_COMPLETED, "last", status="completed")

        selected = server._main.turns.reported_id
        if selected == "last" and sequence in ("child", "wrapped"):
            if sequence == "wrapped":
                server._main.sub_agents.turn = subagents.DONE_TURN
                stage = "refresh"
            deliver(protocol.N_TURN_COMPLETED, "t-kid", "th-kid", status="completed")
            return
        if selected == "last" and sequence == "again":
            deliver(protocol.N_TURN_STARTED, "next")
            deliver(protocol.N_TURN_COMPLETED, "next", status="completed")
            return
        if selected == "next":
            deliver(protocol.N_TURN_STARTED, "final")
            deliver(protocol.N_TURN_COMPLETED, "final", status="completed")
            return
        if selected in ("last", "final") and server._main.turns.active:
            if interrupt:
                raise KeyboardInterrupt
            deliver(protocol.N_TURN_COMPLETED, "t-self", status="completed")
            return
        pump(server, deadline, receive)

    monkeypatch.setattr(steer.SteeringServer, "pump", inject)
    if sequence == "child":
        extra = subagent_wait._extra_main_turn

        def reject_wrapper(server, attempt, timeout, wait, start=None):
            if start is not None:
                return subagent_wait.TurnFailure("request rejected")
            return extra(server, attempt, timeout, wait)

        monkeypatch.setattr(subagent_wait, "_extra_main_turn", reject_wrapper)

    published = []
    publish = turn._publish

    def capture(attempts, *args):
        published.append(attempts[-1].outcome)
        return publish(attempts, *args)

    monkeypatch.setattr(turn, "_publish", capture)

    def run():
        return wire.run_fake_turn(tmp_path, monkeypatch, "sibling-open",
                                  sandbox=record.sandbox, role=record.role)

    if interrupt:
        with pytest.raises(KeyboardInterrupt):
            run()
    else:
        outcome = run()
        assert outcome.status == "completed"
    if sequence == "again":
        assert len(denied) == 2
    if read_error:
        assert denied
    if read_error and read_error != "refresh" and not (
            sequence in ("again", "child", "wrapped") and after):
        assert AgentStore("w").read_answer().startswith("new answer")
        assert report.read_bytes() == (after or b"partial")
        assert published[-1].report_read_error == (
            "KeyboardInterrupt" if sequence == "during-read" else "PermissionError")
        assert published[-1].report_source == "message"
        return
    expected = after or before
    assert AgentStore("w").read_answer().startswith(
        expected.decode() if expected else ("new answer" if read_error else "selected answer"))
    if interrupt != "locked" or after:
        assert (report.read_bytes() if report.exists() else None) == expected


@pytest.mark.parametrize("scenario", ["subrep-silent", "subrep-fail"])
@pytest.mark.parametrize("draft", [False, True])
def test_child_completes_report_after_main_answer(
        tmp_path, monkeypatch, worker_report, held_turn, scenario, draft):
    record, report = worker_report
    if not draft:
        held_turn.when(_turn_event(protocol.N_TURN_STARTED, "t-main"), report.unlink)
    held_turn.when(_turn_event(protocol.N_TURN_COMPLETED, "t-kid"),
                   lambda: report.write_bytes(b"child finished report"))
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, scenario,
                                 sandbox=record.sandbox, role=record.role)
    assert report.read_bytes() == b"child finished report"
    assert outcome.text.startswith("child finished report")
    if scenario == "subrep-silent":
        assert "merged the kid's result" in outcome.text


@pytest.mark.parametrize("transient_only", [False, True])
def test_unreadable_report_cannot_replace_child_reply(
        tmp_path, monkeypatch, worker_report, transient_only):
    record, report = worker_report
    read = type(report).read_bytes
    failures = []

    def transient(path):
        if (path == report and len(wire.turn_starts(tmp_path)) == 1
                and not (transient_only and failures)):
            failures.append(path)
            raise PermissionError
        return read(path)

    monkeypatch.setattr(type(report), "read_bytes", transient)
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "subrep-silent",
                                 sandbox=record.sandbox, role=record.role)
    assert failures and "merged the kid's result" in outcome.text
    if not transient_only:
        assert outcome.report_read_error == "PermissionError"
    assert report.exists()


@pytest.mark.parametrize("mode", ["once", "both", "unlink", "expect", "child"])
def test_failed_refresh_keeps_checkpoint(tmp_path, monkeypatch, worker_report, held_turn, mode):
    record, report = worker_report
    read = type(report).read_bytes
    reads = []

    def transient(path):
        if path == report:
            reads.append(path)
            if mode != "unlink" and (len(reads) == 2 or (mode != "once" and len(reads) == 3)):
                raise PermissionError
        return read(path)

    monkeypatch.setattr(type(report), "read_bytes", transient)
    unlink, replace = type(report).unlink, type(report).replace

    def locked(path, **kwargs):
        if path == report and path.exists():
            raise PermissionError
        return unlink(path, **kwargs)

    def locked_replace(path, target):
        if target == report:
            raise PermissionError
        return replace(path, target)

    if mode in ("unlink", "expect"):
        monkeypatch.setattr(type(report), "unlink", locked)
    if mode == "expect":
        monkeypatch.setattr(type(report), "replace", locked_replace)
    scenario = "subrep-fail"
    if mode == "child":
        scenario = "sub-agent-done-fail"
        held_turn.when(_turn_event(protocol.N_TURN_STARTED, "t-main"),
                       lambda: report.write_bytes(b"### Done\nfirst"))
        held_turn.when(KID_ENDED, lambda: report.write_bytes(b"child report"))
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, scenario,
                                 expect="merged the kid" if mode == "expect" else "",
                                 sandbox=record.sandbox, role=record.role)
    assert len(reads) >= 2
    assert "### Done\nfirst" in outcome.text
    if mode in ("both", "child"):
        assert outcome.report_read_error == "PermissionError"
        assert read(report) == (b"child report" if mode == "child" else b"## Report\n### Done\npartial")
        return
    if mode == "unlink":
        assert not outcome.report_read_error
        assert "read_error" not in next(m for m in AgentStore("w").events()
                                        if m.get("_meta") == events.REPORT_META)
    if mode == "expect":
        assert outcome.expect_met and "partial" not in outcome.text
        assert b"partial" in report.read_bytes()
        return
    assert outcome.text.startswith(report.read_text(encoding="utf-8"))
    assert b"### Done\nfirst" in report.read_bytes()


def test_snapshot_error_before_continuation(tmp_path, monkeypatch, worker_report, held_turn):
    record, report = worker_report
    read = type(report).read_bytes
    failures = []

    def transient(path):
        if path == report and not failures:
            failures.append(path)
            raise PermissionError
        return read(path)

    monkeypatch.setattr(type(report), "read_bytes", transient)
    held_turn.when(KID_ENDED, lambda: report.write_bytes(b"final report"))
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "sub-agent-continue",
                                 sandbox=record.sandbox, role=record.role)
    assert failures and outcome.text.startswith("final report")


def _assert_dispute(report, expected):
    disputed, = report.parent.glob("report.disputed.*.md")
    assert disputed.read_bytes() == expected
    archived, = [m for m in AgentStore("w").events() if m.get("_meta") == "report_disputed"]
    assert archived["path"] == str(disputed)


@pytest.mark.parametrize("status", ["completed", "failed", "interrupted"])
@pytest.mark.parametrize("wrapper", ["wrapper", "silent", "child"])
def test_child_finishes_after_wrapper(tmp_path, monkeypatch, worker_report, held_turn,
                                      status, wrapper):
    record, report = worker_report
    original = TurnRunner.on_event
    ended = _turn_event(protocol.N_TURN_COMPLETED, "t-late" if wrapper != "silent" else "t-kid")

    def finish(runner, message):
        if ended(message):
            report.write_bytes(b"final report" if status == "completed" else b"partial")
            message["params"]["turn"]["status"] = status
        original(runner, message)

    monkeypatch.setattr(TurnRunner, "on_event", finish)
    if wrapper != "silent":
        # Either writer can leave exactly these bytes before the same
        # wrapper verdict. The next child write destroys the only copy.
        writer = "t-late" if wrapper == "child" else "t-wrap"
        held_turn.when(_turn_event(protocol.N_TURN_STARTED, writer),
                       lambda: report.write_bytes(b"wrapper report"))
    scenario = "subrep-late" if wrapper != "silent" else "subrep-silent"
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, scenario,
                                 sandbox=record.sandbox, role=record.role)
    assert len(wire.turn_starts(tmp_path)) == 2
    assert AgentStore("w").read_answer() == outcome.text
    assert outcome.report_source == "file"
    if wrapper != "silent" and status != "completed":
        assert outcome.report_read_error == "AmbiguousReportWriter"
        assert outcome.text.startswith("## Report\n### Done\nfirst")
        assert "waiting for the last report" in outcome.text
        assert report.read_bytes() == b"partial"
        _assert_dispute(report, b"wrapper report")
        return
    expected = "## Report\n### Done\nfirst"
    if status == "completed":
        expected = "final report"
    assert outcome.text.startswith(expected)
    assert report.read_bytes().startswith(expected.encode())
    assert not outcome.report_read_error


@pytest.mark.parametrize("locked", [False, True])
@pytest.mark.parametrize("writer", ["child", "wrapper", "both"])
def test_failed_child_inside_wrapper(tmp_path, monkeypatch, worker_report, held_turn, locked, writer):
    record, report = worker_report
    original, unlink = TurnRunner.on_event, type(report).unlink
    blocked = []

    def deny(path, **kwargs):
        if path == report and path.exists():
            blocked.append(path)
            raise PermissionError
        return unlink(path, **kwargs)

    if locked:
        monkeypatch.setattr(type(report), "unlink", deny)

    def deliver(runner, message):
        if _turn_event(protocol.N_TURN_COMPLETED, "t-late")(message):
            return
        if _turn_event(protocol.N_TURN_COMPLETED, "t-wrap")(message):
            original(runner, _event(protocol.N_TURN_COMPLETED, {
                "threadId": "th-late", "turn": {"id": "t-late", "status": "failed"}}))
        original(runner, message)

    monkeypatch.setattr(TurnRunner, "on_event", deliver)
    if writer != "child":
        held_turn.when(_turn_event(protocol.N_TURN_STARTED, "t-wrap"),
                       lambda: report.write_bytes(b"same"))
    if writer != "wrapper":
        held_turn.when(_turn_event(protocol.N_TURN_STARTED, "t-late"),
                       lambda: report.write_bytes(b"same"))
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "subrep-late",
                                 sandbox=record.sandbox, role=record.role)
    assert bool(blocked) == locked
    assert outcome.report_source == "file" and outcome.report_read_error == "AmbiguousReportWriter"
    assert outcome.text.startswith("## Report\n### Done\nfirst")
    assert "waiting for the last report" in outcome.text
    store = AgentStore("w")
    assert store.read_answer() == outcome.text and report.read_bytes() == b"same"
    selection, = [m for m in store.events() if m.get("_meta") == events.REPORT_META]
    assert selection["read_error"] == "AmbiguousReportWriter"
    _assert_dispute(report, b"same")


@pytest.mark.parametrize("renamed", [False, True])
def test_disputed_copy_locked_target(tmp_path, monkeypatch, renamed):
    dispute = report_snapshots.DisputeCopy((tmp_path / "report.md", b"candidate"))
    archive = report_snapshots.ReportSnapshots.archive_dispute
    rename, read = type(tmp_path).rename, type(tmp_path).read_bytes
    targets, blocked = [], []

    def move(path, target):
        targets.append(target)
        if len(targets) == 1:
            if renamed:
                rename(path, target)
                raise KeyboardInterrupt
            target.write_bytes(b"other writer")
            raise PermissionError
        return rename(path, target)

    def locked(path):
        if path == targets[0]:
            blocked.append(path)
            raise PermissionError
        return read(path)

    monkeypatch.setattr(type(tmp_path), "rename", move)
    monkeypatch.setattr(type(tmp_path), "read_bytes", locked)
    if renamed:
        with pytest.raises(KeyboardInterrupt):
            archive(dispute)
    else:
        assert archive(dispute)["error"] == "PermissionError"

    event = archive(dispute)
    first = targets[0]
    assert not list(tmp_path.glob("report.disputed.*.tmp"))
    if renamed:
        assert targets == blocked == [first]
        assert read(first) == b"candidate"
        assert event["unverified_path"] == str(first) and event["error"] == "PermissionError"
        assert "path" not in event
    else:
        assert not blocked and read(first) == b"other writer"
        assert len(targets) == 2 and targets[1] != first
        assert event["path"] == str(targets[1]) and read(targets[1]) == b"candidate"


def _break_log_after_completion(monkeypatch, meta, *, persistent, interrupt=None):
    event_log = AgentStore.event_log
    original = TurnRunner.on_event
    completed, failures = [], []

    def deliver(runner, message):
        original(runner, message)
        if runner.done and not completed:
            completed.append(runner.outcome)
            if interrupt:
                raise interrupt

    @contextmanager
    def broken(store, **kwargs):
        with event_log(store, **kwargs) as append:
            def write(message):
                matches = message.get("_meta") == meta and (
                    meta != events.OPENER_META or message.get("phase") == events.OPENER_DONE)
                if (completed and matches) or (failures and persistent):
                    failures.append(message)
                    raise OSError("late log failure")
                append(message)
            yield write

    monkeypatch.setattr(TurnRunner, "on_event", deliver)
    monkeypatch.setattr(AgentStore, "event_log", broken)
    return failures


@pytest.mark.parametrize("interrupted", [False, True])
def test_network_stop_log_failure(tmp_path, monkeypatch, network_clock, caplog, interrupted):
    interrupt = KeyboardInterrupt() if interrupted else None
    failures = _break_log_after_completion(monkeypatch, events.NETWORK_WAIT_META,
                                           persistent=interrupted, interrupt=interrupt)

    def run():
        return wire.run_fake_turn(tmp_path, monkeypatch, "network-complete", timeout=100)

    if interrupted:
        with pytest.raises(KeyboardInterrupt) as caught:
            run()
        assert caught.value is interrupt
    else:
        outcome = run()
        assert outcome.network_wait_s == 253.868 and outcome.status == "completed"
        assert "late log failure" in outcome.error
    assert failures[0]["_meta"] == events.NETWORK_WAIT_META
    assert "late log failure" in caplog.text
    assert AgentStore("w").read_answer() == "network recovered"


@pytest.mark.parametrize("mode", ["green", "red", "persistent", "locked", "runner-error",
                                  "rerun-error", "answer-error"])
def test_gate_log_failure(tmp_path, monkeypatch, worker_report, mode, capsys):
    record, report = worker_report
    persistent = mode in ("persistent", "locked")
    failures = _break_log_after_completion(monkeypatch, events.GATE_META,
                                           persistent=persistent)
    if mode == "locked":
        _lock_existing_report(monkeypatch, report)
    command = wire.GATES[0]
    runner = wire.GateRunner({command: [int(mode != "green")]})

    def gate(*args):
        if mode in ("runner-error", "answer-error") or (mode == "rerun-error" and runner.calls):
            raise PermissionError("gate runner denied")
        return runner(*args)

    def run():
        scenario = "report-partial" if mode == "rerun-error" else "report-file"
        return wire.gated_turn(tmp_path, monkeypatch, scenario, gate,
                               commands=[command], record=record)

    if mode == "answer-error":
        def reject_answer(store, text):
            raise OSError("answer denied")

        monkeypatch.setattr(AgentStore, "write_answer", reject_answer)
        with pytest.raises(PermissionError, match="gate runner denied") as caught:
            run()
        assert str(caught.value.__cause__) == "answer denied"
        return
    if mode in ("runner-error", "rerun-error"):
        with pytest.raises(PermissionError, match="gate runner denied"):
            run()
        assert len(runner.calls) == int(mode == "rerun-error")
        original = report.read_text(encoding="utf-8")
        assert "### Not done" in original and "gate runner denied" not in original
        saved = AgentStore("w").read_answer()
        assert saved.startswith(original)
        assert f"Gates not finished: {command}: gate runner denied" in saved
        assert (f"Previously failed: {command}" in saved) == (mode == "rerun-error")
        capsys.readouterr()
        assert core_main(["result", "w"]) == 0
        assert capsys.readouterr().out == saved
        return
    outcome = run()
    assert failures[0]["running"] and failures[1]["exit"] == int(mode != "green")
    assert len(runner.calls) == (2 if mode == "red" else 1)
    assert "late log failure" in outcome.error
    assert outcome.gates[0].passed == (mode == "green")
    assert outcome.report_source == "file" and "### Done" in outcome.text
    if persistent:
        assert failures[2]["_meta"] == events.FOLLOWUP_META
        if mode == "locked":
            assert failures[3]["_meta"] == "report_unlink_error"
        assert "gate follow-up failed" in outcome.error and "first answer is kept" in outcome.error
        assert outcome.text.startswith("## Report\n### Done\nEdited café.")
        assert "## Wrapper gates (0/1 green" in outcome.text and "- FAIL" in outcome.text
    assert AgentStore("w").read_answer() == outcome.text


@pytest.mark.parametrize("rerun", [False, True])
@pytest.mark.parametrize("failure", [PermissionError, KeyboardInterrupt])
@pytest.mark.parametrize("interrupt_note", [False, True])
def test_incomplete_gate_pass(tmp_path, monkeypatch, worker_report, rerun, failure, interrupt_note):
    record, report = worker_report
    first, second = wire.GATES[:2]
    runner = wire.GateRunner({first: [0, 1] if rerun else [1], second: [1]})
    error = failure("runner stopped")

    def gate(command, cwd, timeout):
        if command == second and len(runner.calls) == (3 if rerun else 1):
            raise error
        return runner(command, cwd, timeout)

    expected = error
    if interrupt_note:
        expected = KeyboardInterrupt()
        render = turn.gates_module._render_failure

        def stop_once(*args):
            monkeypatch.setattr(turn.gates_module, "_render_failure", render)
            raise expected

        monkeypatch.setattr(turn.gates_module, "_render_failure", stop_once)

    with pytest.raises(type(expected)) as caught:
        wire.gated_turn(tmp_path, monkeypatch, "report-partial", gate,
                        commands=[first, second], record=record)
    assert caught.value is expected
    saved = AgentStore("w").read_answer()
    original = report.read_text(encoding="utf-8")
    assert original.startswith("## Report\n### Done\nEdited café.")
    assert ("### Not done" in original) == rerun
    assert saved.startswith(original)
    reason = "KeyboardInterrupt" if interrupt_note else f"{second}: runner stopped"
    assert saved.count(f"Gates not finished: {reason}\n") == 1
    assert saved.count(f"Failed this pass: {first}\n") == 1
    assert saved.count(f"Previously passed: {first}\n") == int(rerun)
    assert saved.count(f"Previously failed: {second}\n") == int(rerun)
    assert saved.count(f"No result: {second}\n") == 1


@pytest.mark.parametrize("boundary", [
    "result", "start", "attach", "green-result", "green-attach", "attached",
    "follow-up", "completed", "skip", "rerun-result",
])
def test_interrupt_between_gates(tmp_path, monkeypatch, worker_report, boundary):
    record, report = worker_report
    first, second = wire.GATES[:2]
    green = boundary in ("green-result", "green-attach", "attached")
    runner = wire.GateRunner({first: [int(not green)], second: [0]})
    interrupt = KeyboardInterrupt()
    event_log = AgentStore.event_log

    @contextmanager
    def interrupted(store, **kwargs):
        with event_log(store, **kwargs) as append:
            def write(message):
                if boundary == "follow-up" and message.get("_meta") == events.FOLLOWUP_META:
                    raise interrupt
                if message.get("_meta") == events.GATE_META:
                    if boundary == "skip" and message["command"] == second and message.get("skipped"):
                        raise interrupt
                    if boundary in ("result", "green-result", "rerun-result") and (
                            "exit" in message and len(runner.calls) == (3 if boundary == "rerun-result" else 1)):
                        raise interrupt
                    if boundary == "start" and message["command"] == second:
                        raise interrupt
                append(message)
            yield write

    attach = turn._attach_gates

    def stop(*args):
        if boundary == "attached":
            attach(*args)
        raise interrupt

    if boundary in ("attach", "green-attach", "attached"):
        monkeypatch.setattr(turn, "_attach_gates", stop)
    if boundary == "skip":
        run = turn.gates_module.run_gates

        def exhausted(commands, project, budget, *args, **kwargs):
            return run(commands, project, 0, *args, **kwargs)

        monkeypatch.setattr(turn.gates_module, "run_gates", exhausted)
    if boundary == "completed":
        deliver = TurnRunner.on_event

        def after_completion(attempt, message):
            deliver(attempt, message)
            if attempt.follow_up_kind == events.FOLLOWUP_GATES and attempt.done:
                raise interrupt

        monkeypatch.setattr(TurnRunner, "on_event", after_completion)
    monkeypatch.setattr(AgentStore, "event_log", interrupted)
    with pytest.raises(KeyboardInterrupt) as caught:
        wire.gated_turn(tmp_path, monkeypatch, "report-partial", runner,
                        commands=[first, second], record=record)
    assert caught.value is interrupt
    saved = AgentStore("w").read_answer()
    original = report.read_text(encoding="utf-8")
    assert original.startswith("## Report\n### Done\nEdited café.")
    assert saved.startswith(original)
    if boundary == "attached":
        assert saved.count("## Wrapper gates (2/2 green)") == 1
        assert "interrupted" not in saved and "Gates not finished" not in saved
        assert "Gate results not attached" not in saved
        return
    if boundary in ("follow-up", "completed"):
        assert ("### Not done" in original) == (boundary == "completed")
        assert "Gates not rerun" in saved
        assert f"Previously failed: {first}" in saved
        return
    if boundary == "skip":
        assert not runner.calls
        assert f"Skipped this pass: {first}, {second}" in saved
        assert "No result:" not in saved
        return
    status = "Passed" if green else "Failed"
    assert f"{status} this pass: {first}" in saved
    if boundary in ("attach", "green-attach"):
        assert "Gates not finished" not in saved and "No result:" not in saved
        assert "Gate results not attached" in saved
        passed = f"{first}, {second}" if green else second
        assert f"Passed this pass: {passed}" in saved
    else:
        assert saved.count("Gates not finished") == 1
        assert f"No result: {second}" in saved
        assert len(runner.calls) == (3 if boundary == "rerun-result" else 1)
    assert (f"Previously failed: {first}" in saved) == (boundary in ("attach", "rerun-result"))


def test_interrupt_expect_before_gate_rerun(tmp_path, monkeypatch, worker_report):
    record, report = worker_report
    original = TurnRunner.on_event
    interrupt = KeyboardInterrupt()
    runner = wire.GateRunner({wire.GATES[0]: [1]})

    def stop(attempt, message):
        original(attempt, message)
        if attempt.follow_up_kind == events.FOLLOWUP_EXPECT and events.completed_item(message):
            raise interrupt

    monkeypatch.setattr(TurnRunner, "on_event", stop)
    with pytest.raises(KeyboardInterrupt) as caught:
        wire.gated_turn(tmp_path, monkeypatch, "report-gate-regress", runner,
                        commands=wire.GATES[:1], record=record, expect="^### Not done")
    assert caught.value is interrupt
    assert len(runner.calls) == 1
    assert report.read_text(encoding="utf-8") == "fixed"
    saved = AgentStore("w").read_answer()
    assert saved.startswith("fixed")
    assert "Gates not rerun" in saved
    assert f"Previously failed: {wire.GATES[0]}" in saved


def _fail_follow_up(monkeypatch, kind):
    deliver = TurnRunner.on_event

    def fail(attempt, message):
        if attempt.follow_up_kind == kind and message.get("method") == protocol.N_TURN_COMPLETED:
            message["params"]["turn"]["status"] = "failed"
        deliver(attempt, message)

    monkeypatch.setattr(TurnRunner, "on_event", fail)


@pytest.mark.parametrize("gate_failed", [False, True])
@pytest.mark.parametrize("boundary", ["normal", "attached", "write",
                                      events.REPORT_META, events.END_META])
def test_interrupt_after_failed_expect_rerun(tmp_path, monkeypatch, worker_report, boundary,
                                             gate_failed):
    record, report = worker_report
    failed_kind = events.FOLLOWUP_GATES if gate_failed else events.FOLLOWUP_EXPECT
    command = wire.GATES[0]
    runner = wire.GateRunner({command: [1, 0]})
    interrupt = KeyboardInterrupt()
    attach = turn._attach_gates
    event_log = AgentStore.event_log
    answers = []

    def attached(outcome, *args):
        attach(outcome, *args)
        answers.append(outcome.text)
        if boundary == "attached":
            raise interrupt

    @contextmanager
    def interrupted(store, **kwargs):
        with event_log(store, **kwargs) as append:
            def write(message):
                if message.get("_meta") == boundary:
                    raise interrupt
                append(message)
            yield write

    _fail_follow_up(monkeypatch, failed_kind)
    monkeypatch.setattr(turn, "_attach_gates", attached)
    monkeypatch.setattr(AgentStore, "event_log", interrupted)
    if boundary == "write":
        write_answer = AgentStore.write_answer

        def truncate(store, text):
            monkeypatch.setattr(AgentStore, "write_answer", write_answer)
            write_answer(store, "")
            raise interrupt

        monkeypatch.setattr(AgentStore, "write_answer", truncate)

    def run():
        return wire.gated_turn(tmp_path, monkeypatch, "report-gate-regress", runner,
                               commands=[command], record=record, expect="^### Not done")

    if boundary == "normal":
        outcome = run()
        assert outcome.status == "failed" and "first answer is kept" in outcome.error
        assert outcome.text == AgentStore("w").read_answer()
    else:
        with pytest.raises(KeyboardInterrupt) as caught:
            run()
        assert caught.value is interrupt
    expected, = answers
    assert AgentStore("w").read_answer() == expected
    if gate_failed:
        assert expected.count("## Wrapper gates (0/1 green, after 1 gate follow-up)") == 1
        assert "gate follow-up interrupted" not in expected
        assert report.read_text(encoding="utf-8") == (
            "## Report\n### Done\nEdited café.\n### Not done / open questions\nnone\n")
    else:
        assert expected.startswith("fixed\n\n## Wrapper gates (1/1 green, after 1 gate follow-up)")
        assert f"- PASS `{command}`" in expected
        assert report.read_text(encoding="utf-8") == "fixed"


@pytest.mark.parametrize("rerun", [False, True, "failed-expect"])
def test_gate_error_publish_interrupted(tmp_path, monkeypatch, worker_report, held_turn, rerun):
    record, _ = worker_report
    command = wire.GATES[0]
    runner = wire.GateRunner({command: [1]})
    interrupt = KeyboardInterrupt()
    writes = []
    write = AgentStore.write_answer

    def gate(*args):
        if rerun and not runner.calls:
            return runner(*args)
        raise PermissionError("gate runner denied")

    def interrupt_once(store, text):
        writes.append(text)
        write(store, text)
        if len(writes) == 1:
            raise interrupt

    monkeypatch.setattr(AgentStore, "write_answer", interrupt_once)
    nested = rerun == "failed-expect"
    if nested:
        _fail_follow_up(monkeypatch, events.FOLLOWUP_EXPECT)
    with pytest.raises(KeyboardInterrupt) as caught:
        scenario = "report-gate-regress" if nested else "subrep-silent"
        wire.gated_turn(tmp_path, monkeypatch, scenario, gate,
                        commands=[command], record=record, expect="^### Not done" if nested else "")
    assert caught.value is interrupt
    first, retry = writes
    assert first == retry == AgentStore("w").read_answer()
    if nested:
        assert retry.startswith("fixed")
        assert f"Previously failed: {command}" in retry
    else:
        assert retry.count("### Sub-agents unfinished") == 1
        assert retry.count("/root/kid") == 1
    assert retry.count("gate runner denied") == 1


def _lock_existing_report(monkeypatch, report):
    unlink = type(report).unlink

    def locked(path, **kwargs):
        if path == report and path.exists():
            raise PermissionError("report locked")
        return unlink(path, **kwargs)

    monkeypatch.setattr(type(report), "unlink", locked)


def test_expect_locked_report_log_failure(tmp_path, monkeypatch, worker_report):
    record, report = worker_report
    _lock_existing_report(monkeypatch, report)
    failures = _break_log_after_completion(monkeypatch, events.FOLLOWUP_META, persistent=True)
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "report-partial", expect="^### Not done",
                                 sandbox=record.sandbox, role=record.role)
    assert failures[1]["_meta"] == "report_unlink_error"
    assert "late log failure" in outcome.error and "first answer is kept" in outcome.error
    assert outcome.text == report.read_text(encoding="utf-8") == "## Report\n### Done\nEdited café."
    assert AgentStore("w").read_answer() == outcome.text


def test_interrupt_follow_up_opener_log_failure(tmp_path, monkeypatch, worker_report, caplog):
    record, report = worker_report
    failures = _break_log_after_completion(monkeypatch, events.OPENER_META, persistent=True)
    request = protocol.AppServer.request
    interrupt = KeyboardInterrupt()

    def resume(server, method, *args, **kwargs):
        if method == protocol.M_THREAD_RESUME:
            raise interrupt
        return request(server, method, *args, **kwargs)

    monkeypatch.setattr(protocol.AppServer, "request", resume)
    with pytest.raises(KeyboardInterrupt) as caught:
        wire.run_fake_turn(tmp_path, monkeypatch, "report-partial", expect="^### Not done",
                           sandbox=record.sandbox, role=record.role)
    assert caught.value is interrupt and failures[0]["phase"] == events.OPENER_DONE
    assert "late log failure" in caplog.text
    assert AgentStore("w").read_answer() == report.read_text(encoding="utf-8")
    assert AgentStore("w").read_answer() == "## Report\n### Done\nEdited café."


@pytest.mark.parametrize("failure", ["write", "flush", "close", "end", "failed", "answer"])
@pytest.mark.parametrize("interrupted", [False, True])
def test_terminal_log_failure(tmp_path, monkeypatch, worker_report, held_turn,
                              capsys, caplog, failure, interrupted):
    # Keep exercising legacy file selection on spawn as well as send.
    monkeypatch.setattr(cli, "MESSAGE_REPORT", "")
    record, report = worker_report
    store = AgentStore(record.name)
    failed = failure == "failed"
    wire.install_fake_server(monkeypatch, tmp_path,
                             "report-terminal-failure" if failed else "subrep-late")
    original = TurnRunner.on_event

    def deliver(runner, message):
        if _turn_event(protocol.N_TURN_COMPLETED, "t-late")(message):
            message["params"]["turn"]["status"] = "failed"
        original(runner, message)

    monkeypatch.setattr(TurnRunner, "on_event", deliver)
    held_turn.when(_turn_event(protocol.N_TURN_STARTED, "t-late"),
                   lambda: report.write_bytes(b"rejected"))
    interrupt = KeyboardInterrupt("operator")
    start = events.END_META if failure == "end" else (
        events.REPORT_META if failed else "report_disputed")
    seen, errors, outcomes = [], [], []
    open_file = type(report).open

    def open_log(path, *args, **kwargs):
        handle = open_file(path, *args, **kwargs)
        if path != store.events_path or handle.mode != "a":
            return handle
        write, flush, close = handle.write, handle.flush, handle.close

        def deny(operation):
            errors.append(operation)
            raise OSError(f"broken {operation}")

        def append(line):
            meta = json.loads(line).get("_meta")
            seen.append(meta)
            if start in seen and failure not in ("flush", "close"):
                deny("write")
            return write(line)

        def drain():
            if start in seen and failure == "flush":
                deny("flush")
            flush()

        def finish():
            handle.flush = flush
            close()
            if failure in ("close", "flush"):
                deny("close")

        handle.write, handle.flush, handle.close = append, drain, finish
        return handle

    monkeypatch.setattr(type(report), "open", open_log)
    check = turn._check_gates

    def before_final_events(**kwargs):
        outcomes.append(kwargs["attempts"][-1].outcome)
        check(**kwargs)
        if interrupted:
            raise interrupt

    monkeypatch.setattr(turn, "_check_gates", before_final_events)
    argv = ["spawn", "w", "task", "--cwd", str(tmp_path), "--role", "worker", "--expect="]
    if failure in ("close", "failed"):
        record.thread_id = "th-fake"
        Registry().put(record)
        argv = ["send", "w", "task", "--expect="]
    if failure == "answer":
        def reject_answer(store, text):
            raise PermissionError("answer denied")

        monkeypatch.setattr(AgentStore, "write_answer", reject_answer)
    if interrupted:
        with pytest.raises(KeyboardInterrupt) as caught:
            core_main(argv)
        assert caught.value is interrupt
        if failure == "answer":
            assert isinstance(interrupt.__cause__, PermissionError)
    elif failure == "answer":
        with pytest.raises(PermissionError, match="answer denied"):
            core_main(argv)
    else:
        assert core_main(argv + ["--quiet"]) == 1
    live = capsys.readouterr().out
    outcome, = outcomes
    assert seen[-2:] == [events.REPORT_META, events.END_META]
    expected = {"flush": {"flush", "close"}, "close": {"close"}}
    assert set(errors) == expected.get(failure, {"write"})
    for operation in set(errors):
        diagnostic = f"broken {operation}"
        assert diagnostic in caplog.text and "events.jsonl" in caplog.text
        if not interrupted and failure != "answer":
            assert diagnostic in outcome.error and diagnostic in live
    if failure == "answer":
        assert store.read_answer() is None
        return
    if interrupted and failed:
        # An interrupted failed attempt has no confirmed answer to publish.
        assert store.read_answer() is None and report.is_file()
        return
    assert store.read_answer() == outcome.text
    assert core_main(["result", "w"]) == 0
    assert capsys.readouterr().out == outcome.text
    if not interrupted:
        assert outcome.text.rstrip() in live
    if failed:
        assert outcome.status == "failed" and "usage limit" in outcome.error
        assert outcome.report_source == "message" and report.is_file()
        assert outcome.text == "## Report\n### Not done / open questions\nnone"
    else:
        assert outcome.status == "completed" and outcome.report_source == "file"
        assert outcome.text.startswith("## Report\n### Done\nfirst")
        assert "waiting for the last report" in outcome.text
        disputed, = report.parent.glob("report.disputed.*.md")
        assert report.read_bytes() == disputed.read_bytes() == b"rejected"


@pytest.mark.parametrize("kind", ["expect", "gate"])
@pytest.mark.parametrize("denials, replacement", [(2, b"B"), (3, b"B"), (2, b"A")])
def test_disputes_across_follow_up(tmp_path, monkeypatch, worker_report, kind, denials, replacement):
    record, report = worker_report
    follow = turn._send_follow_up
    deliver = TurnRunner.on_event
    archive = report_snapshots.ReportSnapshots.archive_dispute
    copies = []

    def replay(**kwargs):
        # Give the follow-up its own main turn and late wrapper.
        (tmp_path / "attempts.txt").write_text("0", encoding="utf-8")
        return follow(**kwargs)

    def contested(runner, message):
        if runner.follows:
            # The second pair of writers must have fresh thread IDs.
            message = json.loads(json.dumps(message).replace("th-kid", "th-kid2")
                                 .replace("th-late", "th-late2"))
            if _turn_event(protocol.N_TURN_STARTED, "t-main")(message):
                report.write_bytes(b"confirmed replacement")
        if _turn_event(protocol.N_TURN_STARTED, "t-late")(message):
            report.write_bytes(replacement if runner.follows else b"A")
        if _turn_event(protocol.N_TURN_COMPLETED, "t-late")(message):
            message["params"]["turn"]["status"] = "failed"
        deliver(runner, message)

    def deny_first(dispute):
        data = dispute.candidate[1]
        copies.append(data)
        if data == b"A" and copies.count(data) <= denials:
            return {"_meta": "report_disputed", "error": "PermissionError"}
        return archive(dispute)

    monkeypatch.setattr(turn, "_send_follow_up", replay)
    monkeypatch.setattr(TurnRunner, "on_event", contested)
    monkeypatch.setattr(report_snapshots.ReportSnapshots, "archive_dispute", staticmethod(deny_first))
    outcome = wire.gated_turn(tmp_path, monkeypatch, "subrep-late",
                              wire.GateRunner({wire.GATES[0]: [1, 0]}), record=record,
                              commands=wire.GATES[:1] if kind == "gate" else [],
                              expect="^MISSING" if kind == "expect" else "")
    assert outcome.status == "completed" and not outcome.error
    assert outcome.text.startswith("confirmed replacement")
    assert AgentStore("w").read_answer() == outcome.text
    assert copies == [b"A", b"A", b"A", replacement] + ([b"A"] if denials == 3 else [])
    files = list(report.parent.glob("report.disputed.*.md"))
    assert sorted(p.read_bytes() for p in files) == [b"A", replacement]
    paths = [m["path"] for m in AgentStore("w").events()
             if m.get("_meta") == "report_disputed" and "path" in m]
    assert sorted(paths) == sorted(map(str, files))


@pytest.mark.parametrize("stage", [
    "create", "write", "log", "denied", "partial", "short", "cleanup", "close",
    "retry-denied", "retry-partial", "retry-log", "retry-before",
    "rename", "renamed", "collision", "interrupt-cleanup", "log-error", "log-masked", "log-bug",
    "marked", "before-append", "retry-appended", "publish", "decision",
])
def test_disputed_copy_failure(tmp_path, monkeypatch, worker_report, held_turn, stage, caplog):
    record, report = worker_report
    original, read = TurnRunner.on_event, type(report).read_bytes
    create = report_snapshots.tempfile.NamedTemporaryFile
    stopped, rereads = [], []
    copies, logs = [], []
    retry = stage.startswith("retry-")
    failure = stage.removeprefix("retry-")
    log_failure = failure in ("log", "before", "log-error", "log-masked", "log-bug")
    copy_error = failure in ("denied", "partial", "short", "cleanup", "close", "rename", "collision")
    if failure == "collision":
        exists = type(report).exists

        def occupied(path):
            if not stopped and path.name.startswith("report.disputed.") and path.suffix == ".md":
                stopped.append(stage)
                return True
            return exists(path)

        monkeypatch.setattr(type(report), "exists", occupied)

    if failure in ("rename", "renamed"):
        rename = type(report).rename

        def move(path, target):
            if not stopped and path.name.startswith("report.disputed."):
                if failure == "renamed":
                    rename(path, target)
                    interrupt()
                stopped.append(stage)
                raise OSError
            return rename(path, target)

        monkeypatch.setattr(type(report), "rename", move)

    if failure in ("cleanup", "interrupt-cleanup"):
        unlink = type(report).unlink

        def deny_cleanup(path, **kwargs):
            if path.name.startswith("report.disputed."):
                raise PermissionError
            return unlink(path, **kwargs)

        monkeypatch.setattr(type(report), "unlink", deny_cleanup)

    if retry:
        close = protocol.AppServer.close
        errors = [OSError] if failure == "appended" else [KeyboardInterrupt, OSError]

        def fail_close(server):
            if errors:
                raise errors.pop(0)
            close(server)

        monkeypatch.setattr(protocol.AppServer, "close", fail_close)

    def interrupt(*args):
        stopped.append(stage)
        if failure == "denied":
            raise PermissionError
        raise KeyboardInterrupt

    if stage in ("publish", "decision"):
        method = "publish" if stage == "publish" else "dispute_wrapper"
        original_method = getattr(report_snapshots.ReportSnapshots, method)

        def interrupt_once(snapshots, *args):
            if not stopped:
                interrupt()
            return original_method(snapshots, *args)

        monkeypatch.setattr(report_snapshots.ReportSnapshots, method, interrupt_once)

    if stage == "marked":
        def mark(wrapper, name, value):
            object.__setattr__(wrapper, name, value)
            if name == "archived" and value is not None:
                interrupt()

        monkeypatch.setattr(subagent_wait._WrapperCandidate, "__setattr__", mark)

    def capture(path):
        if path == report and stopped:
            rereads.append(path)
        return read(path)

    def archive(**kwargs):
        if kwargs.get("prefix") != "report.disputed.":
            return create(**kwargs)
        copies.append(stage)
        if failure in ("create", "denied") and not stopped:
            interrupt()
        stream = create(**kwargs)
        if not stopped and failure in ("write", "partial", "short", "cleanup", "close",
                                      "interrupt-cleanup"):
            write = stream.write

            def partial(data):
                count = write(data[:2])
                if failure in ("write", "interrupt-cleanup"):
                    interrupt()
                stopped.append(stage)
                if failure == "short":
                    return count
                raise OSError

            close_file = stream.file.close

            def fail_flush():
                stream.file.close = close_file
                close_file()
                stopped.append(stage)
                raise OSError

            if failure == "close":
                stream.file.close = fail_flush
            else:
                stream.write = partial
        return stream

    def deliver(runner, message):
        if _turn_event(protocol.N_TURN_COMPLETED, "t-late")(message):
            message["params"]["turn"]["status"] = "failed"
            if retry:
                report.write_bytes(b"later draft")
            if failure in ("before-append", "appended"):
                class Queue(list):
                    def append(self, dispute):
                        if not stopped and failure == "before-append":
                            interrupt()
                        super().append(dispute)
                        if not stopped:
                            interrupt()

                runner.servers.wait.pending_disputes._pending = Queue()
            if log_failure:
                wait = runner.servers.wait
                log = wait.log

                def log_once(message):
                    if message.get("_meta") == "report_disputed":
                        logs.append(message["path"])
                        if failure == "log-error" and not stopped:
                            stopped.append(stage)
                            raise OSError("first append failed")
                        if failure == "log-masked" and stopped:
                            raise OSError("second append failed")
                        if failure == "log-bug" and stopped:
                            raise RuntimeError("second append failed")
                        if stage != "retry-log" and not stopped:
                            interrupt()
                    log(message)
                    if message.get("_meta") == "report_disputed" and not stopped:
                        interrupt()

                wait.log = log_once
        original(runner, message)

    monkeypatch.setattr(TurnRunner, "on_event", deliver)
    monkeypatch.setattr(type(report), "read_bytes", capture)
    monkeypatch.setattr(report_snapshots.tempfile, "NamedTemporaryFile", archive)
    held_turn.when(_turn_event(protocol.N_TURN_STARTED, "t-late"),
                   lambda: report.write_bytes(b"rejected"))

    def run():
        return wire.run_fake_turn(tmp_path, monkeypatch, "subrep-late",
                                  sandbox=record.sandbox, role=record.role)

    store = AgentStore("w")
    if (copy_error and not retry) or stage == "log-error":
        assert run().text == store.read_answer()
    elif stage == "interrupt-cleanup":
        with pytest.warns(UserWarning, match="Cannot remove partial report"):
            with pytest.raises(KeyboardInterrupt):
                run()
    else:
        with pytest.raises(KeyboardInterrupt):
            run()
    assert stopped == [stage] and not rereads
    assert not retry or not errors
    assert read(report) == (b"later draft" if retry else b"rejected")
    disputed, = report.parent.glob("report.disputed.*.md")
    assert disputed.read_bytes() == b"rejected"
    entries = [m for m in store.events() if m.get("_meta") == "report_disputed"]
    leftovers = list(report.parent.glob("report.disputed.*.tmp"))
    one_copy = log_failure or failure in (
        "renamed", "marked", "before-append", "appended", "publish", "decision")
    assert len(copies) == (1 if one_copy else 2)
    if log_failure:
        assert logs == [str(disputed)] * 2
    if copy_error:
        error = entries.pop(0)
        assert error["error"] == {
            "denied": "PermissionError", "collision": "FileExistsError"}.get(failure, "OSError")
        if failure == "cleanup":
            leftover, = leftovers
            assert error["cleanup_error"] == "PermissionError"
            assert error["partial_path"] == str(leftover)
    if failure == "interrupt-cleanup":
        assert len(leftovers) == 1
    elif failure != "cleanup":
        assert not leftovers
    if stage == "log-bug":
        assert not entries
    elif stage == "log-masked":
        assert not entries and str(disputed) in caplog.text
    else:
        assert [m["path"] for m in entries] == [str(disputed)] * (2 if stage == "retry-log" else 1)
    assert store.read_answer().startswith("## Report\n### Done\nfirst")
    assert "waiting for the last report" in store.read_answer()
    selection, = [m for m in store.events() if m.get("_meta") == events.REPORT_META]
    assert selection["source"] == "file" and selection["read_error"] == "AmbiguousReportWriter"


@pytest.mark.parametrize("status", ["failed", "completed"])
@pytest.mark.parametrize("failure", ["once", "twice", "stat", "capture", "interrupt"])
def test_locked_wrapper_comparison_retry(tmp_path, monkeypatch, worker_report, held_turn,
                                         status, failure):
    record, report = worker_report
    unlink, stat, read = type(report).unlink, type(report).stat, type(report).read_bytes
    original = TurnRunner.on_event
    blocked, rereads = [], []

    def locked(path, **kwargs):
        if path == report and path.exists():
            raise PermissionError
        return unlink(path, **kwargs)

    def deny(path):
        if path == report:
            if len(blocked) < (1 if failure in ("once", "interrupt") else 2):
                blocked.append(path)
                if failure == "interrupt":
                    raise KeyboardInterrupt
                raise PermissionError
            rereads.append(path)
        return read(path)

    def deny_stat(path, **kwargs):
        if path == report:
            blocked.append(path)
            raise PermissionError
        return stat(path, **kwargs)

    def deliver(runner, message):
        if _turn_event(protocol.N_TURN_COMPLETED, "t-late")(message):
            message["params"]["turn"]["status"] = status
        original(runner, message)

    def lock():
        if failure != "once":
            report.write_bytes(b"unverified")
        if failure == "stat":
            monkeypatch.setattr(type(report), "stat", deny_stat)
        monkeypatch.setattr(type(report), "read_bytes", deny)

    monkeypatch.setattr(TurnRunner, "on_event", deliver)
    if failure not in ("stat", "capture"):
        monkeypatch.setattr(type(report), "unlink", locked)
    held_turn.when(_turn_event(protocol.N_TURN_COMPLETED, "t-wrap"), lock)

    def run():
        return wire.run_fake_turn(tmp_path, monkeypatch, "subrep-late",
                                  sandbox=record.sandbox, role=record.role)

    store = AgentStore("w")
    if failure == "interrupt":
        with pytest.raises(KeyboardInterrupt):
            run()
    else:
        outcome = run()
        assert outcome.text == store.read_answer()
        assert outcome.report_source == "file"
        assert bool(outcome.report_read_error) == (failure != "once")
    assert store.read_answer().startswith("## Report\n### Done\nfirst")
    assert "waiting for the last report" in store.read_answer()
    assert len(blocked) == (2 if failure in ("twice", "capture") else 1)
    if failure == "once":
        assert b"### Done\nfirst" in read(report)
    else:
        assert not rereads and read(report) == b"unverified"
        selection, = [m for m in store.events() if m.get("_meta") == events.REPORT_META]
        assert selection["source"] == "file" and selection["read_error"]
        if failure == "interrupt":
            assert selection["read_error"] == "KeyboardInterrupt"


@pytest.mark.parametrize("replace", [
    None, b"", b" \r\n", b"\xef\xbb\xbf", b"\xff\xfe", " \t".encode("utf-16"),
    b"final report", "final report".encode("utf-16")])
def test_successful_child_after_failed_writer(tmp_path, monkeypatch, worker_report, held_turn, replace):
    record, report = worker_report
    original = TurnRunner.on_event

    def deliver(runner, message):
        if _turn_event(protocol.N_TURN_COMPLETED, "t-wrap")(message):
            original(runner, _event(protocol.N_TURN_STARTED, {
                "threadId": "th-other", "turn": {"id": "t-other"}}))
            report.write_bytes(b"rejected")
            original(runner, _event(protocol.N_TURN_COMPLETED, {
                "threadId": "th-other", "turn": {"id": "t-other", "status": "failed"}}))
        if replace is not None and _turn_event(protocol.N_TURN_COMPLETED, "t-late")(message):
            report.write_bytes(replace)
        original(runner, message)

    monkeypatch.setattr(TurnRunner, "on_event", deliver)
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "subrep-late",
                                 sandbox=record.sandbox, role=record.role)
    assert AgentStore("w").read_answer() == outcome.text
    assert outcome.report_source == "file"
    assert report.read_bytes() == (b"rejected" if replace is None else replace)
    if replace in (b"final report", "final report".encode("utf-16")):
        assert not outcome.report_read_error and outcome.text.startswith("final report")
    else:
        assert outcome.report_read_error == "AmbiguousReportWriter"
        assert outcome.text.startswith("## Report\n### Done\nfirst")
        assert "waiting for the last report" in outcome.text
        _assert_dispute(report, b"rejected")


def test_silent_restore_denied(tmp_path, monkeypatch, worker_report):
    record, report = worker_report
    replace = type(report).replace
    denied = []

    def locked(path, target):
        if target == report:
            denied.append(path)
            raise PermissionError
        return replace(path, target)

    monkeypatch.setattr(type(report), "replace", locked)
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "subrep-silent",
                                 sandbox=record.sandbox, role=record.role)
    assert denied and not report.exists()
    assert outcome.report_source == "file" and "### Done\nfirst" in outcome.text
    assert "merged the kid's result" in AgentStore("w").read_answer()


@pytest.mark.parametrize("status", ["completed", "failed", "cut"])
@pytest.mark.parametrize("before", [False, True], ids=["after-stat", "before-stat"])
def test_late_writer_keeps_open_path(tmp_path, monkeypatch, worker_report, held_turn, status, before):
    record, report = worker_report
    writers = []
    stat, replace = type(report).stat, type(report).replace
    live = []

    def start():
        writers.append(report.open("wb"))
        writers[-1].write(b"late ")
        writers[-1].flush()

    def race(path, **kwargs):
        try:
            return stat(path, **kwargs)
        except FileNotFoundError:
            if path == report and live and not writers:
                start()
            raise

    def check(path, target):
        if target == report:
            assert not writers
        return replace(path, target)

    def finish():
        live.clear()
        with writers.pop() as writer:
            writer.write(b"report")

    original = TurnRunner.on_event

    def deliver(runner, message):
        if _turn_event(protocol.N_TURN_COMPLETED, "t-late")(message):
            if status == "cut":
                runner.subs.interrupt_open(time.monotonic() + subagents.SUB_AGENT_INTERRUPT_S)
            message["params"]["turn"]["status"] = "interrupted" if status == "cut" else status
        original(runner, message)

    monkeypatch.setattr(TurnRunner, "on_event", deliver)
    monkeypatch.setattr(type(report), "stat", race)
    monkeypatch.setattr(type(report), "replace", check)
    held_turn.when(_turn_event(protocol.N_TURN_COMPLETED, "t-wrap"),
                   start if before else lambda: live.append(True))
    held_turn.when(_turn_event(protocol.N_TURN_COMPLETED, "t-late"), finish)
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "subrep-late",
                                 sandbox=record.sandbox, role=record.role)
    assert outcome.text == AgentStore("w").read_answer()
    assert outcome.report_source == "file"
    if before and status != "completed":
        assert (outcome.report_read_error, report.read_bytes(), outcome.text.splitlines()[0]) == (
            "AmbiguousReportWriter", b"late report", "## Report")
        assert "### Done\nfirst" in outcome.text and "waiting for the last report" in outcome.text
        return
    assert not outcome.report_read_error
    if status == "completed":
        assert outcome.text.startswith("late report") and report.read_bytes() == b"late report"
    else:
        assert (outcome.sub_agents.late[-1].state == "cut") == (status == "cut")
        assert outcome.text.startswith("## Report\n### Done\nfirst")
        assert b"### Done\nfirst" in report.read_bytes()


@pytest.mark.parametrize("first, second, name, fresh", [
    ("kid", "", "same", False), ("", "kid", "same", False),
    ("kid", "other", "same", True), ("kid", "kid", "", False),
    ("kid", "kid", "", True),
])
def test_inherited_report_completion(first, second, name, fresh):
    def deliver(tracker, method, thread):
        tracker.on_child_message(_event(method, {
            "threadId": thread, "turn": {"id": name, "status": "completed"}}))

    earlier = subagents.SubAgentTracker()
    deliver(earlier, protocol.N_TURN_STARTED, first)
    deliver(earlier, protocol.N_TURN_COMPLETED, first)
    assert earlier.last_child_completion
    current = subagents.SubAgentTracker(earlier)
    if fresh:
        deliver(current, protocol.N_TURN_STARTED, second)
    elif not name:
        current.on_record({"type": "subAgentActivity", "kind": "started",
                           "agentThreadId": second})
        assert second in current.open_threads()
    deliver(current, protocol.N_TURN_COMPLETED, second)
    assert second not in current.open_threads()
    assert bool(current.last_child_completion) == fresh


def _finish_report_child(on_event, name="t-kid", thread="th-kid"):
    on_event(_event(protocol.N_TURN_COMPLETED, {
        "threadId": thread, "turn": {"id": name, "status": "completed"}}))


def test_report_binding_survives_usage_only_followup():
    earlier = subagents.SubAgentTracker()
    _finish_report_child(earlier.on_child_message, thread="")
    middle = subagents.SubAgentTracker(earlier)
    middle.on_child_message(_event(protocol.N_TOKEN_USAGE, {
        "threadId": "th-first", "turnId": "t-kid",
        "tokenUsage": {"total": {"totalTokens": 42}}}))
    current = subagents.SubAgentTracker(middle)
    current.on_child_message(_event(protocol.N_TURN_STARTED, {
        "threadId": "th-kid", "turn": {"id": "t-kid"}}))
    _finish_report_child(current.on_child_message, thread="th-first")
    assert not current.last_child_completion
    _finish_report_child(current.on_child_message)
    assert current.last_child_completion


def test_anonymous_report_start_keeps_usage_and_roster_separate():
    earlier = subagents.SubAgentTracker()
    _finish_report_child(earlier.on_child_message, thread="")
    current = subagents.SubAgentTracker(earlier)
    current.on_child_message(_event(protocol.N_TURN_STARTED, {
        "turn": {"id": "t-kid", "rootTurnId": "t2"}}))
    current.on_child_message(_event(protocol.N_TOKEN_USAGE, {
        "threadId": "th-kid", "turnId": "t-kid",
        "tokenUsage": {"total": {"inputTokens": 42}}}))
    assert current.usage == {"th-kid": {"input_tokens": 42}}
    assert current.open_threads() == {("t-kid",): "t-kid"}
    current.on_record({"type": "subAgentActivity", "kind": "completed",
                       "agentThreadId": "th-kid", "id": "subagent-completed-t-kid"})
    assert current.open_threads() == {"th-kid": "t-kid"}
    # The start now belongs to th-kid alone. The same ID on th-first
    # can still identify the inherited verdict.
    checkpoint = current.last_child_completion
    current.on_record({"type": "subAgentActivity", "kind": "completed",
                       "agentThreadId": "th-first", "id": "subagent-completed-t-kid"})
    _finish_report_child(current.on_child_message, thread="th-first")
    assert current.last_child_completion == checkpoint
    _finish_report_child(current.on_child_message)
    assert current.last_child_completion > checkpoint
    assert not current.open_threads()
    assert current.usage == {"th-kid": {"input_tokens": 42}}


def _report_child_history(message, on_event, completion, binding):
    def usage(thread="th-first"):
        on_event(_event(protocol.N_TOKEN_USAGE, {
            "threadId": thread, "turnId": "t-kid",
            "tokenUsage": {"total": {"inputTokens": 42}}}))

    def activity(thread):
        on_event(_event(protocol.N_ITEM_COMPLETED, {
            "threadId": "th-fake", "turnId": "t2", "item": {
                "type": "subAgentActivity", "kind": "completed",
                "agentThreadId": thread, "id": "subagent-completed-t-kid"}}))

    if ((binding or completion in ("inherited", "fresh"))
            and _turn_event(protocol.N_TURN_STARTED, "t1")(message)):
        # The expect follow-up inherits this verdict. Replaying it
        # after the next checkpoint cannot confirm a fresh write.
        if binding:
            if binding == "usage-before":
                usage()
            on_event(_event(protocol.N_TURN_COMPLETED, {
                "turn": {"id": "t-kid", "status": "completed", "rootTurnId": "t1"}}))
            if binding in ("usage-after", "restart"):
                usage()
        else:
            _finish_report_child(on_event, "earlier" if completion == "fresh" else "t-kid")
    followup = _turn_event(protocol.N_TURN_STARTED, "t2")(message)
    if followup and binding == "usage-followup":
        usage()
    if followup and binding in ("restart", "other-turn"):
        on_event(_event(protocol.N_TURN_STARTED, {
            "threadId": "th-first", "turn": {"id": "t-kid" if binding == "restart" else "t-next"}}))
    child_start = _turn_event(protocol.N_TURN_STARTED, "t-kid")(message)
    if child_start and binding in ("own-usage", "anonymous-usage"):
        usage("th-kid")
    if binding == "anonymous-activity" and child_start:
        activity("th-kid")
        if completion == "collision-replay":
            activity("th-first")
    elif ((binding in ("early", "other-turn") and followup)
          or (binding == "late" and child_start)):
        activity("th-first")
    if completion == "previous" and _turn_event(protocol.N_TURN_COMPLETED, "t1")(message):
        # Already finished before the checkpoint. Only the sibling
        # writes afterwards, so its draft must be rolled back.
        _finish_report_child(on_event)


def _run_automatic_stop(tmp_path, monkeypatch, scenario, record, stop, **options):
    def run():
        return wire.run_fake_turn(tmp_path, monkeypatch, scenario,
                                  sandbox=record.sandbox, role=record.role, **options)

    if stop == "ctrl-c":
        with pytest.raises(KeyboardInterrupt):
            run()
        return None
    outcome = run()
    assert outcome.status == "completed" and outcome.sub_agents.failure
    return outcome


@pytest.mark.parametrize("write_report", [True, False])
@pytest.mark.parametrize("stop, completion, binding", [
    (stop, completion, None) for stop in ("timeout", "ctrl-c", "failed")
    for completion in ("before", "drain", "interrupted", "previous", "inherited", "fresh")
] + [
    (stop, completion, binding) for stop in ("timeout", "ctrl-c", "failed")
    for completion in ("collision-replay", "collision-fresh")
    for binding in ("early", "late", "usage-before", "usage-after", "unknown")
] + [
    (stop, "collision-replay", binding) for stop in ("timeout", "ctrl-c", "failed")
    for binding in ("restart", "other-turn", "usage-followup", "anonymous-activity")
] + [
    (stop, "collision-fresh", binding) for stop in ("timeout", "ctrl-c", "failed")
    for binding in ("own-usage", "anonymous-usage", "anonymous-activity")
] + [("ctrl-c", "unreadable", None)])
def test_automatic_stop_with_overlapping_child(
        tmp_path, monkeypatch, worker_report, held_turn, write_report, stop, completion, binding):
    record, report = worker_report
    if write_report:
        held_turn.when(_turn_event(protocol.N_TURN_STARTED, "t-self"),
                       lambda: report.write_bytes(b"selected report A"))
    pump = steer.SteeringServer.pump
    pending = False
    drained = False
    collision = binding is not None
    inherited = collision or completion in ("inherited", "fresh")
    keep_child = binding == "unknown" or completion in (
        "before", "drain", "unreadable", "fresh", "collision-fresh")
    if completion == "unreadable":
        read = type(report).read_bytes

        def locked(path):
            if path == report and not pending:
                raise PermissionError
            return read(path)

        monkeypatch.setattr(type(report), "read_bytes", locked)

    def advance(server, deadline, on_event):
        def receive(message):
            nonlocal pending
            if (binding in ("anonymous-usage", "anonymous-activity")
                    and _turn_event(protocol.N_TURN_STARTED, "t-kid")(message)):
                message = _event(protocol.N_TURN_STARTED, {
                    "turn": {**message["params"]["turn"], "rootTurnId": "t2"}})
            on_event(message)
            _report_child_history(message, on_event, completion, binding)
            if (events.completed_item(message) or {}).get("text") == "unfinished":
                pending = True
                report.write_bytes(b"child report B" if keep_child else b"draft")
                if completion == "collision-replay":
                    _finish_report_child(on_event, thread="th-first")
                elif completion in ("before", "inherited", "unreadable", "fresh", "collision-fresh"):
                    _finish_report_child(on_event)

        if pending:
            if stop == "ctrl-c":
                raise KeyboardInterrupt
            if stop == "failed":
                on_event(_event(protocol.N_TURN_STARTED, {
                    "threadId": "th-fake", "turn": {"id": "automatic"}}))
                on_event(_event(protocol.N_TURN_COMPLETED, {
                    "threadId": "th-fake", "turn": {"id": "t-self", "status": "completed"}}))
                return on_event(_event(protocol.N_TURN_COMPLETED, {
                    "threadId": "th-fake", "turn": {"id": "automatic", "status": "failed",
                                                    "error": {"message": "automatic failed"}}}))
            held_turn.clock.skip(deadline - held_turn.clock.monotonic())
            raise TimeoutError
        pump(server, deadline, receive)

    drain = TurnRunner.on_sub_agent_event

    def settle(runner, message):
        nonlocal drained
        if _turn_event(protocol.N_TURN_COMPLETED, "t-kid")(message):
            drained = True
            if completion == "drain":
                message["params"]["turn"]["status"] = "completed"
            else:
                assert message["params"]["turn"]["status"] == "interrupted"
        drain(runner, message)

    monkeypatch.setattr(TurnRunner, "on_sub_agent_event", settle)
    monkeypatch.setattr(steer.SteeringServer, "pump", advance)

    scenario = "sibling-expect" if inherited else "sibling-open"
    outcome = _run_automatic_stop(tmp_path, monkeypatch, scenario, record, stop,
                                  expect="selected" if inherited else "")
    if stop == "failed":
        assert "automatic failed" in outcome.sub_agents.note
    assert drained == (completion in ("drain", "interrupted", "collision-replay"))
    store = AgentStore("w")
    use_file = write_report and completion != "unreadable"
    answer = store.read_answer()
    selected = "selected report A" if use_file else "selected answer"
    if inherited and not use_file:
        assert answer.startswith("first part") and selected in answer
    else:
        assert answer.startswith(selected)
    assert "child report B" not in answer and "draft" not in answer
    if not keep_child:
        assert (report.read_bytes() if report.exists() else None) == (
            b"selected report A" if write_report else None)
    else:
        assert report.read_bytes() == b"child report B"
    selection, = [m for m in store.events() if m.get("_meta") == events.REPORT_META]
    assert selection["source"] == ("file" if use_file else "message")
    if completion == "unreadable":
        assert selection["read_error"] == "PermissionError"
    elif stop == "ctrl-c" and keep_child:
        assert selection["read_error"] == "KeyboardInterrupt"
    else:
        assert selection.get("read_error") == (None if write_report else "FileNotFoundError")


@pytest.mark.parametrize("scenario", ["sub-agent-mixed", "subrep-late"])
@pytest.mark.parametrize("stop, last", [
    ("ctrl-c", "child"), ("ctrl-c", "unreadable"), ("failed", "child"), ("timeout", "child"),
    ("failed", "draft"), ("timeout", "draft"),
])
def test_automatic_stop_after_child_report(
        tmp_path, monkeypatch, worker_report, held_turn, scenario, stop, last):
    record, report = worker_report
    peer = scenario == "sub-agent-mixed"
    selected, child = ("t-main", "t-a") if peer else ("t-wrap", "t-late")
    if last == "unreadable":
        read = type(report).read_bytes

        def locked(path):
            data = read(path)
            if path == report and data == b"selected report A":
                raise PermissionError
            return data

        monkeypatch.setattr(type(report), "read_bytes", locked)
    held_turn.when(_turn_event(protocol.N_TURN_STARTED, selected),
                   lambda: report.write_bytes(b"selected report A"))
    completed = _turn_event(protocol.N_TURN_COMPLETED, child)
    original = TurnRunner.on_event

    def wake(runner, message):
        if not completed(message):
            return original(runner, message)

        def start():
            original(runner, _event(protocol.N_TURN_STARTED, {
                "threadId": "th-fake", "turn": {"id": "automatic"}}))
            if stop != "ctrl-c":
                report.write_bytes(b"automatic draft")

        # Both notifications reach the idle wait in one pump.
        if last == "child" and stop != "ctrl-c":
            start()
        report.write_bytes(b"child report B")
        original(runner, message)
        if last == "draft" or stop == "ctrl-c":
            start()

    pump = steer.SteeringServer.pump

    def interrupt(server, deadline, on_event):
        runner = server._main
        if runner.active_turn == "automatic":
            assert not runner.done and bool(runner.subs.open_threads()) == peer
            if stop == "ctrl-c":
                raise KeyboardInterrupt
            if stop == "timeout":
                held_turn.clock.skip(deadline - held_turn.clock.monotonic())
                raise TimeoutError
            return on_event(_event(protocol.N_TURN_COMPLETED, {
                "threadId": "th-fake", "turn": {"id": "automatic", "status": "failed"}}))
        pump(server, deadline, on_event)

    monkeypatch.setattr(TurnRunner, "on_event", wake)
    monkeypatch.setattr(steer.SteeringServer, "pump", interrupt)

    _run_automatic_stop(tmp_path, monkeypatch, scenario, record, stop)
    store = AgentStore("w")
    answer = store.read_answer()
    assert "automatic draft" not in answer and "child report B" not in answer
    assert report.read_bytes() == (b"automatic draft" if last == "draft" else b"child report B")
    selection, = [m for m in store.events() if m.get("_meta") == events.REPORT_META]
    assert selection["status"] == "completed"
    assert len(wire.turn_starts(tmp_path)) == (1 if peer else 2)
    if last == "unreadable":
        assert selection["read_error"] == "PermissionError"
        if peer:
            assert selection["source"] == "message"
        else:
            # Only the wrapper had a confirmed report before the lock.
            assert selection["source"] == "file"
            assert answer.startswith("## Report\n### Done\nfirst")
            assert "waiting for the last report" in answer
        return
    assert answer.startswith("selected report A")
    assert selection["source"] == "file"
    if stop == "ctrl-c":
        assert selection["read_error"] == "KeyboardInterrupt"
    else:
        assert "read_error" not in selection


@pytest.mark.parametrize("stage", ["wrapper", "partial", "missing", "close", "silent-close"])
def test_report_interrupt_boundary(tmp_path, monkeypatch, worker_report, held_turn, stage):
    record, report = worker_report
    scenario = "subrep-late"
    stopped = []

    def stop():
        stopped.append(True)
        raise KeyboardInterrupt

    if stage in ("close", "silent-close"):
        close = protocol.AppServer.close

        def retry(server):
            if not stopped:
                stop()
            close(server)

        monkeypatch.setattr(protocol.AppServer, "close", retry)
        if stage == "close":
            held_turn.when(_turn_event(protocol.N_TURN_STARTED, "t-wrap"),
                           lambda: report.write_bytes(b"wrapper report"))
            held_turn.when(_turn_event(protocol.N_TURN_COMPLETED, "t-late"),
                           lambda: report.write_bytes(b"final report"))
    elif stage == "missing":
        held_turn.when(_turn_event(protocol.N_TURN_COMPLETED, "t-late"), stop)
    else:
        scenario = "subrep-fail" if stage == "partial" else "subrep-silent"
        name = "t-wrap" if stage == "partial" else "t-wrap2"
        held_turn.when(_turn_event(protocol.N_TURN_STARTED, name), stop)

    with pytest.raises(KeyboardInterrupt):
        wire.run_fake_turn(tmp_path, monkeypatch, scenario,
                           sandbox=record.sandbox, role=record.role)
    store = AgentStore("w")
    expected = "final report" if stage == "close" else "## Report\n### Done\nfirst"
    assert stopped and store.read_answer().startswith(expected)
    assert report.read_bytes().startswith(expected.encode())
    selection = next(m for m in store.events() if m.get("_meta") == events.REPORT_META)
    assert selection["source"] == "file"
    if stage != "missing":
        assert "read_error" not in selection


@pytest.mark.parametrize("replacement", [None, b"child report"])
def test_closed_report_after_rejected_draft(tmp_path, monkeypatch, worker_report,
                                            held_turn, replacement):
    record, report = worker_report
    held_turn.when(_turn_event(protocol.N_TURN_STARTED, "t-wrap"),
                   lambda: report.write_bytes(b"wrapper report"))
    held_turn.when(_turn_event(protocol.N_TURN_STARTED, "brief"),
                   lambda: report.write_bytes(b"rejected"))
    ended, denied = [], []
    held_turn.when(_turn_event(protocol.N_TURN_COMPLETED, "t-late"), lambda: ended.append(True))
    read, close = type(report).read_bytes, protocol.AppServer.close

    def transient(path):
        if path == report and ended and not denied:
            denied.append(path)
            raise PermissionError
        return read(path)

    def flush(server):
        close(server)
        assert read(report) == b"rejected"
        if replacement:
            report.write_bytes(replacement)

    monkeypatch.setattr(type(report), "read_bytes", transient)
    monkeypatch.setattr(protocol.AppServer, "close", flush)
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "subrep-chain",
                                 sandbox=record.sandbox, role=record.role)
    assert denied and len(wire.turn_starts(tmp_path)) == 2
    assert outcome.message_text == "new answer" and not outcome.report_read_error
    expected = replacement or b"wrapper report"
    assert outcome.text.startswith(expected.decode()) and read(report) == expected


def test_interrupt_after_empty_report_selection(tmp_path, monkeypatch, worker_report, held_turn):
    record, report = worker_report
    select = report_snapshots.ReportSnapshots.dispute_wrapper
    interrupt = KeyboardInterrupt()

    def select_then_stop(snapshots, saved, error):
        select(snapshots, saved, error)
        monkeypatch.setattr(report_snapshots.ReportSnapshots, "dispute_wrapper", select)
        raise interrupt

    monkeypatch.setattr(report_snapshots.ReportSnapshots, "dispute_wrapper", select_then_stop)
    held_turn.when(_turn_event(protocol.N_TURN_STARTED, "t-wrap"),
                   lambda: report.write_bytes(b" \n"))
    with pytest.raises(KeyboardInterrupt) as caught:
        wire.run_fake_turn(tmp_path, monkeypatch, "subrep-late",
                           sandbox=record.sandbox, role=record.role)
    assert caught.value is interrupt
    store = AgentStore("w")
    answer = store.read_answer()
    assert answer.startswith("## Report\n### Done\nfirst")
    assert "waiting for the last report" in answer
    selection, = [m for m in store.events() if m.get("_meta") == events.REPORT_META]
    assert selection["read_error"] == "EmptyReport"


@pytest.mark.parametrize("data", [b" \n", None])
def test_late_child_removes_candidate(tmp_path, monkeypatch, worker_report, held_turn, data):
    record, report = worker_report
    held_turn.when(_turn_event(protocol.N_TURN_STARTED, "t-wrap"),
                   lambda: report.write_bytes(b"wrapper report"))
    held_turn.when(_turn_event(protocol.N_TURN_COMPLETED, "t-late"),
                   lambda: report.unlink() if data is None else report.write_bytes(data))
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "subrep-late",
                                 sandbox=record.sandbox, role=record.role)
    assert outcome.report_read_error == ("FileNotFoundError" if data is None else "EmptyReport")
    assert outcome.text.startswith("## Report\n### Done\nfirst")
    assert AgentStore("w").read_answer() == outcome.text
    _assert_dispute(report, b"wrapper report")
    assert (report.read_bytes() if report.exists() else None) == data


@pytest.mark.parametrize("error", [KeyboardInterrupt, PermissionError])
def test_solo_wrapper_capture(tmp_path, monkeypatch, worker_report, held_turn, error):
    record, report = worker_report
    read, close = type(report).read_bytes, protocol.AppServer.close
    denied, closed = [], []

    def locked(path):
        if path == report and not closed:
            denied.append(path)
            raise error
        return read(path)

    def lock():
        report.write_bytes(b"wrapper report")
        monkeypatch.setattr(type(report), "read_bytes", locked)

    def release(server):
        close(server)
        closed.append(server)

    monkeypatch.setattr(protocol.AppServer, "close", release)
    held_turn.when(_turn_event(protocol.N_TURN_COMPLETED, "t-wrap2"), lock)

    def run():
        return wire.run_fake_turn(tmp_path, monkeypatch, "subrep-silent",
                                  sandbox=record.sandbox, role=record.role)

    store = AgentStore("w")
    if error is KeyboardInterrupt:
        with pytest.raises(KeyboardInterrupt):
            run()
        selection, = [m for m in store.events() if m.get("_meta") == events.REPORT_META]
        assert selection["read_error"] == "KeyboardInterrupt"
        assert store.read_answer().startswith("## Report\n### Done\nfirst")
    else:
        outcome = run()
        assert not outcome.report_read_error
        assert store.read_answer() == outcome.text and outcome.text.startswith("wrapper report")
    assert denied and closed and read(report) == b"wrapper report"


@pytest.mark.parametrize("replacement", [None, b" \n", "locked"])
def test_solo_wrapper_refresh_fallback(tmp_path, monkeypatch, worker_report, held_turn, replacement):
    record, report = worker_report
    held_turn.when(_turn_event(protocol.N_TURN_STARTED, "t-wrap2"),
                   lambda: report.write_bytes(b"wrapper report"))
    read, close = type(report).read_bytes, protocol.AppServer.close

    def deny(path):
        if path == report:
            raise PermissionError
        return read(path)

    def finish(server):
        close(server)
        assert read(report) == b"wrapper report"
        if replacement == "locked":
            monkeypatch.setattr(type(report), "read_bytes", deny)
        elif replacement is None:
            report.unlink()
        else:
            report.write_bytes(replacement)

    monkeypatch.setattr(protocol.AppServer, "close", finish)
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "subrep-silent",
                                 sandbox=record.sandbox, role=record.role)
    assert outcome.text.startswith("wrapper report") and not outcome.sub_agents.reply
    assert AgentStore("w").read_answer() == outcome.text
    assert outcome.report_read_error == {None: "FileNotFoundError", b" \n": "EmptyReport",
                                         "locked": "PermissionError"}[replacement]
    assert not list(report.parent.glob("report.disputed.*.md"))


@pytest.mark.parametrize("order", [
    "after", "both", "locked", "before", "same", "unreadable", "interrupt", "retry-close",
    "blank", "deleted",
])
def test_solo_wrapper_before_failed_child(tmp_path, monkeypatch, worker_report, held_turn, order):
    record, report = worker_report
    original, pump = TurnRunner.on_event, steer.SteeringServer.pump
    read = type(report).read_bytes

    def deny(path):
        if path == report and read(path) == b"wrapper report":
            raise PermissionError
        return read(path)

    if order == "locked":
        monkeypatch.setattr(type(report), "read_bytes", deny)
    # Identical observations in "after" and "both": wrapper report, then
    # later draft. In "both" the child actually wrote both versions.
    if order != "both":
        held_turn.when(_turn_event(protocol.N_TURN_STARTED, "t-wrap2"),
                       lambda: report.write_bytes(b"wrapper report"))

    def overlap(runner, message):
        if _turn_event(protocol.N_TURN_COMPLETED, "t-wrap2")(message):
            original(runner, _event(protocol.N_TURN_STARTED, {
                "threadId": "th-fake", "turn": {"id": "automatic"}}))
            if order == "before":
                report.write_bytes(b"later draft")
            elif order == "both":
                report.write_bytes(b"wrapper report")
        original(runner, message)

    def fail(server, deadline, on_event):
        if server._main.active_turn != "automatic":
            return pump(server, deadline, on_event)
        on_event(_event(protocol.N_TURN_STARTED, {
            "threadId": "th-new", "turn": {"id": "new"}}))
        if order == "unreadable":
            monkeypatch.setattr(type(report), "read_bytes", deny)
        elif order == "deleted":
            report.unlink()
        elif order == "blank":
            report.write_bytes(b" \n")
        elif order != "before":
            report.write_bytes(b"wrapper report" if order == "same" else b"later draft")
        for thread, turn in [("th-new", "new"), ("th-fake", "automatic")]:
            on_event(_event(protocol.N_TURN_COMPLETED, {
                "threadId": thread, "turn": {"id": turn, "status": "failed"}}))

    monkeypatch.setattr(TurnRunner, "on_event", overlap)
    monkeypatch.setattr(steer.SteeringServer, "pump", fail)

    def run():
        return wire.run_fake_turn(tmp_path, monkeypatch, "subrep-silent",
                                  sandbox=record.sandbox, role=record.role)

    store = AgentStore("w")
    if order in ("interrupt", "retry-close"):
        close = protocol.AppServer.close
        errors = [KeyboardInterrupt]
        if order == "retry-close":
            errors.append(OSError)

        def retry(server):
            if errors:
                raise errors.pop(0)
            close(server)

        monkeypatch.setattr(protocol.AppServer, "close", retry)
        with pytest.raises(KeyboardInterrupt):
            run()
        assert not errors
        selection, = [m for m in store.events() if m.get("_meta") == events.REPORT_META]
        error = selection["read_error"]
    else:
        outcome = run()
        assert any(f.thread_id == "th-new" and f.status == "failed" for f in outcome.sub_agents.late)
        assert store.read_answer() == outcome.text
        error = outcome.report_read_error
    assert store.read_answer().startswith("## Report\n### Done\nfirst")
    assert "merged the kid's result" in store.read_answer()
    assert error == ("PermissionError" if order == "locked" else "AmbiguousReportWriter")
    live = {"deleted": None, "blank": b" \n", "same": b"wrapper report",
            "unreadable": b"wrapper report"}.get(order, b"later draft")
    assert (read(report) if report.exists() else None) == live
    if order != "locked":
        _assert_dispute(report, b"later draft" if order == "before" else b"wrapper report")


@pytest.mark.parametrize("writer", ["wrapper", "late"])
@pytest.mark.parametrize("data", [b"", b" \t\n", b"\xef\xbb\xbf", b"\xff\xfe", " \n".encode("utf-16")])
def test_blank_wrapper_replacement(tmp_path, monkeypatch, worker_report, held_turn, writer, data):
    record, report = worker_report
    if writer == "wrapper":
        scenario = "subrep-silent"
        event = _turn_event(protocol.N_TURN_STARTED, "t-wrap2")
        reply = "merged the kid's result"
    else:
        scenario = "subrep-late"
        event = _turn_event(protocol.N_TURN_COMPLETED, "t-late")
        reply = "waiting for the last report"
    held_turn.when(event, lambda: report.write_bytes(data))
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, scenario,
                                 sandbox=record.sandbox, role=record.role)
    assert report.read_bytes() == data
    assert outcome.report_source == "file" and outcome.report_read_error == "EmptyReport"
    assert outcome.text.startswith("## Report\n### Done\nfirst") and reply in outcome.text
    assert AgentStore("w").read_answer() == outcome.text


@pytest.mark.parametrize("persistent", [False, True, "candidate", "interrupt", "before"])
def test_final_refresh_error(tmp_path, monkeypatch, worker_report, held_turn, persistent):
    record, report = worker_report
    read = type(report).read_bytes
    failures = []

    def transient(path):
        if path == report and read(path) == b"final report" and (persistent or not failures):
            failures.append(path)
            if persistent == "interrupt":
                raise KeyboardInterrupt
            raise PermissionError
        return read(path)

    monkeypatch.setattr(type(report), "read_bytes", transient)
    held_turn.when(_turn_event(protocol.N_TURN_COMPLETED, "t-late"),
                   lambda: report.write_bytes(b"final report"))
    def run():
        return wire.run_fake_turn(tmp_path, monkeypatch, "subrep-late",
                                  sandbox=record.sandbox, role=record.role)

    if persistent in ("interrupt", "before"):
        if persistent == "before":
            def stop():
                raise KeyboardInterrupt

            held_turn.when(_turn_event(protocol.N_TURN_COMPLETED, "t-late"), stop)
        held_turn.when(_turn_event(protocol.N_TURN_STARTED, "t-wrap"),
                       lambda: report.write_bytes(b"wrapper report"))
        with pytest.raises(KeyboardInterrupt):
            run()
        assert bool(failures) == (persistent == "interrupt")
        assert read(report) == b"final report"
        store = AgentStore("w")
        assert store.read_answer().startswith("wrapper report")
        selection = next(m for m in store.events() if m.get("_meta") == events.REPORT_META)
        assert selection["source"] == "file" and selection["read_error"] == "KeyboardInterrupt"
        return
    if persistent == "candidate":
        held_turn.when(_turn_event(protocol.N_TURN_STARTED, "t-wrap"),
                       lambda: report.write_bytes(b"wrapper report"))
    outcome = run()
    assert failures and read(report) == b"final report"
    if persistent:
        assert outcome.report_read_error == "PermissionError"
        assert outcome.report_source == "file" and outcome.text.startswith("## Report\n### Done\nfirst")
        assert "waiting for the last report" in outcome.text
        store = AgentStore("w")
        assert store.read_answer() == outcome.text
        selection, = [m for m in store.events() if m.get("_meta") == events.REPORT_META]
        assert selection["read_error"] == "PermissionError"
    else:
        assert outcome.text.startswith("final report")


@pytest.mark.parametrize("scenario", ["report-absent", "report-file", "report-retry",
                                      "report-retry-unchanged"])
def test_locked_initial_report(tmp_path, monkeypatch, worker_report, scenario):
    record, report = worker_report
    report.parent.mkdir(exist_ok=True, parents=True)
    unchanged = scenario == "report-retry-unchanged"
    if unchanged:
        scenario = "report-retry"
        report.write_bytes("## Report\n### Done\nEdited café.\n### Not done / open questions\nnone\n".encode())
    else:
        report.write_bytes(b"previous report")
    unlink = type(report).unlink

    def locked(path, **kwargs):
        if path == report:
            raise PermissionError
        return unlink(path, **kwargs)

    monkeypatch.setattr(type(report), "unlink", locked)
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, scenario,
                                 sandbox=record.sandbox, role=record.role,
                                 sleep=lambda seconds: None, reachable=lambda: True)
    assert "previous report" not in outcome.text
    assert outcome.report_source == ("message" if unchanged or scenario == "report-absent" else "file")
    assert outcome.service_retries == int(scenario == "report-retry")


@pytest.mark.parametrize("scenario", ["subrep-live", "subrep-silent",
                                      "report-fallback", "report-partial"])
def test_locked_unlink(tmp_path, monkeypatch, worker_report, scenario):
    record, report = worker_report
    unlink = type(report).unlink
    blocked = []

    def locked(path, **kwargs):
        if path == report and path.exists():
            blocked.append(path)
            raise PermissionError
        return unlink(path, **kwargs)

    monkeypatch.setattr(type(report), "unlink", locked)
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, scenario,
                                 sandbox=record.sandbox, role=record.role,
                                 expect="^### Not done")
    assert blocked and outcome.report_source == "file"
    assert "### Done" in outcome.text
    if scenario.startswith("subrep"):
        assert "merged the kid's result" in outcome.text
        assert ("### Done\nfirst" in outcome.text) == (scenario == "subrep-silent")
    else:
        assert outcome.expect_met
        assert bool(outcome.report_note) == (scenario == "report-fallback")


@pytest.mark.parametrize("interrupted", [False, True])
@pytest.mark.parametrize("stale", [False, True])
def test_failed_follow_up_without_confirmed_file(tmp_path, monkeypatch, worker_report,
                                                interrupted, stale):
    record, report = worker_report
    unlink = type(report).unlink
    deliver = TurnRunner.on_event
    if stale:
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_bytes(b"old report")

        def locked_once(path, **kwargs):
            if path == report:
                monkeypatch.setattr(type(report), "unlink", unlink)
                raise PermissionError
            return unlink(path, **kwargs)

        monkeypatch.setattr(type(report), "unlink", locked_once)

    def fail(runner, message):
        if runner.follows and message.get("method") == protocol.N_TURN_COMPLETED:
            if interrupted:
                raise KeyboardInterrupt
            message["params"]["turn"]["status"] = "failed"
        deliver(runner, message)

    monkeypatch.setattr(TurnRunner, "on_event", fail)

    def run():
        return wire.run_fake_turn(tmp_path, monkeypatch, "report-missing",
                                  sandbox=record.sandbox, role=record.role, expect="^### Not done")

    if interrupted:
        with pytest.raises(KeyboardInterrupt):
            run()
    else:
        outcome = run()
        assert outcome.report_source == "message" and "first answer is kept" in outcome.error
        assert outcome.report_read_error == ("PermissionError" if stale else "FileNotFoundError")
    assert AgentStore("w").read_answer() == "Finished editing."
    assert not report.exists()


@pytest.mark.parametrize("interrupted", [False, True])
@pytest.mark.parametrize("silent", ["expect", "gate", "replacement"])
def test_silent_follow_up_before_failure(tmp_path, monkeypatch, worker_report,
                                         interrupted, silent):
    record, report = worker_report
    deliver = TurnRunner.on_event
    kinds = []
    expected = "## Report\n### Done\nEdited café."
    if silent == "replacement":
        expected = "replacement without a message"
    chain = [events.FOLLOWUP_EXPECT, events.FOLLOWUP_GATES]
    if silent == "gate":
        chain.append(events.FOLLOWUP_EXPECT)

    def finish(runner, message):
        if runner.follow_up_kind and message.get("method") == protocol.N_TURN_COMPLETED:
            kinds.append(runner.follow_up_kind)
            if len(kinds) == len(chain):
                report.write_bytes(b"failed draft")
                if interrupted:
                    raise KeyboardInterrupt
                message["params"]["turn"]["status"] = "failed"
            elif silent == "replacement":
                report.write_text(expected, encoding="utf-8")
        deliver(runner, message)

    monkeypatch.setattr(TurnRunner, "on_event", finish)

    def run():
        return wire.gated_turn(tmp_path, monkeypatch, "report-silent",
                               wire.GateRunner({wire.GATES[0]: [1, 0]}),
                               commands=wire.GATES[:1], record=record, expect="^### Not done")

    if interrupted:
        with pytest.raises(KeyboardInterrupt):
            run()
    else:
        outcome = run()
        assert "first answer is kept" in outcome.error and outcome.report_source == "file"
        assert outcome.text == AgentStore("w").read_answer()
    assert kinds == chain
    heading = "Gates not rerun" if interrupted and silent == "gate" else "## Wrapper gates"
    assert AgentStore("w").read_answer().startswith(expected + "\n\n" + heading)
    assert report.read_text(encoding="utf-8") == expected


def _run_silent_follow_up(tmp_path, monkeypatch, record, kind, *, gate_results):
    if kind == events.FOLLOWUP_GATES:
        return wire.gated_turn(tmp_path, monkeypatch, "report-silent",
                               wire.GateRunner({wire.GATES[0]: gate_results}),
                               commands=wire.GATES[:1], record=record)
    return wire.run_fake_turn(tmp_path, monkeypatch, "report-silent",
                              sandbox=record.sandbox, role=record.role, expect="^### Not done")


@pytest.mark.parametrize("kind", [events.FOLLOWUP_EXPECT, events.FOLLOWUP_GATES])
@pytest.mark.parametrize("replacement", ["missing", "late", "new", "blank", "denied", "no-link"])
@pytest.mark.parametrize("interrupted", [False, "before-carry", "mid-carry", "read"])
def test_silent_follow_up_read(tmp_path, monkeypatch, worker_report, caplog,
                               kind, replacement, interrupted):
    record, report = worker_report
    deliver = TurnRunner.on_event
    read = report_snapshots.AttemptReport.read
    follow = []
    stopped = False
    data = {"new": b"new report", "blank": b" \n"}.get(replacement)
    snapshot = report_snapshots._read_snapshot
    reads = []

    def observe(path):
        if follow and path == report:
            reads.append(path)
            if replacement == "denied" and len(reads) == 1:
                raise PermissionError
        return snapshot(path)

    def stop_before_carry(base, runner):
        assert runner is follow[0]
        raise KeyboardInterrupt("before-carry")

    keep_source = turn._keep_report_source

    def stop_mid_carry(base, runner):
        assert runner.outcome.text == base.outcome.text
        monkeypatch.setattr(turn, "_keep_report_source", keep_source)
        raise KeyboardInterrupt("mid-carry")

    def deny_link(source, target):
        assert target == report and not report.exists()
        assert source.read_bytes() == "## Report\n### Done\nEdited café.".encode()
        raise OSError("unsupported link")

    def finish(runner, message):
        if runner.follow_up_kind and message.get("method") == protocol.N_TURN_COMPLETED:
            assert runner.follow_up_kind == kind
            follow.append(runner)
            if data is not None:
                report.write_bytes(data)
        deliver(runner, message)

    def stop_once(attempt, path):
        nonlocal stopped
        result = read(attempt, path)
        if not stopped and follow and attempt is follow[0].report:
            if replacement in ("late", "denied"):
                report.write_bytes(b"late writer")
            if interrupted == "read":
                stopped = True
                raise KeyboardInterrupt("read")
        return result

    monkeypatch.setattr(TurnRunner, "on_event", finish)
    monkeypatch.setattr(report_snapshots.AttemptReport, "read", stop_once)
    monkeypatch.setattr(report_snapshots, "_read_snapshot", observe)
    if interrupted == "before-carry":
        monkeypatch.setattr(turn, "_carry_over", stop_before_carry)
    if interrupted == "mid-carry":
        monkeypatch.setattr(turn, "_keep_report_source", stop_mid_carry)
    if replacement == "no-link":
        monkeypatch.setattr(report_snapshots.os, "link", deny_link)

    def run():
        return _run_silent_follow_up(tmp_path, monkeypatch, record, kind, gate_results=[1, 0])

    if interrupted:
        with pytest.raises(KeyboardInterrupt, match=interrupted):
            run()
        outcome = follow[0].outcome
    else:
        outcome = run()
    assert len(follow) == 1
    expected = "new report" if replacement == "new" else "## Report\n### Done\nEdited café."
    assert outcome.status == "completed" and outcome.report_source == "file"
    assert reads == [report]
    error = "PermissionError" if replacement == "denied" else "FileNotFoundError"
    assert outcome.report_read_error == (error if data is None else "")
    assert outcome.text == AgentStore("w").read_answer()
    if kind == events.FOLLOWUP_GATES:
        heading = "Gates not rerun" if interrupted else "## Wrapper gates"
        assert outcome.text.startswith(expected + "\n\n" + heading)
    else:
        assert outcome.text == expected
    if replacement == "no-link":
        assert not report.exists()
        assert "unsupported link" in caplog.text
    elif replacement in ("late", "denied"):
        assert report.read_bytes() == b"late writer"
    else:
        assert report.read_bytes() == (data if data is not None else expected.encode())


@pytest.mark.parametrize("kind", [events.FOLLOWUP_EXPECT, events.FOLLOWUP_GATES])
def test_empty_base_read_error(tmp_path, monkeypatch, worker_report, kind):
    record, report = worker_report
    deliver = TurnRunner.on_event
    read = report_snapshots.AttemptReport.read
    follow = []

    def deny(path):
        raise PermissionError

    def silence(runner, message):
        if not runner.follow_up_kind:
            item = events.completed_item(message)
            if item and item.get("type") == "agentMessage":
                item["text"] = ""
            if message.get("method") == protocol.N_TURN_COMPLETED:
                report.unlink()
        elif message.get("method") == protocol.N_TURN_COMPLETED:
            follow.append(runner)
            monkeypatch.setattr(report_snapshots, "_read_snapshot", deny)
        deliver(runner, message)

    def stop_once(attempt, path):
        result = read(attempt, path)
        if follow:
            monkeypatch.setattr(report_snapshots.AttemptReport, "read", read)
            raise KeyboardInterrupt("empty base")
        return result

    monkeypatch.setattr(TurnRunner, "on_event", silence)
    monkeypatch.setattr(report_snapshots.AttemptReport, "read", stop_once)
    with pytest.raises(KeyboardInterrupt, match="empty base"):
        _run_silent_follow_up(tmp_path, monkeypatch, record, kind, gate_results=[1])
    runner, = follow
    store = AgentStore("w")
    selection, = [m for m in store.events() if m.get("_meta") == events.REPORT_META]
    assert runner.outcome.report_read_error == selection["read_error"] == "PermissionError"
    assert (store.read_answer() or "") == runner.outcome.text
    assert not report.exists()


@pytest.mark.parametrize("base,boundary", [
    (base, boundary) for base in ("message", "missing", "file")
    for boundary in ("before_text", "after_text", "after_join")
] + [("file", "after_report_source")])
def test_interrupt_expect_join(tmp_path, monkeypatch, worker_report, base, boundary):
    record, report = worker_report
    first = "## Findings\n1. one thing"
    second = "## Coverage\nall of them"
    scenario, options = "partial", {}
    if base != "message":
        options = dict(sandbox=record.sandbox, role=record.role)
    if base == "file":
        scenario = "report-fallback"
        first = "## Report\n### Done\nEdited café."
        second = "## Report\n### Not done / open questions\nnone"

    join = turn._join_expect
    captured = []
    stop = KeyboardInterrupt(boundary)

    def interrupt(previous, runner):
        monkeypatch.setattr(turn, "_join_expect", join)
        captured.append(runner)
        if boundary == "before_text":
            raise stop
        if boundary != "after_join":
            assign = turn.TurnOutcome.__setattr__

            def split(outcome, name, value):
                assign(outcome, name, value)
                if boundary == "after_" + name:
                    raise stop

            with monkeypatch.context() as patch:
                patch.setattr(turn.TurnOutcome, "__setattr__", split)
                join(previous, runner)
            pytest.fail(f"missed {boundary}")
        join(previous, runner)
        raise stop

    monkeypatch.setattr(turn, "_join_expect", interrupt)
    with pytest.raises(KeyboardInterrupt) as caught:
        wire.run_fake_turn(tmp_path, monkeypatch, scenario, expect=second.splitlines()[-1], **options)
    assert caught.value is stop
    runner, = captured
    outcome = runner.outcome
    store = AgentStore("w")
    assert outcome.message_text == second
    assert outcome.text == store.read_answer() == first + "\n\n" + second
    assert not report.exists()
    if base == "message":
        assert not outcome.report_source
    else:
        selection, = [m for m in store.events() if m.get("_meta") == events.REPORT_META]
        assert selection["source"] == outcome.report_source == ("file" if base == "file" else "message")
        assert selection["read_error"] == outcome.report_read_error == "FileNotFoundError"
        assert selection["differs"] == outcome.report_differs == (True if base == "file" else None)
        assert outcome.report_note == ("follow-up answered in the message" if base == "file" else "")
        assert runner.report.confirmed_report == (report, first.encode() if base == "file" else None)


@pytest.mark.parametrize("kind", ["expect", "gate", "joined", "silent", "absent"])
def test_interrupt_follow_up_keeps_base(tmp_path, monkeypatch, worker_report, kind):
    record, report = worker_report
    original = TurnRunner.on_event

    def interrupt(runner, message):
        original(runner, message)
        if kind == "joined" and runner.follow_up_kind != events.FOLLOWUP_GATES:
            return
        if runner.follows and ((kind == "silent" and runner.done) or
                               (kind != "silent" and events.completed_item(message))):
            raise KeyboardInterrupt

    monkeypatch.setattr(TurnRunner, "on_event", interrupt)
    with pytest.raises(KeyboardInterrupt):
        if kind in ("gate", "joined"):
            scenario = "report-fallback-then-fail" if kind == "joined" else "report-partial"
            wire.gated_turn(tmp_path, monkeypatch, scenario,
                            wire.GateRunner({wire.GATES[0]: [1]}),
                            commands=wire.GATES[:1], record=record,
                            expect="^### Not done" if kind == "joined" else "")
        else:
            scenario = {"silent": "report-silent", "absent": "report-missing"}
            wire.run_fake_turn(tmp_path, monkeypatch, scenario.get(kind, "report-partial"),
                               sandbox=record.sandbox, role=record.role, expect="^### Not done")
    store = AgentStore("w")
    if kind == "absent":
        assert store.read_answer() == "Finished editing."
        assert not report.exists()
        return
    answer = "## Report\n### Done\nEdited café."
    if kind in ("gate", "joined"):
        kept = answer
        if kind == "joined":
            kept += "\n\n## Report\n### Not done / open questions\nnone"
        saved = store.read_answer()
        assert saved.startswith(kept + "\n\n## Wrapper gates (0/1 green)")
        assert saved.count("gate follow-up interrupted") == 1
        assert saved.count(f"- FAIL `{wire.GATES[0]}`") == 1
        assert "Previously failed:" not in saved
    else:
        assert store.read_answer() == answer
    assert [m["source"] for m in store.events() if m.get("_meta") == events.REPORT_META] == ["file"]
    assert report.read_text(encoding="utf-8") == answer


@pytest.mark.parametrize("boundary", ["render", "attached"])
def test_interrupt_render_during_gate_follow_up_recovery(tmp_path, monkeypatch, worker_report, boundary):
    record, report = worker_report
    command = wire.GATES[0]
    store = AgentStore("w")
    store.write_answer("previous turn")
    deliver = TurnRunner.on_event
    follow_up = KeyboardInterrupt("follow-up")
    rendering = KeyboardInterrupt("render")

    def stop_follow_up(runner, message):
        deliver(runner, message)
        if runner.follow_up_kind == events.FOLLOWUP_GATES and events.completed_item(message):
            raise follow_up

    def stop_render(results, follow_ups):
        raise rendering

    monkeypatch.setattr(TurnRunner, "on_event", stop_follow_up)
    if boundary == "render":
        monkeypatch.setattr(turn.gates_module, "render", stop_render)
    else:
        assign = turn.gates_module.GateCheck.__setattr__

        def stop_after_assignment(check, name, value):
            assign(check, name, value)
            if name == "attached_text" and value is not None:
                # The fallback note still exists until the next assignment.
                assert "Gates not rerun" in check.failure_note
                raise rendering

        monkeypatch.setattr(turn.gates_module.GateCheck, "__setattr__", stop_after_assignment)
    with pytest.raises(KeyboardInterrupt) as caught:
        wire.gated_turn(tmp_path, monkeypatch, "report-partial",
                        wire.GateRunner({command: [1]}), commands=[command], record=record)
    assert caught.value is rendering
    assert rendering.__context__ is follow_up
    answer = "## Report\n### Done\nEdited café."
    saved = store.read_answer()
    if boundary == "render":
        assert saved == (
            f"{answer}\n\nGates not rerun: KeyboardInterrupt\nPreviously failed: {command}\n")
    else:
        assert saved.startswith(answer + "\n\n## Wrapper gates (0/1 green)")
        assert saved.count("## Wrapper gates") == 1
        assert saved.count(f"- FAIL `{command}`") == 1
        assert saved.count("gate follow-up interrupted") == 1
        assert "Gates not rerun" not in saved
        assert "Previously failed:" not in saved
    assert report.read_text(encoding="utf-8") == answer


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
    assert not runner.subs.main_running and runner.active_turn == "t-own"
    tell(protocol.N_TURN_COMPLETED, "t-own", status="failed", error={"message": "its own"})
    assert runner.done and (runner.outcome.status, runner.outcome.error) == ("completed", "")
    assert not runner.subs.main_running and runner.active_turn == ""


def test_held_overlap_stays_busy_until_the_last_turn_ends():
    runner = TurnRunner()
    runner.outcome.thread_id = "th-main"
    runner.turn_start_sent()
    runner.turn_start_answered("ours")
    for method, name, fields in [
            (protocol.N_TURN_STARTED, "older", {}),
            (protocol.N_TURN_COMPLETED, "ours", {
                "status": "failed", "error": LOGGED_DROP["params"]["error"]}),
            (protocol.N_TURN_STARTED, "newer", {}),
            (protocol.N_TURN_COMPLETED, "newer", {"status": "completed"}),
            (protocol.N_TURN_COMPLETED, "older", {"status": "completed"})]:
        receive = runner.on_held_event if turn._service_drop(runner.outcome) else runner.on_event
        receive(_event(method, {"threadId": "th-main", "turn": {"id": name, **fields}}))
        assert runner.subs.main_running == bool(runner.active_turn)
    assert not runner.active_turn and turn._service_drop(runner.outcome)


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

    def interrupted(*args, **kwargs):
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
