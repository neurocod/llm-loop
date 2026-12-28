"""Waiting for Codex sub-agents, reporting their results and continuing the turn."""

import os
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from llm_agents.codex import (
    cli, events, gates as gates_module, paths, protocol, steer, subagent_report,
    subagent_wait, subagents, turn,
)
from llm_agents.codex.registry import AgentRecord, Registry
from llm_agents.codex.store import AgentStore
from llm_agents.codex.testing import wire
from llm_agents.codex.testing.fixtures import no_badge, worker_report  # noqa: F401
from llm_agents.codex.turn import TurnRunner
from llm_loop import appserver
from codex_wire_support import (
    _asked, _cli, _event, _fates, _interrupts, _sub_agent_lines,
)
from codex_wire_support import network_clock, network_clock_base, servers  # noqa: F401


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
    trace = AgentStore("w").last_turn()
    assert trace.context_tokens == outcome.context_tokens
    assert trace.context_window == outcome.context_window == 258400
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


def test_wrapper_starts_once_before_rpc():
    runner = TurnRunner()
    runner.main_completed()

    class Server:
        def request(self, method, params, *, on_event, on_poll):
            started.assert_called_once_with()
            assert runner.subs.main_running and not runner.done
            on_event(_event("item/completed", {
                "turnId": "wrap", "item": {"type": "agentMessage", "text": "combined"}}))
            on_event(_event("turn/completed", {"turn": {"id": "wrap", "status": "completed"}}))
            return {"turn": {"id": "wrap"}}

    server = steer.SteeringServer(Server(), None, runner, lambda _: None)
    wait = subagent_wait.SubAgentWait(lambda _: None, "w")
    with patch.object(runner, "main_started", wraps=runner.main_started) as started:
        assert subagent_wait._sub_agent_turn(
            server, runner, {}, "summarize", subagents.DONE_TURN, 0, None, wait)
        started.assert_called_once_with()
    assert runner.done and not runner.subs.main_running
    assert runner.message() == "combined"


def test_a_child_outliving_the_main_answer_is_waited_for_and_its_result_sent(
        tmp_path, monkeypatch, capsys, network_clock):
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
    assert outcome.sub_agents.wait_s == pytest.approx(0.2)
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
    command = subagent_report.full_text_command("w", "/root/kid")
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


@pytest.mark.parametrize("retry", ["close", "interrupt", "successor"])
def test_wrapper_selection_after_a_late_write(tmp_path, monkeypatch, retry):
    runner = TurnRunner()
    subs = runner.subs
    events = []
    wait = subagent_wait.SubAgentWait(log=events.append, name="w")
    report = tmp_path / "report.md"
    report.write_bytes(b"candidate")
    wait.capture_wrapper(runner, subs.writer_boundary(), report, b"first", "wrapper reply")
    report.write_bytes(b"late")
    wait.select_report(subs, report, overlapping=True, frozen=False)

    def finish(stopped):
        wait.finish_attempt(subs, runner.report, failed=False, interrupted=False, stopped=stopped)

    if retry == "close":
        finish(False)
        assert runner.report.saved_report == (report, b"candidate")
        assert not runner.sub_agents.reply and not events
    subs.on_turn_started("kid", "turn")
    subs.on_turn_completed("kid", {"id": "turn", "status": "failed"})
    if retry == "successor":
        wait.select_report(subs, report, overlapping=True, frozen=False)
        finish(True)
        assert runner.report.saved_report == (report, b"late")
        assert not runner.sub_agents.reply and not events
        return
    if retry == "interrupt":
        dispute = wait.reports.dispute_wrapper

        def stop_after_selection(saved, error):
            dispute(saved, error)
            monkeypatch.setattr(wait.reports, "dispute_wrapper", dispute)
            raise KeyboardInterrupt

        monkeypatch.setattr(wait.reports, "dispute_wrapper", stop_after_selection)
        with pytest.raises(KeyboardInterrupt):
            finish(True)
        wait.retry_dispute()
    else:
        finish(False)
        finish(True)
    assert runner.report.saved_report == (report, b"first")
    assert runner.report.report_error == "AmbiguousReportWriter"
    assert runner.sub_agents.reply == "wrapper reply"
    assert report.read_bytes() == b"late"
    copy, = tmp_path.glob("report.disputed.*.md")
    assert copy.read_bytes() == b"candidate"
    assert [event["path"] for event in events] == [str(copy)]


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
    assert outcome.sub_agents.block.startswith(subagent_report.BLOCK_HEADING)
    assert AgentStore("w").read_answer() == "an earlier turn's answer"
    cli.print_outcome("w", outcome, quiet=True)
    assert subagent_report.BLOCK_HEADING in capsys.readouterr().out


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


@pytest.mark.parametrize("first,second", [("cut", "finished"), ("finished", "cut")])
def test_cut_wins_over_finished_for_same_thread_in_one_end_record(
        tmp_path, monkeypatch, first, second):
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    store = AgentStore("wait")
    child = {"thread": "th-a", "path": "/root/a"}
    _waiting_log(store, {"_meta": events.SUB_AGENTS_META, "phase": events.SUB_AGENTS_END,
                         first: [child], second: [child]})
    assert store.last_turn().cut_sub_agents == ("/root/a",)


def test_partial_legacy_records_in_status_and_logs(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    store = AgentStore("wait")
    end = {"_meta": events.SUB_AGENTS_META, "phase": events.SUB_AGENTS_END}
    _waiting_log(store, dict(end, cut=[{"path": "a"}, {"thread": "b"}, {"path": "c"}]))
    assert store.last_turn().cut_sub_agents == ("a", "?", "c")
    update = dict(end, finished=[{"path": "a", "told": True, "told_part": True},
                                 {"thread": "b", "path": "renamed"}])
    store.append_events([update])
    assert store.last_turn().cut_sub_agents == ("c",)
    assert cli._sub_agents_lines(update) == [
        "--- sub-agent a finished after a main turn had ended; "
        "the start of its result passed to the main thread",
        "--- sub-agent renamed finished after a main turn had ended; "
        "UNREAD by the main thread (quoted under the answer)",
    ]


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


@pytest.mark.parametrize("params", [None, {"turnId": "next"}, {"turnId": "next", "turn": None}])
def test_null_completion_in_legacy_log(tmp_path, monkeypatch, capsys, params):
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    store = AgentStore("legacy")
    store.append_events([{"_meta": events.TURN_META},
                         {"method": "turn/completed", "params": params}])
    trace = store.last_turn()
    assert trace.ended and trace.status == "completed"
    cli.cmd_logs(cli.build_parser().parse_args(["logs", "legacy"]))
    assert "ignored" not in capsys.readouterr().out


def test_log_diagnostics_preserve_raw_notifications(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(paths.STATE_DIR_ENV, str(tmp_path))
    store = AgentStore("bad")
    conflict = {"threadId": "wrong", "turnId": "two", "turn": {"id": "one"}}
    main = {"threadId": "root", "turnId": "good"}
    records = [
        {"_meta": events.TURN_META},
        {"method": "custom/event", "params": [1]},
        {"method": "item/completed", "params": {"item": [1]}},
        {"method": "turn/completed", "params": {"turn": False}},
        _event("thread/started", {"thread": []}),
        _event("thread/tokenUsage/updated", {"tokenUsage": False}),
        _event("thread/tokenUsage/updated", {"tokenUsage": {"total": []}}),
        _event("thread/tokenUsage/updated", {"tokenUsage": {"last": False}}),
        _event(protocol.N_TURN_STARTED, conflict),
        _event(protocol.N_ITEM_COMPLETED, {**conflict, "item": {
            "type": "commandExecution", "command": "untrusted"}}),
        _event(protocol.N_TURN_STARTED, main),
        _event(protocol.N_ITEM_COMPLETED, {**main, "item": {
            "type": "commandExecution", "command": "valid"}}),
        _event(protocol.N_TURN_COMPLETED, main),
    ]
    store.append_events(records)
    trace = store.last_turn()
    assert trace.ended and trace.commands == 1
    cli.cmd_logs(cli.build_parser().parse_args(["logs", "bad"]))
    lines = capsys.readouterr().out.splitlines()
    assert "$ valid" in lines and not any("untrusted" in line for line in lines)
    assert "--- ignored custom/event: non-object params" in lines
    assert "--- ignored item/completed: non-object item" in lines
    assert "--- ignored turn/completed: non-object turn" in lines
    assert "--- ignored thread/started: non-object thread" in lines
    for field in ("tokenUsage", "tokenUsage.total", "tokenUsage.last"):
        assert f"--- ignored thread/tokenUsage/updated: non-object {field}" in lines
    assert "--- ignored item/completed: conflicting turn IDs" in lines
    assert list(store.events()) == records
    store.append_events([records[-2]] * 41)
    with pytest.raises(SystemExit, match="9 ignored notifications.*logs bad --tail 0"):
        cli.cmd_logs(cli.build_parser().parse_args(["logs", "bad", "--child", "/root/kid"]))
    cli.cmd_logs(cli.build_parser().parse_args(["logs", "bad"]))
    assert "ignored" not in capsys.readouterr().out
    cli.cmd_logs(cli.build_parser().parse_args(["logs", "bad", "--tail", "0"]))
    assert capsys.readouterr().out.count("--- ignored") == 9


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


@pytest.mark.parametrize("kind", ["started", "completed"])
def test_logs_label_a_grandchild_and_show_an_interrupted_child(
        tmp_path, monkeypatch, capsys, kind):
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
            "type": "subAgentActivity", "kind": kind, "id": "subagent-completed-t-grand",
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
    assert f"--- sub-agent /root/server/net {kind}" in printed
    assert "--- sub-agent /root/server interrupted" in printed
    assert not any("/root interacted" in line for line in printed)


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
