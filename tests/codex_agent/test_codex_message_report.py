"""A worker's final message as the sole input to report publication."""

import pytest

from llm_agents.codex import events, protocol, report_snapshots, sandbox, turn
from llm_agents.codex.held_report import MessageReport
from llm_agents.codex.registry import AgentRecord, MESSAGE_REPORT
from llm_agents.codex.store import AgentStore
from llm_agents.codex.testing import wire
from llm_agents.codex.testing.fixtures import no_badge, worker_report  # noqa: F401


def test_contract_survives_resume(worker_report):
    record, path = worker_report
    legacy = record.to_json()
    assert "reportContract" not in legacy
    assert sandbox.report_input(AgentRecord.from_json("w", legacy)) == path
    record.report_contract = MESSAGE_REPORT
    resumed = AgentRecord.from_json("w", record.to_json())
    assert sandbox.report_input(resumed) is None and sandbox.report_path(resumed) == path
    briefing = sandbox.thread_params(resumed)["developerInstructions"]
    assert str(path) not in briefing and "complete report in your final message" in briefing
    resumed.report_contract = "future"
    with pytest.raises(ValueError):
        sandbox.report_input(resumed)


def _runner(tmp_path):
    runner = turn.TurnRunner()
    runner.export = MessageReport(tmp_path / "report.md", lambda event: None)
    runner.outcome.thread_id = "main"
    runner.turn_start_sent()
    return runner


def _event(runner, method, **params):
    runner.on_event({"method": method, "params": {"threadId": "main", **params}})


def _say(runner, name, **params):
    _event(runner, protocol.N_ITEM_COMPLETED, item={
        "type": "agentMessage", "phase": "final_answer", "text": name}, **params)


def _end(runner, name):
    _event(runner, protocol.N_TURN_COMPLETED, turn={"id": name, "status": "completed"})


@pytest.mark.parametrize("selected", ["a", "b"])
def test_only_rpc_selected_final_confirms(tmp_path, selected):
    runner = _runner(tmp_path)
    for name in ("a", "b"):
        _event(runner, protocol.N_TURN_STARTED, turn={"id": name})
        _say(runner, name, turnId=name)
        _end(runner, name)
    assert runner.confirmed is None
    runner.turn_start_answered(selected)
    _say(runner, "replay", turnId=selected)
    assert runner.confirmed.turn_id == runner.confirmed.text == runner.outcome.text == selected


@pytest.mark.parametrize("ids", [
    {}, {"turnId": "a", "threadId": ""}, {"turnId": "a", "threadId": "other"},
    {"turnId": "a", "turn": {"id": "b"}}, {"turnId": "a", "thread": {"id": "other"}},
])
def test_uncertain_final_never_confirms(tmp_path, ids):
    runner = _runner(tmp_path)
    runner.turn_start_answered("a")
    _say(runner, "untrusted", **ids)
    _end(runner, "a")
    assert runner.confirmed is None and not runner.outcome.text


def test_expect_uses_complete_replacement(tmp_path, monkeypatch, worker_report):
    record, path = worker_report
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "message-replacement",
                                 sandbox=record.sandbox, role=record.role,
                                 report_contract=MESSAGE_REPORT, expect="complete")
    assert outcome.expect_met and outcome.follow_ups == 1 and not outcome.report_read_error
    assert path.read_bytes() == "complete café".encode()
    assert outcome.text == AgentStore("w").read_answer() == "complete café"
    assert "COMPLETE replacement" in wire.turn_starts(tmp_path)[1]["params"]["input"][0]["text"]


def test_export_interrupt_keeps_store_and_closes_trace(tmp_path, monkeypatch, worker_report):
    record, path = worker_report

    def interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(report_snapshots.os, "link", interrupt)
    with pytest.raises(KeyboardInterrupt):
        wire.run_fake_turn(tmp_path, monkeypatch, "message-replacement", sandbox=record.sandbox,
                           role=record.role, report_contract=MESSAGE_REPORT)
    store = AgentStore("w")
    assert store.read_answer() == "first" and not path.exists()
    report, end = list(store.events())[-2:]
    assert report["_meta"] == events.REPORT_META and report["read_error"] == "KeyboardInterrupt"
    assert end["_meta"] == events.END_META
