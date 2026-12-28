"""A worker's final message as the sole input to report publication."""

from functools import partial

import pytest

from core_policy import core_main

from llm_agents.codex import cli, events, held_report, protocol, report_snapshots, sandbox, turn
from llm_agents.codex.held_report import ConfirmedMessage, MessageReport
from llm_agents.codex.registry import AgentRecord, MESSAGE_REPORT, Registry
from llm_agents.codex.store import AgentStore
from llm_agents.codex.subagent_wait import SubAgentWait
from llm_agents.codex.testing import wire
from llm_agents.codex.testing.fixtures import no_badge, worker_report  # noqa: F401


@pytest.mark.parametrize("options", [[], ["--sandbox", "danger-full-access"]])
def test_cli_worker_publishes_once_per_confirmed_turn(
        tmp_path, monkeypatch, capsys, worker_report, options):
    _, path = worker_report
    wire.install_fake_server(monkeypatch, tmp_path, "message-replay-cli")
    store = AgentStore("w")
    exports = []
    for number, argv in enumerate((
            ["spawn", "w", "task", "--cwd", str(tmp_path), "--role", "worker", *options],
            ["send", "w", "again"]), 1):
        assert core_main(argv) == 0
        output = capsys.readouterr().out
        assert f"[codex:w] report {path}" in output
        record = Registry().get("w")
        assert record.report_contract == "message-v2" and record.turns == number
        answer = f"## Report\n### Done\ncafé {number}\n### Not done / open questions\nnone"
        assert output.count("## Report") == 1 and answer in output
        assert store.read_answer() == answer and path.read_bytes() == answer.encode()
        exports.append(answer.encode())
        assert core_main(["result", "w"]) == 0
        assert capsys.readouterr().out == answer
        assert core_main(["status", "w"]) == 0
        assert f"report={path}" in capsys.readouterr().out
    briefing = wire.first_request(tmp_path, "thread/start")["params"]["developerInstructions"]
    assert str(path) not in briefing and "complete report in your final message" in briefing
    assert core_main(["send", "w", "silent", "--quiet"]) == 1
    output = capsys.readouterr().out
    assert "No confirmed" in output and "## Report" not in output
    assert core_main(["result", "w"]) == 0
    assert capsys.readouterr().out == answer == store.read_answer()
    assert path.read_bytes() == answer.encode()
    prompts = [s["params"]["input"][0]["text"] for s in wire.turn_starts(tmp_path)]
    assert prompts[:-1] == ["task", "again", "silent"]
    assert "COMPLETE replacement report in your final message" in prompts[-1]
    reports = [e for e in store.events() if e.get("_meta") == events.REPORT_META]
    assert [e.get("turnId") for e in reports] == ["t1", "t2", None]
    archives = [e for e in store.events() if e.get("_meta") in ("report_previous", "report_disputed")]
    assert [e["_meta"] for e in archives] == ["report_previous"] * 2
    copies = {str(p): p.read_bytes() for p in path.parent.glob("report.disputed.*.md")}
    assert len(copies) == 2 and [copies[e["path"]] for e in archives] == exports


def test_cli_worker_confirmed_then_follow_up_fails(tmp_path, monkeypatch, capsys, worker_report):
    _, path = worker_report
    wire.install_fake_server(monkeypatch, tmp_path, "message-replay-confirmed-limit")
    assert core_main(["spawn", "w", "task", "--cwd", str(tmp_path), "--role", "worker"]) == 1
    output = capsys.readouterr().out
    assert "[codex:w] failed" in output and "first answer is kept" in output
    assert "No confirmed final worker message" not in output
    assert core_main(["result", "w"]) == 0
    assert capsys.readouterr().out == "first" and path.read_bytes() == b"first"


def _assert_unphased_hidden(output, report, events_path, *, gate_cwd=None):
    if gate_cwd is not None:
        output = output.replace(f"(cwd {gate_cwd})", "(cwd <path>)")
    for path in (events_path, report, report.parent):
        output = output.replace(str(path), "<path>")
    assert "unphased" not in output, "unphased worker message leaked"


def test_unphased_check_ignores_only_worker_paths(tmp_path):
    root = tmp_path / "unphased 1"
    report = root / "scratch" / "report.md"
    log = root / "w" / "events.jsonl"
    output = f"scratch directory {report.parent}\nreport {report}\nlog {log}\ngate (cwd {root})"
    _assert_unphased_hidden(output, report, log, gate_cwd=root)
    with pytest.raises(AssertionError, match="unphased"):
        _assert_unphased_hidden(f"{output} error: unphased 1 (preview)", report, log, gate_cwd=root)


@pytest.mark.parametrize("previous", [False, True])
def test_cli_worker_unconfirmed_then_follow_up_fails(
        tmp_path, monkeypatch, capsys, worker_report, previous):
    _, path = worker_report
    scenario = "message-replay-previous-limit" if previous else "message-replay-unphased-limit"
    wire.install_fake_server(monkeypatch, tmp_path, scenario)
    argv = ["spawn", "w", "task", "--cwd", str(tmp_path), "--role", "worker"]
    if previous:
        assert core_main(argv) == 0
        capsys.readouterr()
        original = path.read_bytes()
        assert original.startswith(b"previous report")
        argv = ["send", "w", "again"]
    assert core_main(argv) == 1
    output = capsys.readouterr().out
    assert "[codex:w] failed" in output
    _assert_unphased_hidden(output, path, AgentStore("w").events_path)
    assert len(wire.turn_starts(tmp_path)) == (3 if previous else 2)
    assert Registry().get("w").report_contract == "message-v2"
    store = AgentStore("w")
    assert events.last_turn_trace(store.events_path).status == "failed"
    report = [e for e in store.events() if e.get("_meta") == events.REPORT_META][-1]
    assert report["status"] == "failed" and "turnId" not in report and "threadId" not in report
    if previous:
        assert core_main(["result", "w"]) == 0
        assert capsys.readouterr().out == store.read_answer() == original.decode()
        assert path.read_bytes() == original
    else:
        with pytest.raises(SystemExit, match="no recorded answer"):
            core_main(["result", "w"])
        assert store.read_answer() is None and not path.exists()
    assert "follow-up for /" in output and "failed: You've hit your usage limit." in output
    assert "first answer is kept" not in output
    assert "No confirmed final worker message" in output and "phase=final_answer" in output


def test_unconfirmed_worker_gate_follow_up_fails(tmp_path, monkeypatch, worker_report):
    record, path = worker_report
    record.report_contract = MESSAGE_REPORT
    project = tmp_path / "unphased 1"
    project.mkdir()
    record.cwd = str(project)
    command = wire.GATES[0]
    gates = wire.GateRunner({command: [1]})
    outcome = wire.gated_turn(tmp_path, monkeypatch, "message-replay-unphased-limit",
                              gates, commands=[command], record=record, expect="")
    assert [cmd for cmd, _ in gates.calls] == [command]
    assert outcome.status == "failed" and "## Wrapper gates" in outcome.text
    _, cwd = gates.calls[0]
    assert f"(cwd {cwd})" in outcome.text
    _assert_unphased_hidden(outcome.text, path, AgentStore("w").events_path, gate_cwd=cwd)
    _assert_unphased_hidden(outcome.error, path, AgentStore("w").events_path)
    assert "gate follow-up failed: You've hit your usage limit." in outcome.error
    assert "No confirmed final worker message" in outcome.error
    assert "first answer is kept" not in outcome.error
    assert AgentStore("w").read_answer() is None and not path.exists()


def test_cli_worker_unphased_messages_are_visible_only_in_logs(
        tmp_path, monkeypatch, capsys, worker_report):
    _, path = worker_report
    wire.install_fake_server(monkeypatch, tmp_path, "message-unphased")
    assert core_main(["spawn", "w", "task", "--cwd", str(tmp_path), "--role", "worker"]) == 1
    output = capsys.readouterr().out
    assert "phase=final_answer" in output and "logs w --tail 0" in output
    store = AgentStore("w")
    _assert_unphased_hidden(output, path, store.events_path)
    assert store.read_answer() is None and not path.exists()
    report, = [e for e in store.events() if e.get("_meta") == events.REPORT_META]
    assert "turnId" not in report and "threadId" not in report
    assert core_main(["logs", "w", "--tail", "0"]) == 0
    logs = capsys.readouterr().out
    assert logs.count("unphased 1") == logs.count("unphased 2") == 1
    assert len(wire.turn_starts(tmp_path)) == 2


@pytest.mark.parametrize("role", [[], ["--role", "reviewer"]])
def test_cli_nonworker_keeps_message_handling(tmp_path, monkeypatch, capsys, worker_report, role):
    _, path = worker_report
    wire.install_fake_server(monkeypatch, tmp_path, "plain")
    assert core_main(["spawn", "w", "task", "--cwd", str(tmp_path), "--expect=", *role]) == 0
    assert "reportContract" not in Registry().get("w").to_json()
    assert str(path) not in capsys.readouterr().out and not path.exists()
    assert AgentStore("w").read_answer() == "fake answer"


def test_cli_legacy_send_accepts_file_alone(tmp_path, monkeypatch, capsys, worker_report):
    record, path = worker_report
    record.thread_id = "th-fake"
    Registry().put(record)
    wire.install_fake_server(monkeypatch, tmp_path, "report-legacy-only")
    assert core_main(["send", "w", "again"]) == 0
    assert "reportContract" not in Registry().get("w").to_json()
    assert str(path) in wire.first_request(tmp_path, "thread/resume")["params"]["developerInstructions"]
    assert capsys.readouterr().out.count("Edited café.") == 1
    assert core_main(["result", "w"]) == 0
    assert capsys.readouterr().out == AgentStore("w").read_answer() == path.read_text(encoding="utf-8")
    assert len(wire.turn_starts(tmp_path)) == 1


@pytest.mark.parametrize("kind", ["retry", "expect", "gate"])
def test_cli_worker_replacement(tmp_path, monkeypatch, capsys, worker_report, kind):
    _, path = worker_report
    scenario = "message-drop" if kind == "retry" else "message-replacement"
    wire.install_fake_server(monkeypatch, tmp_path, scenario)
    command = wire.GATES[0]
    gates = wire.GateRunner({command: [1, 0]})
    monkeypatch.setattr(cli, "run_turn", partial(turn.run_turn, run_gate=gates,
                                                sleep=lambda _: None, reachable=lambda: True))
    prompt = "task"
    options = ["--expect=complete" if kind == "expect" else "--expect="]
    if kind == "gate":
        prompt += f"\n## Gates\n```\n{command}\n```"
        options.append("--gates-from-prompt")
    assert core_main(["spawn", "w", prompt, "--cwd", str(tmp_path), "--role", "worker", *options]) == 0
    output = capsys.readouterr().out
    assert len(wire.turn_starts(tmp_path)) == 2
    assert [cmd for cmd, _ in gates.calls] == ([command, command] if kind == "gate" else [])
    store = AgentStore("w")
    report, = [e for e in store.events() if e.get("_meta") == events.REPORT_META]
    assert report["turnId"] == "t2" and path.read_bytes() == "complete café".encode()
    assert core_main(["result", "w"]) == 0
    answer = capsys.readouterr().out
    assert answer == store.read_answer() and answer.startswith("complete café")
    assert answer.count("complete café") == output.count("complete café") == 1
    assert "first" not in answer and answer.count("## Wrapper gates") == int(kind == "gate")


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


@pytest.mark.parametrize("contract", ["future", None, 42])
def test_unknown_contract_does_not_open_a_trace(tmp_path, monkeypatch, worker_report, contract):
    record, path = worker_report
    with pytest.raises(ValueError, match="Unknown worker report contract"):
        wire.run_fake_turn(tmp_path, monkeypatch, "message-replacement", sandbox=record.sandbox,
                           role=record.role, report_contract=contract)
    assert not AgentStore("w").events_path.exists()
    assert not path.exists()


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


@pytest.mark.parametrize("method, params", [
    ("item/completed", [1]),
    ("item/completed", {"item": "bad"}),
    ("turn/started", False),
    ("turn/completed", {"turnId": "a", "turn": {"id": "b"}}),
])
def test_invalid_notification_does_not_trigger_export_snapshot(tmp_path, method, params):
    runner = _runner(tmp_path)
    runner.export.path.write_bytes(b"draft")
    runner.on_event({"method": method, "params": params})
    assert runner.export.observed is None
    _event(runner, protocol.N_TURN_STARTED, turn={"id": "a"})
    assert runner.export.observed is not None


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


def test_restore_keeps_the_saved_turn_as_author(tmp_path):
    runner = _runner(tmp_path)
    runner.turn_start_answered("first")
    _say(runner, "original", turnId="first")
    _end(runner, "first")
    kept = runner.answer()
    runner.turn_start_sent()
    runner.turn_start_answered("next")
    _say(runner, "replacement", turnId="next")
    _end(runner, "next")
    assert runner.confirmed.turn_id == "next"
    runner.restore_answer(kept)
    assert runner.confirmed.turn_id == "first"
    assert runner.confirmed.text == runner.outcome.text == "original"


@pytest.mark.parametrize("scenario", ["message-replay", "message-replay-silent",
                                      "message-replay-refused", "message-replay-resume-refused"])
def test_resume_replay_cannot_sign_a_new_send(tmp_path, monkeypatch, worker_report, scenario):
    record, path = worker_report
    record.report_contract = MESSAGE_REPORT
    wire.install_fake_server(monkeypatch, tmp_path, scenario)
    first = turn.run_turn(record=record, prompt="start", resume=False)
    assert first.text == "first" and path.read_bytes() == b"first"
    record.thread_id = first.thread_id
    resumed = AgentRecord.from_json(record.name, record.to_json())
    outcome = turn.run_turn(record=resumed, prompt="send", resume=True)
    assert not outcome.report_read_error
    assert wire.first_request(tmp_path, "thread/resume")["params"]["threadId"] == "th-fake"
    store = AgentStore("w")
    # The old final was delivered twice, including before the resume reply.
    assert sum(e.get("method") == protocol.N_ITEM_COMPLETED
               and e["params"].get("turnId") == "t1"
               and e["params"]["item"].get("text") == "first" for e in store.events()) == 2
    old, new = [e for e in store.events() if e.get("_meta") == events.REPORT_META]
    assert old["turnId"] == "t1"
    status = "failed" if scenario.endswith("refused") else "completed"
    assert outcome.status == new["status"] == store.last_turn().status == status
    archive, = [e for e in store.events() if e.get("_meta") in ("report_previous", "report_disputed")]
    assert archive["_meta"] == "report_previous"
    copy, = path.parent.glob("report.disputed.*.md")
    assert archive["path"] == str(copy) and copy.read_bytes() == b"first"
    if scenario == "message-replay":
        assert not outcome.error and outcome.text == "complete café"
        assert (new["threadId"], new["turnId"]) == ("th-fake", "t2")
        assert path.read_bytes() == store.read_answer().encode() == outcome.text.encode()
    else:
        expected = "no such thread" if scenario.endswith("refused") else "No confirmed"
        assert expected in outcome.error and not outcome.text
        assert "turnId" not in new and "threadId" not in new
        assert path.read_bytes() == store.read_answer().encode() == b"first"


@pytest.mark.parametrize("scenario", ["message-replay-live-only", "message-replay-mixed",
                                      "message-replay-unfinished", "message-replay-live-accepted",
                                      "message-replay-old-loose", "message-replay-old-limit",
                                      "message-replay-resume-empty", "message-replay-old-unnamed",
                                      "message-replay-failed", "message-replay-limit"])
def test_only_live_resume_errors_trigger_retry(tmp_path, monkeypatch, worker_report, scenario):
    record, path = worker_report
    record.report_contract = MESSAGE_REPORT
    wire.install_fake_server(monkeypatch, tmp_path, scenario)
    record.thread_id = turn.run_turn(record=record, prompt="start", resume=False).thread_id
    outcome = turn.run_turn(record=record, prompt="again", resume=True,
                            sleep=lambda _: None, reachable=lambda: True)
    store = AgentStore("w")
    trace = list(store.events())
    final = events.last_turn_trace(store.events_path)
    assert final.ended and final.status == outcome.status and final.retries == outcome.service_retries
    if scenario in ("message-replay-failed", "message-replay-mixed"):
        assert any(e.get("method") == protocol.N_TURN_COMPLETED
                   and e["params"]["turn"].get("error", {}).get("message") == "old disconnect"
                   for e in trace)
    retries = [e["reason"] for e in trace
               if e.get("_meta") == events.RETRY_META and e.get("waiting")]
    if scenario in ("message-replay-limit", "message-replay-live-accepted", "message-replay-old-limit"):
        accepted = scenario == "message-replay-live-accepted"
        assert outcome.status == "failed" and outcome.error == ("turn limit" if accepted else "live limit")
        assert outcome.error_kind == "usageLimitExceeded" and not retries
        assert [s["params"]["input"][0]["text"] for s in wire.turn_starts(tmp_path)] == (
            ["start", "again"] if accepted else ["start"])
        assert path.read_bytes() == b"first"
    elif scenario in ("message-replay-failed", "message-replay-old-loose", "message-replay-old-unnamed"):
        assert outcome.status == "failed" and "no such thread" in outcome.error
        assert not outcome.error_kind and not outcome.service_retries and not retries
        assert path.read_bytes() == b"first"
    else:
        assert retries == ["serverOverloaded"] and outcome.service_retries == 1
        assert [s["params"]["input"][0]["text"] for s in wire.turn_starts(tmp_path)] == [
            "start", "again"]
        assert outcome.status == "completed" and not outcome.error
        assert path.read_bytes() == "complete café".encode()


@pytest.mark.parametrize("scenario", ["message-replay-retired", "message-replay-retired-limit"])
def test_repeated_resume_discards_retired_turn_errors(tmp_path, monkeypatch, worker_report, scenario):
    record, path = worker_report
    record.report_contract = MESSAGE_REPORT
    wire.install_fake_server(monkeypatch, tmp_path, scenario)
    record.thread_id = turn.run_turn(record=record, prompt="start", resume=False).thread_id
    outcome = turn.run_turn(record=record, prompt="again", resume=True,
                            sleep=lambda _: None, reachable=lambda: True)
    assert outcome.status == "failed"
    if scenario.endswith("-limit"):
        assert outcome.error.startswith("live limit") and outcome.error_kind == "usageLimitExceeded"
    else:
        assert "no such thread" in outcome.error and not outcome.error_kind
    store = AgentStore("w")
    assert outcome.service_retries == events.last_turn_trace(store.events_path).retries == 1
    boundaries = [e["method"] for e in store.events()
                  if e.get("method") in (protocol.N_TURN_STARTED, protocol.N_TURN_COMPLETED)
                  and e["params"].get("threadId") == "th-fake"
                  and e["params"]["turn"]["id"] == "t-old"]
    assert boundaries == [protocol.N_TURN_STARTED, protocol.N_TURN_COMPLETED] * 2
    assert [e["reason"] for e in store.events()
            if e.get("_meta") == events.RETRY_META and e.get("waiting")] == ["serverOverloaded"]
    assert len(wire.turn_starts(tmp_path)) == 1
    assert path.read_bytes() == b"first"


@pytest.mark.parametrize("resume", [False, True])
def test_successful_opener_cannot_mask_start_refusal(tmp_path, monkeypatch, worker_report, resume):
    record, _ = worker_report
    scenario = "message-replay-live-refused" if resume else "message-replay-start-refused"
    wire.install_fake_server(monkeypatch, tmp_path, scenario)
    if resume:
        record.thread_id = turn.run_turn(record=record, prompt="start", resume=False).thread_id
    outcome = turn.run_turn(record=record, prompt="again", resume=resume,
                            sleep=lambda _: None, reachable=lambda: True)
    assert outcome.status == "failed" and "no such thread" in outcome.error
    assert not outcome.error_kind and not outcome.service_retries
    assert not any(e.get("_meta") == events.RETRY_META for e in AgentStore("w").events())
    assert events.last_turn_trace(AgentStore("w").events_path).status == "failed"


def test_closed_after_valid_opener_does_not_reuse_overload(tmp_path, monkeypatch, worker_report):
    record, _ = worker_report
    wire.install_fake_server(monkeypatch, tmp_path, "message-replay-name-closed")
    outcome = turn.run_turn(record=record, prompt="start", resume=False,
                            sleep=lambda _: None, reachable=lambda: True)
    assert outcome.status == "failed" and "closed" in outcome.error
    assert not outcome.error_kind and not outcome.service_retries
    assert not wire.turn_starts(tmp_path)


@pytest.mark.parametrize("scenario", ["message-replay", "message-replay-unfinished"])
def test_replay_does_not_close_the_live_status(tmp_path, monkeypatch, worker_report, scenario):
    record, _ = worker_report
    wire.install_fake_server(monkeypatch, tmp_path, scenario)
    record.thread_id = turn.run_turn(record=record, prompt="start", resume=False).thread_id
    turn.run_turn(record=record, prompt="again", resume=True,
                  sleep=lambda _: None, reachable=lambda: True)
    log = list(AgentStore("w").events())
    start = max(i for i, e in enumerate(log) if e.get("_meta") == events.TURN_META)
    partial = AgentStore("partial")
    for entry in log[start:]:
        if entry.get("_meta") == events.END_META:
            break
        partial.append_events([entry])
        status = events.last_turn_trace(partial.events_path)
        if (entry.get("method") == protocol.N_TURN_COMPLETED
                and entry["params"]["turn"]["id"] == "t2"):
            assert status.ended and status.status == "completed"
            return
        assert not status.ended and not status.status
    pytest.fail("missing new completion")


@pytest.mark.parametrize("scenario, retries, expected", [
    ("message-replay-start-drop", 1, ["task B"]),
    ("message-replay-start-empty", 1, ["task B"]),
    ("message-drop", 1, ["task B", turn.SERVICE_RETRY_PROMPT]),
    ("message-replay-drop-open", 2, ["task B", turn.SERVICE_RETRY_PROMPT]),
])
def test_opener_retry_preserves_the_pending_input(
        tmp_path, monkeypatch, worker_report, scenario, retries, expected):
    record, _ = worker_report
    record.report_contract = MESSAGE_REPORT
    wire.install_fake_server(monkeypatch, tmp_path, scenario)
    outcome = turn.run_turn(record=record, prompt="task B", resume=False,
                            sleep=lambda _: None, reachable=lambda: True)
    assert [s["params"]["input"][0]["text"] for s in wire.turn_starts(tmp_path)] == expected
    assert outcome.status == "completed" and not outcome.error and not outcome.error_kind
    assert outcome.service_retries == retries


@pytest.mark.parametrize("worker", [False, True])
@pytest.mark.parametrize("scenario", ["message-replay-silent", "message-replay-refused"])
def test_replayed_chat_cannot_replace_saved_answer(
        tmp_path, monkeypatch, worker_report, worker, scenario):
    record, _ = worker_report
    if not worker:
        record.role = ""
    wire.install_fake_server(monkeypatch, tmp_path, scenario)
    record.thread_id = turn.run_turn(record=record, prompt="start", resume=False).thread_id
    store = AgentStore("w")
    store.write_answer("full report")
    outcome = turn.run_turn(record=record, prompt="again", resume=True)
    assert not outcome.text and not outcome.message_text
    assert store.read_answer() == "full report"


@pytest.mark.parametrize("scenario", ["message-replay", "message-replay-refused",
                                      "message-replay-resume-refused"])
def test_send_counts_only_the_new_completion_after_replay(
        tmp_path, monkeypatch, worker_report, capsys, scenario):
    record, _ = worker_report
    record.report_contract = MESSAGE_REPORT
    refused = scenario.endswith("refused")
    wire.install_fake_server(monkeypatch, tmp_path, scenario)
    record.thread_id = turn.run_turn(record=record, prompt="start", resume=False).thread_id
    record.turns = 1
    record.last_turn = "2000-01-01 00:00:00"
    Registry().put(record)
    assert cli.main(["send", "w", "--prompt", "again"]) == (1 if refused else 0)
    summary = capsys.readouterr().out
    saved = Registry().get("w")
    if refused:
        assert (saved.turns, saved.last_turn) == (1, record.last_turn)
        assert "[codex:w] failed" in summary
    else:
        assert "[codex:w] completed" in summary
        assert saved.turns == 2 and saved.last_turn != record.last_turn


@pytest.mark.parametrize("confirmed", [False, True])
def test_failed_turn_about_late_child(tmp_path, monkeypatch, worker_report, capsys, confirmed):
    record, path = worker_report
    scenario = "message-replay-child-limit" if confirmed else "message-replay-child-unphased-limit"
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, scenario, sandbox=record.sandbox,
                                 role=record.role, report_contract=MESSAGE_REPORT, expect="")
    assert outcome.status == "completed"
    assert "the kid's result" in wire.turn_starts(tmp_path)[1]["params"]["input"][0]["text"]
    note = outcome.sub_agents.note
    assert note.startswith("sub-agent done turn failed: You've hit your usage limit.")
    assert ("first answer is kept" in note) == confirmed
    assert cli.print_outcome("w", outcome, quiet=True) == (0 if confirmed else 1)
    output = capsys.readouterr().out
    assert note in output and output.count("consider pausing the current task") == 1
    _assert_unphased_hidden(output, path, AgentStore("w").events_path)
    stored = AgentStore("w").read_answer()
    if confirmed:
        assert not outcome.error and path.read_bytes() == b"first"
        assert stored == outcome.text and stored.startswith("first\n") and note in stored
    else:
        assert "No confirmed final worker message" in outcome.error
        assert not outcome.text and stored is None and not path.exists()


@pytest.mark.parametrize("kind", ["drop", "child", "gate"])
def test_message_report_on_second_turn(tmp_path, monkeypatch, worker_report, kind):
    record, path = worker_report
    record.report_contract = MESSAGE_REPORT
    if kind == "gate":
        command = wire.GATES[0]
        gates = wire.GateRunner({command: [1, 0]})
        outcome = wire.gated_turn(tmp_path, monkeypatch, "message-replacement", gates,
                                  commands=[command], record=record)
        assert [cmd for cmd, _ in gates.calls] == [command, command]
        assert "## Wrapper gates (1/1 green, after 1 gate follow-up)" in outcome.text
    else:
        outcome = wire.run_fake_turn(tmp_path, monkeypatch, "message-" + kind,
                                     sandbox=record.sandbox, role=record.role,
                                     report_contract=MESSAGE_REPORT, sleep=lambda _: None,
                                     reachable=lambda: True)
        if kind == "drop":
            assert outcome.service_retries == 1
            assert sum(e.get("method") == "initialize" for e in wire.received(tmp_path)) == 2
            assert wire.first_request(tmp_path, "thread/resume")["params"]["threadId"] == "th-fake"
        else:
            assert "the kid's result" in wire.turn_starts(tmp_path)[1]["params"]["input"][0]["text"]
    store = AgentStore("w")
    assert not outcome.error and not outcome.report_read_error
    assert outcome.text == store.read_answer() and outcome.text.startswith("complete café")
    assert path.read_bytes() == "complete café".encode()
    report, = [e for e in store.events() if e.get("_meta") == events.REPORT_META]
    assert (report["threadId"], report["turnId"]) == ("th-fake", "t2")


def test_expect_uses_complete_replacement(tmp_path, monkeypatch, worker_report):
    record, path = worker_report
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "message-replacement",
                                 sandbox=record.sandbox, role=record.role,
                                 report_contract=MESSAGE_REPORT, expect="complete")
    assert outcome.expect_met and outcome.follow_ups == 1 and not outcome.report_read_error
    assert path.read_bytes() == "complete café".encode()
    assert outcome.text == AgentStore("w").read_answer() == "complete café"
    assert "COMPLETE replacement" in wire.turn_starts(tmp_path)[1]["params"]["input"][0]["text"]


@pytest.mark.parametrize("locked", ["first", "final"])
def test_export_requires_a_successful_final_read(tmp_path, monkeypatch, locked):
    path = tmp_path / "report.md"
    path.write_bytes(b"child")
    log = []
    export = MessageReport(path, log.append)
    read = held_report._read_snapshot
    phase = "first"

    def snapshot(target):
        if target == path and phase == locked:
            raise PermissionError
        return read(target)

    monkeypatch.setattr(held_report, "_read_snapshot", snapshot)
    export.observe()
    phase = "final"
    assert export.finish(ConfirmedMessage("main", "t", "answer")) == "PermissionError"
    assert path.read_bytes() == (b"answer" if locked == "first" else b"child")
    copy, = path.parent.glob("report.disputed.*.md")
    assert copy.read_bytes() == b"child"
    assert any(event.get("error") == "PermissionError" for event in log)


@pytest.mark.parametrize("failure", [KeyboardInterrupt, OSError])
def test_dispute_log_failure_before_and_during_shutdown(tmp_path, failure):
    path = tmp_path / "report.md"
    path.write_bytes(b"previous")
    events = []

    def log(event):
        events.append(event)
        if len(events) <= 2:
            raise failure

    wait = SubAgentWait(log, "worker")
    export = MessageReport(path, log, wait.pending_disputes)
    with pytest.raises(failure):
        export.observe(previous=True)
    copy = export.observed
    assert copy.event is None
    target = copy.target
    assert target.read_bytes() == b"previous"
    assert events == [{"_meta": "report_previous", "path": str(target), "original": str(path)}]
    export.observe()
    assert len(events) == 1

    # Shutdown retries the archive as a dispute and commits before logging.
    if failure is KeyboardInterrupt:
        with pytest.raises(KeyboardInterrupt):
            wait.retry_dispute()
    else:
        wait.retry_dispute()
    assert copy.event == events[1] == {"_meta": "report_disputed", "path": str(target)}
    target.write_bytes(b"changed")
    wait.retry_dispute()
    wait.retry_dispute()
    assert events[1:] == [events[1], events[1]]
    assert list(tmp_path.glob("report.disputed.*.md")) == [target]
    assert export.finish(ConfirmedMessage("main", "t", "answer")) == "DisputeCopyChanged"
    assert path.read_bytes() == b"previous"


def test_export_checks_even_a_displaced_archive(tmp_path):
    path = tmp_path / "report.md"
    export = MessageReport(path, lambda event: None)
    path.write_bytes(b"early")
    export.observe()
    copy, = path.parent.glob("report.disputed.*.md")
    path.write_bytes(b"late")
    export.observe()
    copy.write_bytes(b"changed")
    assert export.finish(ConfirmedMessage("main", "t", "answer")) == "DisputeCopyChanged"
    assert path.read_bytes() == b"late"


def test_store_failure_keeps_previous_export(tmp_path, monkeypatch, worker_report):
    record, path = worker_report
    store = AgentStore("w")
    store.write_answer("previous")
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(b"previous")

    def locked(self, text):
        raise PermissionError("locked store")

    monkeypatch.setattr(AgentStore, "write_answer", locked)
    with pytest.raises(PermissionError, match="locked store"):
        wire.run_fake_turn(tmp_path, monkeypatch, "message-replacement", sandbox=record.sandbox,
                           role=record.role, report_contract=MESSAGE_REPORT)
    assert path.read_bytes() == b"previous" and store.read_answer() == "previous"
    report, end = list(store.events())[-2:]
    assert end["_meta"] == events.END_META and report["_meta"] == events.REPORT_META
    assert report["read_error"] == "AnswerNotStored" and "turnId" not in report


@pytest.mark.parametrize("error", [RuntimeError, OSError, KeyboardInterrupt])
@pytest.mark.parametrize("locked", [False, True])
def test_gate_exception_after_confirmation(tmp_path, monkeypatch, worker_report, locked, error):
    record, path = worker_report
    record.report_contract = MESSAGE_REPORT
    store = AgentStore("w")
    store.write_answer("previous")
    failure = error("gate crashed")
    first, second, third = wire.GATES
    run = wire.GateRunner({first: [0]})

    def gate(command, cwd, timeout):
        if command == first:
            return run(command, cwd, timeout)
        assert command == second
        path.write_bytes(b"disputed")
        raise failure

    def blocked(self, text):
        raise PermissionError("locked store")

    if locked:
        monkeypatch.setattr(AgentStore, "write_answer", blocked)
    with pytest.raises(error) as caught:
        wire.gated_turn(tmp_path, monkeypatch, "message-replacement", gate, record=record)
    assert caught.value is failure
    report, end = list(store.events())[-2:]
    assert end["_meta"] == events.END_META and report["_meta"] == events.REPORT_META
    copy, = path.parent.glob("report.disputed.*.md")
    assert copy.read_bytes() == b"disputed"
    if locked:
        assert report["read_error"] == "AnswerNotStored, AmbiguousReportWriter"
        assert "turnId" not in report
        assert isinstance(failure.__cause__, PermissionError)
        assert store.read_answer() == "previous" and path.read_bytes() == b"disputed"
    else:
        assert report["read_error"] == "AmbiguousReportWriter"
        assert report["turnId"] == "t1"
        saved = store.read_answer()
        assert saved.startswith("first") and path.read_bytes() == b"first"
        assert f"Gates not finished: {second}: gate crashed" in saved
        assert f"Passed this pass: {first}\n" in saved
        assert f"No result: {second}, {third}\n" in saved


@pytest.mark.parametrize("boundary", ["rerun", "attached", "published"])
def test_failed_expect_gate_interrupt_keeps_confirmed_export(
        tmp_path, monkeypatch, worker_report, boundary):
    record, path = worker_report
    record.report_contract = MESSAGE_REPORT
    first, second = wire.GATES[:2]
    run = wire.GateRunner({first: [1, 0], second: [0]})
    stop = KeyboardInterrupt()
    deliver = turn.TurnRunner.on_event
    write = AgentStore.write_answer
    writes = []

    def fail_expect(runner, message):
        if (runner.follow_up_kind == events.FOLLOWUP_EXPECT
                and message.get("method") == protocol.N_TURN_COMPLETED):
            message["params"]["turn"]["status"] = "failed"
        deliver(runner, message)

    def gate(command, cwd, timeout):
        if boundary == "rerun" and len(run.calls) == 3:
            raise stop
        return run(command, cwd, timeout)

    def publish(store, text):
        write(store, text)
        writes.append(store.read_answer())
        if boundary == "published" and len(writes) == 1:
            raise stop

    monkeypatch.setattr(turn.TurnRunner, "on_event", fail_expect)
    monkeypatch.setattr(AgentStore, "write_answer", publish)
    if boundary == "attached":
        attach = turn.gates_module.GateCheck.attach

        def after_attach(check, text, interrupted):
            attach(check, text, interrupted)
            raise stop  # Before the outcome receives the formatted text.

        monkeypatch.setattr(turn.gates_module.GateCheck, "attach", after_attach)
    with pytest.raises(KeyboardInterrupt) as caught:
        wire.gated_turn(tmp_path, monkeypatch, "message-replacement", gate,
                        commands=[first, second], record=record, expect="^first$")
    assert caught.value is stop
    store = AgentStore("w")
    saved = store.read_answer()
    assert saved.startswith("complete café\n\n")
    assert path.read_bytes() == "complete café".encode()
    report, end = list(store.events())[-2:]
    assert end["_meta"] == events.END_META and report["turnId"] == "t2"
    assert any(e.get("kind") == events.FOLLOWUP_EXPECT for e in store.events())
    if boundary == "rerun":
        assert writes == [saved]
        assert saved.splitlines()[2:] == [
            f"Gates not finished: {second}: KeyboardInterrupt",
            f"Passed this pass: {first}",
            f"Previously passed: {second}",
            f"Previously failed: {first}",
            f"No result: {second}",
        ]
    else:
        assert writes == [saved] * (2 if boundary == "published" else 1)
        assert saved.count("## Wrapper gates (2/2 green, after 1 gate follow-up)") == 1
        for command in (first, second):
            assert saved.count(f"- PASS `{command}`") == 1
        assert "KeyboardInterrupt" not in saved


@pytest.mark.parametrize("kind,error", [
    ("expect", KeyboardInterrupt), ("gates", RuntimeError), ("gates", KeyboardInterrupt),
])
def test_failure_during_follow_up(tmp_path, monkeypatch, worker_report, kind, error):
    record, path = worker_report
    record.report_contract = MESSAGE_REPORT
    stop = error("after confirmation")
    assign = turn.TurnRunner.__setattr__
    deliver = turn.TurnRunner.on_event

    def silent_first(runner, message):
        if (events.completed_item(message) or {}).get("text") != "first":
            deliver(runner, message)

    def interrupt(runner, name, value):
        assign(runner, name, value)
        if name == "confirmed" and value and value.turn_id == "t2":
            raise stop

    end_server = turn._Servers.end

    def fail_shutdown(servers, runner):
        end_server(servers, runner)
        if runner.confirmed and runner.confirmed.turn_id == "t2":
            raise stop

    if error is KeyboardInterrupt:
        monkeypatch.setattr(turn.TurnRunner, "__setattr__", interrupt)
    else:
        monkeypatch.setattr(turn._Servers, "end", fail_shutdown)
    first, second = wire.GATES[:2]
    gates = wire.GateRunner({first: [0], second: [1]})
    with pytest.raises(error) as caught:
        if kind == "expect":
            monkeypatch.setattr(turn.TurnRunner, "on_event", silent_first)
            wire.run_fake_turn(tmp_path, monkeypatch, "message-replacement",
                               sandbox=record.sandbox, role=record.role,
                               report_contract=MESSAGE_REPORT, expect="complete")
        else:
            wire.gated_turn(tmp_path, monkeypatch, "message-replacement", gates,
                            commands=[first, second], record=record)
    assert caught.value is stop
    store = AgentStore("w")
    saved = store.read_answer()
    assert saved and saved.startswith("complete café")
    assert path.read_bytes() == "complete café".encode()
    selection, end = list(store.events())[-2:]
    assert end["_meta"] == events.END_META and selection["turnId"] == "t2"
    if kind == "gates":
        assert [command for command, _ in gates.calls] == [first, second]
        assert "Gates not rerun" in saved
        if error is RuntimeError:
            assert "Gates not rerun: after confirmation" in saved
        assert f"Previously passed: {first}\n" in saved
        assert f"Previously failed: {second}\n" in saved
        assert "this pass" not in saved and "No result" not in saved


@pytest.fixture
def failed_follow_up(monkeypatch):
    run = turn._run_turn_logged

    def fail_after_confirmation(*args, **kwargs):
        run(*args, **kwargs)
        runner = args[7]
        if runner.follow_up_kind:
            assert runner.confirmed.turn_id == "t2"
            runner.outcome.error = "late failure"

    monkeypatch.setattr(turn, "_run_turn_logged", fail_after_confirmation)


def test_render_failure_counts_first_pass_once(tmp_path, monkeypatch, worker_report, failed_follow_up):
    record, path = worker_report
    record.report_contract = MESSAGE_REPORT
    first, second = wire.GATES[:2]
    gates = wire.GateRunner({first: [0], second: [1]})

    def fail_render(results, follow_ups):
        raise RuntimeError("render failed")

    monkeypatch.setattr(turn.gates_module, "render", fail_render)
    with pytest.raises(RuntimeError, match="render failed"):
        wire.gated_turn(tmp_path, monkeypatch, "message-replacement", gates,
                        commands=[first, second], record=record)
    assert [command for command, _ in gates.calls] == [first, second]
    store = AgentStore("w")
    saved = store.read_answer()
    assert saved.startswith("first") and path.read_bytes() == b"first"
    report, end = list(store.events())[-2:]
    assert end["_meta"] == events.END_META and report["turnId"] == "t1"
    assert saved.splitlines()[-3:] == [
        "Gates not rerun: render failed",
        f"Previously passed: {first}",
        f"Previously failed: {second}",
    ]


def test_failed_expect_restores_author(tmp_path, monkeypatch, worker_report, failed_follow_up):
    record, path = worker_report
    outcome = wire.run_fake_turn(tmp_path, monkeypatch, "message-replacement",
                                 sandbox=record.sandbox, role=record.role,
                                 report_contract=MESSAGE_REPORT, expect="complete")
    store = AgentStore("w")
    assert "late failure" in outcome.error
    assert outcome.text == store.read_answer() == path.read_text(encoding="utf-8") == "first"
    report, end = list(store.events())[-2:]
    assert end["_meta"] == events.END_META and report["turnId"] == "t1"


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
