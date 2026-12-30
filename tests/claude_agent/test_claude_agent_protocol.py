"""Offline transport regressions using a real Python child, never live Claude."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock
import uuid

import pytest

from llm_agents import host_policy
from llm_agents.claude import cli, denials, follow_up, protocol, review_git
from llm_agents.claude.state import registry_deadline
from llm_loop import procend
from _runfixtures import DIRECT_PYTHON


def test_shell_quote_powershell_literal(monkeypatch):
    monkeypatch.setattr(protocol, "os", SimpleNamespace(name="nt"))
    assert protocol.shell_quote("C:/plain") == "'C:/plain'"
    assert protocol.shell_quote("it's $x `y \u2018a\u2019b\u201ac\u201b") == (
        "'it''s $x `y \u2018\u2018a\u2019\u2019b\u201a\u201ac\u201b\u201b'")


@pytest.mark.parametrize("error, answer, advise", [
    ("You've hit your limit · resets 5pm", "", True),
    ("Claude returned a result but exited 1", "handle Too Many Requests", False),
    ("API Error: 429 rate_limit_error", "", True),
    ("Error 429 Too Many Requests. Retry-After: 42", "", True),
    ("too many requests, wait 30 seconds", "", True),
    ("You've hit your Opus limit", "", True),
    ("5-hour limit reached ∙ resets 3am", "", True),
    ("Disk quota exceeded", "", False),
    ("storage quota exceeded", "", False),
    ("disk-quota exceeded", "", False),
    ("Account quota exhausted", "", True),
    ("Follow-up failed: usage limit reached", "first answer", True),
    ("error_max_turns", "", False),
    ("Connection failed", "", False),
    ("", "You've hit your limit", False),
])
def test_limit_advice(tmp_path, capsys, error, answer, advise):
    store = cli.Store(tmp_path)
    result = dict(name="review", turn=1, error=error, answer=answer,
                  status="failed" if error else "completed")
    for waiting in (True, False):
        for structured in (True, False):
            assert cli.emit_result(store, result, structured, waiting=waiting) == int(bool(error))
            output = capsys.readouterr().out
            if structured:
                assert json.loads(output) == result
            else:
                assert error in output
                assert output.count("consider pausing the current task") == int(advise)


@pytest.mark.parametrize("scenario, advise", [("limit", True), ("nonzero", False)])
def test_follow_up_limit_advice(tmp_path, capsys, fake_cli, scenario, advise):
    first = dict(expect="Too Many Requests", follow_ups=0, answer="Original answer")
    run, _, _ = fake_cli
    failure = run(scenario, prompt="handle Too Many Requests")
    failure.update(name="review", turn=1)
    result = follow_up.merge_follow_up(first, failure, tmp_path)
    assert result["answer"] == first["answer"]
    assert ("usage limit reached" in result["error"]) == advise
    assert "Private details" not in result["error"]
    assert cli.emit_result(cli.Store(tmp_path), result, False, waiting=True) == 1
    assert capsys.readouterr().out.count("consider pausing the current task") == int(advise)


FAKE_CLAUDE = r'''
import json
from pathlib import Path
import subprocess
import sys
import time

scenario = sys.argv[1]
root = Path(sys.argv[2])
sys.stdin.reconfigure(encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8")
if scenario == "blocked_input":
    (root / "ready").write_text("ready", encoding="utf-8")
    import threading
    threading.Event().wait()
payload = sys.stdin.read()
(root / "received.json").write_text(payload, encoding="utf-8")
message = json.loads(payload)
if scenario == "context":
    print(json.dumps({"type":"system","subtype":"init","model":"primary[1m]"}), flush=True)
    print(json.dumps({"type":"assistant","message":{"model":"primary","usage":{
        "input_tokens":10000,"cache_creation_input_tokens":40000,"cache_read_input_tokens":400000
    }}}), flush=True)
if scenario in ("rate_limit", "rate_limit_bare"):
    # The shape of .claude-agents/review-s/turn-0002, line 4.
    info = {"status": "allowed", "resetsAt": 1794402000, "rateLimitType": "seven_day"}
    if scenario == "rate_limit":
        info["unifiedWindows"] = {"seven_day": {
            "utilization": 0.18, "resetsAt": 1794402000, "status": "allowed"}}
    print(json.dumps({"type": "rate_limit_event", "rate_limit_info": info,
                      "session_id": message["session_id"]}), flush=True)
print("diagnostic before JSON", flush=True)
print("[]", flush=True)
print(json.dumps({"type": "assistant", "message": {"content": [
    {"type": "thinking", "thinking": "DO_NOT_EXPOSE_THINKING"},
    {"type": "text", "text": "DO_NOT_EXPOSE_PROGRESS"}]}}), flush=True)
print("stderr diagnostic", file=sys.stderr, flush=True)
if scenario == "interrupt":
    (root / "ready").write_text("ready", encoding="utf-8")
    while True:
        time.sleep(0.01)
if scenario == "no_result":
    sys.exit(0)
if scenario == "inherited_stdout":
    subprocess.Popen([sys.executable, "-c", "import threading; threading.Event().wait()"],
                     stdin=subprocess.DEVNULL)
result = {"type": "result", "subtype": "success", "is_error": False,
          "session_id": message["session_id"], "result": message["message"]["content"],
          "usage": {"input_tokens": 17, "output_tokens": 23},
          "total_cost_usd": 0.125, "permission_denials": []}
if scenario == "is_error":
    result.update(is_error=True, result="Provider refused the request")
elif scenario == "limit":
    result.update(is_error=True, errors=["API error"], result="You've hit your weekly limit. Private details")
elif scenario == "error_subtype":
    result.update(subtype="error_max_turns", errors=["Maximum turns exceeded"])
elif scenario == "denied":
    result["permission_denials"] = [{"tool_name": "Bash", "tool_input": {"command": "write"}}]
elif scenario == "review_denials":
    for key, command in [("a", "cd kit; git show HEAD"), ("b", "git ls-tree HEAD"),
                         ("c", 'git grep -n -i -E "private|needle`" HEAD -- src'), ("d", "git show missing")]:
        request = {"type": "tool_use", "id": key, "name": "Bash", "input": {"command": command}}
        print(json.dumps({"type": "assistant", "message": {"content": [request]}}))
        reason = "bad revision"
        meta = []
        if key == "a":
            reason = "PreToolUse:Bash hook error: Blocked by gate.\n  - Run one command at a time."
            meta = [{"id": key, "non_execution_kind": "permission-rule", "refused_by": "hook",
                     "permission_decision": {"decision": "reject", "source": "hook", "reason_type": "hook"}}]
        elif key in ("b", "c"):
            reason = "Denied in don't ask mode. IMPORTANT: generic instructions"
            meta = [{"id": key, "non_execution_kind": "permission-rule",
                     "permission_decision": {"decision": "reject", "source": "config", "reason_type": "mode"}}]
            print(json.dumps({"type": "system", "subtype": "permission_denied",
                              "tool_use_id": key, "tool_name": "Bash", "message": reason,
                              "decision_reason_type": "mode"}))
            result["permission_denials"].append({"tool_use_id": key, "tool_name": "Bash",
                                                  "tool_input": request["input"]})
        error = {"type": "tool_result", "tool_use_id": key, "is_error": True, "content": reason}
        print(json.dumps({"type": "user", "message": {"content": [error]}, "tool_result_meta": meta}))
elif scenario == "context":
    result["modelUsage"] = {"auxiliary":{"contextWindow":200000},
                            "primary[1m]":{"canonicalModel":"primary","contextWindow":1000000}}
print(json.dumps(result, ensure_ascii=False), flush=True)
sys.exit(7 if scenario == "nonzero" else 0)
'''


@pytest.fixture
def fake_cli(tmp_path, monkeypatch):
    script = tmp_path / "fake_claude.py"
    script.write_text(FAKE_CLAUDE, encoding="utf-8")
    agent = {"cwd": str(tmp_path), "session_id": str(uuid.uuid4()),
             "options": {"profile": "configured"}}

    def run(scenario="success", prompt="FINAL ANSWER", cancel=None, on_session=None, on_context=None,
            deadline=None, on_week_used=None):
        monkeypatch.setattr(protocol, "command", lambda agent, resume: [
            sys.executable, str(script), scenario, str(tmp_path)])
        outcome = protocol.run_turn(agent, {"resume": False, "prompt": prompt},
                                    tmp_path / "logs", cancel or (lambda: False),
                                    on_session=on_session, on_context=on_context,
                                    on_week_used=on_week_used, deadline=deadline)
        return outcome

    return run, tmp_path, agent


# The core tests' review host: a settings file naming the gate hook, a
# built gate newer than its sources, and a submodule for the briefing.
SUBMODULE = "sub/module"


@pytest.fixture
def review_host(tmp_path):
    root = tmp_path / "host"
    gate = root / "gate"
    (gate / "cpp" / "third_party").mkdir(parents=True)
    (gate / "hooks").mkdir()
    (gate / "hooks" / "ask_user_gate.py").write_text("", encoding="utf-8")
    (gate / "hooks" / "ask_user_gate.exe").write_text("", encoding="utf-8")
    (root / "settings.json").write_text(json.dumps({"hooks": {"PreToolUse": [{
        "matcher": "Bash|PowerShell|Monitor", "hooks": [{"type": "command",
            "command": '"$CLAUDE_PROJECT_DIR/gate/hooks/ask_user_gate.exe"'}]}]}}),
        encoding="utf-8")
    profile = host_policy.ReviewProfile(settings="settings.json", gate="gate",
                                        submodule=SUBMODULE, note="Core test note.")
    with host_policy.installed(host_policy.HostPolicy(review=profile), root):
        yield root


def test_without_a_host_a_review_refuses_with_its_reason(fake_cli, monkeypatch):
    """No host names a gate hook, so the review profile does not start: a
    named refusal, not a FileNotFoundError about some path of a host."""
    run, root, agent = fake_cli
    agent["options"]["profile"] = "review"
    with host_policy.installed(host_policy.EMPTY):
        with pytest.raises(protocol.ReviewUnavailable,
                           match="sets HostPolicy.review, or spawn a new agent with --profile configured"):
            protocol.verify_review_gate()
        monkeypatch.setattr(protocol.shutil, "which", lambda name: "claude")
        with pytest.raises(protocol.ReviewUnavailable):
            protocol.command(agent, resume=False)
        outcome = protocol.run_turn(agent, {"resume": False, "prompt": "p"},
                                    root / "logs", lambda: False)
    assert outcome["status"] == "failed"
    assert outcome["error"].startswith("ReviewUnavailable: the review profile needs")
    assert not (root / "received.json").exists()


def test_success_waits_for_eof_and_returns_only_final_answer(fake_cli, capsys):
    run, root, agent = fake_cli
    outcome = run()
    assert outcome["status"] == "completed"
    assert outcome["answer"] == "FINAL ANSWER"
    assert outcome["error"] == ""
    assert outcome["session_id"] == agent["session_id"]
    assert outcome["usage"] == {"input_tokens": 17, "output_tokens": 23}
    assert outcome["total_cost_usd"] == 0.125
    assert capsys.readouterr().out == ""
    received = json.loads((root / "received.json").read_text(encoding="utf-8"))
    assert received["message"] == {"role": "user", "content": "FINAL ANSWER"}
    assert received["type"] == "user"
    assert received["parent_tool_use_id"] is None
    assert str(uuid.UUID(received["uuid"])) == received["uuid"]


@pytest.mark.parametrize("scenario,reason", [
    ("is_error", "Provider refused"),
    ("error_subtype", "Maximum turns exceeded"),
    ("no_result", "without a result"),
    ("nonzero", "exited 7"),
])
def test_failed_turns_are_not_reported_as_success(fake_cli, scenario, reason):
    run, _, _ = fake_cli
    outcome = run(scenario)
    assert outcome["status"] == "failed"
    assert reason in outcome["error"]
    if scenario == "nonzero":
        assert outcome["answer"] == "FINAL ANSWER"


@pytest.mark.parametrize("scenario, diagnostic, expected, tokens, code", [
    ("success-error", "API error (usage limit reached)", "Findings", 14, 0),
    ("error-success", "error_max_turns", "Update", 14, 0),
    ("success-error-success", "Provider refused", "Findings\n\nUpdate", 19, 0),
    ("missing-usage", "Provider refused", "Findings\n\nUpdate", None, 7),
    ("nonzero", "exited 7", "Findings\n\nUpdate", 14, 7),
    ("deadline", "exceeded caller deadline", "Findings", 11, 0),
])
def test_failed_stream_keeps_successful_text_without_follow_up(
        fake_cli, monkeypatch, scenario, diagnostic, expected, tokens, code):
    _, root, agent = fake_cli
    store = Mock()
    store.get.return_value = agent
    store.cancelled.return_value = False
    first = dict(type="result", session_id=agent["session_id"], subtype="success",
                 result="Findings", usage={"output_tokens": 11}, total_cost_usd=0.1)
    last = dict(first, result="Update", usage={"output_tokens": 3}, total_cost_usd=0.2)
    events = [first, last]
    if scenario == "success-error":
        last.update(is_error=True, errors="API error", result="You've hit your weekly limit")
    elif scenario == "error-success":
        first.update(subtype="error_max_turns", result="")
    elif scenario in ("success-error-success", "missing-usage"):
        middle = dict(first, is_error=True, result="Provider refused", total_cost_usd=0.15)
        if scenario == "missing-usage":
            del middle["usage"]
        else:
            middle["usage"] = {"output_tokens": 5}
        events.insert(1, middle)
    elif scenario == "deadline":
        # Advance a synthetic clock when the first result establishes the session.
        agent["options"]["turn_timeout"] = 1
        clock = Mock()
        clock.monotonic.side_effect = lambda: 2 if store.session_ready.called else 0
        monkeypatch.setattr(protocol, "time", clock)
        monkeypatch.setattr(follow_up, "monotonic", clock.monotonic)
    stream = "\n".join(map(json.dumps, events))
    script = f"import sys; sys.stdin.read(); print({stream!r}); sys.exit({code})"
    command = Mock(return_value=[sys.executable, "-c", script])
    monkeypatch.setattr(protocol, "command", command)
    turn = dict(turn=1, resume=False, prompt="Review", expect="## Coverage")
    outcome = follow_up.answer_turn(store, "review", "owner", turn, root / "logs")
    command.assert_called_once()
    assert outcome["status"] == "failed"
    assert diagnostic in outcome["error"]
    if code:
        assert f"exited {code}" in outcome["error"]
    assert outcome["follow_ups"] == 0
    assert outcome["answer"] == expected
    assert (root / "logs" / "answer.md").read_text(encoding="utf-8") == expected
    saved = json.loads((root / "logs" / "result.json").read_text(encoding="utf-8"))
    assert saved["answer"] == expected
    assert saved["error"] == outcome["error"]
    assert outcome["usage"] == ({} if tokens is None else {"output_tokens": tokens})
    assert outcome["total_cost_usd"] == (0.1 if scenario == "deadline" else 0.2)


def test_unicode_and_raw_diagnostics_survive_without_polluting_answer(fake_cli):
    run, root, _ = fake_cli
    answer = "Review: Привет, café, 日本語, 😀\nsecond line"
    outcome = run(prompt=answer)
    assert outcome["status"] == "completed"
    assert outcome["answer"] == answer
    logs = root / "logs"
    assert (logs / "answer.md").read_text(encoding="utf-8") == answer
    assert json.loads((logs / "result.json").read_text(encoding="utf-8")) == outcome
    raw = (logs / "events.jsonl").read_text(encoding="utf-8")
    assert "diagnostic before JSON" in raw
    assert "DO_NOT_EXPOSE_THINKING" in raw
    assert "DO_NOT_EXPOSE_PROGRESS" in raw
    assert "Привет" in raw
    assert (logs / "stderr.log").read_text(encoding="utf-8").strip() == "stderr diagnostic"


def test_interrupt_terminates_real_child_and_persists_outcome(fake_cli):
    run, root, _ = fake_cli
    outcome = run("interrupt", cancel=lambda: (root / "ready").exists())
    assert outcome["status"] == "interrupted"
    assert outcome["error"] == "Interrupted by caller"
    assert outcome["answer"] == ""
    assert (root / "logs" / "result.json").exists()


def test_permission_denials_are_preserved(fake_cli):
    run, _, _ = fake_cli
    outcome = run("denied")
    assert outcome["permission_denials"] == [
        {"tool_name": "Bash", "tool_input": {"command": "write"}}]


def test_review_denials_survive_follow_up_without_counting_git_errors(fake_cli, capsys):
    run, root, _ = fake_cli
    outcome = run("review_denials")
    assert outcome["status"] == "completed"
    assert len(outcome["permission_denials"]) == 3
    replay = {"status": "completed", "permission_denials": [
        {"tool_use_id": "b", "tool_name": "Bash", "tool_input": {"command": "git ls-tree HEAD"}}]}
    merged = follow_up.merge_follow_up(outcome | {"expect": "x", "follow_ups": 0}, replay, root)
    assert len(merged["permission_denials"]) == 3
    cli.emit(merged | {"name": "review", "turn": 1}, False, profile="review")
    printed = capsys.readouterr().out
    assert "Tool requests denied: 3 (PreToolUse: 1, mode: 2)" in printed
    assert "cd kit; git show HEAD" in printed and "Run one command at a time." in printed
    assert printed.count("git ls-tree HEAD") == 1
    assert printed.count("Denied in don't ask mode.") == 2
    assert printed.count("git grep -n -F 'word' HASH -- path") == 1
    assert "private|needle" not in printed
    assert "generic instructions" not in printed
    assert "git show missing" not in printed and "bad revision" not in printed
    assert "DO_NOT_EXPOSE" not in printed


def test_literal_search_hint_uses_full_command_only_in_reviews():
    pattern = "secret" * 40 + "`" + "suffix" * 40
    command = f'git -C "sub module" grep -E "{pattern}" HEAD -- src'
    row = {"tool_name": "Bash", "decision_reason_type": "mode", "tool_input": {"command": command}}
    assert denials.summary([row], profile="configured") == [
        "Tool requests denied: 1 (mode: 1)", denials.CONFIGURED_REFUSAL]
    assert "separate clone or free worktree, subject to that copy's own permissions" in denials.CONFIGURED_REFUSAL
    assert denials.summary([row], profile="") == ["Tool requests denied: 1 (mode: 1)"]
    assert denials.summary([], profile="configured") == []
    result = denials.summary([row], profile="review")[-1]
    assert "git grep -n -F" in result and "secret" not in result
    assert "suffix" not in result and "sub module" not in result
    for change in ({"decision_reason_type": "hook"}, {"tool_name": "PowerShell"},
                   {"tool_input": {"command": "git grep word HEAD -- 'file`'"}},
                   {"tool_input": {"command": "git grep 'unfinished`"}},
                   {"tool_input": {"command": "git show 'word`'"}}, {"tool_input": None}):
        assert "plain fragment" not in denials.summary([row | change], profile="review")[-1]


def test_hook_text_blocks_keep_advice_and_compact_only_the_display(capsys):
    tracker = protocol.Denials()
    command = "git show\n" + "x" * 600 + " HEAD"
    tracker.observe({"type": "assistant", "message": {"content": [
        {"type": "tool_use", "id": "a", "name": "Bash", "input": {"command": command}},
        {"type": "tool_use", "id": "b", "name": "Write",
         "input": {"file_path": "notes.txt", "content": "PRIVATE"}}]}})
    tracker.observe({"type": "user", "tool_result_meta": [
        {"id": key, "non_execution_kind": "permission-rule", "refused_by": "hook"}
        for key in ("a", "b")], "message": {"content": [
            {"type": "tool_result", "tool_use_id": "a", "content": [
                {"type": "text", "text": command}, {"type": "image", "text": "PRIVATE"},
                {"type": "text", "text": "Try again with a shorter path."}]}]}})
    rows = tracker.finish({"permission_denials": [
        {"tool_name": "Custom", "tool_input": {"command": "PRIVATE", "path": "PRIVATE"}}]})
    cli.emit({"name": "review", "status": "completed", "turn": 1,
              "permission_denials": rows}, False, profile="review")
    output = capsys.readouterr().out
    assert "Tool requests denied: 3" in output
    assert len(output.splitlines()) == 5 and len(output) < 900
    assert "git show" in output and "HEAD Try again with a shorter path." in output
    assert "Write notes.txt" in output and "PRIVATE" not in output
    assert rows[0]["tool_input"] == {"command": command}
    assert rows[0]["message"] == command + "\nTry again with a shorter path."
    assert rows[1]["tool_input"] == {"file_path": "notes.txt"}


def test_legacy_denials_without_source_or_id_stay_separate(capsys):
    row = {"tool_name": "Bash", "tool_input": {"command": "git show HEAD"}}
    result = {"name": "old", "status": "completed", "turn": 1,
              "permission_denials": [row, row]}
    cli.emit(result, False)
    assert "git show HEAD" not in capsys.readouterr().out
    cli.emit(result, False, profile="review")
    printed = capsys.readouterr().out
    assert "unknown: 2" in printed
    assert printed.count("git show HEAD") == 2


def test_partial_stream_matches_parallel_replies_by_id_and_keeps_system_denial():
    tracker = protocol.Denials()
    tracker.observe({"type": "system", "subtype": "permission_denied", "tool_use_id": "first",
                     "tool_name": "Bash", "message": "Unavailable", "decision_reason_type": "mode"})
    tracker.observe({"type": "user", "tool_result_meta": [
        {"id": "second", "non_execution_kind": "permission-rule", "refused_by": "hook"}],
        "message": {"content": [
            {"type": "tool_result", "tool_use_id": "other", "content": "bad revision", "is_error": True},
            {"type": "tool_result", "tool_use_id": "second", "content": "Review only", "is_error": True}]}})
    rows = tracker.finish({})
    assert [(row["decision_reason_type"], row["message"]) for row in rows] == [
        ("mode", "Unavailable"), ("hook", "Review only")]


def test_session_is_recorded_before_outcome_is_returned(fake_cli):
    run, _, agent = fake_cli
    sessions = []
    outcome = run(on_session=sessions.append)
    assert outcome["status"] == "completed"
    assert sessions == [agent["session_id"]]


def test_completed_parent_does_not_wait_for_descendant_stdout(fake_cli):
    run, _, agent = fake_cli
    # Plain child 0.185 s measured 2026-09-08; the broken inherited-pipe case
    # consumed the entire 10 s caller deadline despite an already valid result.
    agent["options"]["turn_timeout"] = 10
    outcome = run("inherited_stdout")
    assert outcome["status"] == "completed", outcome
    assert outcome["answer"] == "FINAL ANSWER"


@pytest.mark.skipif(not procend.POSIX_GROUPS, reason="a kept group: POSIX, Python 3.11+")
def test_a_reaped_leader_s_descendants_end_without_a_group_number(fake_cli, monkeypatch):
    """`run_turn` reaps the leader (its poll) before ending the descendant
    holding stdout: the kept group ends it by the keeper's membership, so no
    `killpg` by the reaped leader's pid is sent — on that pid's reuse it
    would name somebody else's group."""
    def refuse(pgid, signum):
        raise AssertionError(f"killpg({pgid}, {signum}) by number")
    monkeypatch.setattr(os, "killpg", refuse)
    run, _, agent = fake_cli
    agent["options"]["turn_timeout"] = 10  # as the inherited-stdout test above
    outcome = run("inherited_stdout")
    assert outcome["status"] == "completed", outcome


@pytest.mark.skipif(os.name == "nt", reason="the POSIX start; Windows has the job")
def test_an_interrupt_before_the_child_is_known_ends_it(fake_cli, monkeypatch):
    """A Ctrl+C on the way out of the launch; `started` keeps the process from
    the collector, as the interrupt's traceback does."""
    run, _, _ = fake_cli
    started, real = [], procend.start_tree

    def interrupted(*args, **kwargs):
        started.append(real(*args, **kwargs))
        raise KeyboardInterrupt

    monkeypatch.setattr(procend, "start_tree", interrupted)
    try:
        with pytest.raises(KeyboardInterrupt):
            run("interrupt")
        started[0].wait(timeout=30)
    finally:
        for proc in started:
            proc.kill()


def test_interrupt_can_cancel_a_large_prompt_before_stdin_drains(fake_cli):
    run, root, agent = fake_cli
    # Same fake process startup measurement as the inherited-stdout test.
    agent["options"]["turn_timeout"] = 10
    outcome = run("blocked_input", prompt="x" * 1_000_000,
                  cancel=lambda: (root / "ready").exists())
    assert outcome["status"] == "interrupted", outcome


def test_a_passed_deadline_replaces_a_fresh_turn_timeout(fake_cli):
    run, root, agent = fake_cli
    # The worker's follow-up passes what is left of the caller's 600 s, here
    # 2 s — ten times the 0.185 s fake startup measured 2026-09-08. A fresh
    # 600 s clock would hang the never-answering child for ten minutes.
    agent["options"]["turn_timeout"] = 600
    started = time.monotonic()
    outcome = run("interrupt", deadline=started + 2)
    assert outcome["status"] == "failed", outcome
    assert outcome["error"] == "Turn exceeded caller deadline (600s)"
    assert time.monotonic() - started < 60


def test_expired_read_does_not_launch_a_child(fake_cli, monkeypatch):
    run, _, _ = fake_cli
    start = Mock(side_effect=AssertionError("unexpected launch"))
    monkeypatch.setattr(protocol, "_start_child", start)
    outcome = run(deadline=time.monotonic() - 1)
    start.assert_not_called()
    assert "deadline" in outcome["error"]


def test_command_preparation_consumes_the_remaining_deadline(fake_cli, monkeypatch):
    _, root, agent = fake_cli
    clock = Mock()
    clock.monotonic.return_value = 1
    monkeypatch.setattr(protocol, "time", clock)

    def prepare(*args):
        clock.monotonic.return_value = 2
        return ["unused"]

    monkeypatch.setattr(protocol, "command", prepare)
    start = Mock(side_effect=AssertionError("unexpected launch"))
    monkeypatch.setattr(protocol, "_start_child", start)
    outcome = protocol.run_turn(agent, {"resume": False, "prompt": "test"},
                                root / "logs", lambda: False, deadline=2)
    start.assert_not_called()
    assert "deadline" in outcome["error"]


def test_turn_deadline_caps_the_registry_wait(fake_cli, monkeypatch):
    _, root, agent = fake_cli
    store = cli.Store(root)
    agent["options"]["turn_timeout"] = 2  # Same fake startup budget as above.
    store.create("review", root, agent["options"], "first")
    assert store.claim("review", "worker")
    turn = store.next_turn("review", "worker")
    monkeypatch.setattr(protocol, "command", lambda *args: [
        sys.executable, str(root / "fake_claude.py"), "context", str(root)])
    with closing(sqlite3.connect(store.path)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        started = time.monotonic()
        outcome = follow_up.answer_turn(store, "review", "worker", turn, root / "logs")
        assert time.monotonic() - started < 10  # Leave room for Windows busy-handler rounding.
    assert outcome["status"] == "failed"
    assert "database is locked" in outcome["error"] or "deadline" in outcome["error"]


def test_cancellation_committed_during_a_blocked_poll_stops_the_child(fake_cli, monkeypatch):
    run, root, _ = fake_cli
    store = cli.Store(root)
    store.create("review", root, {}, "first")
    assert store.claim("review", "worker")
    store.next_turn("review", "worker")
    polling = threading.Event()
    read_finished = threading.Event()
    connect = sqlite3.connect

    class PollConnection(sqlite3.Connection):
        def execute(self, sql, *args):
            # The exclusive writer can block statement preparation itself,
            # before a SQLite trace callback would see the SELECT.
            if not sql.startswith("SELECT owner, cancelled"):
                return super().execute(sql, *args)
            polling.set()
            try:
                return super().execute(sql, *args)
            finally:
                read_finished.set()

    def traced(*args, **kwargs):
        return connect(*args, factory=PollConnection, **kwargs)

    def interruptible():
        deadline = time.monotonic() + 10  # Same fake child as the interrupt test.
        with registry_deadline(deadline):
            return run("interrupt", cancel=lambda: store.cancelled("review", "worker"),
                       deadline=deadline)

    with closing(connect(store.path)) as writer, ThreadPoolExecutor(1) as pool:
        writer.execute("BEGIN EXCLUSIVE")
        writer.execute("UPDATE agents SET cancelled = 1")
        monkeypatch.setattr(sqlite3, "connect", traced)
        pending = pool.submit(interruptible)
        assert polling.wait(10)
        assert not read_finished.wait(0.1)  # Hold through one stream poll interval.
        writer.commit()
        assert pending.result()["status"] == "interrupted"
        assert read_finished.is_set()


def test_busy_registry_keeps_the_stream_and_its_answer(fake_cli, monkeypatch):
    run, root, _ = fake_cli
    store = cli.Store(root)
    store.create("review", root, {}, "first")
    assert store.claim("review", "worker")
    store.next_turn("review", "worker")

    attempting = threading.Event()
    connect = sqlite3.connect

    def traced(*args, **kwargs):
        db = connect(*args, **kwargs)
        db.set_trace_callback(lambda sql: attempting.set() if sql == "BEGIN IMMEDIATE" else None)
        return db

    def save(snapshot):
        if not snapshots:
            # Hold a competing writer past sqlite3's default five seconds.
            # Start the hold here so child startup cannot consume the delay.
            with closing(sqlite3.connect(store.path)) as db, ThreadPoolExecutor(1) as pool:
                db.execute("BEGIN IMMEDIATE")
                monkeypatch.setattr(sqlite3, "connect", traced)
                pending = pool.submit(store.context_ready, "review", "worker", snapshot)
                assert attempting.wait(20)  # Same budget as the registry's busy wait.
                time.sleep(8)
                db.rollback()
                pending.result()
        else:
            store.context_ready("review", "worker", snapshot)
        snapshots.append(snapshot)

    snapshots = []
    outcome = run("context", cancel=lambda: store.cancelled("review", "worker"),
                  on_context=save)
    assert outcome["status"] == "completed", outcome["error"]
    assert outcome["answer"]
    store.finish("review", "worker", 1, outcome)
    reopened = cli.Store(root)
    assert reopened.get("review")["context"] == snapshots[-1] == outcome["context"]
    assert reopened.result("review")["answer"] == outcome["answer"]


def test_context_callback_reports_live_input_then_measured_capacity(fake_cli):
    run, _, _ = fake_cli
    snapshots = []
    outcome = run("context", on_context=snapshots.append)
    assert outcome["status"] == "completed"
    assert any(s["input_tokens"] == 450000 and s["context_window"] is None for s in snapshots)
    assert snapshots[-1]["context_window"] == 1000000
    assert snapshots[-1]["used_percent"] == 45.0
    assert snapshots[-1]["warning"] is True
    assert outcome["context"] == snapshots[-1]


@pytest.mark.parametrize("scenario, expected", [
    ("rate_limit", [(18.0, "")]),
    ("rate_limit_bare", [(None, "rate_limit_event without unifiedWindows.seven_day.utilization")]),
    ("success", []),
])
def test_the_streams_weekly_figure_reaches_the_counter_callback(fake_cli, scenario, expected):
    """The on-screen counter's Claude figure comes off the turn's own stream
    (`protocol.week_used_percent`): a fraction there, a percent here, and a
    stream without it is a reason, not silence."""
    run, _, _ = fake_cli
    reported = []
    outcome = run(scenario, on_week_used=lambda used, why: reported.append((used, why)))
    assert outcome["status"] == "completed"
    assert reported == expected


def test_child_environment_keeps_auth_without_nested_session_markers(monkeypatch):
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("CLAUDE_CODE_ENTRYPOINT", "parent")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "test-placeholder-not-a-secret")
    env = protocol.child_environment()
    assert "CLAUDECODE" not in env
    assert "CLAUDE_CODE_ENTRYPOINT" not in env
    assert env["CLAUDE_CODE_OAUTH_TOKEN"] == "test-placeholder-not-a-secret"
    assert env["PYTHONIOENCODING"] == "utf-8"
    assert "CLAUDE_AGENT_REVIEW_GATE" not in env
    assert protocol.child_environment(review=True)["CLAUDE_AGENT_REVIEW_GATE"] == "1"


def test_review_command_ignores_ambient_grants_without_disabling_oauth(
        monkeypatch, tmp_path, review_host):
    monkeypatch.setattr(protocol.shutil, "which", lambda name: "fake-claude-executable")
    agent = {"session_id": str(uuid.uuid4()), "cwd": str(tmp_path),
             "options": {"profile": "review"}}
    argv = protocol.command(agent, resume=False)
    assert argv[argv.index("--session-id") + 1] == agent["session_id"]
    assert argv[argv.index("--permission-mode") + 1] == "dontAsk"
    assert argv[argv.index("--permission-prompts") + 1] == "none"
    assert argv[argv.index("--setting-sources") + 1] == ""
    settings = json.loads(argv[argv.index("--settings") + 1])
    hooks = settings["hooks"]["PreToolUse"]
    assert set(settings) == {"hooks"} and set(settings["hooks"]) == {"PreToolUse"}
    assert len(hooks) == 2 and hooks[0]["matcher"] == "Bash|PowerShell|Monitor"
    assert hooks[1]["matcher"] == "Bash"
    # Bound to the host's gate, resolved under its root, not to $CLAUDE_PROJECT_DIR.
    assert hooks[0]["hooks"] == [{"type": "command", "command":
        f'"{(review_host / "gate/hooks/ask_user_gate.exe").resolve().as_posix()}"'}]
    grants = argv[argv.index("--allowedTools") + 1:argv.index("--setting-sources")]
    assert grants == ["Read", "Glob", "Grep", "Bash(git *)"]
    instructions = argv[argv.index("--append-system-prompt") + 1]
    assert f"git -C {SUBMODULE} show HASH" in instructions
    assert "git diff --no-textconv A B" in instructions
    assert "git grep -n -F 'word' HASH -- path" in instructions
    assert "git -C <directory>" in instructions and "verified checkout" in instructions
    assert "git cat-file blob HASH:path" in instructions
    assert "git blame --no-textconv -L 10,20 HASH -- path" in instructions
    assert "Do not edit files" in instructions
    assert review_git.EXPERIMENT in instructions
    assert "Core test note." in instructions
    assert "--strict-mcp-config" in argv and "--bare" not in argv
    assert "--dangerously-skip-permissions" not in argv
    resumed = protocol.command(agent, resume=True)
    assert resumed[resumed.index("--resume") + 1] == agent["session_id"]
    # A settings file whose hook entry changed is refused, not merged.
    (review_host / "settings.json").write_text(json.dumps({"hooks": {"PreToolUse": []}}))
    with pytest.raises(ValueError, match="no longer contain"):
        protocol.command(agent, resume=False)


@pytest.mark.parametrize(("command", "advice"), [
    ("git ls-tree --name-only HEAD phone/src/", ""),
    ("git ls-tree HEAD sub/module", ""),
    ("git -C sub/module grep -n -E -C30 'push|commit' HEAD -- src", ""),
    ("git grep -F '&&' HEAD -- src", ""),
    ('git grep -F "|" HEAD -- src', ""),
    ("git log --grep=';'", ""),
    ("git grep -F '&&' HEAD && git status", "read-only"),
    ("git show HEAD|more", "read-only"),
    ("git grep -E 'a|b' HEAD | head", "git blame --no-textconv -L 10,20 HASH -- path"),
    (r"git grep -F \||head", "git blame --no-textconv -L 10,20 HASH -- path"),
    ("git status || git log | head", "git blame --no-textconv -L 10,20 HASH -- path"),
    ("git show HEAD:src/file.py | sed -n '10,20p'", "git blame --no-textconv -L 10,20 HASH -- path"),
    ("git -C sub/module show HEAD:src/file.py 2>NUL", "git cat-file blob HASH:path"),
    ("git -C 'a b' show HEAD --stat", ""),
    ("git diff A B -- --output", ""),
    ("git diff A B -- --textconv", ""),
    ("git cat-file blob HEAD:src/file.py", ""),
    ("git blame --no-textconv -L 10,20 HEAD -- src/file.py", ""),
    ("git show HEAD:src/file.py --textconv", "git cat-file blob HASH:path"),
    ("git -C sub/module show HEAD:src/file.py --textconv -L 10,20",
     "git blame --no-textconv -L 10,20 HASH -- path"),
    ("git diff --ext-diff A B", "directly"),
    ("git branch --show-current", ""),
    ("git stash list", ""),
    ("git worktree list --porcelain", ""),
    ("git branch -D topic", "inspect refs"),
    ("git worktree remove slot", "worktree list"),
    ("git stash", "git diff"),
    ("git -C sub/module commit -m x", "author"),
    ("git --no-pager reset --hard", "author"),
    ("git push origin master", "orchestrator"),
    ("git merge topic", "orchestrator"),
    ("git show --output=written HEAD", "directly"),
    ("git grep -O./helper.sh needle", "directly"),
    ("git show HEAD > written", "read-only"),
    ("python build.py", "read-only"),
])
def test_review_bash_hook_only_denies_with_advice(review_host, command, advice):
    reason = _review_hook_reason(command)
    if advice:
        assert advice in reason
    else:
        assert not reason


def _review_hook_reason(command):
    import shlex
    hook = json.loads(protocol.review_settings())["hooks"]["PreToolUse"][1]["hooks"][0]
    result = subprocess.run(shlex.split(hook["command"]), check=True, capture_output=True,
                            text=True, encoding="utf-8",
                            input=json.dumps({"tool_input": {"command": command}}))
    if not result.stdout:
        return ""
    output = json.loads(result.stdout)["hookSpecificOutput"]
    assert output["hookEventName"] == "PreToolUse"
    assert output["permissionDecision"] == "deny"
    return output["permissionDecisionReason"]


@pytest.mark.parametrize("command", [
    "git worktree add ../copy HEAD",
    "git clone . ../copy",
    "git apply fix.patch",
    "git -C sub/module commit -m x",
    "python -m pytest",
])
def test_review_refusal_names_a_separate_copy_for_an_experiment(review_host, command):
    reason = _review_hook_reason(command)
    # The caller reads the hook's advice in the denial summary, uncut.
    row = {"tool_name": "Bash", "tool_input": {"command": command}, "decision_reason_type": "hook",
           "message": f"PreToolUse:Bash hook error: {reason}"}
    for text in (reason, denials.summary([row], profile="review")[-1]):
        assert "describe it in the report" in text
        assert "`--profile configured` in a separate clone or free worktree" in text


@pytest.mark.parametrize("command", [
    "git grep -E 'foo|bar' HEAD && git status",
    r"git grep -E foo\|bar HEAD && git status",
    "git grep -E 'a<b>' HEAD && git status",
    "git status || git log",
])
def test_review_chain_with_literal_operators_does_not_suggest_snapshot_reads(command):
    advice = review_git.reminder(command)
    assert "read-only" in advice
    assert review_git.SNAPSHOT_READS not in advice


def test_review_refuses_to_start_without_compiled_gate(monkeypatch, review_host):
    original = Path.is_file
    monkeypatch.setattr(Path, "is_file", lambda path: False if path.name == "ask_user_gate.exe"
                        else original(path))
    with pytest.raises(FileNotFoundError, match="Review gate is missing"):
        protocol.verify_review_gate()


def test_review_turn_fails_before_launch_when_gate_is_missing(fake_cli, monkeypatch):
    run, root, agent = fake_cli
    agent["options"]["profile"] = "review"

    def missing_gate():
        raise FileNotFoundError("Review gate is missing")

    monkeypatch.setattr(protocol, "verify_review_gate", missing_gate)
    outcome = run()
    assert outcome["status"] == "failed"
    assert "Review gate is missing" in outcome["error"]
    assert not (root / "received.json").exists()


def test_review_profile_briefs_the_codex_reviewer_answer_contract(monkeypatch, review_host):
    """Both wrappers' reviews of one commit are merged before one fixer, so the
    review profile carries codex_agent's reviewer skeleton verbatim — the one
    that asks for missed siblings, a verdict and per-question coverage."""
    from llm_agents.answer_contract import REVIEWER_BRIEFING
    monkeypatch.setattr(protocol.shutil, "which", lambda name: "fake-claude-executable")
    agent = {"session_id": str(uuid.uuid4()), "options": {"profile": "review"}}
    argv = protocol.command(agent, resume=False)
    told = argv[argv.index("--append-system-prompt") + 1]
    assert told.endswith(REVIEWER_BRIEFING)
    headings = [line for line in told.splitlines() if line.startswith("## ")]
    assert headings == ["## Findings", "## Missed siblings", "## Verdict", "## Coverage"]
    assert "blocker / should / nit" in told
    # The shared briefing allows a requested gate; this profile's tools cannot run one.
    assert "report a gate the task asks you to run as not run" in told
    configured = protocol.command(agent | {"options": {"profile": "configured"}}, resume=False)
    assert "--append-system-prompt" not in configured
    # Local rules decide, and nobody is asked: no grant, settings or hook of ours.
    assert configured[configured.index("--permission-mode") + 1] == "dontAsk"
    assert configured[configured.index("--permission-prompts") + 1] == "none"
    assert not {"--tools", "--allowedTools", "--setting-sources", "--settings"} & set(configured)


JOB_OWNER = r'''
import json
import os
from pathlib import Path
import subprocess
import sys

if sys.argv[1] == "grandchild":
    print(json.dumps({"grandchild": os.getpid()}), flush=True)
    sys.stdin.readline()
elif sys.argv[1] == "child":
    grandchild = subprocess.Popen(
        [sys.executable, __file__, "grandchild"], stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, text=True, creationflags=subprocess.CREATE_NO_WINDOW)
    ready = json.loads(grandchild.stdout.readline())
    ready["child"] = os.getpid()
    print(json.dumps(ready), flush=True)
    sys.stdin.readline()
else:
    sys.path.insert(0, sys.argv[2])
    from llm_agents.child_job import ChildJob
    job = ChildJob()
    child = job.start(
        [sys.executable, __file__, "child"], stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, text=True, creationflags=subprocess.CREATE_NO_WINDOW)
    print(child.stdout.readline().strip(), flush=True)
    sys.stdin.readline()
'''


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Object lifetime contract")
def test_owner_crash_kills_assigned_child_and_grandchild(tmp_path):
    """Prove OS handle cleanup works when no Python finally block can run."""
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    helper = tmp_path / "job_owner.py"
    helper.write_text(JOB_OWNER, encoding="utf-8")
    owner = subprocess.Popen(
        [DIRECT_PYTHON, str(helper), "owner", str(Path(__file__).resolve().parents[2] / "src")],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", creationflags=subprocess.CREATE_NO_WINDOW)
    handles = []
    try:
        # Both descendants send readiness through pipes. The child runs only
        # once it is in the job (`ChildJob.start`), so this covers inherited membership.
        line = owner.stdout.readline()
        assert line, owner.stderr.read()
        ready = json.loads(line)
        for key in ("child", "grandchild"):
            handle = kernel.OpenProcess(0x100000 | 0x0001, False, ready[key])
            assert handle, ctypes.WinError(ctypes.get_last_error())
            handles.append(handle)
            assert kernel.WaitForSingleObject(handle, 0) == 258
        started = time.monotonic()
        owner.kill()  # TerminateProcess skips ChildJob.close and all finally blocks.
        owner.wait()
        for handle in handles:
            # 0.0053 s measured 2026-09-08 for both exits; allow 10 s per handle.
            assert kernel.WaitForSingleObject(handle, 10_000) == 0
        print(f"Owner crash killed child and grandchild in {time.monotonic() - started:.4f}s")
    finally:
        if owner.poll() is None:
            owner.kill()
        owner.wait()
        for handle in handles:
            if kernel.WaitForSingleObject(handle, 0) == 258:
                kernel.TerminateProcess(handle, 1)
            kernel.CloseHandle(handle)
        for stream in (owner.stdin, owner.stdout, owner.stderr):
            stream.close()
