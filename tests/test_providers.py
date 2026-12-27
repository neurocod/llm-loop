import io
import json
import os
import subprocess
import sys
import threading
import time

import pytest

from llm_loop import (appserver, codex_usage, compactline, console, ctrlc, cyclecore,
                      limits, parallel, procend, providers, statusline, streamrender,
                      textwidth, win_job, wire)
from llm_loop.agentwork import AgentCommand, Driver
from llm_loop.providers import (build_agent_argv, provider_spec,
                                   runtime_argv, start_agent_process,
                                   usage_source_for)

from _fakeproc import JsonLinesProcess
from _runfixtures import isolated_run


@pytest.fixture(autouse=True)
def _isolated_run(tmp_path, monkeypatch):
    with isolated_run(monkeypatch, tmp_path):
        yield


@pytest.fixture
def no_live_messages(_isolated_run):
    """The pre-operator-notes transport: prompt in argv, stdin inherited.
    Put back by `isolated_run`, which is why it is requested first."""
    providers.set_live_messages(False)


def test_claude_argv_keeps_existing_contract(no_live_messages):
    argv = build_agent_argv(AgentCommand("work", "opus"), "claude", "/repo")
    assert argv[:5] == ["claude", "-p", "work", "--model", "opus"]
    assert "--output-format" in argv
    assert "stream-json" in argv
    assert "--input-format" not in argv


def test_codex_argv_uses_the_steerable_app_server():
    argv = build_agent_argv(AgentCommand("work", "gpt-test"), "codex", "/repo")
    assert argv == ["codex", "app-server", "--stdio"]
    assert argv.model == "gpt-test"
    assert argv.sandbox_mode == ""
    assert "work" not in argv


def test_codex_argv_can_select_a_workflow_specific_sandbox():
    command = AgentCommand("work", "gpt-test",
                           sandbox_mode="danger-full-access")
    argv = build_agent_argv(command, "codex", "/repo")

    assert argv == ["codex", "app-server", "--stdio"]
    assert argv.sandbox_mode == "danger-full-access"


def test_codex_no_live_messages_keeps_the_app_server(
        no_live_messages):
    argv = build_agent_argv(AgentCommand("work", "gpt-test"), "codex", "/repo")

    assert argv == ["codex", "app-server", "--stdio"]
    assert argv.model == "gpt-test"


def test_codex_app_server_thread_policy_matches_the_exec_policy():
    automatic = wire.codex_app_thread_start(1, "/repo", "gpt-test", "")
    explicit = wire.codex_app_thread_start(
        1, "/repo", "gpt-test", "danger-full-access")

    assert automatic["params"]["sandbox"] == "workspace-write"
    assert automatic["params"]["approvalPolicy"] == "on-request"
    assert automatic["params"]["approvalsReviewer"] == "auto_review"
    assert explicit["params"]["sandbox"] == "danger-full-access"
    assert explicit["params"]["approvalPolicy"] == "never"
    assert explicit["params"]["approvalsReviewer"] is None


def test_unknown_provider_is_rejected():
    with pytest.raises(ValueError, match="Unknown LLM provider"):
        provider_spec("gemini")


def test_codex_weekly_only_window_is_not_misclassified_as_a_session():
    snapshot = codex_usage.parse_rate_limits({"rateLimits": {
        "primary": {
            "usedPercent": 16,
            "windowDurationMins": 7 * 24 * 60,
            "resetsAt": 1787231258,
        },
        "secondary": None,
    }})
    assert snapshot.session.percent is None
    assert snapshot.week_all.percent == 16
    assert snapshot.week_all.reset_ts == 1787231258
    assert snapshot.summary_lines[0].startswith(
        "Current week (all models): 16% used")


def test_codex_short_and_long_windows_map_to_both_policy_slots():
    snapshot = codex_usage.parse_rate_limits({"rateLimits": {
        "primary": {
            "usedPercent": 40,
            "windowDurationMins": 300,
            "resetsAt": 1000,
        },
        "secondary": {
            "usedPercent": 80,
            "windowDurationMins": 10080,
            "resetsAt": 2000,
        },
    }})
    assert snapshot.session.percent == 40
    assert snapshot.session.reset_ts == 1000
    assert snapshot.week_all.percent == 80
    assert snapshot.week_all.reset_ts == 2000


def test_codex_reached_window_is_treated_as_full():
    snapshot = codex_usage.parse_rate_limits({"rateLimits": {
        "primary": {"usedPercent": 42, "windowDurationMins": 300},
        "rateLimitReachedType": "primary",
    }})
    assert snapshot.session.percent == 100


def test_codex_default_policy_watches_session_and_week():
    policy = limits.default_policy("codex")
    assert [rule.label for rule in policy.rules] == [
        "Current session", "Current week (all models)"]


class _FakeAppServer(JsonLinesProcess):
    """A stand-in that runs until the client ends it."""

    returncode = None

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = -15

    def kill(self):
        self.returncode = -9

    def wait(self, timeout=None):
        if self.returncode is None:
            self.returncode = 0
        return self.returncode


def test_codex_usage_source_uses_app_server_and_caches(monkeypatch):
    created = []

    def fake_popen(argv, **kwargs):
        proc = _FakeAppServer(
            {"id": 0, "result": {"userAgent": "test"}},
            {"id": 1, "result": {"rateLimits": {
                "primary": {"usedPercent": 16,
                            "windowDurationMins": 10080,
                            "resetsAt": time.time() + 86400},
                "secondary": None,
            }}},
        )
        created.append((argv, proc))
        return proc

    # A program that exists: before Python 3.11 off Windows `procend` looks for
    # it before the launch, and there a launcher stands in front of it.
    monkeypatch.setattr(codex_usage.shutil, "which", lambda name: sys.executable)
    monkeypatch.setattr(codex_usage.subprocess, "Popen", fake_popen)
    source = codex_usage.CodexUsageSource()
    assert source.get_usage().week_all.percent == 16
    assert source.get_usage().week_all.percent == 16
    assert len(created) == 1
    argv, proc = created[0]
    assert argv[-2:] == [sys.executable, "app-server"]
    methods = [message["method"] for message in proc.sent()]
    assert methods == ["initialize", "initialized", "account/rateLimits/read"]


def test_codex_provider_constructs_its_own_usage_source():
    assert isinstance(usage_source_for("codex"), codex_usage.CodexUsageSource)


def test_runtime_argv_resolves_windows_command_shim(monkeypatch):
    monkeypatch.setattr("llm_loop.providers.shutil.which",
                        lambda executable: "C:/npm/codex.CMD")
    assert runtime_argv(["codex", "app-server", "--stdio"], "codex") == [
        "C:/npm/codex.CMD", "app-server", "--stdio"]


class _PromptSink:
    def __init__(self):
        self.text = ""
        self.closed = False

    def write(self, value):
        self.text += value
        return len(value)

    def flush(self):
        pass

    def close(self):
        self.closed = True


class _FakeAgentProcess:
    def __init__(self, has_stdin=True, stdout="", returncode=0):
        self.stdin = _PromptSink() if has_stdin else None
        self.stdout = io.StringIO(stdout)
        self.returncode = returncode

    def wait(self, timeout=None):
        return self.returncode

    def poll(self):
        # Always "already exited": this fake's stdout is a fixed string, so it
        # models a process whose stream has ended, never one still running.
        # Both runners ask before reaping (see `providers.reap_agent_process`),
        # and a fake that answered None would have the reaper signalling a pid
        # nobody owns.
        return self.returncode


def test_codex_process_starts_an_app_server_thread_and_turn(monkeypatch):
    created = []

    def fake_popen(argv, **kwargs):
        replies = "".join(json.dumps(message) + "\n" for message in [
            {"id": 0, "result": {"userAgent": "test"}},
            {"id": 1, "result": {"thread": {"id": "thread-1"}}},
            {"id": 2, "result": {"turn": {"id": "turn-1"}}},
        ])
        proc = _FakeAgentProcess(
            has_stdin=kwargs.get("stdin") is subprocess.PIPE, stdout=replies)
        created.append((argv, kwargs, proc))
        return proc

    monkeypatch.setattr(providers.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(providers.shutil, "which", lambda name: sys.executable)
    prompt = "x" * 50_000

    command = AgentCommand(prompt, "gpt-test")
    proc = start_agent_process(
        build_agent_argv(command, "codex", "/repo"),
        "codex", prompt, "/repo")

    argv, kwargs, raw_proc = created[0]
    assert argv[-3:] == [sys.executable, "app-server", "--stdio"]
    assert kwargs["stdin"] is subprocess.PIPE
    assert kwargs.get("creationflags", 0) == _OWN_CONSOLE_IN_A_JOB
    requests = [json.loads(line) for line in raw_proc.stdin.text.splitlines()]
    assert [request["method"] for request in requests] == [
        "initialize", "initialized", "thread/start", "turn/start"]
    assert requests[2]["params"]["model"] == "gpt-test"
    assert requests[3]["params"]["input"][0]["text"] == prompt
    assert not raw_proc.stdin.closed
    proc.stdin.close()
    assert raw_proc.stdin.closed


def test_codex_process_bills_nested_agents_but_streams_only_the_root_turn():
    """A sub-agent's answer, completion and error never reach the stream —
    its `turn/completed` would end the job with the child's answer — but its
    tokens are the job's cost: the turn's usage sums every thread's `total`.
    Its `last` is not the root's window, so the context reading stays root's."""
    def notification(method, thread_id, turn_id, **params):
        return {
            "method": method,
            "params": {"threadId": thread_id, "turnId": turn_id, **params},
        }

    messages = [
        notification("thread/tokenUsage/updated", "child-thread", "child-turn",
                     tokenUsage={"total": {"inputTokens": 900,
                                           "cachedInputTokens": 800,
                                           "outputTokens": 70},
                                 "last": {"inputTokens": 300}}),
        # A thread's `total` is cumulative: its next reading replaces it.
        notification("thread/tokenUsage/updated", "child-thread", "child-turn",
                     tokenUsage={"total": {"inputTokens": 1000,
                                           "cachedInputTokens": 850,
                                           "outputTokens": 80},
                                 "last": {"inputTokens": 100}}),
        notification("item/completed", "child-thread", "child-turn",
                     item={"id": "child-message", "type": "agentMessage",
                           "text": "child finished"}, completedAtMs=1),
        {"method": "turn/completed",
         "params": {"threadId": "child-thread",
                    "turn": {"id": "child-turn", "items": [],
                             "status": "completed"}}},
        notification("error", "child-thread", "child-turn",
                     error={"message": "child failed"}, willRetry=False),
        {"method": "turn/completed",
         "params": {"threadId": "child-thread",
                    "turn": {"id": "child-turn", "items": [],
                             "status": "failed",
                             "error": {"message": "child failed"}}}},
        {"method": "turn/completed",
         "params": {"threadId": "root-thread",
                    "turn": {"id": "other-root-turn", "items": [],
                             "status": "completed"}}},
        {"method": "turn/completed",
         "params": {"threadId": "root-thread",
                    "turn": {"items": [], "status": "completed"}}},
        notification("thread/tokenUsage/updated", "root-thread", "root-turn",
                     tokenUsage={"total": {"inputTokens": 9,
                                           "cachedInputTokens": 8,
                                           "outputTokens": 7},
                                 "last": {"inputTokens": 5}}),
        notification("item/completed", "root-thread", "root-turn",
                     item={"id": "root-message", "type": "agentMessage",
                           "text": "root finished"}, completedAtMs=2),
        {"method": "turn/completed",
         "params": {"threadId": "root-thread",
                    "turn": {"id": "root-turn", "items": [],
                             "status": "completed"}}},
    ]
    raw = _FakeAgentProcess(
        stdout=_app_server_stream(*messages))
    proc = providers._CodexAppProcess(
        appserver.Connection(raw), [], thread_id="root-thread", turn_id="root-turn")

    context = next(proc.stdout)
    item = next(proc.stdout)
    completed = next(proc.stdout)

    assert context["type"] == "thread.token_usage.updated"
    assert context["tokenUsage"]["last"]["inputTokens"] == 5
    assert item["type"] == "item.completed"
    assert item["item"]["text"] == "root finished"
    assert completed == {
        "type": "turn.completed",
        "usage": {"input_tokens": 1009, "cached_input_tokens": 858,
                  "output_tokens": 87},
    }


def _app_server_stream(*items):
    """App-server stdout: dicts become JSON lines, strings stay as written."""
    return JsonLinesProcess(*items).stdout.getvalue()


_ROOT_MESSAGE = {"method": "item/completed", "params": {
    "threadId": "root", "turnId": "turn", "completedAtMs": 1,
    "item": {"id": "m", "type": "agentMessage", "text": "корень готов"}}}


def test_codex_app_events_arrive_as_objects_and_diagnostics_as_lines():
    """No dumps/loads round trip between the provider and its renderers."""
    raw = _FakeAgentProcess(stdout=_app_server_stream(
        "npm warn deprecated\n", "[1]\n", _ROOT_MESSAGE))
    proc = providers._CodexAppProcess(appserver.Connection(raw), [], "root", "turn")

    assert next(proc.stdout) == "npm warn deprecated\n"
    assert next(proc.stdout) == "[1]\n"
    event = next(proc.stdout)
    assert isinstance(event, dict)
    assert event["type"] == "item.completed"
    assert event["item"]["text"] == "корень готов"


def test_one_decoder_splits_stream_items_into_events_and_diagnostics():
    """Both renderers read `dict | str` items through `wire.decode_stream_item`."""
    ev = {"type": "turn.completed"}
    assert wire.decode_stream_item(ev) == (ev, None)
    assert wire.decode_stream_item('{"type": "x"}\n') == (
        {"type": "x"}, '{"type": "x"}')
    assert wire.decode_stream_item("\n") == (None, None)
    assert wire.decode_stream_item("npm warn\n") == (None, "npm warn")
    assert wire.decode_stream_item("[1]\n") == (None, "[1]")
    assert wire.decode_stream_item("42\n") == (None, "42")


@pytest.mark.parametrize("runner", ["sequential", "parallel"])
def test_a_json_non_object_is_a_diagnostic_in_both_renderers(
        monkeypatch, capsys, runner):
    """Printed live by one renderer, kept in the failure tail by the other."""
    raw = _FakeAgentProcess(returncode=1, stdout=_app_server_stream(
        "[1, 2, 3]\n", _ROOT_MESSAGE))
    proc = providers._CodexAppProcess(appserver.Connection(raw), [], "root", "turn")
    monkeypatch.setattr(streamrender, "start_agent_process", lambda *a: proc)
    monkeypatch.setattr(parallel, "start_agent_process", lambda *a: proc)

    if runner == "parallel":
        parallel.run_job(1, AgentCommand("p", "gpt-test", "j", "codex"))
    else:
        streamrender.run_agent_streaming(["codex"], "codex", raw=False)

    assert "[1, 2, 3]" in capsys.readouterr().out


@pytest.mark.parametrize("runner", ["sequential", "raw", "parallel"])
def test_both_renderers_take_codex_app_events_as_objects(
        monkeypatch, capsys, runner):
    """The object path keeps diagnostics, raw JSONL and the outcome alike."""
    raw = _FakeAgentProcess(returncode=1, stdout=_app_server_stream(
        "provider said: boom\n", _ROOT_MESSAGE))
    proc = providers._CodexAppProcess(appserver.Connection(raw), [], "root", "turn")
    monkeypatch.setattr(streamrender, "start_agent_process", lambda *a: proc)
    monkeypatch.setattr(parallel, "start_agent_process", lambda *a: proc)

    if runner == "parallel":
        rc, _, _ = parallel.run_job(
            1, AgentCommand("p", "gpt-test", "j", "codex"))
    else:
        rc = streamrender.run_agent_streaming(
            ["codex"], "codex", raw=runner == "raw")

    out = capsys.readouterr().out
    assert rc == 1
    # Printed live by the sequential renderer, kept as the failure tail by the
    # parallel one — either way the diagnostic reaches the screen.
    assert "provider said: boom" in out
    if runner == "raw":
        # Normalized, ASCII-escaped JSONL — what the old string tract printed.
        events = [json.loads(ln) for ln in out.splitlines()
                  if ln.startswith("{")]
        assert [ev["item"]["text"] for ev in events] == ["корень готов"]
        assert "корень" not in out
    else:
        assert "корень готов" in out


def test_codex_no_live_process_closes_stdin_after_the_turn(
        monkeypatch, no_live_messages):
    # Historical exec fallback: disabling notes must now retain the control
    # channel until the provider has waited for children and the follow-up.
    created = []

    def fake_popen(argv, **kwargs):
        proc = _FakeAgentProcess(has_stdin=True, stdout=_app_server_stream(
            {"id": 0, "result": {}},
            {"id": 1, "result": {"thread": {"id": "root"}}},
            {"id": 2, "result": {"turn": {"id": "turn"}}},
            {"method": "turn/completed", "params": {
                "threadId": "root", "turn": {"id": "turn", "status": "completed"}}},
        ))
        created.append((argv, proc))
        return proc

    monkeypatch.setattr(providers.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(providers.shutil, "which", lambda name: sys.executable)
    argv = build_agent_argv(AgentCommand("work", "gpt-test"), "codex", "/repo")

    proc = start_agent_process(argv, "codex", "work", "/repo")

    assert created[0][0][-1] == "--stdio"
    assert not proc.stdin.closed
    assert list(proc.stdout)[-1]["type"] == "turn.completed"
    assert proc.stdin.closed


def test_claude_process_keeps_prompt_out_of_stdin(monkeypatch, no_live_messages):
    created = []

    def fake_popen(argv, **kwargs):
        proc = _FakeAgentProcess(has_stdin=False)
        created.append((argv, kwargs, proc))
        return proc

    monkeypatch.setattr(providers.subprocess, "Popen", fake_popen)
    argv = ["claude", "-p", "work", "--output-format", "stream-json"]

    proc = start_agent_process(argv, "claude", "work", "/repo")

    launched, kwargs, _ = created[0]
    assert launched[1:] == argv[1:]
    assert "stdin" not in kwargs
    assert proc.stdin is None
    assert kwargs.get("creationflags", 0) == _OWN_CONSOLE_IN_A_JOB


# What keeps a provider off the runner's console, whose one input queue the CLI
# would otherwise read keys from (`providers._console_isolation`).
_OWN_CONSOLE = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
# ... started suspended, so that it is in its job before it runs
# (`procend.start_tree`).
_OWN_CONSOLE_IN_A_JOB = _OWN_CONSOLE | (win_job.CREATE_SUSPENDED if os.name == "nt" else 0)


def test_sequential_codex_runner_forwards_prompt_to_stdin_transport(monkeypatch):
    calls = []

    def fake_start(argv, provider, prompt, project_dir):
        calls.append((argv, provider, prompt, project_dir))
        return _FakeAgentProcess(has_stdin=False)

    monkeypatch.setattr(streamrender, "start_agent_process", fake_start)

    assert streamrender.run_agent_streaming(
        ["codex", "app-server", "--stdio"], "codex", False,
        prompt="sequential prompt",
    ) == 0
    assert calls[0][1:3] == ("codex", "sequential prompt")


def test_parallel_codex_runner_forwards_prompt_to_stdin_transport(monkeypatch):
    calls = []

    def fake_start(argv, provider, prompt, project_dir):
        calls.append((argv, provider, prompt, project_dir))
        return _FakeAgentProcess(has_stdin=False)

    monkeypatch.setattr(parallel, "start_agent_process", fake_start)
    command = AgentCommand("parallel prompt", "gpt-test", "job", "codex")

    assert parallel.run_job(1, command)[0] == 0
    assert calls[0][0][-1] == "--stdio"
    assert calls[0][1:3] == ("codex", "parallel prompt")


def test_parallel_job_tag_remains_visible_in_rich_markup():
    rich_markup = pytest.importorskip("rich.markup")
    plain, markup = parallel._job_tag(3)

    assert rich_markup.render(markup).plain == plain


@pytest.mark.parametrize("shape,args", [
    ("line", ("$ grep '[job 3]' *.md",)),
    ("tool", ("Grep", "[job 3] in products")),
])
def test_a_bracket_in_a_worker_line_reaches_the_screen(monkeypatch, shape, args):
    """rich reads '[' as the start of a style tag and drops what follows it
    without complaining, so the screen quietly lost text the log still had."""
    rich_markup = pytest.importorskip("rich.markup")
    printed = []
    monkeypatch.setattr(parallel, "print_markup",
                        lambda plain, markup: printed.append((plain, markup)))

    getattr(parallel.job_lines(3), shape)(*args)

    plain, markup = printed[0]
    assert "[job 3]" in plain                     # twice: the tag and the text
    assert rich_markup.render(markup).plain == plain


@pytest.mark.parametrize("line", ["0", "null", "true", '"text"', "[]", "[1]"])
def test_sequential_runner_treats_non_object_json_as_diagnostic(
        monkeypatch, capsys, line):
    monkeypatch.setattr(
        streamrender, "start_agent_process",
        lambda *args: _FakeAgentProcess(has_stdin=False, stdout=f"{line}\n"),
    )

    assert streamrender.run_agent_streaming(
        ["codex", "app-server", "--stdio"], "codex", False,
    ) == 0
    assert capsys.readouterr().out.strip() == line


@pytest.mark.parametrize("line", ["0", "null", "true", '"text"', "[]", "[1]"])
def test_parallel_runner_ignores_non_object_json(monkeypatch, line):
    monkeypatch.setattr(
        parallel, "start_agent_process",
        lambda *args: _FakeAgentProcess(has_stdin=False, stdout=f"{line}\n"),
    )

    command = AgentCommand("parallel prompt", "gpt-test", "job", "codex")
    assert parallel.run_job(1, command) == (0, None, None)


# Both lines as the CLI writes them (shape measured 2026-09-22), trimmed.
_CLAUDE_MODEL_STREAM = "".join(json.dumps(ev) + "\n" for ev in [
    {"type": "system", "subtype": "init", "model": "claude-opus-5-5"},
    {"type": "result", "subtype": "success", "is_error": False,
     "total_cost_usd": 0.01, "duration_ms": 1000,
     "modelUsage": {"claude-opus-5-5": {"contextWindow": 1000000}}},
])


@pytest.mark.parametrize("runner", ["sequential", "parallel"])
def test_both_renderers_tell_the_bound_job_what_the_cli_runs(
        monkeypatch, no_live_messages, capsys, status_row, runner):
    """The init and result events reach the row the caller bound — through the
    real stream loop of each runner, not a stub of it."""
    def fake_start(*args):
        return _FakeAgentProcess(has_stdin=False, stdout=_CLAUDE_MODEL_STREAM)

    job = status_row("opus")
    with statusline.describing(job):
        if runner == "sequential":
            monkeypatch.setattr(streamrender, "start_agent_process", fake_start)
            assert streamrender.run_agent_streaming(["claude"], "claude",
                                                    raw=True) == 0
        else:
            monkeypatch.setattr(parallel, "start_agent_process", fake_start)
            assert parallel.run_job(1, AgentCommand("p", "opus", "j"))[0] == 0

    assert job.snapshot().model_label() == "claude-opus-5-5 · 1M"


@pytest.mark.parametrize("runner", ["sequential", "raw", "parallel"])
def test_claude_context_reaches_status_while_streaming(monkeypatch, status_row,
                                                       runner):
    job = status_row("opus")

    def source():
        yield json.dumps({"type": "stream_event", "event": {
            "type": "message_start", "message": {
                "model": "claude-opus-5-5", "usage": {"input_tokens": 2,
                    "cache_creation_input_tokens": 8246,
                    "cache_read_input_tokens": 32160}}}}) + "\n"
        assert job.snapshot().context_label() == "ctx 40k"
        yield _CLAUDE_MODEL_STREAM.splitlines(keepends=True)[1]
        assert job.snapshot().context_label() == "ctx 40k/1M (4%)"

    proc = _FakeAgentProcess(has_stdin=False)
    proc.stdout = source()
    monkeypatch.setattr(streamrender, "start_agent_process", lambda *a: proc)
    monkeypatch.setattr(parallel, "start_agent_process", lambda *a: proc)
    with statusline.describing(job):
        if runner == "parallel":
            assert parallel.run_job(1, AgentCommand("p", "opus", "j"))[0] == 0
        else:
            assert streamrender.run_agent_streaming(
                ["claude"], "claude", raw=runner == "raw") == 0


@pytest.mark.parametrize("runner", ["sequential", "raw", "parallel"])
def test_codex_context_reaches_status_before_turn_ends(monkeypatch, status_row,
                                                      runner):
    """Exercise app-server normalization and both real stream readers."""
    job = status_row("gpt-test")

    def usage(tokens, thread="root", turn="turn"):
        return json.dumps({"method": "thread/tokenUsage/updated", "params": {
            "threadId": thread, "turnId": turn,
            "tokenUsage": {"last": {"totalTokens": tokens},
                           "total": {"totalTokens": 9_000_000},
                           "modelContextWindow": 258_400}}}) + "\n"

    # The source runs on the connection's pump thread, which reads ahead of
    # the renderer: each check first waits for the renderer to ask for the
    # NEXT item (`_Lockstep`), so everything before it has been rendered.
    # A failed check is recorded, not raised — raised there it would only
    # end the pump thread.
    failures = []
    started = threading.Event()
    holder = []

    def check(asked, label, actual, expected):
        if not holder[0].until_asked(asked):
            failures.append(f"{label}: the renderer never asked for item "
                            f"{asked} (asked {holder[0].asked})")
            return
        if actual() != expected:
            failures.append(f"{label}: {actual()!r} != {expected!r}")

    def source():
        if not started.wait(_LOCKSTEP_WAIT_S):
            failures.append("the source was never released (holder unset)")
        yield usage(88_764)
        check(2, "root reading", lambda: job.snapshot().context_label(),
              "ctx 88k/258k (34%)")
        yield usage(240_000, thread="child", turn="child-turn")
        yield usage(240_000, turn="old-turn")
        check(4, "foreign readings", lambda: job.snapshot().context_tokens,
              88_764)
        yield usage(20_000)
        check(5, "next root reading", lambda: job.snapshot().context_label(),
              "ctx 20k/258k (8%)")
        yield json.dumps({"method": "turn/completed", "params": {
            "threadId": "root", "turn": {"id": "turn", "status": "completed"}
        }}) + "\n"

    raw = _FakeAgentProcess(has_stdin=True)
    raw.stdout = source()
    holder.append(_Lockstep(raw))
    started.set()
    proc = providers._CodexAppProcess(holder[0], [], "root", "turn")
    monkeypatch.setattr(streamrender, "start_agent_process", lambda *a: proc)
    monkeypatch.setattr(parallel, "start_agent_process", lambda *a: proc)
    with statusline.describing(job):
        if runner == "parallel":
            assert parallel.run_job(
                1, AgentCommand("p", "gpt-test", "j", "codex"))[0] == 0
        else:
            assert streamrender.run_agent_streaming(
                ["codex"], "codex", raw=runner == "raw") == 0
    assert failures == []
    assert holder[0].asked >= 5, "the source was not read to its end"


# The bound on each lockstep wait. The renderer handles an item in
# milliseconds; this only bounds a loaded machine, and a miss is recorded as a
# failure, never hung on. 20 s: the repo's fallback max(T + 10 s, 2T) over the
# former unmeasured 10 s.
_LOCKSTEP_WAIT_S = 20.0


class _Lockstep(appserver.Connection):
    """A connection that counts the reader's requests for an item."""

    def __init__(self, proc):
        self.asked = 0
        self._asked = threading.Condition()
        super().__init__(proc)

    def take(self, deadline, what):
        with self._asked:
            self.asked += 1
            self._asked.notify_all()
        return super().take(deadline, what)

    def until_asked(self, count) -> bool:
        """Whether the reader asked for `count` items within the bound."""
        with self._asked:
            return self._asked.wait_for(lambda: self.asked >= count,
                                        timeout=_LOCKSTEP_WAIT_S)


@pytest.mark.parametrize("tokens,window,expected", [
    (0, 1000, "ctx 0/1k (0%)"),
    (1234, None, "ctx 1k"),
    (1234, 0, "ctx 1k"),
    (1234, True, "ctx 1k"),
    (None, None, ""),
    (None, 1000, ""),
    (-1, None, ""),
    ("1234", None, ""),
    (True, None, ""),
])
def test_codex_context_unknowns_and_reset(status_row, tokens, window, expected):
    job = status_row("gpt-test")
    job.observe_codex_event({"type": "thread.token_usage.updated", "tokenUsage": {
        "last": {"totalTokens": 500}, "modelContextWindow": 1000}})
    assert job.snapshot().context_label() == "ctx 500/1k (50%)"
    event = {"type": "thread.token_usage.updated", "tokenUsage": {
        "last": {"totalTokens": tokens}, "modelContextWindow": window}}
    job.observe_codex_event(event)
    assert job.snapshot().context_label() == expected
    job.start(model="next")
    assert job.snapshot().model_label() == "next"
    assert job.snapshot().context_label() == ""
    job.observe_codex_event(event)
    job.select("other")
    assert job.snapshot().model_label() == "other"
    assert job.snapshot().context_label() == ""


def test_codex_context_survives_incomplete_readings_in_one_thread(status_row):
    job = status_row("gpt-test")

    def report(usage):
        job.observe_codex_event({"type": "thread.token_usage.updated", "tokenUsage": usage})

    start = {"type": "thread.started", "thread_id": "first"}
    job.observe_codex_event(start)
    report({"last": {"totalTokens": 500}, "modelContextWindow": 1000})
    job.observe_codex_event(start)
    for empty in (None, {}, {"total": {"inputTokens": 23}},
                  {"last": {}, "modelContextWindow": 2000}, {"last": {"inputTokens": 1}}):
        report(empty)
        assert job.snapshot().context_label() == "ctx 500/1k (50%)"
    report({"last": {"totalTokens": 0}})
    assert job.snapshot().context_label() == "ctx 0"
    job.observe_codex_event({**start, "thread_id": "second"})
    report(None)
    assert job.snapshot().context_label() == ""


def test_exec_cumulative_usage_is_not_displayed_as_context(status_row):
    job = status_row("gpt-test")
    job.observe_codex_event({"type": "turn.completed", "usage": {
        "input_tokens": 9_000_000, "output_tokens": 1234}})
    assert job.snapshot().model_label() == "gpt-test"
    assert job.snapshot().context_label() == ""


# --- the sequential runner owes its child an ending too --------------------------

# The fake provider writes one line and then simply stays alive. Long enough
# that "still running when the runner returned" cannot be a race with a child
# about to exit by itself — the question this pin asks is whether anything
# ENDED it.
_ORPHAN_LIFETIME_S = 120

# The text of that line. A non-JSON line is printed straight through by
# `run_agent_streaming`, so this is what lets the stub stdout fail on the ONE
# write that happens with a child process running.
_KILLS_THE_WRITER = "boom"

_FAKE_PROVIDER_SRC = (
    "import sys, time\n"
    "sys.stdout.write(%r)\n"
    "sys.stdout.flush()\n"
    "time.sleep(%d)\n"
) % (_KILLS_THE_WRITER + "\n", _ORPHAN_LIFETIME_S)

# How long a child gets to be dead once the runner has returned. The reaping is
# synchronous inside `run_agent_streaming`, so a healthy call has already
# collected it and this bound is never approached; it is here so the FAILING
# case reports an orphan instead of blocking for `_ORPHAN_LIFETIME_S`.
REAP_WAIT_S = 5.0


class _StdoutThatDies:
    """A terminal that goes away mid-line, as a closed pipe does."""

    def write(self, text):
        if _KILLS_THE_WRITER in text:
            raise BrokenPipeError("the terminal went away mid-line")
        return len(text)

    def flush(self):
        pass


def _outlived_the_runner(proc, timeout=REAP_WAIT_S) -> bool:
    """Is `proc` still running `timeout` after the call that started it returned?

    Always leaves the child dead: a pin that fails must not also leak the very
    process it is complaining about into the rest of the suite.
    """
    try:
        proc.wait(timeout=timeout)
        return False
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=REAP_WAIT_S)
        return True


def test_a_dying_sequential_turn_does_not_leave_the_provider_running(monkeypatch):
    """`run_agent_streaming` that raises must not walk away from a live child.

    Its `proc.wait()` is the only reaping exit, and every write to the terminal
    sits above it — the sequential runner used to guard only `KeyboardInterrupt`,
    and even that guard called `proc.terminate()`, which on Windows aims at the
    npm `.cmd` shim and leaves the CLI (a grandchild) running.

    A real subprocess rather than a stub, because the defect is exactly the
    thing a stub does not have — an OS process that outlives the function that
    started it.
    """
    children = []

    def fake_provider(argv, provider, prompt, project_dir):
        proc = subprocess.Popen(
            [sys.executable, "-c", _FAKE_PROVIDER_SRC],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", bufsize=1)
        children.append(proc)
        return proc

    monkeypatch.setattr(streamrender, "start_agent_process", fake_provider)
    monkeypatch.setattr(sys, "stdout", _StdoutThatDies())

    with pytest.raises(BrokenPipeError):
        streamrender.run_agent_streaming(
            ["codex", "app-server", "--stdio"], "codex", False)

    assert children, "the fake provider was never started — the pin proved nothing"
    assert not _outlived_the_runner(children[0]), \
        "run_agent_streaming unwound past a live provider child: orphaned, not reaped"


def test_a_failed_prompt_handover_does_not_leave_the_provider_running(monkeypatch):
    """The one stretch neither runner's `finally` can cover.

    Both runners guard from `start_agent_process`'s RETURN onwards, so an
    exception between `Popen` and that return leaves a live CLI with no reaper
    anywhere — nobody has the handle yet. Building the stdin payload is inside
    that stretch, and it can raise on its own (a pipe closed under us, a payload
    that will not encode).

    A real subprocess again, and a real failure at the real seam: the launcher
    is asked for the live-message transport, and the call that builds its first
    message raises.
    """
    started = []
    real_popen = subprocess.Popen

    def watch_popen(argv, **kwargs):
        proc = real_popen(argv, **kwargs)
        started.append(proc)
        return proc

    def boom(prompt):
        raise ValueError("the payload could not be encoded")

    providers.set_live_messages(True)       # put back by `isolated_run`
    monkeypatch.setattr(
        providers, "runtime_argv",
        lambda argv, provider: [sys.executable, "-c", _FAKE_PROVIDER_SRC])
    monkeypatch.setattr(providers, "user_message_line", boom)
    monkeypatch.setattr(providers.subprocess, "Popen", watch_popen)

    with pytest.raises(ValueError):
        start_agent_process(["claude", "-p"], "claude", "work", os.getcwd())

    assert started, "no process was started — the pin proved nothing"
    assert not _outlived_the_runner(started[0]), \
        "start_agent_process raised past a live provider child: orphaned, not reaped"


def test_an_interrupt_before_the_cli_s_process_is_known_ends_it(monkeypatch, tmp_path):
    """A Ctrl+C on the way out of the launch; `started` keeps the process from
    the collector, as the interrupt's traceback does."""
    started, real = [], providers.start_tree

    def interrupted(*args, **kwargs):
        started.append(real(*args, **kwargs))
        raise KeyboardInterrupt

    providers.set_live_messages(True)       # put back by `isolated_run`
    monkeypatch.setattr(providers, "start_tree", interrupted)
    monkeypatch.setattr(providers, "runtime_argv", lambda *_: [
        sys.executable, "-c", _FAKE_PROVIDER_SRC])
    with pytest.raises(KeyboardInterrupt):
        start_agent_process(["claude", "-p"], "claude", "work", str(tmp_path))
    assert not _outlived_the_runner(started[0])


def test_a_press_frees_a_prompt_the_cli_does_not_read(monkeypatch):
    """The prompt does not fit the pipe: only the CLI's end frees the write."""
    writing, pressed, real = threading.Event(), [], providers.start_tree

    class Stdin:
        def __init__(self, stream):
            self._stream = stream

        def write(self, text):
            writing.set()
            return self._stream.write(text)

        def __getattr__(self, name):
            return getattr(self._stream, name)

    def start(*args, **kwargs):
        proc = real(*args, **kwargs)
        proc.stdin = Stdin(proc.stdin)
        return proc

    providers.set_live_messages(True)       # put back by `isolated_run`
    monkeypatch.setattr(providers, "start_tree", start)
    # Its own end, past `_PRESSED_S`, so that a lost press fails and does not hang.
    monkeypatch.setattr(providers, "runtime_argv", lambda *_: [
        sys.executable, "-c", f"import time; time.sleep({2 * _PRESSED_S})"])
    with pytest.raises(SystemExit):
        with ctrlc.captured() as interrupt:
            def press():
                if writing.wait(30):
                    pressed.append(time.monotonic())
                    interrupt.press()
            threading.Thread(target=press, daemon=True).start()
            assert streamrender.run_agent_streaming(
                ["claude", "-p"], "claude", False, prompt="x" * 1_000_000) == ctrlc.EXIT_CODE
            took = time.monotonic() - pressed[0]
    assert took < _PRESSED_S


class _ListedProcess:
    """A provider process that is nothing but its stdout lines."""

    def __init__(self, lines):
        self.stdout = lines


def test_a_press_before_the_turn_s_hook_still_ends_its_cli(monkeypatch):
    """A press between the runner's last look and `ended_on_press` going in.

    The hook runs only for presses made inside the block, and the child never
    hears the console's Ctrl+C (`_console_isolation`): unasked, the CLI of a
    turn the operator already stopped runs on. Asked exactly once — the hook
    does not fire for a press it was not there for — and nothing is read.
    """
    ended = []
    monkeypatch.setattr(providers, "ask_agent_process_to_end", ended.append)

    def lines():
        # The read of a stream some other process holds open would not return.
        pytest.fail("the stream was read")
        yield

    proc = _ListedProcess(lines())
    with pytest.raises(SystemExit):
        with ctrlc.captured() as interrupt:
            interrupt.press()
            with providers.ended_on_press(proc) as stream:
                assert list(stream) == []
            assert stream.pressed
    assert ended == [proc]


def test_a_turn_s_stream_stops_at_the_first_line_after_a_press(monkeypatch):
    """The press's hook ends the CLI, and the stream ends with it."""
    ended = []
    monkeypatch.setattr(providers, "ask_agent_process_to_end", ended.append)

    def lines():
        yield "first\n"
        ctrlc.current().press()
        yield "after the press\n"

    proc = _ListedProcess(lines())
    with pytest.raises(SystemExit):
        with ctrlc.captured():
            with providers.ended_on_press(proc) as stream:
                assert list(stream) == ["first\n"]
    assert ended == [proc]


# A CLI that ignores SIGTERM and SIGINT, says it is up, and then prints
# nothing: its reader blocks, so only an escalation the press arms itself
# can end it (`procend.end_after_grace`).
_SILENT_STUBBORN_CLI = ("import signal, time\n"
                        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                        "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
                        "print('up', flush=True)\n"
                        "time.sleep(60)\n")


def test_one_press_ends_a_silent_cli_that_ignores_sigterm():
    """One press, nothing read after it: the CLI is ended within the grace
    (plus a loaded machine's slack), and the stream closes with it. A
    failsafe kills it at 30 s, so a regression fails on the time instead of
    hanging the suite."""
    proc = procend.start_tree([sys.executable, "-c", _SILENT_STUBBORN_CLI],
                              stdout=subprocess.PIPE, text=True)
    failsafe = threading.Timer(30, proc.kill)
    failsafe.start()
    took = None
    try:
        with pytest.raises(SystemExit):
            with ctrlc.captured() as interrupt:
                with providers.ended_on_press(proc) as stream:
                    lines = iter(stream)
                    assert next(lines) == "up\n"
                    pressed = time.monotonic()
                    threading.Timer(0.1, interrupt.press).start()
                    assert list(lines) == []
                    took = time.monotonic() - pressed
        # The grace, and 10 s for a loaded machine (TREE_END_S in
        # test_procend_tree.py).
        assert took is not None and took < procend.REAP_GRACE_S + 10, took
    finally:
        failsafe.cancel()
        proc.kill()
        proc.wait(timeout=30)


@pytest.mark.parametrize("runner", ["sequential", "parallel"])
def test_a_press_ends_a_cli_that_closed_its_output_and_stayed(
        monkeypatch, no_live_messages, runner):
    """The stream is over and the runner waits for the exit: the press's hook
    is still what ends the CLI. The end of the stream is staged on this side,
    since a Python launcher may hold the child's stdout for it."""
    waiting = threading.Event()
    proc = procend.start_tree(
        [sys.executable, "-c", f"import time; time.sleep({_ORPHAN_LIFETIME_S})"],
        stdout=subprocess.DEVNULL)
    proc.stdout = io.StringIO("")
    real_wait = proc.wait

    def wait(timeout=None):
        if timeout is None:
            waiting.set()
        return real_wait(timeout=timeout)

    proc.wait = wait
    monkeypatch.setattr(streamrender, "start_agent_process", lambda *a: proc)
    monkeypatch.setattr(parallel, "start_agent_process", lambda *a: proc)
    codes = []

    def run():
        if runner == "parallel":
            codes.append(parallel.run_job(1, AgentCommand("p", "opus", "j"))[0])
        else:
            codes.append(streamrender.run_agent_streaming(["claude"], "claude", raw=False))

    try:
        with pytest.raises(SystemExit):
            with ctrlc.captured() as interrupt:
                turn = threading.Thread(target=run, daemon=True)
                turn.start()
                assert waiting.wait(30)
                interrupt.press()
                turn.join(_PRESSED_S)
                assert codes == [ctrlc.EXIT_CODE]
    finally:
        proc.kill()
        real_wait(timeout=30)


class _Exited:
    """A process that has exited by the time anybody waits for it."""

    def wait(self, timeout=None):
        return 0


def test_a_press_ends_what_an_exited_cli_left_behind(monkeypatch):
    """A descendant may hold the pipes that a reader or a writer is blocked on.
    The real one: test_procend_group.py."""
    class Tree:
        closed = threading.Event()

        def close(self):
            self.closed.set()

    proc = _Exited()
    monkeypatch.setitem(procend._trees, proc, Tree())
    procend.end_after_grace(proc)
    assert Tree.closed.wait(10)


def test_a_second_press_inside_the_first_one_s_handler_does_not_block(monkeypatch):
    """SIGINT's handler may be interrupted by the next SIGINT, on the thread
    that holds the lock."""
    proc = _Exited()

    class Interrupted(set):
        again = True

        def __contains__(self, item):
            if self.again:
                self.again = False
                procend.end_after_grace(proc)
            return super().__contains__(item)

    monkeypatch.setattr(procend, "_escalating", Interrupted())
    handler = threading.Thread(target=procend.end_after_grace, args=(proc,), daemon=True)
    handler.start()
    handler.join(10)
    assert not handler.is_alive()


# An app-server that answers until the method in argv[2], which it answers only
# with argv[3] == "answered"; then it creates the file argv[1] and neither reads
# nor writes any more. Double the old 60 s sleep so a natural exit
# outlasts the 30 s watcher delay plus the 34 s Windows press budget.
_SILENT_APP_SERVER = (
    "import json, sys, time\n"
    "for line in sys.stdin:\n"
    "    message = json.loads(line)\n"
    "    last = message['method'] == sys.argv[2]\n"
    "    if 'id' in message and (not last or sys.argv[3] == 'answered'):\n"
    "        print(json.dumps({'id': message['id'], 'result': {\n"
    "            'thread': {'id': 'th'}, 'turn': {'id': 'tu'}}}), flush=True)\n"
    "    if last:\n"
    "        open(sys.argv[1], 'w').close()\n"
    "        break\n"
    "time.sleep(120)\n")

# How long a pressed startup may take: the grace twice over (the press's own
# escalation, the connection's close) and 10 s for a loaded machine.
def _press_budget():
    return 2 * procend.REAP_GRACE_S + 10


_PRESSED_S = _press_budget()


@pytest.fixture
def silent_startup(monkeypatch, tmp_path, windows_reap_budget):
    """`start(last, reply)` makes the next Codex turn meet `_SILENT_APP_SERVER`;
    `at(moment, act)` runs `act` on another thread once `moment(connection)`
    holds after the server fell silent, and notes when. The bounds of the
    startup itself are far past `pressed_s`, and finite, so that a lost press
    fails instead of hanging the suite."""
    from types import SimpleNamespace

    marker, made, real = tmp_path / "silent", [], appserver.connect
    pressed_s = _press_budget()
    limit = 2 * pressed_s
    monkeypatch.setattr(appserver, "THREAD_OPEN_TIMEOUT_S", limit)
    monkeypatch.setattr(appserver, "STARTUP_TIMEOUT_S", limit)
    monkeypatch.setattr(appserver, "WRITE_TIMEOUT_S", limit)

    def connect(*args, **kwargs):
        made.append(real(*args, **kwargs))
        return made[-1]

    monkeypatch.setattr(appserver, "connect", connect)
    kit = SimpleNamespace(made=made, acted=[], pressed_s=pressed_s)

    def start(last, reply=""):
        monkeypatch.setattr(providers, "runtime_argv", lambda *_: [
            sys.executable, "-c", _SILENT_APP_SERVER, str(marker), last, reply])

    def at(moment, act):
        def watch():
            deadline = time.monotonic() + 30
            while not (marker.exists() and moment(made[0])):
                if time.monotonic() > deadline:
                    return
                time.sleep(0.01)
            kit.acted.append(time.monotonic())
            act()
        threading.Thread(target=watch, daemon=True).start()

    kit.start, kit.at = start, at
    yield kit
    for connection in made:
        connection.close()


def _run_codex_turn(runner, prompt="p"):
    if runner == "parallel":
        return parallel.run_job(1, AgentCommand(prompt, "gpt-test", "j", "codex"))[0]
    return streamrender.run_agent_streaming(["codex"], "codex", False, prompt=prompt)


@pytest.mark.parametrize("runner", ["sequential", "parallel"])
def test_a_press_while_the_thread_is_opened_ends_the_turn(
        silent_startup, capsys, runner):
    """`thread/start` is accepted and never answered. The press was counted,
    and nobody looked before the request's own 600 s were over."""
    silent_startup.start("thread/start")
    with pytest.raises(SystemExit):
        with ctrlc.captured() as interrupt:
            silent_startup.at(lambda connection: True, interrupt.press)
            assert _run_codex_turn(runner) == ctrlc.EXIT_CODE
            took = time.monotonic() - silent_startup.acted[0]
    assert took < silent_startup.pressed_s
    assert silent_startup.made[0].proc.poll() is not None
    assert "nterrupted" in capsys.readouterr().out


def test_a_press_frees_a_startup_blocked_in_its_write(silent_startup):
    """The prompt does not fit the pipe and is not read: only the server's end
    frees the write."""
    def blocked(connection):
        # `turn/start` is awaited only once the write before it is over.
        return (any(pending.method == "turn/start"
                    for pending in list(connection._pending.values()))
                and connection._writing_since is not None)

    silent_startup.start("thread/start", "answered")
    with pytest.raises(SystemExit):
        with ctrlc.captured() as interrupt:
            silent_startup.at(blocked, interrupt.press)
            assert _run_codex_turn("sequential", "x" * 1_000_000) == ctrlc.EXIT_CODE
            took = time.monotonic() - silent_startup.acted[0]
    assert took < silent_startup.pressed_s


def test_a_press_is_noticed_though_the_server_s_stdout_stays_open(
        silent_startup, monkeypatch):
    """A process that left the server's tree may hold the pipe: no end of the
    stream says that the server is gone. Staged as an ask that ends nothing."""
    asked = []
    monkeypatch.setattr(providers, "ask_agent_process_to_end", asked.append)
    monkeypatch.setattr(providers, "end_after_grace", lambda proc: None)
    silent_startup.start("thread/start")
    with pytest.raises(SystemExit):
        with ctrlc.captured() as interrupt:
            silent_startup.at(lambda connection: True, interrupt.press)
            assert _run_codex_turn("sequential") == ctrlc.EXIT_CODE
            took = time.monotonic() - silent_startup.acted[0]
    assert asked and took < silent_startup.pressed_s


def test_a_startup_ended_before_its_press_is_counted_is_not_a_failure(
        silent_startup, tmp_path):
    """The Windows wakeup thread runs the hook a moment before the signal
    handler counts the press."""
    silent_startup.start("thread/start")
    with ctrlc.captured() as interrupt:
        silent_startup.at(lambda connection: True, interrupt.wake)
        proc = start_agent_process(["codex"], "codex", "p", str(tmp_path))
        assert not interrupt.requested
        assert proc.poll() is not None
        assert list(proc.stdout) == []


def test_a_turn_already_interrupted_opens_no_thread(silent_startup, monkeypatch):
    sent, real = [], appserver.Connection.send
    monkeypatch.setattr(appserver.Connection, "send",
                        lambda self, body, *args: (sent.append(body), real(self, body, *args)))
    silent_startup.start("thread/start")
    with pytest.raises(SystemExit):
        with ctrlc.captured() as interrupt:
            interrupt.press()
            assert _run_codex_turn("sequential") == ctrlc.EXIT_CODE
    assert sent == [] and silent_startup.made[0].proc.poll() is not None


def test_codex_events_render_message_commands_and_usage(capsys):
    streamrender._render_codex_event({
        "type": "item.started",
        "item": {"type": "command_execution", "command": "pytest -q"},
    })
    streamrender._render_codex_event({
        "type": "item.completed",
        "item": {"type": "agent_message", "text": "Finished cleanly."},
    })
    streamrender._render_codex_event({
        "type": "turn.completed",
        "usage": {"input_tokens": 12, "cached_input_tokens": 3,
                  "output_tokens": 4},
    })
    output = capsys.readouterr().out
    assert "pytest -q" in output
    assert "Finished cleanly." in output
    assert "input 12" in output
    assert "cached 3" in output
    assert "output 4" in output


class _OneShotCodexDriver(Driver):
    provider = "codex"

    def __init__(self):
        self.served = False

    def next_command(self):
        if self.served:
            return None
        self.served = True
        return AgentCommand("do the thing", "", "thing", self.provider)


def test_codex_dry_run_uses_codex_policy_not_claude_usage_source(
        tmp_path, monkeypatch, capsys):
    from llm_loop import usage

    def forbidden_usage_source():
        raise AssertionError("Codex must not read Claude usage")

    monkeypatch.setattr(usage, "UsageSource", forbidden_usage_source)
    args = cyclecore.parse_args([
        "--codex", "--dry-run", "--git-push", "none",
        "--project-dir", str(tmp_path),
    ])
    cyclecore.run_loop(_OneShotCodexDriver(), args, app_name="pytest-provider")
    output = capsys.readouterr().out
    assert "provider: Codex CLI" in output
    assert "Current session" in output
    assert "Current week (all models)" in output
    assert "DRY-RUN: codex app-server --stdio" in output


# --- a provider-reported failure overrides a successful process exit -----------

@pytest.mark.parametrize("runner", ["sequential", "parallel"])
@pytest.mark.parametrize(("subtype", "expected_rc"), [
    ("success", 0),
    ("error_during_execution", 1),
])
def test_claude_result_verdict_overrides_a_zero_process_exit(
        monkeypatch, runner, subtype, expected_rc):
    """Claude can report a failed turn while its CLI still exits successfully."""
    event = json.dumps({
        "type": "result",
        "subtype": subtype,
        "total_cost_usd": 0.25,
        "duration_ms": 1000,
    }) + "\n"
    proc = _FakeAgentProcess(
        has_stdin=False, stdout=event, returncode=0)

    if runner == "sequential":
        monkeypatch.setattr(streamrender, "start_agent_process",
                            lambda *args: proc)
        rc = streamrender.run_agent_streaming(
            ["claude", "-p"], "claude", False)
    else:
        monkeypatch.setattr(parallel, "start_agent_process",
                            lambda *args: proc)
        rc, cost, duration = parallel.run_job(
            4, AgentCommand("p", "opus", "job", "claude"))
        assert cost == 0.25
        assert duration == 1.0

    assert rc == expected_rc


# --- Codex retries are diagnostics until the root turn reports its outcome ---

@pytest.mark.parametrize("runner", ["sequential", "raw", "parallel"])
@pytest.mark.parametrize("events,process_rc,expected_rc", [
    (["error", "turn.completed"], 0, 0),
    (["error", "error", "turn.completed"], 0, 0),
    (["turn.completed"], 0, 0),
    (["error"], 0, 1),
    (["error", "turn.failed"], 0, 1),
    (["turn.failed"], 0, 1),
    (["turn.failed", "turn.completed"], 0, 1),
    (["turn.completed", "error"], 0, 1),
    (["error", "turn.completed"], 7, 7),
    (["turn.completed"], 1, 1),
    ([], 9, 9),
])
def test_codex_terminal_outcome_controls_all_runners(
        monkeypatch, capsys, runner, events, process_rc, expected_rc):
    # The live motorhome run on 2026-09-07 reconnected, committed and completed,
    # then printed exit 1. Replay the stream with a controlled process status.
    stream = [{"type": event, "message": "Reconnecting... 2/5"}
              for event in events]
    proc = _FakeAgentProcess(
        has_stdin=False, returncode=process_rc,
        stdout="".join(json.dumps(event) + "\n" for event in stream))
    if runner == "parallel":
        monkeypatch.setattr(parallel, "start_agent_process", lambda *args: proc)
        rc, _, _ = parallel.run_job(
            1, AgentCommand("work", "gpt-test", "job", "codex"))
    else:
        monkeypatch.setattr(streamrender, "start_agent_process", lambda *args: proc)
        rc = streamrender.run_agent_streaming(
            ["codex", "app-server", "--stdio"], "codex", runner == "raw")
    assert rc == expected_rc
    output = capsys.readouterr().out
    if "error" in events:
        assert "Reconnecting... 2/5" in output
    if expected_rc:
        assert f"process exit {process_rc}" in output


@pytest.mark.parametrize("runner", ["sequential", "parallel"])
def test_codex_failed_tool_does_not_fail_a_completed_turn(monkeypatch, runner):
    stream = [
        {"type": "item.completed", "item": {
            "type": "command_execution", "command": "rg missing",
            "exit_code": 1, "status": "failed"}},
        {"type": "turn.completed"},
    ]
    proc = _FakeAgentProcess(
        has_stdin=False,
        stdout="".join(json.dumps(event) + "\n" for event in stream))
    if runner == "parallel":
        monkeypatch.setattr(parallel, "start_agent_process", lambda *args: proc)
        rc, _, _ = parallel.run_job(
            1, AgentCommand("work", "gpt-test", "job", "codex"))
    else:
        monkeypatch.setattr(streamrender, "start_agent_process", lambda *args: proc)
        rc = streamrender.run_agent_streaming(
            ["codex", "app-server", "--stdio"], "codex", False)
    assert rc == 0


# --- a failed parallel job must say why ----------------------------------------
#
# The child's stderr is merged into its stdout, so a provider that dies with a
# plain-text message says so on lines the compact renderer skips as non-JSON.
# Dropping them is how a job printed `✗ … (exit 1)` with no cause anywhere.

def _codex_job(monkeypatch, stdout, returncode):
    monkeypatch.setattr(
        parallel, "start_agent_process",
        lambda *args: _FakeAgentProcess(
            has_stdin=False, stdout=stdout, returncode=returncode))
    return parallel.run_job(4, AgentCommand("p", "gpt-test", "job", "codex"))


def test_a_failed_job_surfaces_the_providers_plain_text_diagnostics(
        monkeypatch, capsys):
    rc, _cost, _dur = _codex_job(
        monkeypatch,
        "error: unexpected argument '--stdio' found\n"
        "try 'codex app-server --help'\n",
        returncode=1)

    out = capsys.readouterr().out
    assert rc == 1
    assert "[job 4]" in out                      # attributed to the failing job
    assert "unexpected argument" in out
    assert "try 'codex app-server --help'" in out


def test_a_successful_job_stays_quiet_about_skipped_lines(monkeypatch, capsys):
    rc, _cost, _dur = _codex_job(
        monkeypatch,
        "npm warn deprecated something@1.0.0\n"
        '{"type": "turn.completed", "usage": {"input_tokens": 1}}\n',
        returncode=0)

    out = capsys.readouterr().out
    assert rc == 0
    assert "npm warn" not in out                 # compact mode stays compact


def test_a_reported_provider_error_is_not_repeated_as_a_tail(monkeypatch, capsys):
    """turn.failed already printed the cause live; repeating it is noise."""
    rc, _cost, _dur = _codex_job(
        monkeypatch,
        "npm warn deprecated something@1.0.0\n"
        '{"type": "turn.failed", "message": "model refused the turn"}\n',
        returncode=0)

    out = capsys.readouterr().out
    assert rc == 1                               # mapped from the failure event
    assert out.count("model refused the turn") == 1
    assert "npm warn" not in out


def test_the_kept_tail_is_bounded_and_truncated(monkeypatch, capsys):
    """A chatty CLI must not be able to grow a worker's memory."""
    # The width is pinned, because the tail is cut to the terminal: run
    # in a 500-column window this same assertion failed, which is the test
    # depending on the developer's terminal rather than on the code.
    _terminal(monkeypatch, 200)
    noise = "".join(f"line {i} {'x' * 400}\n" for i in range(50))
    _codex_job(monkeypatch, noise, returncode=1)

    out = capsys.readouterr().out
    kept = [ln for ln in out.splitlines() if "line " in ln]
    assert len(kept) == parallel.FAILURE_TAIL_LINES
    assert "line 49" in out and "line 44" not in out   # the LAST few lines
    assert all(len(ln) < 300 for ln in kept)           # each one cut to the row


# --- the SECOND renderer reads the same stream ---------------------------------
#
# `parallel.run_job` renders the events `streamrender` renders, one atomic line
# at a time. Everything below is about a branch of it that nothing else reaches:
# the pins around the live renderer say nothing about this one, and until `wire`
# existed the two were written independently.

def test_a_worker_surfaces_the_runs_own_rate_limit_verdict(monkeypatch, capsys):
    """The parallel runner's half of the limit backstop, and it was BROKEN.

    Measured on the revision before `wire`: `run_job` bound the name `usage` as a
    local in its `turn.completed` branch, so the `rate_limit_event` branch's
    `usage.rate_limit_event_from(ev)` raised `UnboundLocalError` — for a claude
    job, where the codex branch never runs and the local is never assigned. Every
    rate-limit verdict in a parallel worker therefore blew the job up instead of
    being reported. Reading the event through `wire` removed the local and fixed
    it silently; nothing pinned it, so nothing would report the regression.
    """
    monkeypatch.setattr(
        parallel, "start_agent_process",
        lambda *args: _FakeAgentProcess(has_stdin=False, stdout=json.dumps({
            "type": "rate_limit_event",
            "rate_limit_info": {"status": "rejected",
                                "rateLimitType": "five_hour"},
        }) + "\n"))

    rc, _cost, _dur = parallel.run_job(
        4, AgentCommand("p", "opus", "job", "claude"))

    out = capsys.readouterr().out
    assert rc == 0
    assert "rate limit: session limit rejected" in out


def test_a_worker_keeps_an_empty_slot_for_a_command_that_reported_no_code(
        monkeypatch, plain_lines):
    """This runner's head is fixed, so an absent exit code leaves a gap.

    The live renderer drops the whole "exit N: " prefix instead, which is why
    `wire.codex_exit_code` takes the default from its CALLER. Both halves of that
    decision need a pin or the parameter is one caller's habit: this is the
    parallel half (the live one is
    `test_a_missing_exit_code_does_not_shrink_the_line`).
    """
    _codex_job(monkeypatch, json.dumps({
        "type": "item.completed",
        "item": {"type": "command_execution", "command": "ls"},
    }) + "\n", returncode=0)

    line, = plain_lines
    assert "exit : ls" in line


# --- command lines are shown the way they can be copied ------------------------
#
# Codex doubles every backslash in the `command` it reports, so a Windows path
# reached the screen as C:\\WINDOWS\\... and had to be hand-edited after copying.

def test_a_doubled_windows_path_is_halved_for_display():
    assert compactline.undouble_backslashes(
        r"powershell.exe -Command 'D:\\work\\research\\x'"
    ) == r"powershell.exe -Command 'D:\work\research\x'"


def test_a_doubled_unc_path_keeps_its_leading_pair():
    assert compactline.undouble_backslashes(
        r"dir \\\\server\\share") == r"dir \\server\share"


def test_a_string_with_an_odd_run_is_left_completely_alone():
    raw = r"grep 'a\b' \\host\c"      # runs of 1, 2, 1: not uniformly doubled
    assert compactline.undouble_backslashes(raw) == raw


def test_a_string_without_backslashes_is_untouched():
    assert compactline.undouble_backslashes("pytest -q") == "pytest -q"


def test_both_renderers_use_the_helper_on_command_execution(monkeypatch, capsys):
    item = {"type": "command_execution", "command": r"cd D:\\work\\loop && ls",
            "exit_code": 0}
    streamrender._render_codex_event({"type": "item.completed", "item": item})
    _codex_job(monkeypatch,
               json.dumps({"type": "item.completed", "item": item}) + "\n",
               returncode=0)

    out = capsys.readouterr().out
    assert out.count(r"cd D:\work\loop && ls") == 2
    assert r"D:\\work" not in out


def test_the_claude_bash_tool_line_uses_the_helper():
    assert compactline.describe_tool("Bash", {"command": r"type C:\\a\\b.txt"}) \
        == r"$ type C:\a\b.txt"


@pytest.mark.parametrize("command,name,expected", [
    (r"'C:\WINDOWS\System32\WindowsPowerShell\v1.0\powershell.exe' "
     "-NoProfile -Command 'Get-Date'", "PowerShell", "Get-Date"),
    (r"'C:\Program Files\PowerShell\7\pwsh.exe' -Command "
     r"'Get-Item C:\\data\\file'", "pwsh", r"Get-Item C:\\data\\file"),
    (r'"C:\\WINDOWS\\System32\\WindowsPowerShell\\v1.0\\powershell.exe" '
     r'-Command "some text"', "PowerShell", "some text"),
    ('pwsh -NoLogo -NoProfile -NonInteractive -c "Get-Date"', "pwsh", "Get-Date"),
    ('"C:/Program Files/PowerShell/7/pwsh.exe" -Command "Get-Date"', "pwsh", "Get-Date"),
    ("PowerShell.EXE -COMMAND 'Get-Date'", "PowerShell", "Get-Date"),
    (r'''pwsh -Command 'Get-Item "\\server\share\file"' ''',
     "pwsh", r'Get-Item "\\server\share\file"'),
    (r'''pwsh -Command "Write-Output \"hello\""''', "pwsh", 'Write-Output "hello"'),
    ("pwsh -Command 'Write-Output one\nWrite-Output two'",
     "pwsh", "Write-Output one\nWrite-Output two"),
    ("pwsh -Command 'Get-Date; whoami >out.txt'", "pwsh", "Get-Date; whoami >out.txt"),
])
def test_powershell_display_decodes_the_argv_wrapper(command, name, expected):
    assert compactline.command_tool(command) == (name, expected)


@pytest.mark.parametrize("command", [
    "pytest -q",
    "pwsh -File task.ps1",
    "pwsh -EncodedCommand Zm9v",
    "pwsh -ExecutionPolicy Bypass -Command 'Get-Date'",
    "pwsh -Command 'Get-Date' extra",
    "pwsh -Command 'unterminated",
    "pwsh -NoProfile",
    "pwsh",
    "echo pwsh -Command 'Get-Date'",
    '''bash -lc 'pwsh -Command "Get-Date"' ''',
    "mypowershell.exe -Command 'Get-Date'",
    "pwsh -Command 'Get-Date'>out.txt",
    "pwsh -Command 'Get-Date';whoami",
    "pwsh -Command 'Get-Date'|cat",
])
def test_powershell_display_preserves_unrecognized_invocations(command):
    assert compactline.command_tool(command) == ("Shell", command)


@pytest.mark.parametrize("command,name", [
    (r'"C:\\WINDOWS\\System32\\WindowsPowerShell\\v1.0\\powershell.exe" '
     r'-Command "Get-Date"', "PowerShell"),
    ('pwsh -Command "Get-Date"', "pwsh"),
])
def test_powershell_commands_are_compact_in_both_providers_and_runners(
        monkeypatch, plain_lines, command, name):
    item = {"type": "command_execution", "command": command, "exit_code": 0}
    events = [{"type": event, "item": item}
              for event in ("item.started", "item.completed")]
    for event in events:
        streamrender._render_codex_event(event)
    _codex_job(monkeypatch, "".join(json.dumps(e) + "\n" for e in events), 0)
    streamrender._render_claude_event(_bash_tool_use(command), True)
    writer = compactline.LineWriter(lambda plain, markup: plain_lines.append(plain),
                                    "[job 4] ")
    writer.tool_use("Bash", {"command": command})
    lines = [line for line in plain_lines if "Get-Date" in line]
    assert len(lines) == 6
    assert all(f"{name}: Get-Date" in line for line in lines)
    assert all("Bash:" not in line and "powershell.exe" not in line for line in lines)
    assert item["command"] == command


def test_powershell_wrapper_is_removed_before_width_truncation(monkeypatch, plain_lines):
    budget = _terminal(monkeypatch, 240)
    command = 'powershell -NoProfile -Command "' + "x" * 500 + '"'
    streamrender._render_codex_event({"type": "item.started", "item": {
        "type": "command_execution", "command": command}})
    line = plain_lines[-1]
    assert line.startswith(" ⚙ PowerShell: xxx")
    assert textwidth.cell_width(line) == budget


# --- one event, one line, the width of the terminal ---------------------------
#
# Each renderer used to cut its variable field at a figure of its own: 200
# characters for a Claude tool call, 160 or 140 for the same command coming from
# codex. How much of a command reached the screen therefore depended on the
# provider rather than on the screen — a wide terminal showed a halved command
# beside a third of a blank row, a narrow one wrapped anyway. All of them now
# ask `textwidth.line_budget`, whose own arithmetic is pinned in
# test_textwidth.py; what follows is that the renderers use it, prefix
# included.

LONG_COMMAND = "echo " + "x" * 500


@pytest.fixture
def plain_lines(monkeypatch):
    """Every rendered line, as the PLAIN copy that goes to the mirror log.

    Collected here rather than from capsys because with rich installed the
    styled copy is wrapped at rich's own console width (80 when stdout is not a
    terminal), so the capture would show that wrapping instead of our cut.

    Both renderers reach their sink through a `compactline.LineWriter` that
    resolves this name per line, which is what makes patching it here work at
    all — a writer built around the function object would print past the capture
    and leave every assertion below reading an empty list.
    """
    lines = []

    def record(plain, _markup):
        lines.append(plain)

    monkeypatch.setattr(console, "print_markup", record)
    monkeypatch.setattr(parallel, "print_markup", record)   # imported by name
    return lines


def _terminal(monkeypatch, columns):
    """Pretend the terminal is `columns` wide; return what one line may fill.

    Only meaningful above `LEGACY_LINE_COLUMNS`, below which a line is allowed
    to wrap rather than record less (see the narrow-terminal test).
    """
    monkeypatch.setattr(textwidth.shutil, "get_terminal_size",
                        lambda fallback=(80, 24): os.terminal_size((columns, 30)))
    return columns - 1          # the column left for the terminal to wrap on


def _bash_tool_use(command):
    return {"type": "assistant", "message": {"content": [
        {"type": "tool_use", "name": "Bash", "input": {"command": command}}]}}


def test_a_tool_line_is_cut_to_the_terminal_not_to_two_hundred(
        monkeypatch, plain_lines):
    fits = _terminal(monkeypatch, 300)

    streamrender._render_claude_event(_bash_tool_use(LONG_COMMAND), True)

    line, = plain_lines
    assert line.endswith("…")                        # it was cut
    assert textwidth.cell_width(line) == fits       # ...to the terminal
    assert len(line) > 200                           # ...not to the old figure


def test_the_same_command_is_cut_the_same_from_either_provider(
        monkeypatch, plain_lines):
    """200 for claude and 160 for codex was the provider deciding the width."""
    fits = _terminal(monkeypatch, 300)

    streamrender._render_claude_event(_bash_tool_use(LONG_COMMAND), True)
    streamrender._render_codex_event({"type": "item.started", "item": {
        "type": "command_execution", "command": LONG_COMMAND}})

    claude_line, codex_line = plain_lines
    assert textwidth.cell_width(claude_line) == fits
    assert textwidth.cell_width(codex_line) == fits


def test_a_worker_line_leaves_room_for_its_job_tag(monkeypatch, plain_lines):
    """`[job 4] ` is furniture too: cut to a bare line, a worker's text would
    overflow by exactly the tag."""
    fits = _terminal(monkeypatch, 300)

    _codex_job(monkeypatch, json.dumps({"type": "item.started", "item": {
        "type": "command_execution", "command": LONG_COMMAND}}) + "\n",
        returncode=0)

    line, = plain_lines
    assert line.startswith("[job 4] ")
    assert textwidth.cell_width(line) == fits


def test_a_worker_tool_line_leaves_room_for_its_job_tag(
        monkeypatch, plain_lines):
    fits = _terminal(monkeypatch, 300)
    monkeypatch.setattr(
        parallel, "start_agent_process",
        lambda *args: _FakeAgentProcess(
            has_stdin=False,
            stdout=json.dumps(_bash_tool_use(LONG_COMMAND)) + "\n"))

    parallel.run_job(4, AgentCommand("p", "opus", "job", "claude"))

    line, = plain_lines
    assert line.startswith("[job 4]  ⚙ Bash: $ ")
    assert textwidth.cell_width(line) == fits


def test_a_narrow_terminal_still_records_what_the_old_limits_did(
        monkeypatch, plain_lines):
    """The mirror log reads these lines too, so a small window is allowed to
    wrap them rather than shrink what the run recorded."""
    _terminal(monkeypatch, 40)

    streamrender._render_claude_event(_bash_tool_use(LONG_COMMAND), True)

    line, = plain_lines
    assert len(line) >= 200         # the old fixed figure, wrapped as it was


def test_a_wide_glyph_body_is_cut_by_cells_not_characters(
        monkeypatch, plain_lines):
    """The budget is columns; spending it in characters put a 299-character
    line 580 columns wide on the screen."""
    pytest.importorskip("rich.cells")
    fits = _terminal(monkeypatch, 300)

    streamrender._render_claude_event(_bash_tool_use("漢" * 500), True)

    line, = plain_lines
    # A two-cell glyph can leave one unused column after the shorter prefix.
    assert fits - 1 <= textwidth.cell_width(line) <= fits
    assert len(line) < 200          # half as many characters as columns


def test_a_printer_coerces_a_detail_that_is_not_a_string(plain_lines):
    """Both printers take whatever their caller has. Joined with `+`, a number
    raised TypeError from inside the renderer — which ends the sequential run,
    and in a worker escapes the thread while it still holds a claimed item."""
    console.LINES.tool("Read", 123)
    parallel.job_lines(4).tool("Read", 123)

    assert plain_lines == [" ⚙ Read: 123", "[job 4]  ⚙ Read: 123"]


@pytest.mark.parametrize("name,tool_input,expected", [
    ("Read", {"file_path": 123}, " ⚙ Read: 123"),
    ("Skill", {"skill": ["deploy"]}, " ⚙ Skill: ['deploy']"),
    ("Grep", {"pattern": 7}, " ⚙ Grep: 7"),
    ("Write", {"file_path": None}, " ⚙ Write"),      # nothing to say, no ': '
])
def test_a_tool_input_that_is_not_a_string_still_prints(
        monkeypatch, plain_lines, name, tool_input, expected):
    """End to end over the same values, since these are whatever the provider's
    JSON held — `null` included, which used to print the word None."""
    _terminal(monkeypatch, 300)

    streamrender._render_claude_event({"type": "assistant", "message": {"content": [
        {"type": "tool_use", "name": name, "input": tool_input}]}}, True)

    assert plain_lines == [expected]


@pytest.mark.parametrize("name,tool_input", [
    ("Read", {"file_path": "p" * 5000}),
    ("Write", {"notebook_path": "n" * 5000}),
    ("Grep", {"pattern": "p" * 5000, "path": "products"}),
    ("Skill", {"skill": "s" * 5000}),
    ("Task", {"description": "d" * 5000}),
    ("WebFetch", {"url": "u" * 5000}),
])
def test_every_tool_argument_is_cut_like_a_long_command(
        monkeypatch, plain_lines, name, tool_input):
    """Only Bash and Task were bounded; a Grep pattern printed a 517-cell line
    and a path is exactly as unbounded as a command."""
    fits = _terminal(monkeypatch, 300)

    streamrender._render_claude_event({"type": "assistant", "message": {"content": [
        {"type": "tool_use", "name": name, "input": tool_input}]}}, True)

    line, = plain_lines
    assert textwidth.cell_width(line) == fits


# --- compact command summaries followed by complete output ------------------

def _codex_completed(command, output="", exit_code=1):
    item = {"type": "command_execution", "command": command,
            "aggregated_output": output}
    if exit_code is not None:
        item["exit_code"] = exit_code
    return {"type": "item.completed", "item": item}


def test_a_command_with_no_output_gets_the_whole_line(monkeypatch, plain_lines):
    fits = _terminal(monkeypatch, 300)

    streamrender._render_codex_event(_codex_completed(LONG_COMMAND))

    line, = plain_lines
    assert textwidth.cell_width(line) == fits


def test_codex_output_does_not_shrink_the_command_summary(monkeypatch, plain_lines):
    fits = _terminal(monkeypatch, 300)

    streamrender._render_codex_event(_codex_completed(LONG_COMMAND, "not found"))

    block, = plain_lines
    summary, output = block.split("\n", 1)
    assert textwidth.cell_width(summary) == fits
    assert summary.endswith("…")
    assert output == "not found"


def test_codex_long_output_is_not_cut_to_terminal_width(monkeypatch, plain_lines):
    fits = _terminal(monkeypatch, 300)

    streamrender._render_codex_event(
        _codex_completed(LONG_COMMAND, "y" * 500))

    block, = plain_lines
    command, output = block.split("\n", 1)
    assert textwidth.cell_width(command) == fits
    assert command.endswith("…")
    assert output == "y" * 500


def test_a_missing_exit_code_does_not_shrink_the_line(monkeypatch, plain_lines):
    """The head is measured from what is printed: no code, no `exit N: `."""
    fits = _terminal(monkeypatch, 300)

    streamrender._render_codex_event(_codex_completed(LONG_COMMAND,
                                                   exit_code=None))

    line, = plain_lines
    assert "exit" not in line
    assert textwidth.cell_width(line) == fits


# --- the other copy of the same line: the one with the colour in it -----------
#
# `LineWriter` builds every line twice — the plain copy the mirror log records
# and the markup copy the screen renders. Everything above reads the plain one,
# so the styling was pinned by nothing at all: deleting the style wrapper from
# `line`, the gear and name tags from `tool` and the mark tag from `mark` left
# the suite green while every verdict, error and tool call went out grey.
#
# These read the markup copy THROUGH rich rather than matching tags in it. What
# a pin owes the reader here is that the text arrives styled and that the styling
# lands on the right piece of the line — not how the tag was spelled, which a
# rewrite is free to change without breaking anything a human sees.


@pytest.fixture
def line_pairs(monkeypatch):
    """Both copies of every rendered line, as `(plain, markup)` pairs."""
    pairs = []
    monkeypatch.setattr(console, "print_markup",
                        lambda plain, markup: pairs.append((plain, markup)))
    return pairs


def _style_over(markup, part):
    """The rich style covering `part` of the rendered line; "" when unstyled."""
    rich_markup = pytest.importorskip("rich.markup")
    text = rich_markup.render(markup)
    start = text.plain.index(part)
    end = start + len(part)
    return " ".join(str(span.style) for span in text.spans
                    if span.start <= start and end <= span.end)


def test_a_styled_line_reaches_the_screen_in_its_style(line_pairs):
    """Worker verdicts, the bold-red error lines and the stop/pause notices are
    all this one shape carrying a style."""
    console.LINES.line("run stopped: stop file", style="bold red")

    plain, markup = line_pairs[0]
    assert plain == "run stopped: stop file"        # the log copy stays plain
    assert _style_over(markup, plain) == "bold red"


def test_a_tool_line_keeps_its_coloured_glyph_and_bold_name(line_pairs):
    console.LINES.tool("Bash", "$ pytest -q")

    _, markup = line_pairs[0]
    assert _style_over(markup, "⚙")                  # the glyph is coloured
    assert "bold" in _style_over(markup, "Bash")     # the name is picked out
    assert _style_over(markup, "$ pytest -q") == ""  # the detail is not


@pytest.mark.parametrize("is_error", [False, True])
@pytest.mark.parametrize("as_parts", [False, True])
@pytest.mark.parametrize("provider", ["claude", "codex"])
def test_tool_output_keeps_lines_indentation_and_full_text(
        monkeypatch, line_pairs, is_error, as_parts, provider):
    _terminal(monkeypatch, 40)
    lines = ["diff --git a/test.py b/test.py", "@@ -1 +1 @@",
             "-    old()", "+    new('[bold]literal[/bold]')", "",
             "    " + "x" * 500, "last line", ""]
    body = "\n".join(lines)
    content = ([{"type": "text", "text": line} for line in lines]
               if as_parts else body)
    if as_parts:
        content.insert(1, {"type": "image", "source": {}})
    if provider == "claude":
        streamrender._render_claude_event({"type": "user", "message": {
            "content": [{"type": "tool_result", "content": content,
                         "is_error": is_error}]}}, True)
    else:
        streamrender._render_codex_event(
            _codex_completed("git diff", body, exit_code=1 if is_error else 0))

    plain, markup = line_pairs[0]
    mark = "✗" if is_error else "✓"
    header = ("" if provider == "claude"
              else f"exit {1 if is_error else 0}: git diff\n")
    assert plain == f"   {mark} {header}{body}"
    rich_markup = pytest.importorskip("rich.markup")
    assert rich_markup.render(markup).plain == plain


def test_a_mark_line_styles_the_glyph_and_not_the_body(line_pairs):
    """The ✓/✗ is the outcome, so it carries the colour; the body beside it is a
    command and its output, which a style would only make harder to read."""
    console.LINES.mark("✗", "red", "exit 1: pytest -q")

    _, markup = line_pairs[0]
    assert _style_over(markup, "✗") == "red"
    assert _style_over(markup, "exit 1: pytest -q") == ""
