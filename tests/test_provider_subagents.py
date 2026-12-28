"""No real CLI: the server keeps working only while its input stays open."""

from collections import deque
from contextlib import contextmanager
from itertools import permutations
import time

import pytest

from llm_agents.codex import events as codex_events, subagents
from llm_loop import appserver, parallel, providers, streamrender, statusline
from llm_loop.agentwork import AgentCommand
from _runfixtures import isolated_run


def turn(method, thread, turn_id, **fields):
    return {"method": method, "params": {
        "threadId": thread, "turn": {"id": turn_id, **fields}}}


def message(thread, turn_id, text, **fields):
    return {"method": "item/completed", "params": {
        "threadId": thread, "turnId": turn_id,
        "item": {"type": "agentMessage", "text": text, **fields}}}


@pytest.mark.parametrize("parts, expected, replay", [
    ([(None, "draft"), ("commentary", "progress"), (None, "answer")], "answer", False),
    ([(None, "answer"), (None, " \t")], "answer", False),
    ([("final_answer", " first "), ("final_answer", "first"),
      ("final_answer", "second"), (None, "draft")], " first \n\nsecond", False),
    ([("final_answer", " "), (None, "legacy"), ("commentary", "progress")], "legacy", False),
    ([("final_answer", "answer")], "answer", True),
])
def test_shared_main_and_child_events(parts, expected, replay):
    from llm_agents.codex.turn import TurnRunner

    worker = TurnRunner()
    worker.outcome.thread_id = "root"
    loop = providers._CodexAppProcess(Server("completed"), [], "root", "first").stdout._wait
    events = [turn("turn/started", "root", "first"),
              turn("turn/started", "child", "child-turn")]
    for phase, text in parts:
        for thread, name in (("root", "first"), ("child", "child-turn")):
            events.append(message(thread, name, text, phase=phase))
    events.append(turn("turn/completed", "root", "first", status="completed"))
    if replay:
        events.append(turn("turn/started", "root", "first"))
    # Completion may repeat the live finals with different outer whitespace.
    items = [message("child", "child-turn", text.strip(), phase=phase)["params"]["item"]
             for phase, text in parts if phase == "final_answer"]
    events.append(turn("turn/completed", "child", "child-turn", status="completed", items=items))
    for event in events:
        worker.on_event(event)
        loop.on_event(event)
    assert worker.message() == loop.message() == expected
    for attempt in (worker, loop):
        assert attempt.done and not attempt.subs.main_running
        attempt.subs.main_answered()
        fate, = attempt.subs.fates()
        assert fate.answer == expected and fate.late and not fate.told


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("draining", [True, False])
def test_invalid_notification_params(reader_name, draining):
    reader = _spawn_reader(reader_name)
    receive = reader.on_sub_agent_event if draining else reader.on_event
    reader.on_event({"method": "turn/started", "params": {"threadId": "root", "turnId": "next"}})
    assert not reader.done
    for params in ([1], [], False, "bad"):
        for method in ("custom/event", "item/started", "item/completed", "turn/completed"):
            receive({"method": method, "params": params})
    assert not reader.done
    reader.on_event(message("root", "next", "valid"))
    reader.on_event(turn("turn/completed", "root", "next", status="completed"))
    assert reader.done and reader.message() == "valid"


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("params", [{}, {"params": None}])
def test_untagged_completion(reader_name, params):
    reader = _spawn_reader(reader_name)
    reader.on_event(turn("turn/started", "root", "next"))
    reader.on_event({"method": "turn/completed", **params})
    # Only the worker allows an untagged verdict to close its active turn.
    assert reader.done == (reader_name == "worker")


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("method, field", [("thread/started", "thread"),
                                          ("thread/tokenUsage/updated", "tokenUsage")])
def test_invalid_thread_payload(reader_name, method, field):
    reader = _spawn_reader(reader_name)
    reader.on_event(turn("turn/started", "root", "next"))
    for bad in ([1], [], False, "bad"):
        event = {"method": method, "params": {"turnId": "next", field: bad}}
        assert codex_events.event_turn_id(event["params"]) is None
        if reader_name == "worker":
            reader.on_event(event)
        else:
            assert reader.observe(event) is None
    assert not reader.done
    reader.on_event(turn("turn/completed", "root", "next", status="completed"))
    assert reader.done


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("fields", [{}, {"turn": None}])
def test_null_nested_fields(reader_name, fields):
    reader = _spawn_reader(reader_name)
    reader.on_event(turn("turn/started", "root", "next"))
    params = {"threadId": "root", "turnId": "next", **fields,
              "thread": None, "tokenUsage": None, "item": None}
    reader.on_event({"method": "item/completed", "params": params})
    assert not reader.done and reader.turns.active == "next"
    reader.on_event({"method": "turn/completed", "params": params})
    assert reader.done and reader.main_verdict() is None


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("early", [False, True])
@pytest.mark.parametrize("fields, loose, expected", [
    ({}, None, None),
    ({"turn": None}, True, None),
    ({"turn": None}, False, "lost connection"),
    ({}, "untagged", "lost connection"),
    ({}, "auto", None),
    ({}, "after_auto", "lost connection"),
    ({"turn": {}}, None, None),
    ({"turn": {"id": "next"}}, None, None),
    ({"turn": {"status": "completed"}}, True, None),
    ({"turn": {"status": "completed"}}, False, "lost connection"),
    ({"turn": {"status": "failed"}}, False, "lost connection"),
    ({"turn": {"status": "failed", "error": "denied"}}, False, "denied"),
    ({"status": "interrupted"}, None, "interrupted"),
    ({"turn": None, "error": {"message": "denied"}}, None, "denied"),
    ({"status": "completed", "error": "denied"}, None, "denied"),
    ({"turn": {"error": {"message": "bad request"}}}, None, "bad request"),
    ({"turn": {"status": "failed"}}, None, "failed"),
])
def test_direct_verdict(reader_name, early, fields, loose, expected, tmp_path):
    import json
    from llm_agents.codex import steer, turn as runner

    server = Server("completed")
    reader = _spawn_reader(reader_name, server)
    params = {"threadId": "root", "turnId": "next"}
    notifications = [turn("turn/started", "root", "next")]
    if loose in ("auto", "after_auto"):
        notifications.extend([
            turn("turn/started", "root", "auto"),
            {"method": "error", "params": {"threadId": "root", "error": "auto failed"}},
            turn("turn/completed", "root", "auto", status="failed"),
            {"method": "error", "params": {"threadId": "kid", "turnId": "next", "error": "kid"}},
        ])
    if loose is not None and loose != "auto":
        notifications.append({"method": "error", "params": {
            **({"threadId": "root"} if loose in ("untagged", "after_auto") else params),
            "error": {"message": "lost connection", "codexErrorInfo": "serverOverloaded"},
            "willRetry": loose is True}})
    notifications.append({"method": "turn/completed", "params": {**params, **fields}})

    def request(*args, on_other=None, on_event=None, **kwargs):
        if early:
            for event in notifications:
                (on_event or on_other)(event)
        return {"turn": {"id": "next"}}

    server.request = request
    transport = (steer.SteeringServer(server, None, reader, lambda _: None, fresh=False)
                 if reader_name == "worker" else reader)
    transport.request("turn/start", {"threadId": "root", "input": []}, on_event=reader.on_event)
    if not early:
        for event in notifications:
            reader.on_event(event)
    assert reader.done
    failure = reader.main_verdict()
    assert (failure.message if failure else None) == expected
    status = "interrupted" if expected == "interrupted" else "failed" if expected else "completed"
    if reader_name == "worker":
        assert reader.outcome.status == status
        if expected == "lost connection":
            assert runner._service_drop(reader.outcome) == "serverOverloaded"
    log = tmp_path / "events.jsonl"
    records = [{"_meta": codex_events.TURN_META}, *notifications]
    log.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    trace = codex_events.last_turn_trace(log)
    assert trace.ended and trace.status == status


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("errors, fields, expected", [
    ([{"codexErrorInfo": "serverOverloaded"}], {}, ("serverOverloaded", "serverOverloaded")),
    ([{"message": None}], {"status": "failed"}, ("failed", "")),
    ([{}], {}, ("failed", "")),
    ([{"message": ""}], {}, ("failed", "")),
    ([{"codexErrorInfo": "serverOverloaded"}], {"status": "completed"}, None),
    ([{}], {"status": "completed"}, None),
    ([{"codexErrorInfo": "serverOverloaded"}, {"message": "lost"}],
     {"status": "completed"}, ("lost", "serverOverloaded")),
    ([{"message": "lost"}, {}], {"status": "completed"}, ("lost", "")),
    ([{}], {"error": {"codexErrorInfo": "other"}}, ("other", "other")),
    ([{"codexErrorInfo": "serverOverloaded"}],
     {"status": "failed", "error": {"message": "denied"}}, ("denied", "serverOverloaded")),
])
def test_main_error_without_message(reader_name, errors, fields, expected, tmp_path):
    import json

    reader = _spawn_reader(reader_name)
    notifications = [turn("turn/started", "root", "next")]
    notifications.extend({"method": "error", "params": {
        "threadId": "root", "turnId": "next", "error": error}} for error in errors)
    notifications.append(turn("turn/completed", "root", "next", **fields))
    for event in notifications:
        reader.on_event(event)
    assert reader.done
    failure = reader.main_verdict()
    assert ((failure.message, failure.kind) if failure else None) == expected
    status = "failed" if expected else "completed"
    if reader_name == "worker":
        assert reader.outcome.status == status
        assert reader.outcome.error_kind == (expected[1] if expected else "")
    else:
        assert reader.terminal_kind == (expected[1] if expected else "")
    log = tmp_path / "events.jsonl"
    records = [{"_meta": codex_events.TURN_META}, *notifications]
    log.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    trace = codex_events.last_turn_trace(log)
    assert trace.ended and trace.status == status


@pytest.mark.parametrize("early", [False, True])
def test_reply_only_trace_after_auto(tmp_path, early):
    import json
    from llm_agents.codex import steer

    server = Server("completed")
    reader = _spawn_reader("worker", server)
    records = [{"_meta": codex_events.TURN_META}]
    auto = [turn("turn/started", "root", "auto"),
            turn("turn/completed", "root", "auto", status="completed")]

    def request(*args, on_event, **kwargs):
        if early:
            for event in auto:
                records.append(event)
                on_event(event)
        return {"turn": {"id": "next"}}

    server.request = request
    transport = steer.SteeringServer(server, None, reader, records.append)
    transport.request("turn/start", {"threadId": "root"}, on_event=reader.on_event)
    log = tmp_path / "events.jsonl"

    def replay(*notifications):
        for event in notifications:
            reader.on_event(event)
            records.append(event)
        log.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
        return codex_events.last_turn_trace(log)

    trace = replay() if early else replay(*auto)
    assert not reader.done and not trace.ended
    trace = replay({"method": "error", "params": {"threadId": "root", "error": "lost"}},
                   turn("turn/completed", "root", "next"))
    assert reader.done and trace.ended and trace.status == reader.outcome.status == "failed"


@pytest.mark.parametrize("buffered", [False, True])
@pytest.mark.parametrize("announced", [False, True])
@pytest.mark.parametrize("after", [False, True])
def test_initial_stream_automatic_error(buffered, announced, after, monkeypatch):
    from llm_loop import diaglog

    diagnostics = []
    monkeypatch.setattr(diaglog, "record", diagnostics.append)
    server = Server("completed")
    notifications = [turn("turn/started", "root", "first")] if announced else []
    notifications.extend([
        turn("turn/started", "root", "auto"),
        message("root", "auto", "unrelated"),
        {"method": "error", "params": {"threadId": "root", "error": "auto failed"}},
        turn("turn/completed", "root", "auto", status="failed"),
    ])
    if after:
        notifications.append({"method": "error", "params": {
            "threadId": "root", "error": "requested failed"}})
    notifications.extend([message("root", "first", "ours"),
                          {"method": "turn/completed", "params": {
                              "threadId": "root", "turnId": "first"}}])
    server.events = deque([] if buffered else notifications)
    proc = providers._CodexAppProcess(server, notifications if buffered else [], "root", "first")
    assert next(proc.stdout)["item"]["text"] == "ours"
    assert proc.turn_id == "first"
    identified = announced or not buffered
    assert proc.stdout._wait.turns.active == ("first" if identified else "")
    assert next(proc.stdout) == ({"type": "turn.failed", "error": "requested failed"}
                                 if after and identified else {"type": "turn.completed"})
    assert diagnostics == (["codex.unattributed_pre_reply_error"] if after and not identified else [])


def test_initial_pre_reply_continuation_during_wait():
    server = Server("completed")
    buffered = [server.events.popleft() for _ in range(3)]
    buffered.extend([turn("turn/started", "root", "auto"),
                     turn("turn/completed", "root", "auto", status="failed", error="auto")])
    # Only a successful initial answer lets the late child report through.
    proc = providers._CodexAppProcess(server, buffered, "root", "first")
    events = list(proc.stdout)
    assert [call["method"] for call in server.calls] == ["turn/start"]
    assert proc.stdout._wait.turns.reported.status == "completed"
    assert events[-1] == {"type": "turn.completed"}


@pytest.mark.parametrize("cut,expire", [(i, False) for i in range(1, 8)] + [(3, True), (7, True)])
def test_initial_buffer_wait_drains_work_before_follow_up(cut, expire, monkeypatch):
    server = Server("completed")
    buffered = [server.events.popleft() for _ in range(3)]
    tail = [
        turn("turn/started", "root", "auto"),
        *server.events,  # The last child ends while the automatic turn is open.
        {"method": "item/completed", "params": {"threadId": "root", "turnId": "auto",
            "item": {"type": "commandExecution", "command": "test", "exitCode": 0}}},
        {"method": "item/completed", "params": {"threadId": "root", "turnId": "auto",
            "item": {"type": "fileChange", "changes": [{"path": "edited.py", "kind": "update"}]}}},
        {"method": "thread/tokenUsage/updated", "params": {"threadId": "root", "turnId": "auto",
            "tokenUsage": {"total": {"inputTokens": 9}}}},
        turn("turn/completed", "root", "auto", status="completed"),
    ]
    server.events = deque(tail[cut:])
    proc = providers._CodexAppProcess(server, buffered + tail[:cut], "root", "first")
    if expire:
        wait = proc.stdout._wait
        observe = wait.on_event
        now = [1.0]
        monkeypatch.setattr(time, "monotonic", lambda: now[0])

        def expire_after_verdict(event):
            due = wait.subs.next_due()
            observe(event)
            if event is tail[2]:
                assert due is not None and wait.subs.next_due() is None
                now[0] = due

        monkeypatch.setattr(wait, "on_event", expire_after_verdict)
    original = server.request
    taken = server.take

    def take(*args):
        if server.events:
            assert proc.turn_id == "auto"
        return taken(*args)

    def request(*args, **kwargs):
        assert not server.events and not proc.stdout._wait.turns.active
        return original(*args, **kwargs)

    server.take = take
    server.request = request
    events = list(proc.stdout)
    if expire:
        assert now[0] > 1.0
    kinds = [event.get("item", {}).get("type") for event in events]
    assert kinds.count("command_execution") == kinds.count("file_change") == 1
    assert events[-1]["type"] == "turn.completed"
    assert events[-1]["usage"]["input_tokens"] == 9
    assert len(server.calls) == 1
    assert any(e.get("item", {}).get("text") == "combined answer" for e in events)


@pytest.mark.parametrize("child", [False, True])
def test_initial_tail_without_deadline(monkeypatch, child):
    server = Server("timeout")
    buffered = list(server.events)[0 if child else 1:]

    def work(name, item_id):
        return {"method": "item/completed", "params": {"threadId": "root", "turnId": name,
                "item": {"type": "commandExecution", "id": item_id,
                         "command": item_id, "exitCode": 0}}}

    def usage(tokens):
        return {"method": "thread/tokenUsage/updated", "params": {
            "threadId": "root", "turnId": "first",
            "tokenUsage": {"total": {"inputTokens": tokens}}}}

    buffered[-1:-1] = [work("first", "before"), usage(10)]
    start = turn("turn/started", "root", "auto")
    private = message("root", "auto", "private")
    late = work("first", "late")
    buffered.extend([
        start,
        private,
        work("auto", "late"),
        {"method": "thread/tokenUsage/updated", "params": {"threadId": "root", "turnId": "auto",
            "tokenUsage": {"total": {"inputTokens": 17}}}},
        turn("turn/completed", "root", "auto", status="failed"),
        late, work("first", "before"), work("first", "late"),
        usage(23), usage(23), usage(10),
    ])
    server.events.clear()
    proc = providers._CodexAppProcess(server, buffered, "root", "first")
    wait = proc.stdout._wait
    now = [1.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    observe = wait.on_event
    request = server.request

    def advance(event):
        observe(event)
        if child and event is start:
            now[0] = wait.subs.next_due()
        if child and event is private:
            assert [call["method"] for call in server.calls] == ["turn/interrupt"]
            now[0] = wait.subs.next_due()
        if event is late:
            assert not wait.subs.open_threads()
            assert wait.stream.aggregate_usage()["input_tokens"] == 17

    def dispatch(*args, **kwargs):
        assert wait.turns.ended("auto") and not wait.turns.active
        return request(*args, **kwargs)

    def interrupt(body):
        server.calls.append(body)
        return len(server.calls)

    wait.on_event = advance
    server.send_request = interrupt
    server.request = dispatch
    events = list(proc.stdout)
    assert [call["method"] for call in server.calls] == (
        ["turn/interrupt", "turn/start"] if child else [])
    assert "private" not in str(events)
    assert [e["item"]["command"] for e in events
            if e.get("item", {}).get("type") == "command_execution"] == ["before", "late", "late"]
    assert [e["tokenUsage"]["total"]["inputTokens"] for e in events
            if "tokenUsage" in e] == [10, 23]
    assert events[-1]["type"] == "turn.completed"
    assert events[-1]["usage"]["input_tokens"] == 23


@pytest.mark.parametrize("sibling_total", [17, 29])
@pytest.mark.parametrize("late_total", [23, None])
def test_drain_usage(late_total, sibling_total):
    from llm_loop import wire

    def reading(total, tokens=None, window=None, name="first"):
        usage = {} if tokens is None else {
            "last": {"totalTokens": tokens}, "modelContextWindow": window}
        if total is not None:
            usage["total"] = {"inputTokens": total}
        return {"method": "thread/tokenUsage/updated", "params": {
            "threadId": "root", "turnId": name, "tokenUsage": usage}}

    server = Server("timeout")
    _, answer, verdict = server.events
    server.events.clear()
    buffered = [
        answer, reading(23, 20, 100), reading(None), verdict,
        turn("turn/started", "root", "auto"),
        reading(23, 20, 100), reading(None), reading(23),
        {"method": "thread/tokenUsage/updated", "params": {
            "threadId": "root", "turnId": "first", "tokenUsage": None}},
        reading(23, 20, 100),
        reading(late_total, 10, 100), reading(late_total, 10, 100),
        reading(late_total, 10, 200), reading(17, 15, 100),
        reading(23, 0, 200), reading(23, 0, 200),
        reading(24), reading(24, 0, 200),
        reading(24, True, 200), reading(24, True, 200),
        reading(sibling_total, 16, 100, "auto"),
        turn("turn/completed", "root", "auto", status="completed"),
    ]
    events = list(providers._CodexAppProcess(server, buffered, "root", "first").stdout)
    assert events[-1]["usage"]["input_tokens"] == max(24, sibling_total)
    assert [wire.codex_context_usage(e) for e in events if "tokenUsage" in e] == [
        (20, 100), None, (10, 100), (10, 200), (0, 200), None, (None, 200)]


def _main_reading(name, total):
    return {"method": "thread/tokenUsage/updated", "params": {
        "threadId": "root", "turnId": name, "tokenUsage": {
            "total": {"inputTokens": total}, "last": {"totalTokens": total},
            "modelContextWindow": 200}}}


def _main_work(name, key, kind="commandExecution"):
    item = {"type": kind, "id": key}
    if kind == "commandExecution":
        item.update(command=key, exitCode=0)
    else:
        item["changes"] = [{"path": "edited.py", "kind": "update"}]
    return {"method": "item/completed", "params": {
        "threadId": "root", "turnId": name, "item": item}}


@pytest.mark.parametrize("before_reply", [True, False])
@pytest.mark.parametrize("kind", ["work", "usage"])
def test_previous_turn_after_send(before_reply, kind):
    initial = [_main_work("first", "seen"), _main_reading("first", 24)]
    late = [_main_work("first", "seen"), _main_work("first", "fresh"),
            _main_work("first", "fresh"), _main_work("first", "edit", "fileChange"),
            _main_work("first", "edit", "fileChange")] if kind == "work" else [
                _main_reading("first", 29), _main_reading("first", 17)]
    late.append(message("root", "first", "stale answer"))

    before = [turn("turn/started", "root", "follow-up"),
              _main_work("follow-up", "seen"), _main_reading("follow-up", 25)]
    after = [message("root", "follow-up", "answer"),
             turn("turn/completed", "root", "follow-up", status="completed")]
    if before_reply:
        before.extend(late)
    else:
        after = late + after
    out, events = _compare_follow_up(initial, before, after)
    assert "stale answer" not in str(events)
    if kind == "work":
        items = [e["item"] for e in events if "item" in e]
        assert [i["command"] for i in items if i["type"] == "command_execution"] == [
            "seen", "seen", "fresh"]
        assert out.commands == 3
        assert sum(i["type"] == "file_change" for i in items) == out.file_changes == 1
    else:
        assert events[-1]["usage"]["input_tokens"] == out.input_tokens == 29
        assert [e["tokenUsage"]["last"]["totalTokens"] for e in events
                if "tokenUsage" in e] == [24, 25]
        assert out.context_tokens == 25


@pytest.mark.parametrize("address_first", [True, False])
@pytest.mark.parametrize("phase", ["selected", "overlap", "late"])
def test_main_work_address(address_first, phase):
    worker = _named_reader("worker")
    loop = _named_reader("loop")
    name = "auto" if phase == "overlap" else "first"
    addressed = _main_work(name, "same")
    anonymous = _main_work(name, "same")
    del anonymous["params"]["threadId"]
    first, replay = (addressed, anonymous) if address_first else (anonymous, addressed)
    for reader in (loop, worker):
        if phase == "overlap":
            reader.on_event(turn("turn/started", "root", "auto"))
        reader.on_event(first)
        if phase == "late":
            reader.on_event(turn("turn/completed", "root", "first", status="completed"))
        reader.on_event(replay)
    assert len(loop.events) == worker.outcome.commands == 1


def _compare_follow_up(initial, before, after, records=None):
    server = Server("completed")
    server.events.extendleft(reversed(initial))
    worker = _named_reader("worker")
    if records is not None:
        worker.event_log = records.append
    for event in server.events:
        worker.on_event(event)

    def request(body, on_other, on_poll):
        worker.turn_start_sent()
        for event in before:
            worker.on_event(event)
            on_other(event)
        worker.turn_start_answered("follow-up")
        for event in after:
            worker.on_event(event)
            server.events.append(event)
        return {"turn": {"id": "follow-up"}}

    server.request = request
    proc = providers._CodexAppProcess(server, [], "root", "first")
    events = list(proc.stdout)
    assert worker.done and worker.outcome.status == "completed"
    assert proc.stdout._wait.message() == worker.message() == "answer"
    assert events[-1]["type"] == "turn.completed"
    assert [e["item"]["text"].splitlines()[0] for e in events
            if e.get("item", {}).get("type") == "agent_message"][-1] == worker.message() == "answer"
    return worker.outcome, events


def test_network_unknown_child_never_charges_main_or_resolves_ambiguous_wait():
    from llm_agents.codex.service import NetworkWait

    network = NetworkWait()
    params = {"turn": {"id": "shared", "rootTurnId": "first"}, "willRetry": True,
              "error": {"message": "waiting for network",
                        "codexErrorInfo": "responseStreamDisconnected"}}
    assert not network.observe({"method": "error", "params": params}, 0, "", "root")
    assert not network.pending and network.seconds(10) == 0
    assert network.observe({"method": "error", "params": dict(params, threadId="one")}, 10, "")
    assert network.observe({"method": "error", "params": params}, 12, "")
    assert network.pending == {"one": 12}
    assert network.observe({"method": "error", "params": dict(params, threadId="two")}, 14, "")
    assert not network.observe({"method": "turn/completed", "params": params}, 20, "")
    assert set(network.pending) == {"one", "two"}
    assert network.observe(turn("turn/completed", "one", "shared"), 21, "")
    assert not network.observe({"method": "turn/completed", "params": params}, 22, "")
    assert network.pending == {"two": 14}


@pytest.fixture
def clock(monkeypatch):
    from types import SimpleNamespace

    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(time, "monotonic", lambda: clock.now)
    return clock


def _held_worker(*, started):
    from types import SimpleNamespace

    from llm_agents.codex import turn as worker

    servers = SimpleNamespace(session=object(), wait=worker.SubAgentWait(lambda _: None, "worker"))
    if not started:
        return worker.TurnRunner(servers=servers)
    first = _named_reader("worker")
    first.servers = servers
    return first


def test_network_child_order_across_held_resend(clock):
    from llm_agents.codex import turn as worker

    first = _held_worker(started=True)
    first.on_event(network_retry("T1", "A"))
    attempts = [first]
    worker._next_attempt(attempts, "continue")
    resumed = attempts[-1]
    resumed.outcome.thread_id = "root"
    clock.now = 10.0
    resumed.on_event(network_retry("T2", "A"))
    clock.now = 20.0
    resumed.on_event(turn("turn/completed", "A", "T1", status="completed"))
    assert resumed.network.pending_turns == {"A": "T2"}
    clock.now = 30.0
    resumed.on_event(network_retry("T2", "A"))
    assert resumed.network.pending == {"A": 30}


def test_network_recovered_transport_across_held_resend(clock):
    from llm_agents.codex import turn as worker

    first = _held_worker(started=True)
    first.on_event(turn("turn/started", "A", "T1"))
    first.on_event(network_retry("X", "A"))
    first.on_event(message("A", "T1", "answer"))
    attempts = [first]
    worker._next_attempt(attempts, "continue")
    resumed = attempts[-1]
    resumed.outcome.thread_id = "root"
    clock.now = 10.0
    resumed.on_event(turn("turn/started", "A", "T2"))
    resumed.on_event(network_retry("T2", "A"))
    clock.now = 20.0
    resumed.on_event(network_retry("X", "A"))
    assert resumed.network.pending_turns == {"A": "T2"}
    # The resumed account must not retire X in the previous snapshot.
    assert first.network.observe(network_retry("X", "A"), clock.now, "")


@pytest.mark.parametrize("child_first", [True, False])
def test_network_handoff_across_held_resend(child_first):
    from llm_agents.codex import turn as worker

    first = _held_worker(started=False)
    assert first.network.observe(network_retry("T", "A"), 0, "", "root")
    attempts = [first]
    worker._next_attempt(attempts, "continue")
    resumed = attempts[-1].network
    assert not resumed.pending
    assert resumed.observe(network_retry("T", "A"), 10, "", "root")

    # Only the previous attempt learns a conflicting binding for T.
    assert first.network.observe(network_retry("T", "B"), 15, "")
    recovery = turn("turn/completed", "", "T", rootTurnId="first")
    handoff = [recovery, network_retry("main")]
    for event in handoff if child_first else reversed(handoff):
        assert resumed.observe(event, 20, "")
    assert resumed.pending == {"root": 20}
    assert resumed.observe(turn("turn/completed", "root", "main"), 35, "")
    assert resumed.total_s == 25 and resumed.child_s == 10
    assert first.network.observe(turn("turn/completed", "A", "T"), 35, "")


def test_network_child_identity_survives_held_resend():
    from llm_agents.codex import turn as worker

    first = _held_worker(started=False)
    attempts = [first]
    for thread in ("one", "two"):
        first.network.observe(turn("turn/started", thread, "shared"), 0, "", "root")
    first.network.observe(turn("turn/completed", "one", "shared"), 1, "")
    first.network.observe(network_retry("old", "two"), 2, "")
    assert first.network.observe(network_retry("shared", "two"), 2, "")
    first.network.observe(network_retry("old", "three"), 2, "")
    first.network.observe(network_retry("new", "three"), 2, "")
    worker._next_attempt(attempts, "continue")
    resumed = attempts[-1].network
    assert not resumed.observe(network_retry("old", "two"), 4, "", "root")
    assert not resumed.observe(network_retry("old", "three"), 4, "", "root")
    assert not resumed.pending
    retry = {"method": "error", "params": {
        "turnId": "shared", "threadId": "two", "willRetry": True,
        "error": {"message": "waiting for network",
                  "codexErrorInfo": "responseStreamDisconnected"}}}
    assert resumed.observe(retry, 10, "", "root")
    replay = {"method": "turn/completed", "params": {"turn": {
        "id": "shared", "rootTurnId": "first", "status": "completed"}}}
    assert not resumed.observe(replay, 20, "")
    assert resumed.pending == {"two": 10}
    assert resumed.observe(turn("turn/completed", "two", "shared"), 40, "")
    assert resumed.child_s == 30 and not resumed.pending


def _run_worker_stream(monkeypatch, server, initial):
    from types import SimpleNamespace
    from llm_agents.codex import turn as worker
    from llm_agents.codex.registry import AgentRecord

    def request(method, params, *, on_event, on_poll):
        assert method == "turn/start"
        for event in initial:
            on_event(event)
        return {"turn": {"id": "first"}}

    wait = worker.SubAgentWait(lambda line: None, "worker")
    session = SimpleNamespace(server=server, sandbox_policy=None)
    servers = SimpleNamespace(session=session, wait=wait,
                              end=lambda runner: worker.settle_sub_agents(server, runner, wait))
    runner = worker.TurnRunner(servers=servers)
    server.request = request
    server.pump = lambda deadline, on_event: on_event(server.take(deadline, "worker"))
    send = server.send_request
    server.send_request = lambda method, params: send({"method": method, "params": params})
    inbox = SimpleNamespace(for_thread=lambda *args: [])
    monkeypatch.setattr(worker, "SteerInbox", lambda name: inbox)
    worker._run_turn_logged(AgentRecord(name="worker", sandbox="read-only"), "prompt", "root",
                            worker.DEFAULT_TURN_TIMEOUT_S, "", None, wait.log, runner)
    return runner


def _sibling_stream(monkeypatch, phase):
    from types import SimpleNamespace

    from llm_agents.codex.turn import DEFAULT_TURN_TIMEOUT_S

    now = [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    server = Server("timeout")
    child, answer, verdict = server.events
    initial = [_main_reading("first", 24), answer]
    if phase != "ordinary":
        initial.append(turn("turn/started", "root", "older"))
    if phase == "closed":
        initial.append(turn("turn/completed", "root", "older", status="completed"))
    if phase == "interrupt":
        initial.append(child)
        verdict["params"]["turn"]["status"] = "failed"
    server.events.clear()
    (initial if phase == "buffered" else server.events).append(verdict)
    start = _main_work("auto", "cmd")
    start["method"] = "item/started"
    work = _main_work("auto", "cmd")
    child_retry = phase in ("child-network", "nested-child", "threadless",
                            "nested-threadless", "child-replay")
    reconnect = child_retry or phase in ("network", "anonymous-child")
    timeout = reconnect or phase in ("timeout", "chain", "late-child")
    drain = timeout or phase in ("live", "buffered", "failed-chain", "near-end")
    credit = 150 if child_retry else 100 if reconnect else 0
    end = DEFAULT_TURN_TIMEOUT_S + credit
    cuts = []
    if phase == "late-child":
        server.events.append(child)
        send = server.send_request

        def interrupt(body):
            cuts.append((now[0], body["params"]))
            result = send(body)
            server.events.rotate()
            return result
        server.send_request = interrupt
    if drain or phase == "interrupt":
        server.events.extend([
            message("root", "older", "hidden"), start,
            *([] if phase == "live" else [
                turn("turn/completed", "root", "auto", status="completed")]),
            work, work, _main_reading("auto", 35), _main_reading("older", 17),
            _main_work("older", "edit", "fileChange")])
        if reconnect:
            thread, name = "root", "older"
            if child_retry:
                server.events.append(child)
                thread, name = "child", "child-turn"
            identity = {"thread": {"id": thread}} if phase.startswith("nested-") else {"threadId": thread}
            server.events.append({"method": "error", "params": {
                **identity, "turnId": name, "willRetry": True,
                "error": {"message": "waiting for network",
                          "codexErrorInfo": "responseStreamDisconnected"}}})
            if phase == "child-replay":
                retry = server.events[-1]["params"]
                server.events.append({"method": "error", "params": dict(retry, threadId="other")})
        if phase == "anonymous-child":
            server.events.append({"method": "turn/completed", "params": {"turn": {
                "id": "anonymous", "rootTurnId": "first", "status": "completed"}}})
        if reconnect or phase in ("chain", "near-end"):
            server.events.append(turn("turn/started", "root", "brief"))
            if phase == "child-replay":
                server.events.append(turn("turn/completed", "other", "child-turn", status="completed"))
                server.events.append({"method": "turn/completed", "params": {"turn": {
                    "id": "child-turn", "rootTurnId": "first", "status": "completed"}}})
            if child_retry:
                completion = turn("turn/completed", "child", "child-turn", status="completed")
                if phase.endswith("threadless"):
                    del completion["params"]["threadId"]
                    completion["params"]["turn"]["rootTurnId"] = "first"
                server.events.append(completion)
            server.events.append(turn("turn/completed", "root", "brief", status="completed"))
        if phase == "failed-chain":
            server.events.extend([
                turn("turn/started", "root", "brief"),
                message("root", "brief", "hidden"),
                turn("turn/completed", "root", "brief", status="failed"),
                _main_work("older", "after-failure"),
                turn("turn/started", "root", "last"),
                message("root", "last", "recovered"),
                turn("turn/completed", "root", "last", status="completed")])
        if phase in ("live", "buffered", "near-end", "failed-chain"):
            server.events.append(turn("turn/completed", "root", "older", status="failed"))
    sentinel = _main_work("older", "past-end")
    if phase != "interrupt":
        server.events.append(sentinel)
    take = server.take

    def read(deadline, what):
        if not server.events or server.events[0] is sentinel:
            assert timeout and now[0] < deadline <= end
            now[0] = deadline
            raise TimeoutError(what)
        pending = server.events[0]
        name = pending["params"].get("turn", {}).get("id")
        at = now[0]
        if name == "anonymous":
            at = 40
        if (name == "child-turn" and child_retry and pending["method"] == "turn/completed"
                and (phase != "child-replay" or pending["params"].get("threadId") == "child")):
            at = 150
        if name == "brief" and phase != "failed-chain" and pending["method"] == "turn/started":
            at = 100 if reconnect else end / 2
        if phase == "near-end" and name == "older" and pending["method"] == "turn/completed":
            at = end - 1
        if pending is child and phase == "late-child":
            at = 100
        if deadline is not None and at >= deadline:
            assert now[0] < deadline
            now[0] = deadline
            raise TimeoutError(what)
        now[0] = at
        return take(deadline, what)

    server.take = read
    return server, initial, SimpleNamespace(
        sentinel=sentinel, cuts=cuts, drain=drain, timeout=timeout,
        finish=end if timeout else end - 1 if phase == "near-end" else 0,
        reconnect=reconnect, child_credit=credit if child_retry else 0)


@pytest.mark.parametrize("reader", ["worker", "loop"])
@pytest.mark.parametrize("phase", [
    "ordinary", "closed", "live", "buffered", "timeout", "chain", "interrupt",
    "failed-chain", "network", "child-network", "nested-child", "anonymous-child",
    "threadless", "nested-threadless", "child-replay", "near-end", "late-child"])
def test_sibling_wait_boundary(monkeypatch, reader, phase):
    server, initial, stream = _sibling_stream(monkeypatch, phase)
    expected = int(stream.drain or (reader == "worker" and phase == "interrupt"))
    if reader == "worker":
        attempt = _run_worker_stream(monkeypatch, server, initial)
        out = attempt.outcome
        commands, edits, tokens = out.commands, out.file_changes, out.input_tokens
        assert out.context_tokens == (17 if stream.drain else 24)
    else:
        proc = providers._CodexAppProcess(server, initial, "root", "first")
        events = list(proc.stdout)
        attempt = proc.stdout._wait
        assert "hidden" not in str(events)
        answers = [e["item"]["text"] for e in events
                   if e.get("item", {}).get("type") == "agent_message"]
        assert answers[0] == "initial answer"
        if phase == "failed-chain":
            assert answers[-1] == "recovered"
        assert events[-1]["type"] == ("turn.failed" if phase == "interrupt" else "turn.completed")
        items = [e["item"]["type"] for e in events if "item" in e]
        commands, edits = items.count("command_execution"), items.count("file_change")
        tokens = (_input_tokens(reader, attempt) if phase == "interrupt"
                  else events[-1]["usage"]["input_tokens"])
    assert list(server.events) == ([] if phase == "interrupt" else [stream.sentinel])
    assert len(server.calls) == int(phase in ("interrupt", "late-child"))
    if phase == "late-child":
        assert stream.cuts == [(100 + subagents.SUB_AGENT_GRACE_S,
                                {"threadId": "child", "turnId": "child-turn"})]
    assert time.monotonic() == stream.finish
    if stream.reconnect:
        assert attempt.network.child_s == stream.child_credit
        assert not attempt.network.pending
    assert attempt.message() == ("recovered" if phase == "failed-chain" else "initial answer")
    assert bool(attempt.main_verdict()) == (phase == "interrupt")
    assert bool(attempt.sub_agents.failure) == stream.timeout
    assert (commands, edits, tokens) == (
        expected + (phase == "failed-chain"), expected, 35 if expected else 24)


def test_retired_follow_up_billing():
    server = Server("completed")
    server.events.appendleft(_main_reading("first", 100))
    worker = _named_reader("worker")
    for event in server.events:
        worker.on_event(event)
    stale = _main_reading("first", 20)

    def request(body, on_other, on_poll):
        on_other(stale)
        return {"turn": {"id": "first"}}

    server.request = request
    proc = providers._CodexAppProcess(server, [], "root", "first")
    events = list(proc.stdout)
    failure = proc.stdout._wait.sub_agents.failure
    assert failure and "did not identify a new turn" in failure.message
    worker.turn_start_sent()
    worker.on_event(stale)
    worker.turn_start_answered("first")
    assert events[-1]["usage"]["input_tokens"] == worker.outcome.input_tokens == 100
    assert worker.outcome.context_tokens == 100
    # The worker allows explicit reuse from the reply onwards.
    assert worker.active_turn == "first"
    worker.on_event(_main_reading("first", 30))
    assert worker.outcome.input_tokens == worker.outcome.context_tokens == 30


@pytest.mark.parametrize("verdict_first", [True, False])
def test_unannounced_tool_during_sibling_drain(verdict_first):
    start = _main_work("auto", "cmd")
    start["method"] = "item/started"
    before = [start, turn("turn/started", "root", "follow-up"),
              turn("turn/started", "root", "other")]
    end = turn("turn/completed", "root", "auto", status="completed")
    work = [_main_work("auto", "cmd"), _main_reading("auto", 35),
            message("root", "auto", "hidden")]
    after = [message("root", "follow-up", "answer"),
             turn("turn/completed", "root", "follow-up", status="completed"),
             *([end, *work] if verdict_first else [*work, end]),
             turn("turn/completed", "root", "other", status="completed")]
    out, events = _compare_follow_up([_main_reading("first", 24)], before, after)
    assert "hidden" not in str(events)
    assert sum(e.get("item", {}).get("type") == "command_execution"
               for e in events) == out.commands == 1
    assert events[-1]["usage"]["input_tokens"] == out.input_tokens == 35


@pytest.mark.parametrize("newer", ["", "follow-up", "other"])
def test_context_before_announcement(newer):
    before = [_main_reading("follow-up", 17), turn("turn/started", "root", "follow-up")]
    if newer == "other":
        before.append(turn("turn/started", "root", newer))
    if newer:
        before.append(_main_reading(newer, 19))
    before.extend([message("root", "follow-up", "answer"),
                   turn("turn/completed", "root", "follow-up", status="completed")])
    if newer == "other":
        before.append(turn("turn/completed", "root", newer, status="completed"))
    records = []
    out, events = _compare_follow_up([_main_reading("first", 24)], before, [], records)
    assert [e["tokenUsage"]["last"]["totalTokens"] for e in events
            if "tokenUsage" in e] == ([24, 17, 19] if newer == "follow-up" else [24, 17])
    expected = 19 if newer else 17
    assert out.context_tokens == expected
    assert [e["tokens"] for e in records if e.get("_meta") == codex_events.CONTEXT_META] == [
        24, expected]


@pytest.mark.parametrize("early", [True, False])
def test_follow_up_billing_boundary(early):
    def reading(name, total, cached, output):
        event = _main_reading(name, total)
        event["params"]["tokenUsage"]["total"].update(
            cachedInputTokens=cached, outputTokens=output)
        return event

    start = turn("turn/started", "root", "follow-up")
    reset = reading("follow-up", 17, 6, 3)
    partial = _main_reading("tail", 19)
    partial["params"]["tokenUsage"]["total"] = {"outputTokens": 9}
    before = [
        turn("turn/started", "root", "auto"),
        turn("turn/completed", "root", "auto", status="completed"),
        *([reset, start] if early else [start, reset]),
        message("root", "follow-up", "answer"),
        turn("turn/completed", "root", "follow-up", status="completed"),
        turn("turn/started", "root", "tail"),
        reading("tail", 12, 8, 7), partial,
        turn("turn/completed", "root", "tail", status="completed"),
    ]
    out, events = _compare_follow_up([reading("first", 24, 8, 4)], before, [])
    usage = events[-1]["usage"]
    assert (usage["input_tokens"], usage["cached_input_tokens"], usage["output_tokens"]) == (
        out.input_tokens, out.cached_input_tokens, out.output_tokens) == (17, 6, 9)
    assert out.context_tokens == 19


@pytest.mark.parametrize("proof", ["work", "usage", "start"])
@pytest.mark.parametrize("before_reply", [True, False])
@pytest.mark.parametrize("prior", [10, 100])
def test_unannounced_turn_tail(proof, before_reply, prior):
    first = _main_work("auto", "a" if proof == "work" else "b")
    if proof == "usage":
        first = _main_reading("auto", 20)
    elif proof == "start":
        first["method"] = "item/started"
    before = [turn("turn/started", "root", "follow-up"), first,
              turn("turn/completed", "root", "auto", status="completed")]
    late = [_main_work("auto", "b"), _main_reading("auto", 35)]
    after = [message("root", "follow-up", "answer"),
             turn("turn/completed", "root", "follow-up", status="completed")]
    if before_reply:
        before.extend(late + after)
        after = []
    else:
        after[:0] = late
    out, events = _compare_follow_up([_main_reading("first", prior)], before, after)
    commands = [e["item"]["command"] for e in events
                if e.get("item", {}).get("type") == "command_execution"]
    assert commands == (["a", "b"] if proof == "work" else ["b"])
    assert out.commands == len(commands)
    assert events[-1]["usage"]["input_tokens"] == out.input_tokens == max(35, prior)
    assert [e["tokenUsage"]["last"]["totalTokens"] for e in events
            if "tokenUsage" in e] == [prior]


@pytest.mark.parametrize("reader", ["worker", "loop"])
def test_final_interrupt_main_accounting(reader):
    attempt = _named_reader(reader)
    for event in [_main_work("first", "seen"), _main_reading("first", 24),
                  message("root", "first", "answer"),
                  turn("turn/completed", "root", "first", status="completed")]:
        attempt.on_event(event)
    for event in [_main_work("first", "seen"), _main_work("first", "fresh"),
                  _main_work("first", "fresh"), _main_reading("first", 29),
                  message("root", "first", "ignored"),
                  turn("turn/completed", "root", "first", status="failed")]:
        attempt.on_sub_agent_event(event)
    assert attempt.message() == "answer" and attempt.main_verdict() is None
    if reader == "worker":
        assert attempt.outcome.commands == 2
        assert attempt.outcome.input_tokens == 29 and attempt.outcome.context_tokens == 24
    else:
        assert "fresh" not in str(attempt.events)
        assert _input_tokens(reader, attempt) == 24


@pytest.mark.parametrize("order", ["overlap", "buffered", "continuation", "live"])
@pytest.mark.parametrize("total", [17, 29])
def test_main_sibling_billing(order, total):
    from llm_agents.codex.turn import TurnRunner

    worker = TurnRunner()
    records = []
    worker.event_log = records.append
    worker.outcome.thread_id = "root"
    worker.turn_start_sent()
    server = Server("timeout")
    server.events.clear()
    initial = [turn("turn/started", "root", "first"), _main_reading("first", 24)]
    start = turn("turn/started", "root", "auto")
    end = turn("turn/completed", "root", "first", status="completed")
    reading = _main_reading("auto", total)
    if order == "buffered":
        initial.extend([end, start, reading])
    elif order == "continuation":
        initial.append(turn("turn/started", "child", "kid"))
        server.events.extend([end, start, reading,
                              turn("turn/completed", "child", "kid", status="completed")])
    elif order == "live":
        server.events.extend([start, reading, end])
    else:
        server.events.extend([start, end, reading])
    server.events.append(turn("turn/completed", "root", "auto", status="completed"))
    for event in initial:
        worker.on_event(event)
    worker.turn_start_answered("first")
    for event in server.events:
        worker.on_event(event)
    events = list(providers._CodexAppProcess(server, initial, "root", "first").stdout)
    expected = total if order in ("live", "continuation") else max(24, total)
    assert events[-1]["usage"]["input_tokens"] == expected
    assert worker.outcome.input_tokens == expected
    assert worker.outcome.context_tokens == total
    assert [(e["tokens"], e["window"]) for e in records
            if e.get("_meta") == codex_events.CONTEXT_META] == [(24, 200), (total, 200)]


def test_worker_overlap_bills_live_turn_without_changing_context():
    worker = _named_reader("worker")

    def report(name, total, tokens):
        worker.on_event({"method": "thread/tokenUsage/updated", "params": {
            "threadId": "root", "turnId": name, "tokenUsage": {
                "total": {"inputTokens": total}, "last": {"totalTokens": tokens},
                "modelContextWindow": 200}}})

    report("first", 100, 50)
    report("historical", 20, 10)
    assert worker.outcome.input_tokens == 100
    worker.on_event(turn("turn/started", "root", "auto"))
    report("auto", 120, 60)
    report("first", 0, 10)
    out = worker.outcome
    assert (out.input_tokens, out.context_tokens) == (0, 60)
    worker.on_event(turn("turn/completed", "root", "first", status="completed"))
    report("auto", 130, 70)
    report("first", 100, 50)
    assert (out.input_tokens, out.context_tokens) == (130, 70)


def _input_tokens(reader, attempt):
    if reader == "worker":
        return attempt.outcome.input_tokens
    return attempt.stream.aggregate_usage()["input_tokens"]


@pytest.mark.parametrize("reader", ["worker", "loop"])
@pytest.mark.parametrize("verdict,reading", [
    ("kid", "kid"), ("", "kid"), ("kid", ""), ("cut", "kid")])
def test_child_usage_after_verdict(reader, verdict, reading):
    from llm_agents.codex.turn import TurnRunner

    attempt = _named_reader(reader)

    def report(name, total):
        params = {"threadId": "child", "tokenUsage": {"total": {"inputTokens": total}}}
        if name:
            params["turnId"] = name
        attempt.on_event({"method": "thread/tokenUsage/updated", "params": params})
        return _input_tokens(reader, attempt)

    attempt.on_event(turn("turn/started", "child", "kid" if verdict else ""))
    if not verdict:
        # Only an unnamed opening accepts an unnamed verdict. Its sole
        # message stream identifies the completed turn.
        attempt.on_event(message("child", "kid", "done"))
    assert report("kid", 100) == 100
    if verdict:
        # An untagged verdict cannot close an explicitly named start.
        attempt.on_event(turn("turn/completed", "child", "", status="completed"))
        assert attempt.subs.open_threads() == {"child": "kid"}
        assert report("kid", 0) == 0
        assert report("kid", 100) == 100
    if verdict == "cut":
        attempt.subs.interrupt_open(1)
        attempt.subs.write_off(1)
    else:
        attempt.on_event(turn("turn/completed", "child", verdict, status="completed"))
    assert not attempt.subs.open_threads()
    assert report(reading, 60) == 100
    assert report(reading, 110) == 110
    if reader == "worker":
        attempt = TurnRunner(attempt)
        attempt.outcome.thread_id = "root"
        assert report(reading, 60) == 110
        identity = link_record("kid")
        identity["params"]["item"]["agentThreadId"] = "child"
        attempt.on_event(identity)
        assert report(reading, 60) == 110
    attempt.on_event(turn("turn/started", "child", "next"))
    assert report("", 0) == 0
    assert report("next", 120) == 120
    assert report("kid", 60) == 120


@pytest.mark.parametrize("reader", ["worker", "loop"])
@pytest.mark.parametrize("thread", ["", "child"])
def test_anonymous_child_usage(reader, thread):
    from llm_agents.codex.turn import TurnRunner

    attempt = _named_reader(reader)

    def report(total):
        event = anonymous("thread/tokenUsage/updated", "kid")
        if thread:
            event["params"]["threadId"] = thread
        event["params"]["tokenUsage"] = {"total": {"inputTokens": total}}
        attempt.on_event(event)
        return _input_tokens(reader, attempt)

    attempt.on_event(anonymous("turn/started", "kid"))
    assert report(100) == 100
    attempt.on_event(anonymous("turn/completed", "kid", status="completed"))
    assert report(60) == 100
    assert report(110) == 110
    if reader == "worker":
        attempt = TurnRunner(attempt)
        attempt.outcome.thread_id = "root"
        assert report(60) == 110
        if thread:
            # An explicitly live address takes precedence over an anonymous match.
            attempt.on_event(turn("turn/started", thread, "kid"))
            assert report(0) == 0


@pytest.mark.parametrize("reader,retry", [("worker", False), ("worker", True), ("loop", False)])
@pytest.mark.parametrize("before,after", [("", "child"), ("child", ""), ("", "")])
def test_child_address_usage(reader, before, after, retry):
    from llm_agents.codex.turn import TurnRunner

    attempt = _named_reader(reader)

    def report(thread, total):
        event = anonymous("thread/tokenUsage/updated", "kid")
        if thread:
            event["params"]["threadId"] = thread
        event["params"]["tokenUsage"] = {"total": {"inputTokens": total}}
        attempt.on_event(event)
        return _input_tokens(reader, attempt)

    attempt.on_event(anonymous("turn/started", "kid"))
    assert report(before, 100) == 100
    if not after:
        attempt.on_event(_child_edit("a"))
    attempt.on_event(anonymous("turn/completed", "kid", status="completed"))
    if retry:
        attempt = TurnRunner(attempt)
        attempt.outcome.thread_id = "root"
    assert report(after, 100) == 100
    assert report(after, 60) == 100
    assert report(after, 110) == 110
    attempt.on_event(turn("turn/started", "other", "kid"))
    assert report("other", 20) == 130
    assert report("other", 0) == 110
    # Both addresses now claim the same turn. Neither owns an unaddressed update.
    assert report("", 7) == 117
    assert not attempt.subs._pending_usage


@pytest.mark.parametrize("reader", ["worker", "loop"])
def test_child_address_previous_turn(reader):
    attempt = _named_reader(reader)
    attempt.on_event(turn("turn/started", "child", "previous"))
    attempt.on_event({"method": "thread/tokenUsage/updated", "params": {
        "threadId": "child", "turnId": "previous", "tokenUsage": {"total": {"inputTokens": 40}}}})
    attempt.on_event(turn("turn/completed", "child", "previous", status="completed"))
    attempt.on_event(anonymous("turn/started", "kid"))
    event = anonymous("thread/tokenUsage/updated", "kid")
    event["params"]["tokenUsage"] = {"total": {"inputTokens": 100}}
    attempt.on_event(event)
    attempt.on_event(anonymous("turn/completed", "kid", status="completed"))
    event["params"]["threadId"] = "child"
    event["params"]["tokenUsage"] = {"total": {"inputTokens": 60}}
    attempt.on_event(event)
    assert _input_tokens(reader, attempt) == 100


@pytest.mark.parametrize("reader", ["worker", "loop"])
@pytest.mark.parametrize("link", [
    "completion", "edit", "usage", "parent", "stale", "stale-partial", "interleaved",
])
def test_child_address_partial(reader, link):
    from llm_agents.codex.turn import TurnRunner
    from llm_loop import wire

    attempt = _named_reader(reader)

    def report(name, thread="", **total):
        event = anonymous("thread/tokenUsage/updated", name)
        if thread:
            event["params"]["threadId"] = thread
        event["params"]["tokenUsage"] = {"total": total}
        attempt.on_event(event)

    def counts():
        if reader == "loop":
            return wire.codex_token_counts({"usage": attempt.stream.aggregate_usage()})
        out = attempt.outcome
        return out.input_tokens, out.cached_input_tokens, out.output_tokens

    report("previous", "child", inputTokens=40, cachedInputTokens=10, outputTokens=5)
    attempt.on_event(anonymous("turn/started", "kid"))
    if link.startswith("stale"):
        report("kid", inputTokens=30, outputTokens=50)
        if link == "stale-partial" and reader == "worker":
            attempt = TurnRunner(attempt)
            attempt.outcome.thread_id = "root"
    if link != "stale":
        report("kid", inputTokens=100)
    if link == "interleaved":
        report("previous", "child", outputTokens=6)
    if link in ("completion", "stale", "stale-partial", "interleaved"):
        attempt.on_event(turn("turn/completed", "child", "kid", status="completed"))
    elif link == "edit":
        attempt.on_event(_child_edit("a"))
    elif link == "parent":
        record = link_record("kid")
        record["params"]["item"]["agentThreadId"] = "child"
        attempt.on_event(record)
    else:
        report("kid", "child", outputTokens=6)
    expected = (40 if link == "stale" else 100, 10, 6 if link in ("usage", "interleaved") else 5)
    assert counts() == expected
    if reader == "worker":
        attempt = TurnRunner(attempt)
        attempt.outcome.thread_id = "root"
        assert counts() == expected
    attempt.on_event(turn("turn/started", "child", "next"))
    report("next", inputTokens=150)
    assert counts() == (150, *expected[1:])


@pytest.mark.parametrize("reader", ["worker", "loop"])
@pytest.mark.parametrize("case,expected", [
    ("live-reset", (50, 0, 5)),
    ("cache-reset", (110, 0, 7)),
    ("delayed-bill", (100, 10, 5)),
    ("overlap", (100, 0, 7)),
    ("late", (100, 0, 5)),
    ("below-floor", (100, 0, 5)),
])
def test_child_pending_usage(reader, case, expected):
    from llm_agents.codex.turn import TurnRunner
    from llm_loop import wire

    attempt = _named_reader(reader)

    def report(name, **total):
        event = anonymous("thread/tokenUsage/updated", name)
        if name == "previous":
            event["params"]["threadId"] = "child"
        event["params"]["tokenUsage"] = {"total": total}
        attempt.on_event(event)

    if case != "delayed-bill":
        report("previous", inputTokens=40, cachedInputTokens=0, outputTokens=5)
    attempt.on_event(anonymous("turn/started", "kid"))
    if case == "delayed-bill":
        report("kid", inputTokens=30, outputTokens=50)
        report("previous", inputTokens=40, cachedInputTokens=10, outputTokens=5)
        report("kid", inputTokens=100)
    elif case == "cache-reset":
        report("kid", inputTokens=100, cachedInputTokens=10, outputTokens=6)
        report("kid", inputTokens=110, cachedInputTokens=0, outputTokens=7)
    else:
        report("kid", inputTokens=100)
        if case == "overlap":
            report("kid", outputTokens=6)
            report("previous", outputTokens=7)
        elif case == "below-floor":
            report("kid", inputTokens=30, outputTokens=50)
        else:
            if case == "late":
                attempt.on_event(anonymous("turn/completed", "kid", status="completed"))
            report("kid", inputTokens=50)

    if case in ("late", "live-reset"):
        assert attempt.subs._pending_usage["kid"] == [
            ({"input_tokens": 100}, False), ({"input_tokens": 50}, case == "late"),
        ]
    first = attempt
    if reader == "worker":
        attempt = TurnRunner(first)
        attempt.outcome.thread_id = "root"
    attempt.on_event(_child_edit("a"))
    if reader == "worker":
        out = attempt.outcome
        assert (out.input_tokens, out.cached_input_tokens, out.output_tokens) == expected
    else:
        assert wire.codex_token_counts({"usage": attempt.stream.aggregate_usage()}) == expected
    assert not attempt.subs._pending_usage
    assert not first.subs._pending_usage
    assert ("kid",) not in attempt.subs.usage


def _check_child_logs(records, tmp_path, monkeypatch, capsys, expected):
    import json
    from types import SimpleNamespace
    from llm_agents.codex import cli

    path = tmp_path / "events.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    assert codex_events.last_turn_trace(path).file_changes == expected
    store = SimpleNamespace(has_events=lambda: True, events=lambda: iter(records))
    monkeypatch.setattr(cli, "AgentStore", lambda name: store)
    assert cli.cmd_logs(SimpleNamespace(name="w", child="", tail=0)) == 0
    assert capsys.readouterr().out.count("~ ") == expected


@pytest.mark.parametrize("reader", ["worker", "loop"])
def test_child_collision(reader, tmp_path, monkeypatch, capsys):
    attempt = _named_reader(reader)
    records = [{"_meta": codex_events.TURN_META}, turn("turn/started", "root", "first")]
    first = anonymous("item/completed", "kid")
    first["params"]["item"] = _child_edit("a")["params"]["item"]
    other = _child_edit("a")
    other["params"].update(threadId="other")
    other["params"]["item"]["changes"][0]["path"] = "b.py"
    for event in (turn("turn/started", "child", "kid"), first,
                  turn("turn/started", "other", "kid"), other, other):
        attempt.on_event(event)
        records.append(event)
    if reader == "worker":
        assert attempt.outcome.file_changes == 2
    attempt.subs.interrupt_open(1)
    attempt.subs.write_off(1)
    assert sorted(path for fate in attempt.subs.fates() for path in fate.files) == ["a.py", "b.py"]
    _check_child_logs(records, tmp_path, monkeypatch, capsys, 2)


def test_child_pending_usage_in_resend():
    from types import SimpleNamespace
    from llm_agents.codex.subagent_wait import SubAgentWait
    from llm_agents.codex.turn import _next_attempt

    def usage(**total):
        event = anonymous("thread/tokenUsage/updated", "kid")
        event["params"]["tokenUsage"] = {"total": total}
        return event

    first = _named_reader("worker")
    first.on_event(anonymous("turn/started", "kid"))
    first.on_event(usage(inputTokens=100))
    first.on_event(anonymous("turn/completed", "kid", status="completed"))
    first.servers = SimpleNamespace(wait=SubAgentWait(log=lambda _: None, name="w"),
                                    session=None)
    attempts = [first]
    _next_attempt(attempts, "resume")
    resent = attempts[-1]
    resent.outcome.thread_id = "root"
    resent.on_event(usage(outputTokens=6))
    resent.on_event(_child_edit("a"))

    assert (resent.outcome.input_tokens, resent.outcome.output_tokens) == (100, 6)
    assert resent.subs is first.subs
    assert resent.subs.usage["child"] == {"input_tokens": 100, "output_tokens": 6}
    assert not resent.subs._pending_usage
    assert ("kid",) not in resent.subs.usage


@pytest.mark.parametrize("reader,followup", [
    ("worker", "before"), ("worker", "after"), ("worker", ""), ("loop", "")])
def test_bound_child_usage_collision(reader, followup):
    from llm_agents.codex.turn import TurnRunner

    attempt = _named_reader(reader)

    def report(thread, total):
        attempt.on_event({"method": "thread/tokenUsage/updated", "params": {
            "threadId": thread, "turnId": "kid", "tokenUsage": {"total": {"inputTokens": total}}}})
        return _input_tokens(reader, attempt)

    attempt.on_event(anonymous("turn/completed", "kid", status="completed"))
    if followup == "before":
        attempt = TurnRunner(attempt)
        attempt.outcome.thread_id = "root"
    assert report("a", 100) == 100
    if followup == "after":
        attempt = TurnRunner(attempt)
        attempt.outcome.thread_id = "root"
    attempt.on_event(turn("turn/started", "b", "kid"))
    assert report("b", 40) == 140
    assert report("a", 10) == 140
    assert report("a", 110) == 150
    assert report("b", 0) == 110
    if reader == "worker":
        attempt.on_event(turn("turn/completed", "b", "kid", status="completed"))
        attempt = TurnRunner(attempt)
        attempt.outcome.thread_id = "root"
        assert report("a", 10) == 110
        attempt.on_event(turn("turn/started", "a", "kid"))
        assert report("a", 0) == 0


def test_inherited_spawn_usage():
    from llm_agents.codex.turn import TurnRunner

    worker = _named_reader("worker")
    spawn = link_record("a")
    spawn["params"]["item"].update(kind="started", id="spawn")

    def report(total):
        worker.on_event({"method": "thread/tokenUsage/updated", "params": {
            "threadId": "kid", "tokenUsage": {"total": {"inputTokens": total}}}})
        return worker.outcome.input_tokens

    worker.on_event(spawn)
    worker.on_event(turn("turn/started", "kid", "a"))
    assert report(100) == 100
    worker.on_event(turn("turn/completed", "kid", "a", status="completed"))
    worker = TurnRunner(worker)
    worker.outcome.thread_id = "root"
    worker.turn_start_answered("first")
    worker.on_event(spawn)
    assert worker.subs.open_threads() == {"kid": ""}
    assert report(60) == 100
    worker.on_event(turn("turn/started", "kid", "b"))
    assert report(0) == 0


def _child_edit(key):
    return {"method": "item/completed", "params": {
        "threadId": "child", "turnId": "kid", "item": {
            "type": "fileChange", "id": key, "changes": [{"path": "a.py"}]}}}


@pytest.mark.parametrize("reader", ["worker", "loop"])
@pytest.mark.parametrize("order", ["named", "anonymous-first", "anonymous-last"])
def test_child_files_in_resend(reader, order, tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace
    from llm_agents.codex.subagent_wait import SubAgentWait
    from llm_agents.codex.turn import _carry_over, _next_attempt

    worker = _named_reader(reader)
    records = [{"_meta": codex_events.TURN_META}, turn("turn/started", "root", "first")]

    def deliver(event):
        records.append(event)
        worker.on_event(event)

    def edit(key, threadless):
        event = _child_edit(key)
        if threadless:
            params = event["params"]
            del params["threadId"]
            params["turn"] = {"id": "kid", "rootTurnId": "first"}
        return event

    deliver(anonymous("turn/started", "kid") if order == "anonymous-first"
            else turn("turn/started", "child", "kid"))
    for key in ("a", "a", "b"):
        deliver(edit(key, order == "anonymous-first"))
    worker.subs.interrupt_open(1)
    worker.subs.write_off(1)
    if reader == "worker":
        assert worker.outcome.file_changes == 2
        worker.servers = SimpleNamespace(wait=SubAgentWait(log=lambda _: None, name="w"),
                                         session=None)
        attempts = [worker]
        assert _next_attempt(attempts, "resume").count("a.py") == 2
        worker = attempts[-1]
        worker.outcome.thread_id = "root"
        deliver(edit("a", order == "anonymous-last"))
        _carry_over(attempts[0], worker)
        assert worker.outcome.file_changes == 2
    else:
        deliver(edit("a", order == "anonymous-last"))
    fate, = worker.subs.fates()
    assert fate.files == ["a.py", "a.py"]
    assert worker.subs.retry_prompt("retry", "worker", 1).text.count("a.py") == 2

    _check_child_logs(records, tmp_path, monkeypatch, capsys, 2)
    other = _child_edit("a")
    other["params"]["threadId"] = "other"
    deliver(other)
    if reader == "worker":
        assert worker.outcome.file_changes == 3
    deliver(edit("a", True))
    # With two candidates only an exact replay can be identified.
    expected = 4 if order == "named" else 3
    if reader == "worker":
        assert worker.outcome.file_changes == expected
    _check_child_logs(records, tmp_path, monkeypatch, capsys, expected)


def test_worker_child_replay_links_anonymous_start():
    from llm_agents.codex.turn import TurnRunner

    first = _named_reader("worker")
    first.on_event(_child_edit("a"))
    follow = TurnRunner(first)
    follow.outcome.thread_id = "root"
    follow.on_event(anonymous("turn/started", "kid"))
    assert follow.subs.open_threads() == {("kid",): "kid"}
    follow.on_event(_child_edit("a"))
    assert follow.subs.open_threads() == {"child": "kid"}
    assert follow.outcome.file_changes == 0
    follow.subs.interrupt_open(1)
    follow.subs.write_off(1)
    fate, = follow.subs.fates()
    assert fate.files == []


def test_partial_totals_in_both_codex_readers():
    from llm_agents.codex.turn import TurnRunner
    from llm_loop import wire

    reader = providers._CodexAppProcess(Server("timeout"), [], "root", "first").stdout
    worker = TurnRunner()
    worker.outcome.thread_id = "root"
    worker.turn_start_answered("first")

    def report(thread, total, expected, *, late=False):
        event = {"method": "thread/tokenUsage/updated", "params": {
            "threadId": thread, "turnId": "first", "tokenUsage": {"total": total}}}
        reader.observe_usage(event, late=late)
        worker.on_event(event)
        out = worker.outcome
        assert wire.codex_token_counts({"usage": reader.aggregate_usage()}) == expected
        assert (out.input_tokens, out.cached_input_tokens, out.output_tokens) == (
            expected or (0, 0, 0))

    report("root", {"inputTokens": None}, None)
    report("root", {"inputTokens": 23, "cachedInputTokens": 9, "outputTokens": 8}, (23, 9, 8))
    report("child", {"inputTokens": 7}, (30, 9, 8))
    report("root", {"inputTokens": 24}, (31, 9, 8))
    report("root", {"totalTokens": 32}, (31, 9, 8))
    for bad in (None, True, False, -1, 1.5, "42", [], {}):
        report("root", {"inputTokens": bad, "cachedInputTokens": bad, "outputTokens": bad},
               (31, 9, 8))
    report("root", {"inputTokens": 25, "outputTokens": None}, (32, 9, 8), late=True)
    report("root", {"cachedInputTokens": 0}, (32, 0, 8))
    report("root", {"inputTokens": 0, "cachedInputTokens": 0, "outputTokens": 0}, (7, 0, 0))
    report("root", {"cachedInputTokens": 4, "outputTokens": 3}, (7, 4, 3))
    worker.on_event(turn("turn/completed", "root", "first", status="completed"))
    report("root", {"inputTokens": 50, "cachedInputTokens": 0}, (7, 4, 3), late=True)
    report("root", {"inputTokens": 50, "outputTokens": False}, (57, 4, 3), late=True)


def test_stream_usage_survives_empty_updates_per_thread():
    def stream(root):
        return providers._CodexAppProcess(Server("timeout"), [], root, "first").stdout

    def report(thread, usage):
        reader.observe_usage({"method": "thread/tokenUsage/updated", "params": {
            "threadId": thread, "tokenUsage": usage}})

    reader = stream("root")
    report("root", {"total": {"inputTokens": 23}})
    report("child", {"total": {"inputTokens": 7}})
    for empty in (None, {}, {"total": {}}, {"last": {"totalTokens": 5}}):
        report("root", empty)
        assert reader.aggregate_usage()["input_tokens"] == 30
    report("root", {"total": {"inputTokens": 0}})
    assert reader.aggregate_usage()["input_tokens"] == 7
    reader = stream("next")
    report("next", None)
    assert reader.aggregate_usage() is None


@pytest.mark.parametrize("phase", ["buffer", "overlap", "live", "failed", "follow"])
@pytest.mark.parametrize("newest_first", [True, False])
def test_stream_waits_for_both_automatic_turns(phase, newest_first):
    server = Server("completed")
    child, answer, verdict, late, end = server.events
    starts = [turn("turn/started", "root", name) for name in ("older", "newer")]
    before = message("root", "newer", "early", phase="final_answer")
    prefix = [child, answer, verdict]
    buffered = []
    pending = []
    if phase == "follow":
        server.follow_up.extend([before, *starts])
        pending = [*prefix, late, end]
    elif phase in ("live", "failed"):
        buffered = [*prefix, before]
        pending = [*starts, late, end]
    elif phase == "overlap":
        buffered = [child, before, starts[0]]
        pending = [starts[1], answer, verdict, late, end]
    else:
        buffered = [*prefix, before, *starts, late, end]
    order = ("newer", "older") if newest_first else ("older", "newer")
    tail = []
    for index, name in enumerate(order):
        tail.extend([
            message("root", name, name, phase="final_answer"),
            {"method": "item/completed", "params": {"threadId": "root", "turnId": name,
                "item": {"type": "commandExecution", "command": name, "exitCode": 0}}},
            {"method": "thread/tokenUsage/updated", "params": {"threadId": "root", "turnId": name,
                "tokenUsage": {"total": {"inputTokens": 20 + index}}}},
            turn("turn/completed", "root", name,
                 status="failed" if name == ("newer" if phase == "failed" else "older")
                 else "completed"),
        ])
    server.events = deque([*pending, *tail])
    proc = providers._CodexAppProcess(server, buffered, "root", "first")
    request = server.request
    take = server.take

    def dispatch(*args, **kwargs):
        assert not proc.stdout._wait.turns.active
        assert list(server.events) == (tail if phase == "follow" else [])
        return request(*args, **kwargs)

    def read(*args):
        assert server.events, "read past the last active turn"
        if len(server.events) <= 4:
            assert proc.turn_id == order[-1]
        return take(*args)

    server.take = read
    server.request = dispatch
    events = list(proc.stdout)
    assert not server.events
    assert [call["method"] for call in server.calls] == (
        ["turn/start"] if phase in ("buffer", "follow", "overlap") else [])
    assert [e["item"]["command"] for e in events
            if e.get("item", {}).get("type") == "command_execution"] == list(order)
    texts = [e["item"]["text"] for e in events
             if e.get("item", {}).get("type") == "agent_message"]
    if phase == "live":
        assert texts[:-1] == ["initial answer", "early", "newer"]
        assert texts[-1].startswith("early\n\nnewer\n\n### Sub-agents")
        assert proc.stdout._wait.message() == "early\n\nnewer"
    else:
        assert not {"early", "older", "newer"}.intersection(texts)
        assert proc.stdout._wait.message() == (
            "initial answer" if phase == "failed" else "combined answer")
    assert bool(proc.stdout._wait.sub_agents.failure) == (phase == "failed")
    assert [e["type"] for e in events if e["type"].startswith("turn.")] == ["turn.completed"]
    assert events[-1]["usage"]["input_tokens"] == 21


@pytest.mark.parametrize("order", list(permutations(("older", "newer", "child"))))
@pytest.mark.parametrize("failed", ["older", "newer", None])
def test_child_credit_ends_at_selected_verdict(order, failed):
    server = Server("completed")
    # The child's real verdict is already queued, even during settling.
    server.send_request = server.calls.append
    child, answer, verdict, late, end = server.events
    server.events = deque([turn("turn/started", "root", name) for name in ("older", "newer")])
    for name in order:
        if name == "child":
            server.events.extend([late, end])
        else:
            server.events.extend([message("root", name, name),
                                  turn("turn/completed", "root", name,
                                       status="failed" if name == failed else "completed")])
    proc = providers._CodexAppProcess(server, [child, answer, verdict], "root", "first")
    events = list(proc.stdout)
    wait = proc.stdout._wait
    assert not server.events
    owed = order.index("child") > order.index("newer")
    if failed == "newer":
        assert wait.sub_agents.failure
        assert [body["method"] for body in server.calls] == (
            ["turn/interrupt"] if order[-1] == "child" else [])
        assert wait.message() == "initial answer" and "late finding" in str(events)
    else:
        assert [body["method"] for body in server.calls] == (["turn/start"] if owed else [])
        assert wait.message() == ("combined answer" if owed else "newer")
    assert events[-1]["type"] == "turn.completed"


@pytest.mark.parametrize("late_child", [True, False])
@pytest.mark.parametrize("third_first", [True, False])
@pytest.mark.parametrize("failure", [None, "newer", "third", "silent"])
def test_third_continuation_preserves_answer_and_credit(late_child, third_first, failure):
    server = Server("completed")
    child, answer, verdict, late, end = server.events
    pending = [turn("turn/started", "root", name) for name in ("older", "newer")]
    if not late_child:
        pending.extend([late, end])
    pending.extend([message("root", "newer", "second answer"),
                    turn("turn/completed", "root", "newer",
                         status="failed" if failure == "newer" else "completed")])
    if late_child:
        pending.extend([late, end])
    pending.append(turn("turn/started", "root", "third"))
    if failure != "silent":
        pending.append(message("root", "third", "third answer"))
    for name in (("third", "older") if third_first else ("older", "third")):
        pending.append(turn("turn/completed", "root", name,
                            status="failed" if name == failure else "completed"))
    server.events = deque(pending)
    proc = providers._CodexAppProcess(server, [child, answer, verdict], "root", "first")
    events = list(proc.stdout)
    assert not server.events
    owed = failure == "newer" or (late_child and failure != "third")
    assert [call["method"] for call in server.calls] == (["turn/start"] if owed else [])
    expected = ("combined answer" if owed else
                "second answer" if failure in ("third", "silent") else "third answer")
    assert proc.stdout._wait.message() == expected
    if failure in ("third", "newer"):
        assert ("third answer" if failure == "third" else "second answer") not in str(events)
    assert events[-1]["type"] == "turn.completed"


@pytest.mark.parametrize("answer", ["silent", "early", "live"])
@pytest.mark.parametrize("older_first", [True, False])
@pytest.mark.parametrize("older_status", ["completed", "failed"])
def test_superseded_draft(answer, older_first, older_status):
    server = Server("completed")
    child, initial, verdict, late, end = server.events
    older = turn("turn/completed", "root", "older", status=older_status)
    newer = turn("turn/started", "root", "newer")
    pending = [turn("turn/started", "root", "older"),
               message("root", "older", "unfinished"), late, end]
    if answer == "early":
        pending.append(message("root", "newer", "replacement"))
    pending.extend([newer, newer])
    if answer == "live":
        pending.append(message("root", "newer", "replacement"))
    if older_first:
        pending.append(older)
    pending.append(turn("turn/completed", "root", "newer", status="completed"))
    if not older_first:
        pending.extend([turn("turn/started", "root", "third"),
                        message("root", "third", "failed draft"),
                        turn("turn/completed", "root", "third", status="failed"), older])
    server.events = deque(pending)
    proc = providers._CodexAppProcess(server, [child, initial, verdict], "root", "first")
    events = list(proc.stdout)
    assert not server.calls and not server.events
    assert proc.stdout._wait.message() == (
        "initial answer" if answer == "silent" else "replacement")
    assert "unfinished" not in str([e.get("item", {}).get("text", "").split("\n")[0]
                                    for e in events])
    assert "failed draft" not in str(events)
    assert sum(e.get("item", {}).get("text") == "replacement" for e in events) == (
        0 if answer == "silent" else 1)


@pytest.mark.parametrize("phase", ["initial", "follow", "live"])
@pytest.mark.parametrize("replay", ["completion", "item", "retry"])
def test_network_during_sibling_drain(clock, phase, replay):
    clock.now = 1.0
    server = Server("completed")
    child, initial, verdict, late, end = server.events
    selected = {"initial": "first", "follow": "follow-up", "live": "newer"}[phase]
    done = turn("turn/completed", "root", selected, status="completed")
    start = turn("turn/started", "root", "older")
    retry = network_retry("older")
    repeated = {"completion": dict(done), "item": message("root", selected, "stale"),
                "retry": network_retry(selected)}[replay]
    tail = [repeated, turn("turn/completed", "root", "older", status="completed")]
    prefix = [initial, verdict]
    if phase == "initial":
        prefix.extend([start, retry])
    elif phase == "follow":
        prefix.insert(0, child)
        tail[:0] = [late, end]

        def request(body, on_other, **kwargs):
            for event in (done, start, retry):
                on_other(event)
            return {"turn": {"id": selected}}

        server.request = request
    else:
        prefix.insert(0, child)
        tail[:0] = [start, turn("turn/started", "root", selected), late, end, done, retry]
    server.events = deque(tail)
    proc = providers._CodexAppProcess(server, prefix, "root", "first")
    network = proc.stdout._wait.network
    take = server.take

    def read(*args):
        event = take(*args)
        if event is repeated or event is tail[-1]:
            assert proc.turn_id == "older" and network.started == 1.0
            assert network.tries == 1
            clock.now += 1
        return event

    server.take = read
    events = list(proc.stdout)
    assert not server.events and "stale" not in str(events)
    assert network.started is None and network.total_s == 2.0


def network_retry(name, thread="root"):
    return {"method": "error", "params": {"threadId": thread, "turnId": name,
            "willRetry": True, "error": {"codexErrorInfo": "responseStreamDisconnected",
                                        "message": "Waiting for network"}}}


@pytest.mark.parametrize("reader", ["loop", "worker"])
def test_network_late_child_completion(clock, reader):
    wait = _named_reader(reader)
    network = wait.network
    wait.on_event(network_retry("T1", "A"))
    clock.now = 10.0
    wait.on_event(network_retry("T2", "A"))
    clock.now = 20.0
    wait.on_event(turn("turn/completed", "A", "T1", status="completed"))
    clock.now = 30.0
    assert network.seconds(clock.now) == 30
    assert network.pending_turns == {"A": "T2"}
    wait.on_event(turn("turn/completed", "A", "T2", status="completed"))
    assert not network.pending
    assert network.total_s == network.child_s == 30


@pytest.mark.parametrize("reader", ["loop", "worker"])
def test_network_unseen_verdict_during_announced_child_turn(clock, reader):
    wait = _named_reader(reader)
    wait.on_event(turn("turn/started", "A", "T2"))
    wait.on_event(network_retry("T2", "A"))
    clock.now = 10.0
    wait.on_event(turn("turn/completed", "A", "unknown", status="completed"))
    assert wait.network.pending_turns == {"A": "T2"}
    clock.now = 20.0
    wait.on_event(turn("turn/completed", "A", "T2", status="completed"))
    assert wait.network.child_s == 20


@pytest.mark.parametrize("reader", ["loop", "worker"])
@pytest.mark.parametrize("prior", ["started", "retry_before_start", "recovered", "completed", "item", "overlap"])
@pytest.mark.parametrize("late", ["completion", "item", "retry"])
def test_network_old_child_without_pending_wait(clock, reader, prior, late):
    wait = _named_reader(reader)
    network = wait.network
    old_item = message("A", "T1", "previous")
    old_end = turn("turn/completed", "A", "T1", status="completed")
    if prior == "recovered":
        wait.on_event(network_retry("T1", "A"))
        clock.now = 5.0
        wait.on_event(old_item)
    elif prior in ("started", "retry_before_start"):
        wait.on_event(turn("turn/started", "A", "T1"))
        if prior == "retry_before_start":
            wait.on_event(network_retry("T2", "A"))
        wait.on_event(turn("turn/started", "A", "T2"))
    elif prior == "overlap":
        wait.on_event(turn("turn/started", "A", "earlier"))
        wait.on_event(old_item)
        wait.on_event(turn("turn/completed", "A", "earlier", status="completed"))
    else:
        wait.on_event(old_end if prior == "completed" else old_item)
    assert not network.pending
    clock.now = 10.0
    wait.on_event(network_retry("T2", "A"))
    clock.now = 20.0
    wait.on_event({"completion": old_end, "item": old_item, "retry": network_retry("T1", "A")}[late])
    assert network.pending_turns == {"A": "T2"}
    clock.now = 300.0
    wait.on_event(network_retry("T2", "A"))
    assert network.pending == {"A": clock.now}
    clock.now = 400.0
    wait.on_event(turn("turn/completed", "A", "T2", status="completed"))
    assert not network.pending
    assert network.total_s == network.child_s == (395 if prior == "recovered" else 390)


@pytest.mark.parametrize("reader", ["loop", "worker"])
@pytest.mark.parametrize("recovery", ["completion", "item", "retry"])
@pytest.mark.parametrize("order", ["start_first", "retry_first"])
def test_network_announced_child_transport(clock, reader, recovery, order):
    wait = _named_reader(reader)
    start = turn("turn/started", "A", "T1")
    if order == "retry_first":
        wait.on_event(network_retry("T1", "A"))
    wait.on_event(start)
    assert not wait.network.pending
    clock.now = 10.0
    wait.on_event(network_retry("transport", "A"))
    assert wait.network.pending == {"A": 10}
    clock.now = 20.0
    if recovery == "retry":
        wait.on_event(network_retry("T1", "A"))
        assert wait.network.pending_turns == {"A": "T1"}
        clock.now = 30.0
    if recovery == "item":
        wait.on_event(message("A", "T1", "answer"))
    else:
        wait.on_event(turn("turn/completed", "A", "T1", status="completed"))
    assert not wait.network.pending
    assert wait.network.seconds(400) == wait.network.child_s == clock.now - 10


@pytest.mark.parametrize("reader", ["loop", "worker"])
@pytest.mark.parametrize("late", ["item", "completion"])
@pytest.mark.parametrize("delayed_start", [False, True])
def test_network_repeated_child_wait(clock, reader, late, delayed_start):
    wait = _named_reader(reader)
    wait.on_event(turn("turn/started", "A", "T1"))
    wait.on_event(network_retry("X", "A"))
    clock.now = 10.0
    if late == "item":
        wait.on_event(message("A", "T1", "answer"))
    else:
        wait.on_event(turn("turn/completed", "A", "T1", status="completed"))
    assert not wait.network.pending
    if delayed_start:
        wait.on_event(turn("turn/started", "A", "X"))
    clock.now = 20.0
    wait.on_event(network_retry("X", "A"))
    assert wait.network.pending == {"A": 20}
    if delayed_start:
        wait.on_event(message("A", "T1", "late"))
        assert wait.network.pending == {"A": 20}
    clock.now = 30.0
    owner = "T1" if late == "item" and not delayed_start else "X"
    wait.on_event(turn("turn/completed", "A", owner, status="completed"))
    assert not wait.network.pending
    assert wait.network.seconds(400) == wait.network.child_s == 20


@pytest.mark.parametrize("reader", ["loop", "worker"])
def test_network_delayed_start_after_retry_replacement(clock, reader):
    wait = _named_reader(reader)
    wait.on_event(network_retry("X", "A"))
    wait.on_event(network_retry("Y", "A"))
    clock.now = 10.0
    wait.on_event(network_retry("X", "A"))
    assert wait.network.pending_turns == {"A": "Y"}
    wait.on_event(turn("turn/started", "A", "X"))
    assert not wait.network.pending
    clock.now = 20.0
    wait.on_event(network_retry("X", "A"))
    assert wait.network.pending == {"A": 20}
    clock.now = 30.0
    wait.on_event(turn("turn/completed", "A", "X", status="completed"))
    assert not wait.network.pending and wait.network.child_s == 20


@pytest.mark.parametrize("reader", ["loop", "worker"])
@pytest.mark.parametrize("retries,order", [
    (retries, "".join(order)) for retries in ("PQR", "SQPR") for order in permutations(retries)
])
def test_network_start_order_after_retries(clock, reader, retries, order):
    wait = _named_reader(reader)
    for name in retries:
        wait.on_event(network_retry(name, "A"))
    # Only a turn later in retry order can replace the last confirmed owner.
    owner = ""
    for name in order:
        clock.now += 10
        wait.on_event(turn("turn/started", "A", name))
        if not owner or retries.index(name) > retries.index(owner):
            owner = name
            assert not wait.network.pending
        else:
            assert wait.network.pending_turns == {"A": owner}
        wait.on_event(network_retry(owner, "A"))
        assert wait.network.pending == {"A": clock.now}
    clock.now += 10
    wait.on_event(turn("turn/completed", "A", retries[-1], status="completed"))
    assert not wait.network.pending and wait.network.child_s == clock.now


@pytest.mark.parametrize("reader", ["loop", "worker"])
def test_network_isolated_before_delayed_start(clock, reader):
    wait = _named_reader(reader)
    wait.on_event(turn("turn/started", "A", "T1"))
    wait.on_event(message("A", "W", "old"))
    wait.on_event(network_retry("X", "A"))
    wait.on_event(network_retry("Z", "A"))
    clock.now = 10.0
    wait.on_event(turn("turn/started", "A", "X"))
    wait.on_event(network_retry("X", "A"))
    clock.now = 20.0
    wait.on_event({"method": "item/started", "params": {
        "threadId": "A", "turnId": "W", "item": {"type": "commandExecution", "id": "work"}}})
    assert wait.network.pending_turns == {"A": "X"}
    clock.now = 30.0
    wait.on_event(turn("turn/completed", "A", "X", status="completed"))
    assert not wait.network.pending and wait.network.child_s == 30


@pytest.mark.parametrize("reader", ["loop", "worker"])
@pytest.mark.parametrize("sequence", ["WXZ", "XWZ", "XZW", "WXZW", "XWZW"])
@pytest.mark.parametrize("owner", ["X", "Z"])
def test_network_isolated_first_observation(clock, reader, sequence, owner):
    wait = _named_reader(reader)
    wait.on_event(turn("turn/started", "A", "T1"))
    for name in sequence:
        wait.on_event(message("A", "W", "item") if name == "W" else network_retry(name, "A"))
    clock.now = 10.0
    wait.on_event(turn("turn/started", "A", owner))
    wait.on_event(network_retry(owner, "A"))
    assert wait.network.pending_turns == {"A": owner}
    clock.now = 20.0
    wait.on_event(turn("turn/started", "A", "W"))
    if sequence.index("W") < sequence.index(owner):
        assert wait.network.pending_turns == {"A": owner}
    else:
        assert not wait.network.pending
        owner = "W"
    clock.now = 30.0
    wait.on_event(network_retry(owner, "A"))
    assert wait.network.pending == {"A": clock.now}
    clock.now = 40.0
    wait.on_event(turn("turn/completed", "A", owner, status="completed"))
    assert not wait.network.pending and wait.network.child_s == (30 if owner == "W" else 40)


@pytest.mark.parametrize("reader", ["loop", "worker"])
@pytest.mark.parametrize("method", ["item/started", "item/agentMessage/delta"])
@pytest.mark.parametrize("starts", ["XW", "WX"])
@pytest.mark.parametrize("retry_at", ["before_item", "between", "after_live"])
def test_network_isolated_turn_becomes_active(clock, reader, method, starts, retry_at):
    wait = _named_reader(reader)
    wait.on_event(turn("turn/started", "A", "T1"))
    if retry_at == "before_item":
        wait.on_event(network_retry("X", "A"))
    wait.on_event(message("A", "W", "item"))
    if retry_at == "between":
        wait.on_event(network_retry("X", "A"))
    clock.now = 10.0
    wait.on_event({"method": method, "params": {
        "threadId": "A", "turnId": "W", "delta": "work",
        "item": {"type": "commandExecution", "id": "work"}}})
    assert not wait.network.pending
    if retry_at == "after_live":
        wait.on_event(network_retry("X", "A"))

    first, second = starts
    clock.now = 20.0
    wait.on_event(turn("turn/started", "A", first))
    wait.on_event(network_retry(first, "A"))
    assert wait.network.pending_turns == {"A": first}
    clock.now = 30.0
    wait.on_event(turn("turn/started", "A", second))
    owner = "X" if retry_at == "after_live" else "W"
    assert wait.network.pending_turns == ({} if second == owner else {"A": owner})
    wait.on_event(network_retry(owner, "A"))
    assert wait.network.pending_turns == {"A": owner}
    assert wait.network.pending == {"A": clock.now}
    clock.now = 40.0
    wait.on_event(turn("turn/completed", "A", owner, status="completed"))
    assert not wait.network.pending and wait.network.child_s == 30


@pytest.mark.parametrize("reader", ["loop", "worker"])
def test_network_successor_after_delayed_start(clock, reader):
    wait = _named_reader(reader)
    wait.on_event(network_retry("X", "A"))
    wait.on_event(network_retry("Y", "A"))
    clock.now = 10.0
    wait.on_event(turn("turn/started", "A", "X"))
    assert not wait.network.pending
    wait.on_event(turn("turn/started", "A", "Y"))
    clock.now = 20.0
    wait.on_event(network_retry("Y", "A"))
    assert wait.network.pending_turns == {"A": "Y"}
    clock.now = 30.0
    wait.on_event(turn("turn/completed", "A", "Y", status="completed"))
    assert not wait.network.pending and wait.network.child_s == 20


@pytest.mark.parametrize("reader", ["loop", "worker"])
@pytest.mark.parametrize("waiting", [False, True])
def test_network_successor_after_replayed_start(clock, reader, waiting):
    wait = _named_reader(reader)
    wait.on_event(turn("turn/started", "A", "T1"))
    wait.on_event({"method": "item/started", "params": {
        "threadId": "A", "turnId": "T2", "item": {"type": "commandExecution", "id": "work"}}})
    if waiting:
        wait.on_event(network_retry("T2", "A"))
    clock.now = 10.0
    wait.on_event(turn("turn/started", "A", "T1"))
    if waiting:
        assert wait.network.pending_turns == {"A": "T2"}
    clock.now = 20.0
    wait.on_event(turn("turn/started", "A", "T2"))
    assert not wait.network.pending
    clock.now = 30.0
    wait.on_event(network_retry("T2", "A"))
    assert wait.network.pending_turns == {"A": "T2"}
    clock.now = 40.0
    wait.on_event(turn("turn/completed", "A", "T2", status="completed"))
    assert not wait.network.pending and wait.network.child_s == (30 if waiting else 10)


@pytest.mark.parametrize("reader", ["loop", "worker"])
@pytest.mark.parametrize("shared", [False, True])
def test_network_threadless_announced_child(clock, reader, shared):
    wait = _named_reader(reader)
    wait.on_event(turn("turn/started", "A", "T1"))
    if shared:
        wait.on_event(turn("turn/started", "B", "T1"))
    wait.on_event(network_retry("transport", "A"))
    clock.now = 10.0
    end = turn("turn/completed", "A", "T1", rootTurnId="first", status="completed")
    del end["params"]["threadId"]
    wait.on_event(end)
    if shared:
        assert wait.network.pending == {"A": 0}
        clock.now = 20.0
        wait.on_event(turn("turn/completed", "A", "T1", status="completed"))
    assert not wait.network.pending
    assert wait.network.child_s == clock.now


@pytest.mark.parametrize("reader", ["loop", "worker"])
def test_network_unseen_child_item_completion(clock, reader):
    wait = _named_reader(reader)
    wait.on_event(turn("turn/started", "A", "T2"))
    wait.on_event(network_retry("T2", "A"))
    clock.now = 10.0
    wait.on_event(message("A", "T1", "late"))
    assert wait.network.pending_turns == {"A": "T2"}
    clock.now = 300.0
    wait.on_event(network_retry("T2", "A"))
    assert wait.network.pending == {"A": 300}
    clock.now = 400.0
    wait.on_event(turn("turn/completed", "A", "T2", status="completed"))
    assert not wait.network.pending and wait.network.child_s == 400


@pytest.mark.parametrize("reader", ["loop", "worker"])
@pytest.mark.parametrize("prior", [
    "retry", "active", "transport", "recovered", "replacement", "transport_item",
])
def test_network_child_predecessor_replay(clock, reader, prior):
    wait = _named_reader(reader)
    if prior != "retry":
        wait.on_event(turn("turn/started", "A", "T1"))
    if prior == "active":
        wait.on_event({"method": "item/started", "params": {
            "threadId": "A", "turnId": "T2", "item": {"type": "commandExecution", "id": "work"}}})
    else:
        wait.on_event(network_retry("X", "A"))
    if prior in ("recovered", "replacement"):
        wait.on_event(message("A", "T1", "answer"))
    elif prior == "transport_item":
        wait.on_event(message("A", "X", "answer"))
    if prior != "replacement":
        wait.on_event(turn("turn/started", "A", "T2"))
    clock.now = 10.0
    wait.on_event(network_retry("T2", "A"))
    clock.now = 20.0
    if prior in ("recovered", "replacement", "transport_item"):
        wait.on_event(network_retry("X", "A"))
    else:
        wait.on_event(turn("turn/started", "A", "T1" if prior == "active" else "X"))
    assert wait.network.pending_turns == {"A": "T2"}
    clock.now = 300.0
    wait.on_event(network_retry("T2", "A"))
    assert wait.network.pending == {"A": clock.now}
    clock.now = 400.0
    wait.on_event(turn("turn/completed", "A", "T2", status="completed"))
    assert not wait.network.pending and wait.network.child_s == 390


@pytest.mark.parametrize("reader", ["loop", "worker"])
@pytest.mark.parametrize("method", ["item/started", "item/agentMessage/delta"])
def test_network_child_live_after_isolated_completion(clock, reader, method):
    wait = _named_reader(reader)
    wait.on_event(turn("turn/started", "A", "T1"))
    wait.on_event(network_retry("T1", "A"))
    clock.now = 10.0
    wait.on_event(message("A", "T2", "first"))
    assert wait.network.pending_turns == {"A": "T1"}
    clock.now = 20.0
    wait.on_event({"method": method, "params": {
        "threadId": "A", "turnId": "T2", "delta": "work",
        "item": {"type": "commandExecution", "id": "work"}}})
    assert not wait.network.pending
    clock.now = 30.0
    wait.on_event(network_retry("T2", "A"))
    assert wait.network.pending == {"A": clock.now}
    clock.now = 40.0
    wait.on_event(turn("turn/completed", "A", "T2", status="completed"))
    assert not wait.network.pending and wait.network.child_s == 30


def test_network_worker_bare_transport_heartbeat(clock):
    wait = _named_reader("worker")
    wait.on_event(network_retry("transport"))
    clock.now = 100.0
    wait.on_event(network_retry("T2", "A"))
    clock.now = 300.0
    heartbeat = network_retry("transport")
    del heartbeat["params"]["threadId"]
    wait.on_event(heartbeat)
    assert wait.network.pending == {"root": 300, "A": 100}
    clock.now = 400.0
    wait.on_event(turn("turn/completed", "A", "T2", status="completed"))
    clock.now = 500.0
    wait.on_event(message("root", "first", "answer"))
    assert not wait.network.pending and wait.network.total_s == 500


@pytest.mark.parametrize("reader", ["loop", "worker"])
@pytest.mark.parametrize("replay", [False, True])
def test_network_child_retry_replacement(clock, reader, replay):
    wait = _named_reader(reader)
    network = wait.network
    wait.on_event(network_retry("T1", "A"))
    clock.now = 10.0
    wait.on_event(network_retry("T2", "A"))
    if replay:
        clock.now = 20.0
        wait.on_event(network_retry("T1", "A"))
        assert network.pending_turns == {"A": "T2"}
    clock.now = 30.0
    wait.on_event(turn("turn/completed", "A", "T2", status="completed"))
    assert not network.pending
    assert network.tries == 2 and network.last == 10
    clock.now = 40.0
    assert network.seconds(clock.now) == network.child_s == 30
    # Supersession on A does not disqualify an explicit binding on B.
    wait.on_event(network_retry("T1", "B"))
    assert network.pending_turns == {"B": "T1"}
    clock.now = 50.0
    wait.on_event(turn("turn/completed", "B", "T1", status="completed"))
    assert network.seconds(400) == network.child_s == 40


@pytest.mark.parametrize("reader", ["loop", "worker"])
@pytest.mark.parametrize("announced,method", [
    (False, "turn/started"), (False, "item/started"), (False, "turn/completed"), (False, "error"),
    (True, "turn/started"), (True, "item/started"), (True, "error"),
])
def test_network_child_progress_without_old_completion(clock, reader, announced, method):
    wait = _named_reader(reader)
    if announced:
        wait.on_event(turn("turn/started", "A", "T1"))
    wait.on_event(network_retry("T1", "A"))
    clock.now = 10.0
    if method.startswith("turn/"):
        status = "completed" if method == "turn/completed" else "inProgress"
        wait.on_event(turn(method, "A", "T2", status=status))
    else:
        fields = ({"error": {"message": "failed"}} if method == "error" else
                  {"item": {"type": "commandExecution", "id": "work"}})
        wait.on_event({"method": method, "params": {"threadId": "A", "turnId": "T2", **fields}})
    assert not wait.network.pending
    clock.now = 20.0
    if method == "turn/started":
        wait.on_event(message("A", "T2", "answer"))
        wait.on_event(turn("turn/completed", "A", "T2", status="completed"))
    wait.on_event(network_retry("T1", "A"))
    assert wait.network.seconds(400) == wait.network.child_s == 10


@pytest.mark.parametrize("reader", ["loop", "worker"])
@pytest.mark.parametrize("shared", [False, True])
def test_network_bare_owner_transition(clock, reader, shared):
    wait = _named_reader(reader)
    wait.on_event(turn("turn/completed", "root", "first", status="completed"))
    wait.on_event(turn("turn/started", "root", "older"))
    wait.on_event(network_retry("older"))
    child = "newer" if shared else "child"
    wait.on_event(network_retry(child, "A"))
    clock.now = 10.0
    start = turn("turn/started", "root", "newer")
    del start["params"]["threadId"]
    wait.on_event(start)
    assert wait.turns.network_owner == "newer"
    if shared:
        assert wait.network.pending_turns == {"root": "older", "A": child}
        wait.on_event(message("root", "newer", "answer"))
    assert wait.network.pending_turns == {"A": child}
    clock.now = 20.0
    wait.on_event(turn("turn/completed", "A", child, status="completed"))
    assert wait.network.total_s == 20 and wait.network.child_s == 10
    assert wait.network.deadline(100, 0, 120) == 120


@pytest.mark.parametrize("reader", ["loop", "worker"])
@pytest.mark.parametrize("case", ["child", "shared", "unknown", "retry"])
def test_network_bare_turn_id_during_concurrent_waits(clock, reader, case):
    wait = _named_reader(reader)
    network = wait.network
    current = "first" if case == "shared" else "T2"
    wait.on_event(network_retry("first"))
    clock.now = 10.0
    wait.on_event(network_retry(current, "A"))
    clock.now = 20.0
    if case == "retry":
        retry = network_retry(current)
        del retry["params"]["threadId"]
        wait.on_event(retry)
    else:
        name = "unknown" if case == "unknown" else current
        wait.on_event({"method": "item/started", "params": {"turnId": name}})
    clock.now = 30.0
    assert network.seconds(clock.now) == 30
    assert network.tries == 2
    assert network.pending_turns == {"root": "first", "A": current}
    if case == "shared":
        wait.on_event(message("root", "first", "answer"))
    else:
        wait.on_event({"method": "item/started", "params": {"turnId": "first"}})
    assert network.pending == {"A": 10}
    clock.now = 40.0
    wait.on_event(turn("turn/completed", "A", current, status="completed"))
    assert not network.pending
    assert network.total_s == 40
    assert network.child_s == 10


def _named_reader(reader):
    if reader == "worker":
        from llm_agents.codex.turn import TurnRunner
        wait = TurnRunner()
        wait.outcome.thread_id = "root"
        wait.turn_start_sent()
        wait.turn_start_answered("first")
        return wait
    return providers._CodexAppProcess(Server("completed"), [], "root", "first").stdout._wait


@pytest.mark.parametrize("reader", ["loop", "worker"])
@pytest.mark.parametrize("prior", ["", "initial", "continuation"])
@pytest.mark.parametrize("replacement", ["", "early", "live"])
def test_replacing_continuation(reader, prior, replacement):
    wait = _named_reader(reader)
    if prior:
        wait.on_event(message("root", "first", "initial"))
    wait.on_event(turn("turn/completed", "root", "first", status="completed"))
    if prior == "continuation":
        wait.on_event(turn("turn/started", "root", "second"))
        wait.on_event(message("root", "second", prior))
        wait.on_event(turn("turn/completed", "root", "second", status="completed"))
    wait.on_event(turn("turn/started", "root", "older"))
    wait.on_event(message("root", "older", "unfinished"))
    if replacement == "early":
        wait.on_event(message("root", "newer", replacement))
    wait.on_event(turn("turn/started", "root", "newer"))
    assert wait.message() == (replacement if replacement == "early" else prior)
    if replacement == "live":
        wait.on_event(message("root", "newer", replacement))
    for name in ("older", "newer"):
        wait.on_event(turn("turn/completed", "root", name, status="completed"))
    assert wait.message() == (replacement or prior)
    assert wait.main_verdict() is None
    if reader == "worker":
        assert wait.outcome.text == wait.message()


@pytest.mark.parametrize("reader", ["loop", "worker"])
def test_network_owner_transition(clock, reader):
    clock.now = 1.0
    wait = _named_reader(reader)

    def target():
        return wait.steer_target()[1] if reader == "worker" else wait.stream.turn_id

    wait.on_event(turn("turn/completed", "root", "first", status="completed"))
    wait.on_event(turn("turn/started", "root", "older"))
    assert target() == "older"
    wait.on_event(network_retry("older"))
    assert wait.network.started == 1.0
    clock.now += 1
    wait.on_event(turn("turn/started", "root", "newer"))
    assert target() == "newer"
    assert wait.network.started is None and wait.network.total_s == 1.0
    wait.on_event(network_retry("older"))
    assert wait.network.started is None
    wait.on_event(network_retry("newer"))
    for name in ("newer", "older"):
        wait.on_event(turn("turn/started", "root", name))
        assert target() == "newer" and wait.network.started == 2.0
    wait.on_event(message("root", "older", "ignored"))
    assert wait.network.started == 2.0
    clock.now += 1
    wait.on_event(turn("turn/completed", "root", "newer", status="completed"))
    if reader == "loop":
        assert wait.resume_main()
    assert target() == "older"
    assert wait.network.started is None and wait.network.total_s == 2.0
    wait.on_event(network_retry("older"))
    wait.on_event(message("root", "newer", "stale"))
    wait.on_event({"method": "item/completed", "params": {
        "threadId": "root", "turnId": "newer",
        "item": {"type": "commandExecution", "command": "late", "exitCode": 0}}})
    assert wait.network.started == 3.0
    wait.on_event(turn("turn/completed", "root", "older", status="completed"))
    assert wait.network.started is None and not wait.message()


@pytest.mark.parametrize("reader", ["loop", "worker"])
def test_late_selected_work(reader):
    wait = _named_reader(reader)
    wait.on_event(turn("turn/started", "child", "child-turn"))
    wait.on_event(turn("turn/completed", "root", "first", status="completed"))
    wait.on_event({"method": "thread/tokenUsage/updated", "params": {
        "threadId": "root", "turnId": "first", "tokenUsage": {"total": {"inputTokens": 9}}}})
    for item in ({"type": "commandExecution", "command": "late", "exitCode": 0},
                 {"type": "fileChange", "changes": [{"path": "edited.py", "kind": "update"}]},
                 {"type": "subAgentActivity", "kind": "started", "agentThreadId": "kid"}):
        wait.on_event({"method": "item/completed", "params": {
            "threadId": "root", "turnId": "first", "item": item}})
    if reader == "worker":
        assert wait.outcome.input_tokens == 9
        assert wait.outcome.commands == wait.outcome.file_changes == 1
    else:
        assert wait.stream.aggregate_usage()["input_tokens"] == 9
        kinds = [e["item"]["type"] for e in wait.events if "item" in e]
        assert kinds.count("command_execution") == kinds.count("file_change") == 1
    assert len(wait.subs.open_threads()) == 2


@pytest.mark.parametrize("reader", ["loop", "worker"])
@pytest.mark.parametrize("sibling_first", [True, False])
@pytest.mark.parametrize("complete", [True, False])
def test_sibling_network_wait(monkeypatch, reader, sibling_first, complete):
    now = [1.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    wait = _named_reader(reader)
    wait.on_event(turn("turn/started", "root", "older"))
    sibling = (turn("turn/completed", "root", "older", status="completed") if complete
               else message("root", "older", "progress"))
    if sibling_first:
        wait.on_event(network_retry("older"))
        assert wait.network.started is None
        wait.on_event(sibling)
    wait.on_event(network_retry("first"))
    now[0] += 1
    if not sibling_first:
        wait.on_event(sibling)
    assert wait.network.started == 1.0
    now[0] += 1
    wait.on_event(message("root", "first", "back"))
    assert wait.network.started is None and wait.network.total_s == 2.0
    if not complete:
        done = turn("turn/completed", "root", "first", status="completed")
        wait.on_event(done)
        wait.on_event(network_retry("older"))
        wait.on_event(done)
        wait.on_event(message("root", "first", "stale"))
        assert wait.network.started == now[0]
        wait.on_event(turn("turn/completed", "root", "older", status="completed"))
        assert wait.network.started is None


@pytest.mark.parametrize("network", [True, False])
def test_resumed_child_window_and_network(monkeypatch, network):
    now = [1.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    server = Server("completed")
    child, answer, verdict, late, end = server.events
    prefix = [answer, verdict, child, turn("turn/started", "root", "auto")]
    server.events = deque([late, end, message("root", "auto", "unselected"),
                           turn("turn/completed", "root", "auto", status="completed")])
    if network:
        server.events.appendleft(network_retry("auto"))
    proc = providers._CodexAppProcess(server, prefix, "root", "first")
    wait = proc.stdout._wait
    take = server.take

    def read(*args):
        assert not wait.subs.main_running, "an unselected turn cannot read child results"
        if server.events[0] is late and not network:
            assert wait.subs.next_due() == 1.0 + subagents.SUB_AGENT_GRACE_S
            assert wait.network.started is None
        event = take(*args)
        if event is late and network:
            assert wait.network.started == 1.0
            now[0] += 1
        return event

    server.take = read
    events = list(proc.stdout)
    assert wait.network.started is None
    assert wait.network.tries == int(network)
    assert wait.network.total_s == int(network)
    assert "unselected" not in str(events)
    assert wait.message() == "combined answer"


@pytest.mark.parametrize("order", list(permutations(("a", "b", "follow-up"))))
def test_steer_overlap(order):
    server = Server("completed")
    proc = providers._CodexAppProcess(server, [], "root", "first")
    take = server.take
    remaining = ["a", "b", "follow-up"]

    def request(body, **kwargs):
        server.calls.append(body)
        server.events.extend(turn("turn/started", "root", name) for name in ("a", "b"))
        server.events.extend(turn("turn/completed", "root", name, status="completed")
                             for name in order)
        return {"turn": {"id": "follow-up"}}

    def read(*args):
        if server.calls:
            assert proc.turn_id == remaining[-1]
            if len(server.events) <= 3:
                remaining.remove(server.events[0]["params"]["turn"]["id"])
        return take(*args)

    server.request = request
    server.take = read
    assert list(proc.stdout)[-1]["type"] == "turn.completed"
    assert not remaining and len(server.calls) == 1


@pytest.mark.parametrize("stop", [False, True])
def test_overlap_has_a_bound_and_keeps_requested_answer(monkeypatch, stop):
    from llm_agents.codex.turn import DEFAULT_TURN_TIMEOUT_S

    now = [1.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    server = Server("completed")
    prefix = [server.events.popleft() for _ in range(3)]
    prefix.extend([turn("turn/started", "root", "older"),
                   turn("turn/started", "root", "newer"), *server.events])
    server.events.clear()
    proc = providers._CodexAppProcess(server, prefix, "root", "first")
    proc.stdout.stop_requested = lambda: stop and now[0] > 1.0

    def take(deadline, what):
        assert now[0] == 1.0 and proc.turn_id == "newer"
        now[0] += 1 if stop else DEFAULT_TURN_TIMEOUT_S
        return turn("turn/completed", "root", "newer", status="failed")

    server.take = take
    events = list(proc.stdout)
    assert now[0] > 1.0 and not server.calls
    assert events[-1] == {"type": "turn.completed"}
    assert proc.stdout._wait.message() == "initial answer"
    assert proc.stdout._wait.stopped == stop
    assert proc.stdout._wait.sub_agents.failure


def test_early_message_belongs_only_to_its_request():
    server = Server("completed")
    buffered = [server.events.popleft() for _ in range(3)]
    buffered.extend([
        message("root", "follow-up", "previous request"),
        message("root", "closed", "never accepted"),
        turn("turn/completed", "root", "closed"),
        message("child", "follow-up", "other thread"),
    ])
    proc = providers._CodexAppProcess(server, buffered, "root", "first")
    events = list(proc.stdout)
    assert proc.stdout._wait.message() == "combined answer"
    for text in ("previous request", "never accepted", "other thread"):
        assert text not in str(events)


@pytest.mark.parametrize("stop", [False, True])
def test_initial_drain_preserves_next_child_verdict(monkeypatch, stop):
    from llm_agents.codex.loop_wait import WaitStopped

    server = Server("completed")
    start, _, _, answer, verdict = server.events
    stream = providers._CodexAppProcess(server, [start, answer, verdict], "root", "first").stdout
    wait = stream._wait
    now = [1.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    stream.stop_requested = lambda: stop and now[0] == 2.0
    seen = []

    def observe(event):
        seen.append(event)
        wait.on_event(event)
        if event is answer:
            now[0] = 2.0

    with pytest.raises(WaitStopped if stop else TimeoutError):
        wait.pump(2.0, observe)
    assert seen == [start, answer]
    wait.settling = True
    wait.pump(3.0, observe)
    assert seen == [start, answer, verdict]
    assert not wait.subs.open_threads()


def test_worker_pre_reply_error_diagnostic():
    from llm_agents.codex.turn import TurnRunner

    worker = TurnRunner()
    records = []
    worker.event_log = records.append
    worker.turn_start_sent()
    for retry in (True, False):
        worker.on_event({"method": "error", "params": {
            "error": "private", "willRetry": retry}})
    assert records == [{"_meta": "unattributed_pre_reply_error"}]
    worker.turn_start_answered("next")
    worker.on_event(turn("turn/completed", "root", "next"))
    assert worker.outcome.status == "completed"


@pytest.mark.parametrize("failure", ["cancel", "invalid", "rpc", "interrupt"])
def test_follow_up_request_propagates_failure(failure):
    from llm_agents.codex.loop_wait import WaitStopped

    server = Server("completed")
    wait = _spawn_reader("loop", server)
    error = {"cancel": WaitStopped("cancelled"),
             "rpc": appserver.RpcError("turn/start", "rejected"),
             "interrupt": KeyboardInterrupt()}.get(failure)
    before = wait.subs.last_child_completion

    def request(*args, on_other, **kwargs):
        on_other(turn("turn/started", "kid", "k"))
        on_other(turn("turn/completed", "kid", "k", status="completed"))
        assert wait.subs.last_child_completion == before
        if error:
            raise error
        return {"turn": {}}

    server.request = request
    with pytest.raises(type(error) if error else RuntimeError) as caught:
        wait.request("turn/start", {"threadId": "root"}, on_event=wait.on_event)
    assert wait.subs.last_child_completion > before
    assert not wait.turns.awaiting_reply
    assert wait.turns.reported_id is None
    if error:
        assert caught.value is error
    else:
        assert type(caught.value) is RuntimeError
        assert "did not identify a new turn" in str(caught.value)


def test_interrupt_during_follow_up_replay_finishes_reply():
    from unittest.mock import patch

    server = Server("completed")
    wait = _spawn_reader("loop", server)

    def request(*args, on_other, **kwargs):
        on_other(message("root", "requested", "combined"))
        return {"turn": {"id": "requested"}}

    def interrupt(event):
        assert wait.turns.awaiting_reply and wait.turns.reported_id == "requested"
        applied.assert_not_called()
        wait.on_event(event)
        raise KeyboardInterrupt

    server.request = request
    with patch.object(wait.subs, "answer_from", wraps=wait.subs.answer_from) as applied:
        with pytest.raises(KeyboardInterrupt):
            wait.request("turn/start", {"threadId": "root"}, on_event=interrupt)
        applied.assert_called_once_with(0)
    assert not wait.turns.awaiting_reply
    assert wait.turns.active == "requested"
    wait.on_event(turn("turn/completed", "root", "requested", status="completed"))
    assert wait.done and wait.message() == "combined"


@pytest.mark.parametrize("stage", ["cancel_before_start", "cancel_after_start", "rejected"])
def test_rejected_follow_up_drain_keeps_output_unselected(stage):
    server = Server("completed")
    proc = providers._CodexAppProcess(server, [], "root", "first")
    wait = proc.stdout._wait

    def reading(total, name="late", **counts):
        return {"method": "thread/tokenUsage/updated", "params": {
            "threadId": "root", "turnId": name, "tokenUsage": {
                "total": {"inputTokens": total, **counts}, "last": {"totalTokens": total}}}}

    def request(body, on_other, on_poll):
        start = turn("turn/started", "root", "late")
        command = {"method": "item/completed", "params": {
            "threadId": "root", "turnId": "late", "item": {
                "type": "commandExecution", "id": "cmd", "command": "late work", "exitCode": 0}}}
        tail = [reading(17, outputTokens=3), message("root", "late", "hidden draft"),
                turn("turn/completed", "root", "late", status="interrupted"),
                message("root", "late", "hidden replay"), reading(23), reading(19),
                command, command, turn("turn/completed", "root", "unannounced"),
                reading(99, "unannounced")]
        if stage == "rejected":
            for event in [start, *tail]:
                on_other(event)
            return {"turn": {}}
        if stage == "cancel_after_start":
            on_other(start)
        else:
            server.events.append(start)
        server.events.extend(tail)
        proc.stdout.stop_requested = lambda: True
        on_poll()
        raise OSError("lost reply after stop")

    server.request = request
    events = list(proc.stdout)
    assert wait.message() == "initial answer"
    assert "hidden" not in str(events)
    assert not any("tokenUsage" in event for event in events)
    assert wait.stream.turn_id == "first"
    assert wait.turns.reported_id is None
    assert events[-1]["usage"]["input_tokens"] == 23
    assert events[-1]["usage"]["output_tokens"] == 3
    assert sum(e.get("item", {}).get("type") == "command_execution" for e in events) == 1


def test_retired_start_during_next_request(tmp_path):
    import json
    from llm_agents.codex import steer

    server = Server("completed")
    worker = _spawn_reader("worker", server)
    follow = _spawn_reader("loop", server)
    old = turn("turn/started", "root", "first")
    records = [{"_meta": codex_events.TURN_META}, old,
               turn("turn/completed", "root", "first")]

    def request(*args, on_event=None, on_other=None, **kwargs):
        if on_event:
            records.append(old)
        (on_event or on_other)(old)
        return {"turn": {"id": "next"}}

    server.request = request
    transport = steer.SteeringServer(server, None, worker, records.append, fresh=False)
    for client, reader in ((transport, worker), (follow, follow)):
        client.request("turn/start", {"threadId": "root"}, on_event=reader.on_event)
    for event in (turn("turn/started", "root", "next"), old,
                  turn("turn/completed", "root", "next")):
        records.append(event)
        for reader in (worker, follow):
            reader.on_event(event)
    for reader in (worker, follow):
        assert reader.done and not reader.turns.active
        assert reader.turns.reported.status == "completed"
    log = tmp_path / "events.jsonl"
    log.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    assert codex_events.last_turn_trace(log).status == "completed"


@pytest.mark.parametrize("old_before", [True, False])
@pytest.mark.parametrize("replay", [False, True])
def test_selected_continuation(tmp_path, old_before, replay):
    """The last closer is neither the requested turn nor its continuation."""
    import json
    from llm_agents.codex import steer

    records = [{"_meta": codex_events.TURN_META}]
    server = Server("completed")
    worker = _spawn_reader("worker", server)
    follow = _spawn_reader("loop", server)
    transport = steer.SteeringServer(server, None, worker, records.append, fresh=False)
    old = turn("turn/started", "root", "old")

    def request(*args, **kwargs):
        return {"turn": {"id": "next"}}

    server.request = request
    log = tmp_path / "events.jsonl"

    def notify(event):
        records.append(event)
        worker.on_event(event)
        follow.on_event(event)
        log.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
        return codex_events.last_turn_trace(log)

    for client, reader in ((transport, worker), (follow, follow)):
        client.request("turn/start", {"threadId": "root"}, on_event=reader.on_event)
    if old_before:
        notify(old)
    notify(turn("turn/completed", "root", "next", status="completed"))
    if not old_before:
        notify(old)
    notify(turn("turn/started", "root", "new"))
    if replay:
        notify(old)
    trace = notify(turn("turn/completed", "root", "new", status="failed", error="lost"))
    assert not trace.ended and not trace.status
    trace = notify(turn("turn/completed", "root", "old", status="completed"))
    for reader in (worker, follow):
        assert reader.turns.reported.status == "failed"
        assert reader.main_verdict().message == "lost"
    assert trace.ended and trace.status == worker.outcome.status == "failed"


@pytest.mark.parametrize("order", [
    "".join(order) for letters in ("NAEan", "AEan") for order in permutations(letters)
    if order.index("A") < order.index("a")
    and ("N" not in order or order.index("N") < order.index("n"))
] + ["Ean", "EaNn", "NEna"])
def test_reply_boundary(tmp_path, order):
    """Uppercase starts, lowercase completes. A missing A spans requests.
    Insert the real reply marker at every cut, even after both verdicts."""
    import json
    from llm_agents.codex import steer, turn as runner

    events = {
        "A": turn("turn/started", "root", "auto"),
        "N": turn("turn/started", "root", "next"),
        "E": {"method": "error", "params": {"threadId": "root", "error": "lost"}},
        "a": turn("turn/completed", "root", "auto", status="interrupted", error="automatic"),
        "n": {"method": "turn/completed", "params": {"threadId": "root", "turnId": "next"}},
    }
    notifications = [events[key] for key in order]
    for cut in range(len(order) + 1):
        sequence = order[:cut] + "R" + order[cut:]
        before = sequence.split("E")[0]
        ours = max(before.rfind("N"), before.rfind("R"))
        auto = before.rfind("A") if "a" not in before else -1
        failed = ours > auto and "n" not in before
        # A start after both the requested verdict and reply is a new
        # continuation for the readers that follow the main thread.
        continuation = sequence.find("A") > max(sequence.index("n"), sequence.index("R"))
        expected = "interrupted" if continuation else "failed" if failed else "completed"
        detail = "automatic" if continuation else "lost" if failed else None
        records = [{"_meta": codex_events.TURN_META}]
        server = Server("completed")
        worker = runner.TurnRunner()
        worker.outcome.thread_id = "root"
        follow = providers._CodexAppProcess(server, [], "root", "first").stdout._wait
        previous = [turn("turn/started", "root", "first")]
        if "A" not in order:
            previous.append(events["A"])
        previous.append(turn("turn/completed", "root", "first"))
        for event in previous:
            worker.on_event(event)
            follow.observe(event)
            records.append(event)

        def request(*args, on_event=None, on_other=None, **kwargs):
            for event in notifications[:cut]:
                if on_event:
                    records.append(event)
                (on_event or on_other)(event)
            return {"turn": {"id": "next"}}

        server.request = request
        transport = steer.SteeringServer(server, None, worker, records.append, fresh=False)
        for client, reader in ((transport, worker), (follow, follow)):
            client.request("turn/start", {"threadId": "root"}, on_event=reader.on_event)
            for event in notifications[cut:]:
                reader.on_event(event)
            assert reader.done and not reader.turns.active, sequence
            assert reader.turns.reported.status == expected, sequence
            failure = reader.main_verdict()
            assert (failure.message if failure else None) == detail, sequence
        records.extend(notifications[cut:])
        log = tmp_path / "events.jsonl"
        with log.open("w", encoding="utf-8") as out:
            pending = False
            for row in records:
                out.write(json.dumps(row) + "\n")
                out.flush()
                if row.get("_meta") == codex_events.TURN_REQUEST_META:
                    pending = True
                elif row.get("_meta") == codex_events.TURN_REPLY_META:
                    pending = False
                trace = codex_events.last_turn_trace(log)
                if pending:
                    assert not trace.ended and not trace.status, (sequence, row)
        assert trace.ended and trace.status == worker.outcome.status == expected, sequence
        if "A" in order:
            server.events = deque(notifications[cut:])
            proc = providers._CodexAppProcess(server, notifications[:cut], "root", "next")
            assert next(proc.stdout) == ({"type": "turn.failed", "error": "lost"} if failed
                                         else {"type": "turn.completed"}), sequence


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("fields, expected", [
    ({"status": "interrupted"}, "interrupted"),
    ({"error": {"message": "denied"}}, "failed"),
])
def test_untagged_failure(reader_name, fields, expected, tmp_path):
    import json
    from llm_loop import wire

    reader = _spawn_reader(reader_name)
    start = turn("turn/started", "root", "next")
    end = {"method": "turn/completed", "params": {"threadId": "root", **fields}}
    reader.on_event(start)
    reader.on_event(end)
    assert wire.codex_app_event(end) == {
        "type": "turn.failed", "error": "denied" if "error" in fields else expected}
    if reader_name == "worker":
        assert reader.done and reader.outcome.status == expected
    else:
        assert not reader.done
        reader.on_event(turn("turn/completed", "root", "next"))
        assert reader.done and reader.main_verdict() is None
    log = tmp_path / "events.jsonl"
    log.write_text("\n".join(map(json.dumps, [{"_meta": codex_events.TURN_META}, start, end]))
                   + "\n", encoding="utf-8")
    assert codex_events.last_turn_trace(log).status == expected


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("tags, fields, expected", [
    ({"turnId": "a"}, {}, ("failed", "lost", "serverOverloaded")),
    ({}, {"status": "failed"}, ("failed", "lost", "serverOverloaded")),
    ({"turnId": "a"}, {"status": "completed"}, ("completed", "lost", "serverOverloaded")),
    ({"turnId": "a"}, {"error": {"message": "denied", "codexErrorInfo": "other"}},
     ("failed", "denied", "other")),
    ({"turnId": "a", "willRetry": True}, {}, ("completed", "", "")),
    ({"turnId": "other"}, {}, ("completed", "", "")),
    ({"turnId": "a", "turn": {"id": "other"}}, {}, ("completed", "", "")),
])
def test_child_diagnostic(reader_name, tags, fields, expected):
    reader = _spawn_reader(reader_name)
    reader.on_event(turn("turn/started", "root", "a"))
    reader.on_event(turn("turn/started", "kid", "a"))
    reader.on_event({"method": "error", "params": {"threadId": "kid", **tags,
                     "error": {"message": "lost", "codexErrorInfo": "serverOverloaded"}}})
    assert reader.subs.open_threads() == {"kid": "a"}
    reader.on_event(turn("turn/completed", "kid", "a", **fields))
    fate, = reader.subs.fates()
    assert (fate.status, fate.error, fate.error_kind) == expected
    reader.on_event(turn("turn/completed", "root", "a"))
    assert reader.done and reader.main_verdict() is None


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("source", ["anonymous", "named", "untagged"])
def test_early_child_diagnostic(reader_name, source):
    reader = _spawn_reader(reader_name)
    if source == "untagged":
        reader.on_event(turn("turn/started", "kid", ""))
        reader.on_event({"method": "error", "params": {"threadId": "kid", "error": "lost"}})
        end = {"method": "turn/completed", "params": {"threadId": "kid"}}
    elif source == "anonymous":
        event = anonymous("error", "a")
        event["params"]["error"] = "lost"
        reader.on_event(event)
        end = turn("turn/completed", "kid", "a")
    else:
        reader.on_event({"method": "error", "params": {
            "threadId": "kid", "turnId": "a", "error": "lost"}})
        end = anonymous("turn/completed", "a")
    reader.on_event(end)
    fate, = reader.subs.fates()
    assert (fate.thread_id, fate.status, fate.error) == ("kid", "failed", "lost")


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("started", [False, True])
@pytest.mark.parametrize("names", [("a",), ("a", "b")])
def test_diagnostic_names_held_child(reader_name, started, names):
    reader = _spawn_reader(reader_name)
    if started:
        reader.on_event(turn("turn/started", "kid", ""))
    for name in names:
        reader.on_event({"method": "error", "params": {
            "threadId": "kid", "turnId": name, "error": "lost"}})
    reader.on_event({"method": "turn/completed", "params": {"threadId": "kid"}})
    fate, = reader.subs.fates()
    assert (fate.status, fate.error) == (("failed", "lost") if len(names) == 1
                                        else ("completed", ""))


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("link", ["early", "late", "late_start"])
@pytest.mark.parametrize("fields, status, state", [
    ({}, "failed", "cut"),
    ({"status": "failed"}, "failed", "cut"),
    ({"status": "completed"}, "completed", "finished"),
])
def test_linked_diagnostic(reader_name, link, fields, status, state):
    reader = _spawn_reader(reader_name)
    reader.on_event(turn("turn/started", "kid", ""))
    reader.on_event({"method": "error", "params": {"threadId": "kid",
                     "error": {"message": "lost", "codexErrorInfo": "serverOverloaded"}}})
    if link == "early":
        reader.on_event(link_record())
    if link == "late_start":
        reader.on_event(anonymous("turn/started", "a"))
    reader.subs.interrupt_open(0)
    reader.on_event(anonymous("turn/completed", "a", **fields))
    if link != "early":
        reader.on_event(link_record())
    fate, = reader.subs.fates()
    assert (fate.status, fate.error, fate.error_kind, fate.state) == (
        status, "lost", "serverOverloaded", state)


def _diagnostic_orders():
    # Cancel precedes write-off. A successor B between write-off and
    # link forces the older-child path. Without a start, only a verdict
    # before B can identify the original opening.
    for steps in ("CWEL", "CWELB"):
        for seq in permutations(steps):
            order = "".join(seq)
            if order.index("C") > order.index("W"):
                continue
            if "B" in order and not order.index("W") < order.index("B") < order.index("L"):
                continue
            yield "S" + order
            if order.startswith("C"):
                yield "CS" + order[1:]
            if "B" not in order or order.index("E") < order.index("B"):
                yield order


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("order", list(_diagnostic_orders()))
@pytest.mark.parametrize("status", ["", "failed", "completed"])
def test_write_off_diagnostic(reader_name, order, status):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    reader.on_event(turn("turn/started", "kid", ""))
    reader.on_event({"method": "error", "params": {"threadId": "kid",
                     "error": {"message": "lost", "codexErrorInfo": "serverOverloaded"}}})
    for step in order:
        if step == "C":
            subs.interrupt_open(0)
        elif step == "S":
            reader.on_event(anonymous("turn/started", "a"))
        elif step == "W":
            subs.write_off(0)
        elif step == "E":
            reader.on_event(anonymous("turn/completed", "a", status=status))
        elif step == "L":
            reader.on_event(link_record())
        else:
            reader.on_event(turn("turn/started", "kid", "b"))
            reader.on_event(turn("turn/completed", "kid", "b"))
    first, *later = subs.fates()
    cut = order.index("C") < order.index("E") and status != "completed"
    assert (first.status, first.error, first.error_kind, first.state) == (
        status or "failed", "lost", "serverOverloaded", "cut" if cut else "finished")
    assert [(f.status, f.error) for f in later] == ([("completed", "")] if "B" in order else [])
    assert subs.turn_prompt("", "w").kind == (
        subagents.RESTART_TURN if cut else subagents.DONE_TURN)


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("links", ["ab", "ba"])
@pytest.mark.parametrize("cancel", ["before", "between", "after"])
@pytest.mark.parametrize("status", ["", "completed", "failed"])
@pytest.mark.parametrize("own", [False, True])
@pytest.mark.parametrize("write_off", [False, True])
def test_opening_owner(reader_name, links, cancel, status, own, write_off):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    reader.on_event(turn("turn/started", "kid", ""))
    reader.on_event({"method": "error", "params": {"threadId": "kid",
                     "error": {"message": "first", "codexErrorInfo": "serverOverloaded"}}})
    reader.on_event(anonymous("turn/started", "a"))
    if cancel == "before":
        subs.interrupt_open(0)
    reader.on_event(anonymous_message("a", "A"))
    reader.on_event(anonymous("turn/completed", "a", status=status))
    if cancel == "between":
        subs.interrupt_open(0)
    reader.on_event(anonymous("turn/started", "b"))
    reader.on_event(anonymous_message("b", "B"))
    fields = {"status": "failed", "error": {"message": "second"}} if own else {}
    reader.on_event(anonymous("turn/completed", "b", **fields))
    if cancel == "after":
        subs.interrupt_open(0)
    if write_off:
        subs.write_off(0)
    for name in links:
        reader.on_event(link_record(name))
    a, b = subs.fates()
    assert (a.answer, b.answer) == ("A", "B")
    cut = cancel == "before" and status != "completed"
    assert (a.status, a.error, a.error_kind, a.state) == (
        status or "failed", "first", "serverOverloaded", "cut" if cut else "finished")
    assert (b.status, b.error, b.error_kind, b.state) == (
        "failed" if own else "completed", "second" if own else "", "", "finished")


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("when", ["before_link", "before_split", "after_split"])
@pytest.mark.parametrize("write_off", [False, True])
@pytest.mark.parametrize("late", [False, True])
def test_live_opening_owner(reader_name, when, write_off, late):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    reader.on_event(turn("turn/started", "kid", ""))
    error = {"method": "error", "params": {"threadId": "kid", "error": "lost"}}
    if not late:
        reader.on_event(error)
    reader.on_event(anonymous("turn/started", "a"))
    reader.on_event(message("kid", "", "first"))
    reader.on_event(anonymous("turn/completed", "a"))
    if late:
        reader.on_event(error)
    subs.interrupt_open(0)
    reader.on_event(anonymous("turn/started", "b"))
    if when == "before_link":
        reader.on_event(anonymous("turn/completed", "b"))
    if write_off:
        subs.write_off(0)
    reader.on_event(link_record("b"))
    if when == "before_split":
        reader.on_event(anonymous("turn/completed", "b"))
    reader.on_event(link_record())
    if when == "after_split":
        reader.on_event(anonymous("turn/completed", "b"))
    a, b = subs.fates()
    assert (a.status, a.error, a.state, a.answer) == (
        "completed" if late else "failed", "" if late else "lost", "finished", "first")
    assert (b.status, b.error, b.state, b.answer) == ("completed", "", "finished", "")


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("order", ["wab", "wba", "awb", "bwa", "abw", "baw"])
@pytest.mark.parametrize("own", [False, True])
@pytest.mark.parametrize("finished_b", [False, True])
def test_unfinished_split(reader_name, order, own, finished_b):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    reader.on_event(turn("turn/started", "kid", ""))
    reader.on_event({"method": "error", "params": {"threadId": "kid", "error": "lost"}})
    if not own:
        subs.interrupt_open(0)
    reader.on_event(anonymous("turn/started", "a"))
    reader.on_event(anonymous_message("a", "answer A"))
    if own:
        subs.interrupt_open(0)
    reader.on_event(anonymous("turn/started", "b"))
    if finished_b:
        reader.on_event(anonymous("turn/completed", "b"))
    for event in order:
        if event == "w":
            subs.write_off(0)
        else:
            reader.on_event(link_record(event))
    reader.on_event(anonymous("turn/completed", "a"))
    if not finished_b:
        assert subs.open_threads() == {"kid": "b"}
        reader.on_event(anonymous("turn/completed", "b"))
    a, b = subs.fates()
    assert (a.status, a.error, a.state, a.answer) == ("failed", "lost", "cut", "answer A")
    assert (b.status, b.error, b.state) == ("completed", "", "finished")
    assert subs.turn_prompt("", "w").kind == subagents.RESTART_TURN


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("sent", [False, True])
@pytest.mark.parametrize("successor", [False, True])
@pytest.mark.parametrize("split_first", [False, True])
@pytest.mark.parametrize("status", ["failed", ""])
@pytest.mark.parametrize("early_cancel", [False, True])
def test_borrowed_timeout(reader_name, sent, successor, split_first, status, early_cancel):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    reader.on_event(turn("turn/started", "kid", ""))
    if early_cancel:
        subs.interrupt_open(0)
    reader.on_event(anonymous("turn/started", "a"))
    reader.on_event(anonymous("turn/completed", "a"))
    if not early_cancel:
        subs.interrupt_open(0)
    reader.on_event(anonymous("turn/started", "b"))
    reader.on_event(link_record("b"))
    reader.on_event(message("kid", "", "answer B"))
    if sent:
        subs.mark_interrupted("kid")
    subs.write_off(0)
    if successor:
        reader.on_event(turn("turn/started", "kid", "c"))
    if split_first:
        reader.on_event(link_record("a"))
        if not sent:
            assert subs.open_threads() == {"kid": "c" if successor else "b"}
            assert subs.turn_prompt("", "w").kind == subagents.DONE_TURN
    reader.on_event(anonymous("turn/completed", "b", status=status))
    if not split_first:
        reader.on_event(link_record("a"))
    assert subs.open_threads() == ({"kid": "c"} if successor else {})
    a, b = subs.fates()
    assert (a.status, a.state) == ("completed", "finished")
    assert (a.answer, b.answer) == ("", "answer B")
    cut = sent and bool(status)
    assert (b.status, b.state) == (status or "completed", "cut" if cut else "finished")
    assert subs.turn_prompt("", "w").kind == (
        subagents.RESTART_TURN if cut else subagents.DONE_TURN)


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("scenario", ["late_b", "early_b", "timeout_c", "direct", "preview"])
def test_withdrawn_owner(reader_name, scenario):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    reader.on_event(turn("turn/started", "kid", ""))
    reader.on_event(anonymous("turn/started", "a"))
    reader.on_event(anonymous("turn/completed", "a"))
    subs.interrupt_open(0)
    reader.on_event(anonymous("turn/started", "b"))
    if scenario == "preview":
        subs.write_off(0)
    direct = scenario == "direct"
    reader.on_event(turn("turn/started", "kid", "b") if direct else link_record("b"))
    reader.on_event(message("kid", "" if direct else "b", "answer B"))
    subs.write_off(0)
    c = "c" if direct or scenario == "preview" else ""
    reader.on_event(turn("turn/started", "kid", c))
    reader.on_event(link_record())
    if not direct:
        reader.on_event({"method": "error", "params": {
            "threadId": "kid", "turnId": "b", "error": "only B"}})
    if scenario == "timeout_c":
        subs.interrupt_open(0)
        subs.write_off(0)
        assert subs.fates()[-1].answer == ""
    reader.on_event(message("kid", "", "answer C"))
    if scenario == "late_b":
        reader.on_event(turn("turn/completed", "kid", ""))
    reader.on_event(anonymous("turn/completed", "b"))
    if scenario != "late_b":
        if scenario != "timeout_c":
            assert subs.open_threads() == {"kid": c}
        reader.on_event(turn("turn/completed", "kid", c, status="completed"))
    assert [(f.thread_id, f.answer, f.status, f.error) for f in subs.fates()] == [
        ("kid", "", "completed", ""),
        ("kid", "answer B", "completed" if direct else "failed", "" if direct else "only B"),
        ("kid", "answer C", "completed", "")]


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("stage", ["live", "expired", "next_window", "linked_first", "dispatched"])
def test_split_clock(reader_name, stage):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    reader.on_event(turn("turn/started", "kid", ""))
    subs.open_window(1)
    reader.on_event(anonymous("turn/started", "a"))
    reader.on_event(anonymous("turn/completed", "a"))
    linked_first = stage in ("linked_first", "dispatched")
    if not linked_first:
        assert subs.interrupt_overdue(1, 2) == ["kid"]
        assert subs.pending_interrupts() == {}
    subs.begin_resend(held=True)
    subs.main_started()
    reader.on_event(anonymous("turn/started", "b"))
    reader.on_event(link_record("b"))
    if linked_first:
        assert subs.interrupt_overdue(1, 2) == ["kid"]
        assert subs.pending_interrupts() == {"kid": "b"}
    if stage == "dispatched":
        subs.mark_interrupted("kid")
    if stage != "live":
        subs.write_off(2)
    if stage == "next_window":
        subs.main_completed()
        subs.open_window(9)
        subs.begin_resend(held=True)
        subs.main_started()
    reader.on_event(link_record())
    assert subs.interrupt_overdue(3, 4) == []
    if stage == "dispatched":
        assert not subs.open_threads()
        assert subs.fates()[-1].state == "cut"
        reader.on_event(anonymous("turn/completed", "b", status="failed", error="stopped B"))
        a, b = subs.fates()
        assert (a.status, a.state) == ("completed", "finished")
        assert (b.status, b.error, b.state) == ("failed", "stopped B", "cut")
        assert subs.turn_prompt("", "w").kind == subagents.RESTART_TURN
        return
    if stage != "next_window":
        assert subs.open_threads(late_only=True) == {}
        assert subs.next_due() is None
        subs.main_completed()
        subs.open_window(9)
    assert subs.next_due() == 9
    assert subs.interrupt_overdue(9, 10) == ["kid"]
    assert subs.pending_interrupts() == {"kid": "b"}
    subs.write_off(10)
    assert not subs.open_threads()


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
def test_split_clock_preserves_own_drain(reader_name):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    reader.on_event(turn("turn/started", "kid", ""))
    subs.open_window(1)
    reader.on_event(anonymous("turn/started", "a"))
    reader.on_event(anonymous("turn/completed", "a"))
    subs.interrupt_overdue(1, 3)
    subs.begin_resend(held=True)
    subs.open_window(2)
    reader.on_event(anonymous("turn/started", "b"))
    subs.interrupt_overdue(2, 5)
    reader.on_event(link_record("b"))
    subs.write_off(3)
    reader.on_event(link_record())
    assert subs.next_due() == 5
    assert subs.pending_interrupts() == {"kid": "b"}
    subs.write_off(5)
    assert not subs.open_threads()
    assert subs.fates()[-1].state == "cut"


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("independent", [False, True])
def test_opening_owner_independent_cut(reader_name, independent):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    reader.on_event(turn("turn/started", "kid", ""))
    reader.on_event({"method": "error", "params": {"threadId": "kid", "error": "original"}})
    reader.on_event(anonymous("turn/started", "a"))
    reader.on_event(anonymous("turn/completed", "a"))
    if independent:
        reader.on_event(anonymous("turn/started", "c"))
    subs.interrupt_open(0)
    if not independent:
        reader.on_event(anonymous("turn/started", "c"))
    subs.write_off(0)
    reader.on_event(turn("turn/started", "kid", "b"))
    reader.on_event(link_record("c"))
    reader.on_event(anonymous("turn/completed", "c", status="failed", error="own"))
    reader.on_event(link_record())
    a, c = subs.fates()
    assert (a.status, a.error, a.state) == ("failed", "original", "finished")
    assert (c.status, c.error, c.state) == ("failed", "own", "cut" if independent else "finished")


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("links", ["a", "ac", "ca"])
@pytest.mark.parametrize("status", ["", "completed"])
def test_drain_answer(reader_name, links, status):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    reader.on_event(turn("turn/started", "kid", ""))
    reader.on_event({"method": "error", "params": {"threadId": "kid", "error": "lost"}})
    subs.interrupt_open(0)
    reader.on_event(anonymous("turn/started", "a"))
    reader.on_event(message("kid", "", "partial"))
    if "c" in links:
        reader.on_event(anonymous("turn/started", "c"))
    subs.write_off(0)
    reader.on_event(turn("turn/started", "kid", "b"))
    reader.on_event(turn("turn/completed", "kid", "b"))
    for name in links:
        reader.on_event(link_record(name))
    if "c" in links:
        reader.on_event(anonymous("turn/completed", "c", status="failed", error="foreign"))
    reader.on_event(anonymous("turn/completed", "a", status=status))
    a, b = subs.fates()
    assert (a.status, a.error, a.state, a.answer) == (
        status or "failed", "lost", "finished" if status else "cut", "partial")
    assert (b.status, b.error, b.answer) == ("completed", "", "")


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("in_flight", [False, True])
@pytest.mark.parametrize("cut", [False, True])
def test_transferred_delivery(reader_name, in_flight, cut):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    reader.on_event(turn("turn/started", "kid", ""))
    reader.on_event({"method": "error", "params": {"threadId": "kid", "error": "lost"}})
    if cut:
        subs.interrupt_open(0)
    for name in "ab":
        reader.on_event(anonymous("turn/started", name))
        reader.on_event(anonymous_message(name, "answer " + name))
        reader.on_event(anonymous("turn/completed", name))
    if not cut:
        subs.interrupt_open(0)
    subs.write_off(0)
    reader.on_event(link_record("b"))
    prompt = subs.turn_prompt("", "w")
    assert prompt.kind == (subagents.RESTART_TURN if cut else subagents.DONE_TURN)
    assert "answer a" in prompt.text and "answer b" in prompt.text
    subs.main_started()
    if in_flight:
        reader.on_event(link_record())
    subs.main_completed()
    subs.main_answered()
    if not in_flight:
        reader.on_event(link_record())
    prompt = subs.turn_prompt("", "w")
    assert prompt.kind == (subagents.RESTART_TURN if cut else subagents.DONE_TURN)
    assert "answer a" in prompt.text and "answer b" in prompt.text
    assert prompt.text.count("failed: lost") == (0 if cut else 1)
    subs.main_started()
    subs.main_completed()
    subs.main_answered()
    assert subs.turn_prompt("", "w") is None


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("in_flight", [False, True])
def test_opening_owner_keeps_delivered_cut(reader_name, in_flight):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    reader.on_event(turn("turn/started", "kid", ""))
    reader.on_event({"method": "error", "params": {"threadId": "kid", "error": "lost"}})
    subs.interrupt_open(0)
    for name in "ab":
        reader.on_event(anonymous("turn/started", name))
        reader.on_event(anonymous("turn/completed", name))
    subs.write_off(0)
    assert subs.turn_prompt("", "w").kind == subagents.RESTART_TURN
    subs.main_started()
    if in_flight:
        reader.on_event(link_record("b"))
    subs.main_completed()
    subs.main_answered()
    if not in_flight:
        reader.on_event(link_record("b"))
    reader.on_event(link_record())
    assert subs.turn_prompt("", "w") is None
    b, = subs.fates()
    assert b.told and b.restarted and b.status == "completed"


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("linked", [False, True])
def test_restart_after_write_off_diagnostic(reader_name, linked):
    reader = _spawn_reader(reader_name)
    reader.on_event(turn("turn/started", "kid", ""))
    reader.on_event({"method": "error", "params": {"threadId": "kid", "error": "old"}})
    reader.subs.interrupt_open(0)
    reader.subs.write_off(0)
    reader.on_event(anonymous("turn/started", "a"))
    if linked:
        reader.on_event(link_record())
    reader.on_event(anonymous("turn/completed", "a"))
    if not linked:
        reader.on_event(link_record())
    fate = reader.subs.fates()[-1]
    assert (fate.status, fate.error, fate.state) == ("completed", "", "finished")


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("started", [False, True])
@pytest.mark.parametrize("status", ["", "failed", "completed"])
def test_corrected_delivery(reader_name, started, status):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    reader.on_event(turn("turn/started", "kid", ""))
    reader.on_event({"method": "error", "params": {"threadId": "kid", "error": "lost"}})
    if started:
        reader.on_event(anonymous("turn/started", "a"))
    reader.on_event(anonymous("turn/completed", "a", status=status))
    subs.interrupt_open(0)
    subs.write_off(0)
    assert "Finished" in subs.turn_prompt("", "w").text
    subs.main_started()
    subs.main_completed()
    subs.main_answered()
    reader.on_event(link_record())
    prompt = subs.turn_prompt("", "w")
    if status == "completed":
        assert prompt is None
    else:
        assert prompt and prompt.kind == subagents.DONE_TURN
        assert "failed: lost" in prompt.text
        subs.main_started()
        subs.main_completed()
        subs.main_answered()
        assert subs.turn_prompt("", "w") is None


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("timing", ["before_start", "after_end", "other_turn"])
def test_unrelated_diagnostic(reader_name, timing):
    reader = _spawn_reader(reader_name)
    error = {"method": "error", "params": {"threadId": "kid", "error": "foreign"}}
    if timing == "before_start":
        reader.on_event(turn("turn/started", "kid", "old"))
        reader.on_event({"method": "error", "params": {**error["params"], "turnId": "x"}})
        reader.on_event(turn("turn/completed", "kid", "old"))
    reader.on_event(turn("turn/started", "kid", ""))
    if timing == "after_end":
        reader.on_event(anonymous("turn/completed", "a"))
        reader.on_event(error)
        reader.on_event(link_record())
    else:
        if timing == "other_turn":
            reader.on_event({"method": "error", "params": {**error["params"], "turnId": "x"}})
            reader.on_event(message("kid", "a", "answer"))
        reader.on_event({"method": "turn/completed", "params": {"threadId": "kid"}})
    fate = reader.subs.fates()[-1]
    assert (fate.status, fate.error) == ("completed", "")
    if timing == "other_turn":
        assert fate.answer == "answer"


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
def test_unaddressed_child(reader_name):
    reader = _spawn_reader(reader_name)
    reader.on_event(turn("turn/started", "kid", "a"))
    reader.on_event(turn("turn/started", "kid", "b"))
    # An unnamed failure could be the old turn's late completion.
    reader.on_event({"method": "turn/completed", "params": {
        "threadId": "kid", "status": "failed", "error": "old"}})
    assert reader.subs.open_threads() == {"kid": "b"}
    reader.on_event(turn("turn/completed", "kid", "b"))
    fate, = reader.subs.fates()
    assert (fate.status, fate.error) == ("completed", "")


@pytest.mark.parametrize("reader_name", ["worker", "loop", "log"])
@pytest.mark.parametrize("nested", [False, True])
def test_malformed_verdict_items(reader_name, nested, capsys):
    from types import SimpleNamespace
    from llm_agents.codex import cli

    fields = {"items": 1, "error": "denied"}
    events = [link_record(), turn("turn/started", "kid", ""), message("kid", "", "partial"),
              {"method": "turn/completed", "params": {
                  "threadId": "kid", **({"turn": fields} if nested else fields)}}]
    if reader_name == "log":
        cli._child_messages(SimpleNamespace(events=lambda: iter(events), name="w"), "/root/kid")
        assert "partial" in capsys.readouterr().out
    else:
        reader = _spawn_reader(reader_name)
        for event in events:
            reader.on_event(event)
        fate, = reader.subs.fates()
        assert (fate.status, fate.error, fate.answer) == ("failed", "denied", "partial")


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
def test_late_child_diagnostic(reader_name):
    reader = _spawn_reader(reader_name)
    reader.on_event(turn("turn/started", "kid", "a"))
    reader.on_event({"method": "error", "params": {"threadId": "kid", "error": "old"}})
    reader.subs.interrupt_open(0)
    reader.subs.write_off(0)
    reader.on_event(turn("turn/started", "kid", "b"))
    reader.on_event(turn("turn/completed", "kid", "a"))
    assert reader.subs.open_threads() == {"kid": "b"}
    reader.on_event({"method": "error", "params": {
        "threadId": "kid", "turnId": "a", "error": "replay"}})
    reader.on_event(turn("turn/completed", "kid", "b"))
    assert [(f.status, f.error, f.state) for f in reader.subs.fates()] == [
        ("failed", "old", "cut"), ("completed", "", "finished")]


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
def test_direct_child_log(reader_name, capsys):
    from types import SimpleNamespace
    from llm_agents.codex import cli

    reader = _spawn_reader(reader_name)
    events = [link_record(), turn("turn/started", "kid", "a")]
    for thread, text in (("root", "parent"), ("kid", "child")):
        events.append({"method": "turn/completed", "params": {
            "threadId": thread, "turnId": "a", "items": [
                message(thread, "a", text)["params"]["item"]]}})
    for event in events:
        reader.on_event(event)
    fate, = reader.subs.fates()
    assert fate.answer == "child"
    cli._child_messages(SimpleNamespace(events=lambda: iter(events), name="w"), "/root/kid")
    assert capsys.readouterr().out.splitlines() == ["--- message of /root/kid:", fate.answer]


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
def test_direct_child_failure(reader_name):
    reader = _spawn_reader(reader_name)
    reader.on_event(turn("turn/started", "kid", "a"))
    reader.on_event({"method": "turn/completed", "params": {
        "threadId": "kid", "turnId": "a", "status": "failed", "error": {"message": "denied"}}})
    fate, = reader.subs.fates()
    assert (fate.status, fate.error) == ("failed", "denied")
    assert reader.main_verdict() is None


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("child", [False, True])
@pytest.mark.parametrize("field", ["item", "turn"])
def test_invalid_nested_notification(reader_name, child, field):
    reader = _spawn_reader(reader_name)
    reader.on_event(turn("turn/started", "root", "next"))
    reader.on_event(turn("turn/started", "kid", "a"))
    thread, name = ("kid", "a") if child else ("root", "next")
    for bad in ([1], [], False, "bad"):
        reader.on_event({"method": field + "/completed", "params": {
            "threadId": thread, "turnId": name, field: bad}})
        assert not reader.done and reader.subs.open_threads() == {"kid": "a"}
    reader.on_event(turn("turn/completed", "kid", "a"))
    reader.on_event(turn("turn/completed", "root", "next", status="completed"))
    assert reader.done and not reader.subs.open_threads()


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("missing", ["turn/started", "turn/completed"])
def test_threadless_direct_child(reader_name, missing):
    reader = _spawn_reader(reader_name)
    reader.on_event(turn("turn/started", "root", "next"))
    for method in ("turn/started", "turn/completed"):
        params = {"turnId": "a", "turn": {"rootTurnId": "next"}}
        if method != missing:
            params["threadId"] = "kid"
        reader.on_event({"method": method, "params": params})
        if method == "turn/started":
            assert "a" in reader.subs.open_threads().values()
    assert not reader.done and not reader.subs.open_threads()


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
def test_direct_child_lifecycle(reader_name):
    reader = _spawn_reader(reader_name)
    reader.on_event(message("kid", "a", "early"))
    for method in ("turn/started", "turn/completed"):
        reader.on_event({"method": method, "params": {"threadId": "kid", "turnId": "a"}})
        if method == "turn/started":
            assert reader.subs.open_threads() == {"kid": "a"}
    fate, = reader.subs.fates()
    assert fate.answer == "early" and fate.state == "finished"
    reader.on_event(turn("turn/started", "kid", "b"))
    reader.on_event({"method": "turn/completed", "params": {"threadId": "kid", "turnId": "a"}})
    assert reader.subs.open_threads() == {"kid": "b"}


def test_invalid_items_before_dispatch():
    from llm_agents.codex import protocol, steer

    raw = []
    server = protocol.AppServer.__new__(protocol.AppServer)
    server._log = raw.append
    steering = steer.SteeringServer(server, None, None, raw.append, fresh=False)
    seen = []
    for method in ("item/started", "item/completed", "turn/completed"):
        for params in ([1], [], False, {"item": [1]}, {"item": []}, {"turn": False},
                       {"thread": [1]}, {"tokenUsage": [1]}, {"tokenUsage": {"total": [1]}}):
            invalid = {"method": method, "params": params}
            server._dispatch(invalid, seen.append)
            assert raw[-1] == invalid and not seen
            steering._consumed(invalid)
    valid = turn("turn/completed", "root", "next")
    server._dispatch(valid, seen.append)
    assert seen == [valid]
    replies = []
    server._send = replies.append
    server._dispatch({"method": protocol.M_COMMAND_APPROVAL, "id": 12, "params": [1]}, None)
    assert replies[0]["id"] == 12 and replies[0]["error"]["code"] == -32602
    server._dispatch({"method": protocol.M_COMMAND_APPROVAL, "id": 13,
                      "params": {"item": [1]}}, seen.append)
    assert replies[1] == {"jsonrpc": "2.0", "id": 13,
                          "error": {"code": -32602, "message": "non-object item"}}
    assert seen == [valid]


@pytest.mark.parametrize("method", ["item/started", "item/completed"])
def test_steer_read_turn_ids(tmp_path, method):
    from llm_agents.codex import steer

    records = []
    steering = steer.SteeringServer(None, None, None, records.append, fresh=False)
    note = steer.SteerNote(tmp_path / "note", "client", "check", "first")
    note.path.touch()
    steering._sent[note.id] = note
    item = {"type": "userMessage", "clientId": note.id}
    steering._consumed({"method": method, "params": {
        "item": item, "turnId": "first", "turn": {"id": "other"}}})
    assert note.path.exists() and not records
    steering._consumed({"method": method, "params": {"item": item}})
    assert not note.path.exists()
    assert [(r["phase"], r["turn"]) for r in records] == [(codex_events.STEER_CONSUMED, "first")]


@pytest.mark.parametrize("ids, accepted", [
    ({"turnId": "first", "turn": {"id": "other"}}, False),
    ({"turn": {"id": "other"}}, False),
    ({"turn": {"id": "first"}}, True),
    ({}, True),
])
def test_context_turn_ids(tmp_path, ids, accepted):
    import json

    from llm_agents.codex.turn import TurnRunner, TurnOutcome

    runner = TurnRunner()
    runner.outcome.thread_id = "root"
    records = [{"_meta": codex_events.TURN_META}]
    runner.event_log = records.append
    params = {"threadId": "root", **ids,
              "tokenUsage": {"last": {"totalTokens": 80}, "modelContextWindow": 100}}
    for event in (turn("turn/started", "root", "first"),
                  {"method": "thread/tokenUsage/updated", "params": params}):
        records.append(event)
        runner.on_event(event)
    path = tmp_path / "events.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    trace = codex_events.last_turn_trace(path)
    assert trace.context_tokens == runner.outcome.context_tokens == (80 if accepted else 0)
    assert codex_events.update_context(TurnOutcome(), params, "first") is accepted


def test_trace_early_child_command(tmp_path):
    import json

    params = {"threadId": "kid", "turnId": "b", "item": {"type": "commandExecution"}}
    records = [{"_meta": codex_events.TURN_META}, turn("turn/started", "root", "first"),
               {"method": "error", "params": {"threadId": "root", "error": {}}},
               {"method": "item/started", "params": params},
               {"method": "item/completed", "params": params},
               anonymous("turn/completed", "b", status="completed")]
    path = tmp_path / "events.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    trace = codex_events.last_turn_trace(path)
    assert not trace.ended and trace.commands == 1
    with path.open("a", encoding="utf-8") as log:
        log.write(json.dumps(turn("turn/completed", "root", "first")) + "\n")
    assert codex_events.last_turn_trace(path).status == "failed"


def test_trace_skips_conflicting_turn_ids(tmp_path):
    import json

    from llm_agents.codex import events

    path = tmp_path / "events.jsonl"
    records = [{"_meta": events.TURN_META}]
    for method in ("turn/started", "item/completed", "turn/completed"):
        invalid = turn(method, "wrong", "one")
        invalid["params"].update(turnId="two", item={"type": "commandExecution"})
        records.append(invalid)
    path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    trace = events.last_turn_trace(path)
    assert not trace.ended and not trace.status and trace.commands == 0
    with path.open("a", encoding="utf-8") as log:
        log.write(json.dumps(turn("turn/completed", "root", "one")) + "\n")
    assert events.last_turn_trace(path).ended


def anonymous(method, name, **fields):
    event = turn(method, "", name, rootTurnId="first", **fields)
    del event["params"]["threadId"]
    return event


def anonymous_message(name, text, **fields):
    event = message("", name, text, **fields)
    event["params"]["turn"] = {"id": name, "rootTurnId": "first"}
    return event


@pytest.mark.parametrize("threadless", [False, True])
def test_provider_replay_and_late_child(threadless):
    server = Server("completed")
    if threadless:
        server.events[0] = anonymous("turn/started", "child-turn")
        server.events.pop()
        item = server.events.pop()["params"]["item"]
        server.events.append(anonymous("turn/completed", "child-turn",
                                       status="completed", items=[item]))
    server.events.insert(3, turn("turn/started", "root", "first"))
    proc = providers._CodexAppProcess(server, [], "root", "first")
    events = list(proc.stdout)
    assert len(server.calls) == 1
    assert "late finding" in server.calls[0]["params"]["input"][0]["text"]
    assert [e["type"] for e in events if e["type"].startswith("turn.")] == ["turn.completed"]
    fate, = proc.stdout._wait.sub_agents.late
    assert fate.told and not fate.answer


def test_anonymous_child_interrupt_requires_real_thread():
    from llm_agents.codex import subagent_wait, turn as worker

    runner = worker.TurnRunner()
    runner.outcome.thread_id = "root"
    for name in ("one", "two"):
        runner.on_event(anonymous("turn/started", name))
    runner.on_event(turn("turn/started", "one", "real"))
    assert len(runner.subs.open_threads()) == 3
    calls = []
    server = Server("timeout")
    server.send_request = lambda method, params: calls.append(params)
    subagent_wait._interrupt(server, runner, subagent_wait.SubAgentWait(lambda _: None, None),
                             runner.subs.interrupt_open(0))
    assert calls == [{"threadId": "one", "turnId": "real"}]
    runner.subs.write_off(0)
    assert not runner.subs.open_threads()


@pytest.mark.parametrize("timing", ["before_start", "no_start", "after_reply", "interleaved"])
@pytest.mark.parametrize("status", ["completed", "failed"])
def test_requested_verdict_after_automatic_turn(timing, status):
    server = Server("completed")

    def request(body, on_other, **kwargs):
        server.calls.append(body)
        on_other(message("root", "first", "stale", phase="final_answer"))
        on_other(turn("turn/completed", "root", "first", status="completed"))
        on_other(turn("turn/started", "root", "auto"))
        on_other(message("root", "auto", "unrelated"))
        on_other(turn("turn/completed", "root", "auto", status="completed"))
        answer = message("root", "requested", "combined answer")
        end = turn("turn/completed", "root", "requested", status=status)
        if timing == "after_reply":
            server.events.extend([answer, end])
        elif timing == "interleaved":
            server.events.extend([turn("turn/started", "root", "other"),
                                  turn("turn/completed", "root", "other", status="completed"),
                                  answer, end])
        else:
            on_other(answer)
            if timing == "before_start":
                on_other(turn("turn/started", "root", "requested"))
            on_other(end)
        return {"turn": {"id": "requested"}}

    server.request = request
    proc = providers._CodexAppProcess(server, [], "root", "first")
    events = list(proc.stdout)
    wait = proc.stdout._wait
    assert not server.events
    assert "stale" not in str(events) and "unrelated" not in str(events)
    fate, = wait.sub_agents.late
    assert fate.told == (status == "completed")
    assert wait.message() == ("combined answer" if fate.told else "initial answer")
    assert bool(wait.sub_agents.failure) == (status == "failed")


@pytest.mark.parametrize("missing", ["start", "end"])
def test_anonymous_child_boundary_with_named_message(missing):
    tracker = subagents.SubAgentTracker()
    tracker.on_record({"type": "subAgentActivity", "kind": "started",
                       "agentThreadId": "child", "agentPath": "/root/child"})
    tracker.on_child_message(anonymous("turn/started", "c") if missing == "start"
                             else turn("turn/started", "child", "c"))
    tracker.on_child_message(message("child", "c", "finding"))
    assert tracker.open_threads() == {"child": "c"}
    tracker.on_child_message(anonymous("turn/completed", "c") if missing == "end"
                             else turn("turn/completed", "child", "c"))
    assert not tracker.open_threads()
    fate, = tracker.fates()
    assert (fate.thread_id, fate.answer) == ("child", "finding")


@pytest.mark.parametrize("previous", ["completed", "open", "cut"])
def test_anonymous_restart_preserves_history(previous):
    tracker = subagents.SubAgentTracker()
    tracker.on_child_message(turn("turn/started", "kid", "a"))
    tracker.on_child_message(message("kid", "a", "old"))
    if previous == "completed":
        tracker.on_child_message(turn("turn/completed", "kid", "a"))
    elif previous == "cut":
        tracker.interrupt_open(0)
        tracker.write_off(0)
    tracker.on_child_message(anonymous("turn/started", "b"))
    tracker.open_window(8)
    tracker.on_child_message(message("kid", "b", "new"))
    assert tracker.open_threads() == {"kid": "b"}
    assert tracker.next_due() == 8
    tracker.on_child_message(turn("turn/completed", "kid", "b"))
    assert not tracker.open_threads()
    fates = tracker.fates()
    assert [f.answer for f in fates] == (["old"] * (previous != "open") + ["new"])
    assert fates[-1].restarted == (previous == "cut")
    if previous != "cut":
        assert tracker.turn_prompt("", "w").kind == subagents.DONE_TURN


def test_anonymous_restart_keeps_original_drain_and_unsettled_cut():
    tracker = subagents.SubAgentTracker()
    tracker.on_child_message(turn("turn/started", "kid", "a"))
    tracker.interrupt_open(0)
    tracker.write_off(0)
    tracker.on_child_message(anonymous("turn/started", "b"))
    tracker.open_window(8)
    tracker.interrupt_overdue(8, 10)
    tracker.window = None
    tracker.main_started()
    tracker.on_child_message(message("kid", "b", "partial"))
    assert tracker.next_due() == 10
    tracker.write_off(10)
    tracker.main_completed()
    tracker.main_answered()
    # Learning the name inside an answering turn did not restart the child.
    assert [(f.state, f.answer) for f in tracker.fates()] == [
        ("cut", ""), ("cut", "partial")]
    tracker.on_child_message(anonymous("turn/completed", "b"))
    assert tracker.fates()[-1].state == "finished"


def test_anonymous_replay_of_superseded_verdict():
    tracker = subagents.SubAgentTracker()
    tracker.on_child_message(turn("turn/started", "kid", "a"))
    tracker.on_child_message(turn("turn/started", "kid", "b"))
    tracker.on_child_message(turn("turn/completed", "kid", "a"))
    tracker.on_child_message(anonymous("turn/started", "a"))
    assert tracker.open_threads() == {"kid": "b"}


@pytest.mark.parametrize("cut", [False, True])
def test_anonymous_history_after_restart(cut):
    tracker = subagents.SubAgentTracker()
    tracker.on_child_message(turn("turn/started", "kid", "old"))
    if cut:
        tracker.interrupt_open(0)
        tracker.write_off(0)
    else:
        tracker.on_child_message(turn("turn/completed", "kid", "old"))
    tracker.on_child_message(turn("turn/started", "kid", "new"))
    tracker.on_child_message(anonymous("turn/started", "old"))
    assert tracker.open_threads() == {"kid": "new"}
    item = message("", "old", "late")["params"]["item"]
    tracker.on_child_message(anonymous("turn/completed", "old", items=[item]))
    assert tracker.open_threads() == {"kid": "new"}
    tracker.on_child_message(turn("turn/completed", "kid", "new"))
    assert not tracker.open_threads()
    assert [f.answer for f in tracker.fates()] == ["late" if cut else "", ""]


@pytest.mark.parametrize("link", ["early", "before", "after", "none"])
def test_anonymous_spawn_requires_explicit_link(link):
    tracker = subagents.SubAgentTracker()
    spawn = {"type": "subAgentActivity", "kind": "started",
             "agentThreadId": "kid", "agentPath": "/root/kid"}
    tracker.on_record(spawn)
    record = dict(spawn, kind="completed", id="subagent-completed-c")
    if link == "early":
        tracker.on_record(record)
        assert tracker.open_threads() == {"kid": ""}
    tracker.on_child_message(anonymous("turn/started", "c"))
    if link == "before":
        tracker.on_record(record)
        assert tracker.open_threads() == {"kid": "c"}
    item = message("", "c", "finding")["params"]["item"]
    tracker.on_child_message(anonymous("turn/completed", "c", status="failed", items=[item]))
    if link == "after":
        tracker.on_record(record)
    if link == "none":
        assert tracker.open_threads() == {"kid": ""}
        assert tracker.fates()[0].thread_id == ""
        tracker.on_child_message(turn("turn/completed", "kid", "c", status="failed"))
    assert not tracker.open_threads()
    fate, = tracker.fates()
    assert (fate.path, fate.status, fate.answer) == ("/root/kid", "failed", "finding")


def test_anonymous_interrupt_linked_after_newer_verdict():
    tracker = subagents.SubAgentTracker()
    tracker.on_child_message(anonymous("turn/started", "old"))
    tracker.interrupt_open(10)
    tracker.on_child_message(turn("turn/started", "kid", "new"))
    tracker.on_child_message(message("kid", "new", "answer"))
    tracker.on_child_message(turn("turn/completed", "kid", "new"))
    tracker.on_child_message(turn("turn/completed", "kid", "old", status="interrupted"))
    assert not tracker.open_threads()
    assert [(f.state, f.answer, f.restarted) for f in tracker.fates()] == [
        ("cut", "", False), ("finished", "answer", True)]


def test_anonymous_cut_linked_after_newer_start():
    tracker = subagents.SubAgentTracker()
    tracker.on_child_message(anonymous("turn/started", "old"))
    tracker.interrupt_open(0)
    tracker.write_off(0)
    tracker.turn_prompt("", "w")
    tracker.main_started()
    tracker.on_child_message(turn("turn/started", "kid", "new"))
    tracker.on_child_message(message("kid", "old", "late"))
    assert tracker.open_threads() == {"kid": "new"}
    tracker.main_completed()
    tracker.main_answered()
    tracker.on_child_message(anonymous("turn/completed", "old"))
    tracker.on_child_message(turn("turn/completed", "kid", "new"))
    assert [(f.thread_id, f.answer) for f in tracker.fates()] == [("kid", "late"), ("kid", "")]


def test_conflicting_child_ids_never_bind_an_address():
    from llm_agents.codex.turn import TurnRunner

    worker = TurnRunner()
    worker.outcome.thread_id = "root"
    loop = providers._CodexAppProcess(Server("completed"), [], "root", "first").stdout._wait
    bad = turn("turn/completed", "kid", "c")
    bad["params"]["turnId"] = "unrelated"
    for reader in (worker, loop):
        reader.on_event(anonymous("turn/started", "c"))
        reader.on_event(bad)
        assert reader.subs.open_threads() == {("c",): "c"}
        reader.on_event(turn("turn/completed", "real", "c"))
        assert reader.subs.fates()[0].thread_id == "real"


@pytest.mark.parametrize("buffered", [True, False])
def test_conflicting_follow_up_ids(buffered):
    server = Server("completed")

    def request(body, on_other, **kwargs):
        bad = turn("turn/completed", "root", "requested", status="failed")
        bad["params"]["turnId"] = "other"
        for event in (bad, message("root", "requested", "valid"),
                      turn("turn/completed", "root", "requested", status="completed")):
            (on_other if buffered else server.events.append)(event)
        return {"turn": {"id": "requested"}}

    server.request = request
    proc = providers._CodexAppProcess(server, [], "root", "first")
    list(proc.stdout)
    wait = proc.stdout._wait
    assert wait.message() == "valid"
    assert wait.sub_agents.late[0].told and not wait.sub_agents.failure


@pytest.mark.parametrize("started", [True, False])
def test_anonymous_log_uses_only_explicit_links(capsys, started):
    from types import SimpleNamespace
    from llm_agents.codex import cli

    spawn = {"type": "subAgentActivity", "kind": "started",
             "agentThreadId": "kid", "agentPath": "/root/kid"}
    events = [{"method": "item/completed", "params": {"item": spawn}},
              turn("turn/started", "kid", "a")]
    invalid = message("kid", "a", "conflicting answer")
    invalid["params"]["turn"] = {"id": "b"}
    events.extend([invalid, {"method": "custom/event", "params": [1]},
                   message("kid", "", "untagged answer")])
    for name in ("a", "b", "other"):
        item = message("", name, "finding-" + name)["params"]["item"]
        events.append(anonymous("turn/completed", name, items=[item]))
    events.append({"method": "item/completed", "params": {
        "item": dict(spawn, kind="completed", id="subagent-completed-b")}})
    if not started:
        events.pop(0)
    cli._child_messages(SimpleNamespace(events=lambda: iter(events), name="w"), "/root/kid")
    printed = capsys.readouterr().out
    assert "conflicting answer" not in printed and "untagged answer" in printed
    assert "finding-a" in printed and "finding-b" in printed and "finding-other" not in printed


def test_anonymous_prompt_omits_unusable_command():
    from llm_agents.codex import subagent_report

    tracker = subagents.SubAgentTracker()
    tracker.on_child_message(anonymous("turn/started", "c"))
    item = message("", "c", "x" * (subagents.ANSWER_CHARS + 1))["params"]["item"]
    tracker.on_child_message(anonymous("turn/completed", "c", items=[item]))
    assert "--child ?" not in tracker.turn_prompt("", "w").text
    tracker.main_started()
    tracker.main_completed()
    tracker.main_answered()
    assert "--child ?" not in subagent_report.render_block(tracker.fates(), "", "w")


@pytest.mark.parametrize("reply", [{}, {"turn": {"id": "first"}}])
def test_provider_replay_without_identifiable_reply_keeps_result_unread(reply):
    server = Server("completed")

    def request(body, on_other, **kwargs):
        on_other(turn("turn/started", "root", "auto"))
        on_other(turn("turn/completed", "root", "auto", status="completed"))
        return reply

    server.request = request
    proc = providers._CodexAppProcess(server, [], "root", "first")
    list(proc.stdout)
    fate, = proc.stdout._wait.sub_agents.late
    assert not fate.told and fate.answer == "late finding"
    assert proc.stdout._wait.sub_agents.failure


def link_record(name="a"):
    return {"method": "item/completed", "params": {
        "threadId": "root", "turnId": "first", "item": {
            "type": "subAgentActivity", "kind": "completed",
            "agentThreadId": "kid", "agentPath": "/root/kid",
            "id": "subagent-completed-" + name}}}


@pytest.mark.parametrize("prompt", ["restart", "resend", "fresh"])
@pytest.mark.parametrize("tagged", [False, True])
@pytest.mark.parametrize("predecessor_at", ["before_start", "started", "completed", "last"])
@pytest.mark.parametrize("link", ["started", "completed", "answered"])
def test_restart_evidence_across_link_order(prompt, tagged, predecessor_at, link):
    direct = _restart_fates(prompt, tagged, "before", predecessor_at)
    assert _restart_fates(prompt, tagged, link, predecessor_at) == direct


def _restart_fates(prompt, tagged, link, predecessor_at):
    from types import SimpleNamespace
    from llm_agents.codex.subagent_wait import SubAgentWait
    from llm_agents.codex.turn import TurnRunner, _next_attempt

    servers = SimpleNamespace(wait=SubAgentWait(log=lambda _: None, name="w"),
                              session=None if prompt == "fresh" else object())
    runner = TurnRunner(servers=servers)
    runner.outcome.thread_id = "root"
    runner.main_started()
    subs = runner.subs
    runner.on_event(turn("turn/started", "kid", "a"))
    runner.main_completed()
    if prompt == "restart":
        subs.main_answered()
    subs.open_window(100)
    assert subs.interrupt_overdue(100, 110) == ["kid"]
    assert subs.pending_interrupts() == {"kid": "a"}
    runner.on_event(turn("turn/started", "kid", ""))
    if tagged:
        subs.on_child_message(anonymous_message("b", "early", phase="final_answer"))
    subs.write_off(110)
    if prompt == "restart":
        assert subs.turn_prompt("", "w").kind == subagents.RESTART_TURN
    else:
        attempts = [runner]
        assert "restart it" in _next_attempt(attempts, "resume")
        runner = attempts[-1]
        assert subs.window is None
    runner.main_started()
    predecessor = turn("turn/completed", "kid", "a", status="interrupted",
                       items=[message("kid", "a", "late partial")["params"]["item"]])
    if predecessor_at == "before_start":
        subs.on_child_message(predecessor)
    if link == "before":
        subs.on_record(link_record("b")["params"]["item"])
    subs.on_child_message(anonymous("turn/started", "b"))
    if predecessor_at == "started":
        subs.on_child_message(predecessor)
    if link == "started":
        subs.on_record(link_record("b")["params"]["item"])
    earlier = tagged and prompt != "fresh" and predecessor_at != "before_start"
    if link in ("before", "started"):
        assert subs.next_due() == (100 if earlier else None)
    subs.on_child_message(anonymous_message("b", "whole", phase="final_answer"))
    subs.on_child_message(anonymous("turn/completed", "b", status="completed"))
    if predecessor_at == "completed":
        subs.on_child_message(predecessor)
    if link == "completed":
        subs.on_record(link_record("b")["params"]["item"])
    runner.main_completed()
    subs.main_answered()
    if link == "answered":
        subs.on_record(link_record("b")["params"]["item"])
    if predecessor_at == "last":
        subs.on_child_message(predecessor)
    fates = subs.fates()
    assert [f.answer for f in fates] == (["late partial"] if earlier else []) + [
        "early\n\nwhole" if tagged else "whole"]
    assert fates[-1].late == earlier
    return fates


def _deadline_reader(reader_name, monkeypatch, *, monotonic=lambda: 100):
    from types import SimpleNamespace
    from llm_agents.codex import subagent_wait

    monkeypatch.setattr(subagent_wait, "time",
                        SimpleNamespace(monotonic=monotonic, strftime=time.strftime))
    server = Server("timeout")
    calls = []
    server.send_request = lambda method, params: calls.append((method, params))
    return _spawn_reader(reader_name, server), server, calls


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("proof", ["start", "verdict"])
@pytest.mark.parametrize("inside,status,kind,answers", [
    (False, "interrupted", subagents.RESTART_TURN, ["partial", "whole"]),
    (False, "completed", None, ["whole"]),
    (True, "interrupted", subagents.DONE_TURN, ["whole"]),
    (True, "completed", subagents.DONE_TURN, ["partial", "whole"]),
])
def test_link_during_drain(reader_name, proof, inside, status, kind, answers, monkeypatch):
    from llm_agents.codex import events, subagent_wait

    def run(delayed):
        reader, server, calls = _deadline_reader(reader_name, monkeypatch)
        subs = reader.subs
        receive = reader.on_event
        subs.main_answered()
        receive(turn("turn/started", "kid", "a"))
        receive(message("kid", "a", "partial"))
        subs.open_window(100)
        logged = []
        wait = subagent_wait.SubAgentWait(logged.append, None)

        def cuts():
            return [line["cut"] for line in logged if line["phase"] == events.SUB_AGENTS_CUT]

        subagent_wait.enforce_deadlines(server, reader, wait)
        expected = [("turn/interrupt", {"threadId": "kid", "turnId": "a"})]
        assert calls == expected
        assert cuts() == [["/root/kid"]]
        assert subs.next_due() == 100 + subagents.SUB_AGENT_INTERRUPT_S
        if not inside:
            receive(turn("turn/started", "kid", ""))
        receive(turn("turn/started", "root", "continuation"))
        assert subs.main_running
        if inside:
            receive(turn("turn/started", "kid", ""))
            receive(turn("turn/completed", "root", "continuation", status="completed"))
            subs.main_answered()
        if not delayed:
            receive(link_record("b"))
        done = anonymous("turn/completed", "b", status="completed",
                         items=[message("kid", "b", "whole")["params"]["item"]])
        receive(anonymous("turn/started", "b") if proof == "start" else done)
        receive(turn("turn/completed", "kid", "a", status=status))
        if delayed:
            receive(link_record("b"))
        if proof == "start":
            assert subs.next_due() == 100
            expected.append(("turn/interrupt", {"threadId": "kid", "turnId": "b"}))
        subagent_wait.enforce_deadlines(server, reader, wait)
        assert calls == expected
        assert cuts() == [["/root/kid"]] * len(expected)
        if proof == "start":
            receive(done)
        assert subs.next_due() is None
        if not inside:
            receive(turn("turn/completed", "root", "continuation", status="completed"))
            subs.main_answered()
        prompt = subs.turn_prompt("", "w")
        assert (prompt.kind if prompt else None) == kind
        fates = subs.fates()
        assert [f.answer for f in fates] == answers
        assert fates[-1].late and fates[-1].restarted == (status == "interrupted")
        return fates

    assert run(False) == run(True)


def _continuation_before_interrupt(reader_name, monkeypatch, inside, window, first):
    reader, server, calls = _deadline_reader(reader_name, monkeypatch)
    subs = reader.subs
    receive = reader.on_event
    subs.main_answered()
    receive(turn("turn/started", "kid", "a"))
    if window:
        subs.open_window(100)
    continuation = turn("turn/started", "root", "continuation")
    if inside:
        receive(continuation)
    if first:
        receive(first)
    if not inside:
        receive(continuation)
    return reader, server, calls


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("order", ["pending_first", "source_first", "source_only", "direct"])
@pytest.mark.parametrize("inside,window,status", [
    (False, True, "interrupted"), (False, True, "completed"),
    (True, True, "completed"), (False, False, "completed"), (True, False, "completed"),
])
def test_link_before_interrupt(reader_name, order, inside, window, status, monkeypatch):
    from llm_agents.codex import subagent_wait

    def run(order, delayed):
        pending = turn("turn/started", "kid", "")
        source = anonymous("turn/started", "b")
        first = {"pending_first": pending, "source_first": source, "source_only": source,
                 "direct": turn("turn/started", "kid", "b")}[order]
        reader, server, calls = _continuation_before_interrupt(
            reader_name, monkeypatch, inside, window, first)
        subs = reader.subs
        receive = reader.on_event
        if order == "pending_first":
            receive(source)
        elif order == "source_first":
            receive(pending)
        if order != "direct" and not delayed:
            receive(link_record("b"))
        receive(turn("turn/completed", "kid", "a", status="completed"))
        if order != "direct" and delayed:
            receive(link_record("b"))
        assert subs.open_threads() == {"kid": "b"}
        assert subs.open_threads(late_only=True) == ({} if inside else {"kid": "b"})
        due = window and not inside
        assert subs.next_due() == (100 if due else None)
        wait = subagent_wait.SubAgentWait(lambda event: None, None)
        subagent_wait.enforce_deadlines(server, reader, wait)
        interrupt = ("turn/interrupt", {"threadId": "kid", "turnId": "b"})
        assert calls == ([interrupt] if due else [])
        assert subs.next_due() == (100 + subagents.SUB_AGENT_INTERRUPT_S if due else None)
        receive(message("kid", "b", "B"))
        receive(turn("turn/completed", "kid", "b", status=status))
        assert subs.next_due() is None
        receive(turn("turn/completed", "root", "continuation", status="completed"))
        subs.main_answered()
        fate, = subs.fates(["kid"])
        assert fate.late == (not inside) and fate.answer == "B" and not fate.told
        assert subs.fates() == ([] if inside else [fate])
        prompt = subs.turn_prompt("", "w")
        if status == "interrupted":
            assert fate.state == "cut" and not fate.maybe_read
            assert prompt.kind == subagents.RESTART_TURN
            receive(turn("turn/started", "root", "restart"))
            receive(turn("turn/completed", "root", "restart", status="completed"))
            subs.main_answered()
            assert subs.fates()[0].told
            assert subs.turn_prompt("", "w") is None
        else:
            assert fate.state == "finished" and fate.maybe_read
            assert prompt is None
        return fate, subs.fates()

    linked = "source_only" if order == "direct" else order
    assert run(order, False) == run(linked, True)


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("follow_up", [False, True])
@pytest.mark.parametrize("inside", [False, True])
@pytest.mark.parametrize("window", [False, True])
def test_verdict_before_owner_finishes(reader_name, follow_up, inside, window, monkeypatch):
    from llm_agents.codex import subagent_wait

    def run(delayed):
        reader, server, calls = _continuation_before_interrupt(
            reader_name, monkeypatch, inside, window, turn("turn/started", "kid", ""))
        subs = reader.subs
        receive = reader.on_event
        if not delayed:
            receive(link_record("b"))
        receive(anonymous("turn/completed", "b", status="completed",
                          items=[message("kid", "b", "B")["params"]["item"]]))
        receive(turn("turn/completed", "kid", "a", status="completed"))
        if delayed:
            receive(link_record("b"))
        assert not subs.open_threads() and subs.next_due() is None
        if follow_up:
            receive(turn("turn/started", "kid", "c"))
            assert subs.open_threads() == {"kid": "c"}
            due = subs.next_due()
            wait = subagent_wait.SubAgentWait(lambda event: None, None)
            subagent_wait.enforce_deadlines(server, reader, wait)
            assert (due, calls) == (None, [])
            receive(message("kid", "c", "C"))
            receive(turn("turn/completed", "kid", "c", status="completed"))
        receive(turn("turn/completed", "root", "continuation", status="completed"))
        subs.main_answered()
        assert subs.turn_prompt("", "w") is None
        fate, = subs.fates(["kid"])
        assert fate.state == "finished" and fate.maybe_read and not fate.told
        assert fate.answer == ("C" if follow_up else "B")
        assert fate.late == (not follow_up and not inside)
        assert subs.fates() == ([] if follow_up or inside else [fate])
        return fate, subs.fates()

    assert run(False) == run(True)


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("delayed", [False, True])
def test_requested_restart_has_fresh_deadline(reader_name, delayed):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    receive = reader.on_event
    subs.main_answered()
    receive(turn("turn/started", "kid", "a"))
    subs.open_window(100)
    assert subs.interrupt_overdue(100, 110) == ["kid"]
    assert subs.pending_interrupts() == {"kid": "a"}
    receive(turn("turn/started", "kid", ""))
    subs.write_off(110)
    assert subs.turn_prompt("", "w").kind == subagents.RESTART_TURN
    receive(turn("turn/started", "root", "restart"))
    receive(anonymous("turn/started", "b"))
    if not delayed:
        receive(link_record("b"))
    receive(turn("turn/completed", "kid", "a", status="interrupted"))
    if delayed:
        receive(link_record("b"))
    assert subs.open_threads() == {"kid": "b"}
    assert subs.next_due() is None
    receive(turn("turn/completed", "kid", "b", status="completed"))
    receive(turn("turn/completed", "root", "restart", status="completed"))
    subs.main_answered()
    fate = subs.fates(["kid"])[-1]
    assert fate.state == "finished" and fate.restarted and not fate.late


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("later_start", [False, True])
@pytest.mark.parametrize("follow_up", [False, True])
def test_verdict_without_opening(reader_name, later_start, follow_up, monkeypatch):
    def run(delayed):
        reader, _, _ = _continuation_before_interrupt(reader_name, monkeypatch, True, True, None)
        subs = reader.subs
        receive = reader.on_event
        if not delayed:
            receive(link_record("b"))
        receive(anonymous("turn/completed", "b", status="completed"))
        if later_start:
            receive(turn("turn/started", "kid", ""))
        assert subs.next_due() == 100
        receive(message("kid", "a", "A"))
        receive(turn("turn/completed", "kid", "a", status="completed"))
        if delayed:
            receive(link_record("b"))
        if follow_up:
            receive(turn("turn/started", "kid", "c"))
            assert subs.next_due() is None
            receive(turn("turn/completed", "kid", "c", status="completed"))
        receive(turn("turn/completed", "root", "continuation", status="completed"))
        subs.main_answered()
        assert subs.turn_prompt("", "w") is None
        fate, = subs.fates(["kid"])
        assert fate.late == (not follow_up)
        assert fate.answer == ("" if follow_up else "A")
        assert subs.fates() == ([] if follow_up else [fate])
        return fate

    assert run(False) == run(True)


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("tags", [("a",), ("a", "b"), ("b", "a")])
@pytest.mark.parametrize("draining", [False, True])
def test_tagged_spawn_clock(reader_name, tags, draining, monkeypatch):
    from llm_agents.codex import subagent_wait

    def run(linked):
        now = 100
        reader, server, calls = _deadline_reader(reader_name, monkeypatch, monotonic=lambda: now)
        subs = reader.subs
        receive = reader.on_event
        for tag in tags:
            receive(message("kid", tag, tag.upper()))
        subs.open_window(100)
        subs.retry_prompt("resume", "w", 10)
        subs.begin_resend(held=True)
        receive(turn("turn/started", "root", "resend"))
        wait = subagent_wait.SubAgentWait(lambda event: None, None)
        assert subs.next_due() == 100
        if draining:
            subagent_wait.enforce_deadlines(server, reader, wait)
            assert not calls
            assert subs.next_due() == 100 + subagents.SUB_AGENT_INTERRUPT_S
            # Learning the interrupt address must not restart the grace period.
            now += subagents.SUB_AGENT_INTERRUPT_S / 2
        if linked:
            receive(anonymous("turn/started", "b"))
            receive(link_record("b"))
        else:
            receive(turn("turn/started", "kid", "b"))
        assert subs.open_threads() == {"kid": "b"}
        replacement = draining and "b" not in tags
        assert subs.open_threads(late_only=True) == ({} if replacement else {"kid": "b"})
        if not draining:
            assert subs.next_due() == 100
        subagent_wait.enforce_deadlines(server, reader, wait)
        subagent_wait.enforce_deadlines(server, reader, wait)
        interrupt = ("turn/interrupt", {"threadId": "kid", "turnId": "b"})
        assert calls == ([] if replacement else [interrupt])
        assert subs.next_due() == (None if replacement else 100 + subagents.SUB_AGENT_INTERRUPT_S)
        receive(turn("turn/completed", "kid", "b", status="completed"))
        receive(turn("turn/completed", "root", "resend", status="completed"))
        subs.main_answered()
        fate = subs.fates(["kid"])[-1]
        assert fate.late == (not replacement)
        assert fate.answer == ("B" if "b" in tags else "")
        return subs.fates()

    assert run(False) == run(True)


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("tags", [("a",), ("a", "b"), ("b", "a")])
@pytest.mark.parametrize("linked", [False, True])
def test_tagged_spawn_verdict_without_start(reader_name, tags, linked):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    receive = reader.on_event
    for tag in tags:
        receive(message("kid", tag, tag.upper()))
    subs.open_window(100)
    receive(turn("turn/started", "root", "continuation"))
    if linked:
        receive(anonymous("turn/completed", "b", status="completed"))
        receive(link_record("b"))
    else:
        receive(turn("turn/completed", "kid", "b", status="completed"))
    # A verdict alone cannot displace the first directly tagged stream.
    if tags[0] == "a":
        assert subs.open_threads(late_only=True) == {"kid": ""}
        assert subs.next_due() == 100
        receive(turn("turn/completed", "kid", "a", status="completed"))
    assert not subs.open_threads() and subs.next_due() is None
    receive(turn("turn/completed", "root", "continuation", status="completed"))
    subs.main_answered()
    fate, = subs.fates()
    assert fate.late and fate.maybe_read and fate.answer == tags[0].upper()
    assert subs.turn_prompt("", "w") is None


@pytest.mark.parametrize("start", ["nameless", "direct", "linked"])
def test_spawn_inherited_lateness_across_link_order(start):
    def run(link):
        subs = subagents.SubAgentTracker()
        subs.main_started()
        record = link_record("b")["params"]["item"]
        subs.on_record(dict(record, kind="started"))
        subs.main_completed()
        subs.open_window(100)
        subs.retry_prompt("resume", "w", 10)
        subs.begin_resend(held=True)
        subs.main_started()
        if start == "linked":
            subs.on_child_message(anonymous("turn/started", "b"))
            subs.on_record(record)
        else:
            subs.on_child_message(turn("turn/started", "kid", "b" if start == "direct" else ""))
        assert subs.next_due() == 100
        if link == "direct":
            subs.on_child_message(turn("turn/completed", "kid", "b", status="completed"))
        else:
            subs.on_child_message(anonymous("turn/completed", "b", status="completed"))
            if link == "completed":
                subs.on_record(record)
        subs.main_completed()
        subs.main_answered()
        if link == "answered":
            subs.on_record(record)
        return subs.fates()

    direct = run("direct")
    assert len(direct) == 1 and direct[0].late
    assert run("completed") == direct
    assert run("answered") == direct


@pytest.mark.parametrize("spawn", [False, True])
def test_timely_anonymous_verdict_linked_after_answer(spawn):
    subs = subagents.SubAgentTracker()
    subs.main_started()
    if spawn:
        record = link_record()["params"]["item"]
        subs.on_record(dict(record, kind="started"))
    else:
        subs.on_child_message(turn("turn/started", "kid", ""))
    subs.on_child_message(anonymous("turn/completed", "b", status="completed"))
    subs.main_completed()
    subs.main_answered()
    subs.on_record(link_record("b")["params"]["item"])
    assert subs.fates() == []


def test_late_identity_replay_cannot_supersede_newer_turn():
    subs = subagents.SubAgentTracker()
    subs.on_child_message(anonymous("turn/started", "a"))
    subs.on_child_message(turn("turn/started", "kid", "b"))
    subs.on_record(link_record()["params"]["item"])
    subs.on_child_message(anonymous("turn/started", "a"))
    assert subs.open_threads() == {"kid": "b"}
    subs.on_child_message(message("kid", "b", "new"))
    subs.on_child_message(turn("turn/completed", "kid", "b"))
    assert [f.answer for f in subs.fates()] == ["new"]


def test_late_identity_keeps_live_final():
    subs = subagents.SubAgentTracker()
    subs.on_child_message(turn("turn/started", "kid", "old"))
    subs.on_child_message(turn("turn/completed", "kid", "old"))
    subs.on_child_message(anonymous("turn/started", "a"))
    live = anonymous_message("a", "live", phase="final_answer")
    subs.on_child_message(live)
    subs.on_child_message(turn("turn/completed", "kid", "a"))
    assert [f.answer for f in subs.fates()] == ["", "live"]


@pytest.mark.parametrize("phase", ["auto", "pinned", "drain"])
@pytest.mark.parametrize("spawn", [True, False])
@pytest.mark.parametrize("streamed", [True, False])
def test_late_identity_without_start(phase, spawn, streamed):
    from llm_agents.codex.turn import TurnRunner

    worker = TurnRunner()
    worker.outcome.thread_id = "root"
    loop = providers._CodexAppProcess(Server("completed"), [], "root", "first").stdout._wait
    for reader in (worker, loop):
        if spawn:
            reader.subs.on_record(dict(link_record()["params"]["item"], kind="started"))
        reader.on_event(turn("turn/completed", "root", "first", status="completed"))
        reader.on_event(turn("turn/started", "root", "auto"))
        if phase == "pinned":
            loop.extra_turn_id = "auto"
        receive = reader.on_sub_agent_event if phase == "drain" else reader.on_event
        live = anonymous_message("a", "answer", phase="final_answer")
        if streamed:
            receive(live)
        receive(anonymous("turn/completed", "a", status="failed",
                          items=[] if streamed else [live["params"]["item"]]))
        receive(link_record())
        assert not reader.subs.open_threads()
        fate, = reader.subs.fates()
        assert (fate.path, fate.status, fate.answer) == ("/root/kid", "failed", "answer")


@pytest.mark.parametrize("order", list(permutations(("message", "link", "verdict"))))
@pytest.mark.parametrize("named", [False, True])
@pytest.mark.parametrize("previous", ["none", "done", "running", "spawn"])
def test_missing_child_start(order, named, previous):
    tracker = subagents.SubAgentTracker()
    if previous == "spawn":
        tracker.on_record(dict(link_record()["params"]["item"], kind="started"))
    elif previous != "none":
        tracker.on_turn_started("kid", "b")
        if previous == "done":
            tracker.on_turn_completed("kid", {"id": "b"})
    live = anonymous_message("a", "live", phase="final_answer")
    verdict = (turn("turn/completed", "kid", "a", status="failed") if named
               else anonymous("turn/completed", "a", status="failed"))
    for event in order:
        if event == "link":
            tracker.identity_record(link_record())
        elif event == "verdict":
            tracker.on_child_message(verdict)
        else:
            tracker.on_child_message(live)
    tracker.on_child_message(anonymous("turn/started", "a"))
    assert tracker.open_threads() == ({"kid": "b"} if previous == "running" else {})
    if previous == "running":
        tracker.on_child_message(message("kid", "b", "new"))
        tracker.on_turn_completed("kid", {"id": "b"})
    expected = ["live" if order.index("message") < order.index("verdict") else ""]
    assert [f.answer for f in tracker.fates()] == (
        [""] * (previous == "done") + expected + ["new"] * (previous == "running"))
    assert all(f.thread_id == "kid" for f in tracker.fates())


@pytest.mark.parametrize("link_after_end", [False, True])
def test_missing_child_start_history_order(link_after_end):
    tracker = subagents.SubAgentTracker()
    tracker.on_turn_started("kid", "b")
    tracker.on_child_message(anonymous("turn/completed", "a", status="failed"))
    if not link_after_end:
        tracker.identity_record(link_record())
    tracker.on_turn_completed("kid", {"id": "b"})
    tracker.identity_record(link_record())
    assert [f.status for f in tracker.fates()] == ["failed", "completed"]


@pytest.mark.parametrize("order", list(permutations(("a", "b"))))
def test_missing_child_start_prompt_identity(order):
    tracker = subagents.SubAgentTracker()
    for name in ("a", "b"):
        item = message("", name, name)["params"]["item"]
        tracker.on_child_message(anonymous("turn/completed", name, items=[item]))
    tracker.turn_prompt("", "w")
    tracker.main_started()
    for name in order:
        tracker.identity_record(link_record(name))
    assert [f.answer for f in tracker.fates()] == ["a", "b"]
    tracker.main_completed()
    tracker.main_answered()
    assert tracker.turn_prompt("", "w") is None


def test_missing_child_start_live_order():
    tracker = subagents.SubAgentTracker()
    tracker.on_record(dict(link_record()["params"]["item"], kind="started"))
    for thread, text in (("", "first"), ("kid", "second")):
        tracker.on_child_message(message(thread, "a", text, phase="final_answer"))
    tracker.on_child_message(anonymous("turn/completed", "a"))
    assert [f.answer for f in tracker.fates()] == ["first\n\nsecond"]


@pytest.mark.parametrize("order", [p for p in permutations(("link", "verdict", "cut", "off"))
                                   if p.index("cut") < p.index("off")])
@pytest.mark.parametrize("status", ["completed", "failed"])
@pytest.mark.parametrize("final", [False, True])
def test_spawn_write_off_order(order, status, final):
    tracker = subagents.SubAgentTracker()
    tracker.on_record(dict(link_record()["params"]["item"], kind="started"))
    tracker.on_child_message(message("", "a", "live", phase="final_answer"))
    for event in order:
        if event == "cut":
            if final:
                tracker.interrupt_open(10)
            else:
                tracker.open_window(0)
                tracker.interrupt_overdue(0, 10)
        elif event == "off":
            tracker.write_off(10)
        elif event == "link":
            tracker.identity_record(link_record())
        else:
            tracker.on_child_message(anonymous("turn/completed", "a", status=status,
                                               error={"message": "detail"}, items=[]))
    cut = status == "failed" and order.index("cut") < order.index("verdict")
    fate, = tracker.fates()
    assert (fate.thread_id, fate.answer, fate.status, fate.error) == ("kid", "live", status, "detail")
    assert fate.state == ("cut" if cut else "finished")
    prompt = tracker.turn_prompt("", "w")
    assert prompt.kind == (subagents.RESTART_TURN if cut else subagents.DONE_TURN)
    assert prompt.text.count("live") == 1


@pytest.mark.parametrize("named", [False, True])
@pytest.mark.parametrize("link_first", [False, True])
def test_spawn_write_off_candidates(link_first, named):
    tracker = subagents.SubAgentTracker()
    tracker.on_record(dict(link_record()["params"]["item"], kind="started"))
    tracker.on_child_message(message("", "a", "first", phase="final_answer"))
    if link_first:
        tracker.identity_record(link_record())
    tracker.interrupt_open(0)
    tracker.write_off(0)
    tracker.identity_record(link_record())
    assert tracker.fates()[0].answer == "first"
    tracker.on_child_message(message("kid" if named else "", "b", "second", phase="final_answer"))
    tracker.identity_record(link_record("b"))
    assert not tracker.fates()[0].answer
    tracker.on_child_message(anonymous("turn/completed", "b"))
    assert [f.answer for f in tracker.fates()] == ["second"]
    tracker.on_child_message(anonymous("turn/completed", "a"))
    assert [f.answer for f in tracker.fates()] == ["second", "first"]


@pytest.mark.parametrize("phase, expected", [(None, "second"), ("final_answer", "first\n\nsecond")])
@pytest.mark.parametrize("link", ["before", "between", "after"])
def test_write_off_stream_order(phase, expected, link):
    from llm_agents.codex.turn import TurnRunner

    worker = TurnRunner()
    worker.outcome.thread_id = "root"
    loop = providers._CodexAppProcess(Server("completed"), [], "root", "first").stdout._wait
    for reader in (worker, loop):
        reader.on_event(turn("turn/started", "root", "first"))
        spawn = link_record()
        spawn["params"]["item"]["kind"] = "started"
        reader.on_event(spawn)
        reader.on_event(turn("turn/completed", "root", "first", status="completed"))
        if link == "before":
            reader.on_event(link_record())
        fields = {"phase": phase} if phase else {}
        first = anonymous_message("a", "first", **fields)
        reader.on_event(first)
        reader.subs.interrupt_open(0)
        reader.subs.write_off(0)
        if link == "between":
            reader.on_event(link_record())
        reader.on_event(message("kid", "a", "second", **fields))
        if link == "after":
            reader.on_event(link_record())
        partial, = reader.subs.fates()
        reader.on_event(anonymous("turn/completed", "a", items=[]))
        finished, = reader.subs.fates()
        assert (partial.answer, finished.answer) == (expected, expected)
        assert (partial.state, finished.state) == ("cut", "finished")


def _spawn_reader(reader_name, server=None):
    from llm_agents.codex.turn import TurnRunner

    if reader_name == "worker":
        reader = TurnRunner()
        reader.outcome.thread_id = "root"
    else:
        proc = providers._CodexAppProcess(server or Server("completed"), [], "root", "first")
        reader = proc.stdout._wait
    reader.on_event(turn("turn/started", "root", "first"))
    spawn = link_record()
    spawn["params"]["item"]["kind"] = "started"
    reader.on_event(spawn)
    reader.on_event(turn("turn/completed", "root", "first", status="completed"))
    return reader


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("final", [False, True])
@pytest.mark.parametrize("missing", ["start", "start_after_named", "start_with_candidate", "verdict"])
def test_write_off_missing_turn_identity(reader_name, final, missing):
    reader = _spawn_reader(reader_name)
    fields = {"phase": "final_answer"} if final else {}
    start = turn("turn/started", "kid", "a")
    first = message("kid", "a", "answer A", **fields)
    if missing == "verdict":
        reader.on_event(start)
        reader.on_event(first)
    else:
        del start["params"]["turn"]["id"]
        if missing == "start":
            del first["params"]["turnId"]
        elif missing == "start_with_candidate":
            del first["params"]["threadId"]
            first["params"]["turn"] = {"id": "a", "rootTurnId": "first"}
        reader.on_event(first)
        if missing == "start_with_candidate":
            reader.on_event(link_record())
        reader.on_event(start)
    reader.subs.interrupt_open(0)
    reader.subs.write_off(0)
    partial, = reader.subs.fates()
    assert partial.answer == "answer A"
    assert "answer A" in reader.subs.turn_prompt("", "w").text

    reader.on_event(message("kid", "b", "answer B", **fields))
    if missing == "start_with_candidate":
        ambiguous, = reader.subs.fates()
        assert not ambiguous.answer
    elif missing == "start_after_named":
        pending, = reader.subs.fates()
        assert pending.answer == "answer A"
    end = turn("turn/completed", "kid", "a", status="completed", items=[])
    if missing == "verdict":
        del end["params"]["turn"]["id"]
    reader.on_event(end)
    reader.on_event(turn("turn/started", "kid", "b"))
    reader.on_event(turn("turn/completed", "kid", "b", status="completed", items=[]))
    assert [(f.state, f.status, f.answer) for f in reader.subs.fates()] == [
        ("finished", "completed", "answer A"),
        ("finished", "completed", "answer B"),
    ]


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("final", [False, True])
@pytest.mark.parametrize("started", [False, True])
@pytest.mark.parametrize("later", ["a", "b", None])
@pytest.mark.parametrize("verdict", ["a", "b", None])
@pytest.mark.parametrize("stage", ["live", "draining", "off"])
def test_nameless_start_owner(reader_name, final, started, later, verdict, stage):
    reader = _spawn_reader(reader_name)
    fields = {"phase": "final_answer"} if final else {}
    if started:
        reader.on_event(turn("turn/started", "kid", "a"))
    reader.on_event(message("kid", "a", "first", **fields))
    start = turn("turn/started", "kid", None)
    del start["params"]["turn"]["id"]
    reader.on_event(start)
    if stage != "live":
        reader.subs.interrupt_open(0)
        assert not reader.subs.pending_interrupts()
    if stage == "off":
        reader.subs.write_off(0)
    update = message("kid", later, "second", **fields)
    if later is None:
        del update["params"]["turnId"]
    reader.on_event(update)
    assert not reader.subs.pending_interrupts()
    preview = "first" if later == "b" else ("first\n\nsecond" if final else "second")
    if stage == "off":
        partial, = reader.subs.fates()
        assert (partial.state, partial.answer) == ("cut", preview)
        prompt = reader.subs.turn_prompt("", "w").text
        assert preview in prompt
        if later == "b":
            assert "second" not in prompt

    end = turn("turn/completed", "kid", verdict, status="completed", items=[])
    if verdict is None:
        del end["params"]["turn"]["id"]
    reader.on_event(end)
    assert not reader.subs.open_threads()
    cut = verdict == "b" and stage != "live"
    prompt = reader.subs.turn_prompt("", "w")
    assert prompt.kind == (subagents.RESTART_TURN if cut else subagents.DONE_TURN)
    expected = preview if verdict != "b" else ("second" if later == "b" else "")
    assert _results(reader) == ([("cut", "", preview)] if cut else []) + [
        ("finished", "completed", expected)]
    if cut:
        assert preview in prompt.text
    reader.on_event(turn("turn/started", "kid", verdict or "a"))
    assert not reader.subs.open_threads()
    if later == "b" and verdict != "b":
        reader.on_event(turn("turn/started", "kid", "b"))
        reader.on_event(turn("turn/completed", "kid", "b", status="completed", items=[]))
        assert _results(reader) == [("finished", "completed", "first"),
                                    ("finished", "completed", "second")]
    if verdict == "b":
        reader.on_event(anonymous("turn/completed", "a", status="completed"))
        a = ("finished", "completed", preview)
        b = ("finished", "completed", expected)
        assert _results(reader) == ([a, b] if cut else [b, a])
        assert not reader.subs.open_threads()


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("named", [False, True])
@pytest.mark.parametrize("stage", ["live", "draining", "off"])
def test_start_after_payload(reader_name, named, stage):
    reader = _spawn_reader(reader_name)
    reader.on_event(message("kid", "a", "answer A"))
    reader.on_event(turn("turn/started", "kid", "a" if named else ""))
    if stage != "live":
        reader.subs.interrupt_open(0)
        assert reader.subs.pending_interrupts() == ({"kid": "a"} if named else {})
    if stage == "off":
        reader.subs.write_off(0)
        reader.on_event(turn("turn/started", "kid", "a"))
        assert not reader.subs.open_threads()
    if named:
        reader.on_event(turn("turn/completed", "kid", "b", status="completed"))
        if stage != "off":
            assert reader.subs.open_threads() == {"kid": "a"}
    reader.on_event(turn("turn/completed", "kid", "a" if named else "", status="completed"))
    assert not reader.subs.open_threads()
    answer = ("finished", "completed", "answer A")
    other = ("finished", "completed", "")
    assert _results(reader) == ([answer] if not named else
                                [answer, other] if stage == "off" else [other, answer])


def _results(reader):
    return [(f.state, f.status, f.answer) for f in reader.subs.fates()]


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("final", [False, True])
@pytest.mark.parametrize("stage", ["live", "off", "completed", "successor"])
def test_started_turn_late_link(reader_name, final, stage):
    reader = _spawn_reader(reader_name)
    fields = {"phase": "final_answer"} if final else {}
    reader.on_event(anonymous("turn/started", "a"))
    first = anonymous_message("a", "first", **fields)
    reader.on_event(first)
    second = message("kid", "", "second", **fields)
    del second["params"]["turnId"]
    reader.on_event(second)
    if final:
        third = anonymous_message("a", "third", **fields)
        reader.on_event(third)
    if stage in ("completed", "successor"):
        items = [first["params"]["item"], third["params"]["item"]] if final else []
        reader.on_event(anonymous("turn/completed", "a", status="completed", items=items))
    if stage == "successor":
        reader.on_event(turn("turn/started", "kid", "b"))
    if stage == "off":
        _stage(reader, "off")
    reader.on_event(link_record())
    expected = "first\n\nsecond\n\nthird" if final else "second"
    if stage == "off":
        assert _results(reader) == [("cut", "", expected)]
    reader.on_event(message("kid", "b", "other", **fields))
    reader.on_event(anonymous("turn/completed", "a", status="completed", items=[]))
    reader.on_event(turn("turn/started", "kid", "b"))
    reader.on_event(turn("turn/completed", "kid", "b", status="completed"))
    assert _results(reader) == [("finished", "completed", expected),
                                ("finished", "completed", "other")]


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("snapshot, expected", [
    ("first", "second"), ("new", "new"), ("final_answer", "first")])
def test_late_link_snapshot(reader_name, snapshot, expected):
    reader = _spawn_reader(reader_name)
    reader.on_event(anonymous("turn/started", "a"))
    reader.on_event(anonymous_message("a", "first"))
    reader.on_event(message("kid", "", "second"))
    item = message("", "a", "first" if snapshot == "final_answer" else snapshot)
    if snapshot == "final_answer":
        item["params"]["item"]["phase"] = snapshot
    reader.on_event(anonymous("turn/completed", "a", status="completed",
                              items=[item["params"]["item"]]))
    reader.on_event(link_record())
    fate, = reader.subs.fates()
    assert fate.answer == expected and not fate.told
    prompt = reader.subs.turn_prompt("", "w")
    assert prompt.kind == subagents.DONE_TURN and expected in prompt.text


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("live, snapshot, expected", [
    (["answer"], ["draft", "answer"], "answer"),
    (["answer"], ["draft", "answer", "revision"], "revision"),
    (["draft", "answer"], ["earlier", "draft"], "answer"),
    (["draft", "answer"], ["draft", "revision"], "revision"),
])
def test_unphased_snapshot_order(reader_name, live, snapshot, expected):
    reader = _spawn_reader(reader_name)
    reader.on_event(turn("turn/started", "kid", "a"))
    for text in live:
        reader.on_event(message("kid", "a", text))
    items = [message("kid", "a", text)["params"]["item"] for text in snapshot]
    reader.on_event(turn("turn/completed", "kid", "a", status="completed", items=items))
    assert _results(reader) == [("finished", "completed", expected)]


def test_tracker_rejects_conflicting_child_ids():
    tracker = subagents.SubAgentTracker()
    invalid = anonymous_message("b", "conflicting")
    invalid["params"]["turnId"] = "a"
    tracker.on_child_message(invalid)
    for name in ("a", "b"):
        tracker.on_child_message(anonymous("turn/completed", name, status="completed"))
    assert [f.answer for f in tracker.fates()] == ["", ""]


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("direct, expected, late_conflict", [
    ("a", "", False), ("b", "for B", False), (None, "for B", False), (None, "for B", True),
], ids=["conflict", "matching", "nested-only", "late-conflict"])
def test_nested_child_message_id(reader_name, direct, expected, late_conflict):
    reader = _spawn_reader(reader_name)
    spawn = link_record("b")
    spawn["params"]["item"].update(kind="started", agentThreadId="other", agentPath="/root/other")
    reader.on_event(spawn)
    event = anonymous_message("b", "for B")
    if direct is None:
        del event["params"]["turnId"]
    else:
        event["params"]["turnId"] = direct
    reader.on_event(event)
    if late_conflict:
        invalid = anonymous_message("b", "conflicting")
        invalid["params"]["turnId"] = "a"
        reader.on_event(invalid)
    reader.on_event(turn("turn/completed", "kid", "a", status="completed"))
    reader.on_event(turn("turn/completed", "other", "b", status="completed"))
    assert [(f.thread_id, f.answer) for f in reader.subs.fates()] == [
        ("kid", ""), ("other", expected)]


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("direct", ["other", "next", None], ids=["conflict", "matching", "nested-only"])
def test_early_main_message_id(reader_name, direct):
    reader = _spawn_reader(reader_name)
    event = turn("item/completed", "root", "next")
    event["params"]["item"] = {"type": "agentMessage", "text": "early answer"}
    if direct:
        event["params"]["turnId"] = direct
    reader.on_event(event)
    assert not reader.message()
    reader.on_event(turn("turn/started", "root", "next"))
    reader.on_event(turn("turn/completed", "root", "next", status="completed"))
    assert reader.message() == ("" if direct == "other" else "early answer")
    if direct == "other":
        reader.on_event(turn("turn/started", "root", "other"))
        reader.on_event(turn("turn/completed", "root", "other", status="completed"))
        assert not reader.message()


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
def test_nested_child_edit(reader_name):
    reader = _spawn_reader(reader_name)
    reader.on_event(turn("turn/started", "other", "b"))
    event = anonymous("item/completed", "b")
    event["params"]["item"] = {"type": "fileChange", "changes": [{"path": "edited.py"}]}
    reader.on_event(event)
    reader.on_event(turn("turn/completed", "kid", "a", status="completed"))
    reader.on_event(turn("turn/completed", "other", "b", status="completed"))
    assert [(f.thread_id, f.files) for f in reader.subs.fates()] == [
        ("kid", []), ("other", ["edited.py"])]


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("nested", [False, True], ids=["direct", "nested"])
@pytest.mark.parametrize("competing", [False, True], ids=["spawn", "message-owner"])
def test_child_edit_before_start(reader_name, nested, competing):
    reader = _spawn_reader(reader_name)
    params = {"threadId": "kid", "item": {"type": "fileChange", "changes": [{"path": "edit.py"}]}}
    params.update({"turn": {"id": "b"}} if nested else {"turnId": "b"})
    reader.on_event({"method": "item/completed", "params": params})
    assert reader.subs.open_threads() == {"kid": ""}
    if competing:
        reader.on_event(message("kid", "a", "answer A"))
    reader.on_event(anonymous("turn/completed", "b", status="completed"))
    assert [(f.thread_id, f.files, f.answer) for f in reader.subs.fates()] == [
        ("kid", ["edit.py"], "")]
    if competing:
        assert reader.subs.open_threads() == {"kid": ""}
        reader.on_event(anonymous("turn/completed", "a", status="completed"))
        assert [f.answer for f in reader.subs.fates()] == ["", "answer A"]
    assert not reader.subs.open_threads()


def _tool_interrupts(reader, *, cut=False):
    from llm_agents.codex import subagent_wait

    calls = []
    server = Server("timeout")
    server.send_request = lambda method, params: calls.append((method, params))
    wait = subagent_wait.SubAgentWait(lambda _: None, None)
    for _ in range(2):
        threads = reader.subs.interrupt_open(0) if cut else []
        subagent_wait._interrupt(server, reader, wait, threads)
    return calls


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("method, kind", [
    ("item/started", "commandExecution"), ("item/completed", "commandExecution"),
    ("item/started", "fileChange"), ("item/started", "mcpToolCall"),
    ("item/started", "agentMessage"), ("item/started", "reasoning"),
    ("item/completed", "mcpToolCall"), ("item/completed", "reasoning"),
])
@pytest.mark.parametrize("scenario", ["finish", "competing", "interrupt"])
def test_child_tool_before_start(reader_name, method, kind, scenario):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    tool = {"method": method, "params": {
        "threadId": "kid", "turnId": "b", "item": {"type": kind}}}
    reader.on_event(tool)
    assert subs.open_threads() == {"kid": ""}
    if scenario == "competing":
        reader.on_event(message("kid", "a", "answer A"))
    if scenario == "interrupt":
        reader.on_event(anonymous("turn/started", "b"))
    else:
        reader.on_event(anonymous("turn/completed", "b", status="completed"))
        if scenario == "competing":
            assert subs.open_threads() == {"kid": ""}
            reader.on_event(anonymous("turn/completed", "a", status="completed"))

    calls = _tool_interrupts(reader, cut=True)
    if scenario == "interrupt":
        assert calls == [("turn/interrupt", {"threadId": "kid", "turnId": "b"})]
        reader.on_event(anonymous("turn/completed", "b", status="completed"))
    else:
        assert not calls
    assert not subs.open_threads()
    finished = subs.fates()
    expected = [("kid", "")] + ([("kid", "answer A")] if scenario == "competing" else [])
    assert [(f.thread_id, f.answer) for f in finished] == expected
    assert all(f.status == "completed" for f in finished)
    for replay in (tool, anonymous("turn/started", "b")):
        reader.on_event(replay)
        assert not subs.open_threads() and not _tool_interrupts(reader, cut=True)
        assert subs.fates() == finished
    assert subs.turn_prompt("", "w").kind == subagents.DONE_TURN
    subs.main_started()
    subs.main_completed()
    subs.main_answered()
    assert all(f.told for f in subs.fates())
    assert subs.turn_prompt("", "w") is None


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("kind", ["commandExecution", "fileChange", "mcpToolCall",
                                  "agentMessage", "reasoning"])
@pytest.mark.parametrize("scenario", ["finish", "drain", "drain_before_message", "verdict_only"])
@pytest.mark.parametrize("dispatch", ["before_replay", "after_replay"])
def test_child_tool_after_anonymous_turn(reader_name, kind, scenario, dispatch):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    tool = {"method": "item/started", "params": {
        "threadId": "kid", "turnId": "b", "item": {"type": kind}}}
    verdict = anonymous("turn/completed", "b", status="completed")
    if scenario == "verdict_only":
        reader.on_event(message("kid", "a", "answer A"))
        reader.on_event(verdict)
    else:
        reader.on_event(anonymous("turn/started", "b"))
        if scenario != "drain_before_message":
            reader.on_event(anonymous_message("b", "answer B"))
        if scenario.startswith("drain"):
            subs.interrupt_open(0)
            assert not subs.pending_interrupts()
    reader.on_event(tool)
    expected = []
    if scenario.startswith("drain"):
        expected = [("turn/interrupt", {"threadId": "kid", "turnId": "b"})]
    if dispatch == "before_replay":
        assert _tool_interrupts(reader) == expected
        expected = []
    reader.on_event(tool)
    assert _tool_interrupts(reader) == expected
    if scenario == "verdict_only":
        assert subs.open_threads() == {"kid": ""}
        assert [(f.thread_id, f.answer) for f in subs.fates()] == [("kid", "")]
        reader.on_event(anonymous("turn/completed", "a", status="completed"))
        assert [f.answer for f in subs.fates()] == ["", "answer A"]
    else:
        assert subs.open_threads() == {"kid": "b"}
        if scenario == "drain_before_message":
            reader.on_event(anonymous_message("b", "answer B"))
        reader.on_event(verdict)
        assert [(f.thread_id, f.answer) for f in subs.fates()] == [("kid", "answer B")]
    assert not subs.open_threads()


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("timing", ["late", "restart", "during"])
@pytest.mark.parametrize("changed", [False, True])
def test_repeated_cut_after_late_start(reader_name, timing, changed):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    reader.on_event(message("kid", "", "partial" + "x" * subagents.ANSWER_CHARS))
    _stage(reader, "off")
    prompt = subs.turn_prompt("", "w")
    assert prompt.kind == subagents.RESTART_TURN and "partial" in prompt.text
    subs.main_started()
    if timing == "late":
        subs.main_completed()
        subs.main_answered()
    reader.on_event(turn("turn/started", "kid", "a"))
    if timing == "restart":
        subs.main_completed()
        subs.main_answered()
    reader.on_event(turn("turn/completed", "kid", "", status="completed"))
    assert subs.open_threads() == {"kid": "a"}
    if changed:
        reader.on_event(message("kid", "a", "update"))
    subs.interrupt_open(1)
    subs.write_off(1)
    if timing == "during":
        assert not subs.fates()[0].told
        subs.main_completed()
        subs.main_answered()
    fate, = subs.fates()
    if timing != "late":
        assert fate.state == "cut" and fate.restarted and not fate.told
        assert fate.answer == ("update" if changed else "")
        assert subs.turn_prompt("", "w").kind == subagents.RESTART_TURN
        return
    assert fate.state == "cut" and fate.told and fate.told_part
    prompt = subs.turn_prompt("", "w")
    if changed:
        assert prompt.kind == subagents.DONE_TURN and "update" in prompt.text
    else:
        assert prompt is None


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("link", ["alone", "before", "during", "after"])
@pytest.mark.parametrize("delivery", ["answered", "pending", "restart"])
def test_announced_cut_with_late_link(reader_name, link, delivery):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    reader.on_event(message("kid", "", "partial"))
    _stage(reader, "off")
    assert subs.turn_prompt("", "w").kind == subagents.RESTART_TURN
    if delivery == "answered":
        subs.main_started()
        subs.main_completed()
        subs.main_answered()
    reader.on_event(anonymous("turn/started", "a"))
    if delivery == "restart":
        subs.main_started()
    if link == "before":
        reader.on_event(link_record())
    if link != "alone":
        reader.on_event(turn("turn/started", "kid", "b"))
    if link == "during":
        reader.on_event(link_record())
    subs.interrupt_open(1)
    subs.write_off(1)
    if link in ("alone", "after"):
        reader.on_event(link_record())
    if delivery != "answered":
        if delivery == "pending":
            subs.main_started()
        subs.main_completed()
        subs.main_answered()
    fate, = subs.fates()
    assert fate.told == (link == "alone")
    assert fate.state == "cut" and not fate.answer
    prompt = subs.turn_prompt("", "w")
    if link != "alone":
        assert prompt.kind == subagents.RESTART_TURN
        assert "### Interrupted: /root/kid\n" in prompt.text and "partial" not in prompt.text
    else:
        assert prompt is None


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("link", ["direct", "before_end", "after_end", "after_message",
                                  "after_result"])
@pytest.mark.parametrize("answered", [False, True])
@pytest.mark.parametrize("outcome", ["cut", "completed"])
@pytest.mark.parametrize("replacement", ["", "answer B"])
@pytest.mark.parametrize("named", [False, True])
def test_restart_history(reader_name, link, answered, outcome, replacement, named):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    if named:
        reader.on_event(turn("turn/started", "kid", "a"))
    reader.on_event(message("kid", "", "partial A"))
    subs.interrupt_open(0)
    subs.write_off(0)
    assert "partial A" in subs.turn_prompt("", "w").text
    subs.main_started()
    reader.on_event(turn("turn/started", "kid", "b") if link == "direct"
                    else anonymous("turn/started", "b"))
    if link == "before_end":
        reader.on_event(link_record("b"))
    subs.main_completed()
    if answered:
        subs.main_answered()
    if link == "after_end":
        reader.on_event(link_record("b"))
    if replacement:
        reader.on_event(message("kid", "", replacement))
    if link == "after_message":
        reader.on_event(link_record("b"))
    if outcome == "cut":
        subs.interrupt_open(1)
        subs.write_off(1)
    else:
        reader.on_event(anonymous("turn/completed", "b", status="completed")
                        if link == "after_result" else
                        turn("turn/completed", "kid", "b", status="completed"))
    if link == "after_result":
        reader.on_event(link_record("b"))
    expected = [] if answered else [("cut", "", "partial A")]
    expected.append(("cut", "", replacement) if outcome == "cut"
                    else ("finished", "completed", replacement))
    assert _results(reader) == expected
    assert all(not f.told for f in subs.fates())
    retry = subs.retry_prompt("retry", "w", 2)
    assert ("partial A" in retry.text) == (not answered)
    assert (replacement or "(no message)") in retry.text


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("link", ["before_start", "after_start", "after_cut"])
@pytest.mark.parametrize("later, delivered, phase", [
    ("", False, "final_answer"), ("later", False, "final_answer"),
    ("later", True, None), ("later", True, "final_answer")])
def test_nested_spawn_quote(reader_name, link, later, delivered, phase):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    reader.on_event(message("kid", "", "original", phase=phase))
    _stage(reader, "off")
    assert "original" in subs.turn_prompt("", "w").text
    subs.main_started()
    subs.main_completed()
    subs.main_answered()
    reader.on_event(anonymous("turn/started", "a"))
    reader.on_event(turn("turn/started", "kid", ""))
    if later:
        reader.on_event(message("kid", "", later, phase="final_answer"))
    _stage(reader, "off")
    if delivered:
        expected = "original\n\nlater" if phase else "later"
        assert expected in subs.turn_prompt("", "w").text
        subs.main_started()
        subs.main_completed()
        subs.main_answered()
    if link == "before_start":
        reader.on_event(link_record())
    reader.on_event(turn("turn/started", "kid", "b"))
    if link == "after_start":
        reader.on_event(link_record())
    subs.interrupt_open(1)
    subs.write_off(1)
    if link == "after_cut":
        reader.on_event(link_record())
    fate, = subs.fates()
    if delivered:
        assert fate.told and not fate.told_part and not fate.answer
        assert subs.turn_prompt("", "w") is None
        if phase:
            # A new event on b can repeat the detached spawn's words.
            reader.on_event(message("kid", "b", "original", phase="final_answer"))
            again = subs.turn_prompt("", "w")
            assert again is not None and "later\n\noriginal" in again.text
        return
    assert _results(reader) == [("cut", "", later)]
    assert not fate.told
    prompt = subs.turn_prompt("", "w")
    assert prompt.kind == subagents.RESTART_TURN and "original" not in prompt.text


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("delivered", [False, True])
@pytest.mark.parametrize("cut", [False, True])
@pytest.mark.parametrize("link", ["before_start", "after_start", "after_cut"])
def test_preview_before_anonymous_start(reader_name, delivered, cut, link):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    reader.on_event(message("kid", "", "original"))
    _stage(reader, "off")
    reader.on_event(turn("turn/started", "kid", ""))
    _stage(reader, "off")
    if delivered:
        assert "original" in subs.turn_prompt("", "w").text
        subs.main_started()
        subs.main_completed()
        subs.main_answered()
    reader.on_event(anonymous("turn/started", "a"))
    if cut:
        _stage(reader, "off")
    if link == "before_start":
        reader.on_event(link_record())
    reader.on_event(turn("turn/started", "kid", "b"))
    if link == "after_start":
        reader.on_event(link_record())
    subs.interrupt_open(1)
    subs.write_off(1)
    if link == "after_cut":
        reader.on_event(link_record())
    expected = [] if delivered else [("cut", "", "original")]
    assert _results(reader) == expected + [("cut", "", "")]
    assert not subs.fates()[-1].told
    prompt = subs.turn_prompt("", "w")
    assert prompt.kind == subagents.RESTART_TURN
    assert prompt.text.count("original") == int(not delivered)


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("link", ["before_start", "after_start", "after_child", "after_main",
                                  "after_idle_start"])
@pytest.mark.parametrize("answered", [False, True])
@pytest.mark.parametrize("cut", [False, True])
def test_superseded_preview_in_continuation(reader_name, link, answered, cut):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    if link != "after_idle_start":
        reader.on_event(turn("turn/started", "root", "continuation"))
    reader.on_event(message("kid", "", "original"))
    _stage(reader, "off")
    reader.on_event(anonymous("turn/started", "a"))
    if cut:
        _stage(reader, "off")
    if link == "after_idle_start":
        # Only b can account for the earlier cuts.
        reader.on_event(turn("turn/started", "root", "continuation"))
    if link == "before_start":
        reader.on_event(link_record())
    reader.on_event(turn("turn/started", "kid", "b"))
    if link == "after_start":
        reader.on_event(link_record())
    reader.on_event(turn("turn/completed", "kid", "b", status="completed"))
    if link == "after_child":
        reader.on_event(link_record())
    reader.on_event(turn("turn/completed", "root", "continuation",
                         status="completed" if answered else "failed"))
    if answered:
        subs.main_answered()
    if link == "after_main":
        reader.on_event(link_record())
    if link == "after_idle_start":
        reader.on_event(turn("turn/started", "kid", "c"))
        reader.on_event(link_record())
        reader.on_event(turn("turn/completed", "kid", "c", status="completed"))
    prompt = subs.turn_prompt("", "w")
    if answered and link == "after_idle_start":
        assert prompt.kind == subagents.DONE_TURN and "original" not in prompt.text
    elif answered:
        assert prompt is None
    else:
        assert prompt.kind == subagents.RESTART_TURN
        assert prompt.text.count("original") == 1
    assert subs.fates()[-1].restarted


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("started", [False, True])
def test_completed_preview_across_two_starts(reader_name, late, started):
    reader = _spawn_reader(reader_name)
    reader.on_event(message("kid", "", "original"))
    _stage(reader, "off")
    if started:
        reader.on_event(anonymous("turn/started", "a"))
    reader.on_event(anonymous("turn/completed", "a", status="completed"))
    reader.on_event(turn("turn/started", "kid", "b"))
    if not late:
        reader.on_event(link_record())
    reader.on_event(turn("turn/started", "kid", "c"))
    if late:
        reader.on_event(link_record())
    assert reader.subs.open_threads() == {"kid": "c"}
    assert _results(reader) == [("finished", "completed", "original")]
    assert reader.subs.turn_prompt("", "w").kind == subagents.DONE_TURN
    reader.on_event(turn("turn/completed", "kid", "c", status="completed"))
    assert not reader.subs.fates()[-1].restarted


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("identity", ["named", "linked", "nameless"])
def test_live_start_keeps_idle_generation(reader_name, identity):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    reader.on_event(turn("turn/started", "kid", "x"))
    reader.on_event(message("kid", "x", "partial x"))
    _stage(reader, "off")
    reader.on_event(turn("turn/started", "kid", "a" if identity == "nameless" else ""))
    reader.on_event(turn("turn/started", "root", "continuation"))
    if identity == "linked":
        reader.on_event(anonymous("turn/started", "a"))
        reader.on_event(link_record())
    else:
        reader.on_event(turn("turn/started", "kid", "" if identity == "nameless" else "a"))
    reader.on_event(turn("turn/completed", "root", "continuation", status="completed"))
    subs.main_answered()
    assert _results(reader) == [("cut", "", "partial x")]
    prompt = subs.turn_prompt("", "w")
    assert prompt.kind == subagents.RESTART_TURN and "partial x" in prompt.text
    assert "partial x" in subs.retry_prompt("retry", "w", 1).text


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("proof,after_answer", [
    ("verdict", False), ("verdict", True), ("link", False), ("link", True),
    ("delayed_link", True), ("start", False), ("start", True)])
@pytest.mark.parametrize("owner", ["a", "b"])
def test_nameless_restart_confirmation(reader_name, proof, after_answer, owner):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    reader.on_event(turn("turn/started", "kid", "x"))
    reader.on_event(message("kid", "x", "partial x"))
    _stage(reader, "off")
    reader.on_event(turn("turn/started", "kid", "a"))
    reader.on_event(turn("turn/started", "root", "continuation"))
    reader.on_event(turn("turn/started", "kid", ""))
    if proof == "delayed_link":
        reader.on_event(anonymous("turn/completed", owner, status="completed"))

    def confirm():
        if proof in ("link", "delayed_link"):
            if proof == "link":
                reader.on_event(anonymous("turn/completed", owner, status="completed"))
            reader.on_event(link_record(owner))
        else:
            if proof == "start":
                reader.on_event(turn("turn/started", "kid", owner))
            reader.on_event(turn("turn/completed", "kid", owner, status="completed"))

    if not after_answer:
        confirm()
    reader.on_event(turn("turn/completed", "root", "continuation", status="completed"))
    subs.main_answered()
    if after_answer:
        assert [f.answer for f in subs.fates() if f.state == "cut"] == ["partial x"]
        confirm()
    assert not subs.open_threads()
    cuts = [f.answer for f in subs.fates() if f.state == "cut"]
    assert cuts == (["partial x"] if owner == "a" else [])
    prompt = subs.turn_prompt("", "w")
    if owner == "a":
        assert prompt.kind == subagents.RESTART_TURN and "partial x" in prompt.text
    elif after_answer and proof != "delayed_link":
        assert prompt.kind == subagents.DONE_TURN and "partial x" not in prompt.text
    else:
        assert prompt is None


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("first", ["source", "pending"])
@pytest.mark.parametrize("timing", ["idle_link_before", "idle_link_after", "inside", "failed"])
def test_linked_restart_keeps_first_opening(reader_name, first, timing):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    reader.on_event(turn("turn/started", "kid", "x"))
    reader.on_event(message("kid", "x", "partial x"))
    _stage(reader, "off")
    reader.on_event(turn("turn/started", "kid", "a"))
    source = anonymous("turn/started", "b")
    pending = turn("turn/started", "kid", "")
    continuation = turn("turn/started", "root", "continuation")
    idle = timing.startswith("idle")
    if not idle:
        reader.on_event(continuation)
    reader.on_event(source if first == "source" else pending)
    boundary = subs._event_order
    reader.on_event(message("kid", "a", "between starts"))
    if idle:
        reader.on_event(continuation)
        reader.on_event(pending if first == "source" else source)
    if timing == "idle_link_before":
        reader.on_event(link_record("b"))
    reader.on_event(turn("turn/completed", "root", "continuation",
                         status="failed" if timing == "failed" else "completed"))
    if timing != "failed":
        subs.main_answered()
    if not idle:
        reader.on_event(pending if first == "source" else source)
    if timing != "idle_link_before":
        reader.on_event(link_record("b"))

    assert subs.open_threads() == {"kid": "b"}
    prompt = subs.turn_prompt("", "w")
    if timing == "inside":
        assert _results(reader) == []
        assert prompt is None
    else:
        assert _results(reader) == [("cut", "", "partial x")]
        assert prompt.kind == subagents.RESTART_TURN and "partial x" in prompt.text
    assert subs._children["kid"].opened_at == boundary


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("linked", [False, True])
def test_failed_quote_before_idle_start(reader_name, linked):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    _stage(reader, "off")
    reader.on_event(message("kid", "x", "partial X"))
    assert "partial X" in subs.turn_prompt("", "w").text
    reader.on_event(turn("turn/started", "root", "restart"))
    reader.on_event(turn("turn/completed", "root", "restart", status="failed"))
    if linked:
        reader.on_event(anonymous("turn/started", "b"))
        reader.on_event(link_record("b"))
    else:
        reader.on_event(turn("turn/started", "kid", "b"))
    reader.on_event(turn("turn/completed", "kid", "b", status="completed"))
    assert _results(reader) == [("cut", "", "partial X"), ("finished", "completed", "")]
    assert subs.turn_prompt("", "w").text.count("partial X") == 1


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("link", ["before", "after", "written_off"])
@pytest.mark.parametrize("named", [False, True])
@pytest.mark.parametrize("drain", ["spawn", "successor"])
@pytest.mark.parametrize("started", ["absent", "before", "during"])
def test_spawn_drain_before_link(reader_name, link, named, drain, started):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    if started == "before":
        reader.on_event(anonymous("turn/started", "a"))
    reader.on_event(message("kid", "", "original", phase="final_answer"))
    if drain == "spawn":
        subs.interrupt_open(1)
    if started == "during":
        reader.on_event(anonymous("turn/started", "a"))
    reader.on_event(anonymous("turn/completed", "a", status="interrupted"))
    if link == "before":
        reader.on_event(link_record())
    address = "b" if named else ""
    reader.on_event(turn("turn/started", "kid", address))
    reader.on_event(message("kid", "", "successor", phase="final_answer"))
    if drain == "successor":
        subs.interrupt_open(2)
    if link == "written_off":
        subs.write_off(1)
    if link != "before":
        reader.on_event(link_record())
    assert subs.being_cut() == (drain == "successor")
    assert subs.pending_interrupts() == ({"kid": "b"} if named and drain == "successor" else {})
    subs.write_off(1)
    assert subs.open_threads() == {"kid": address}
    reader.on_event(turn("turn/completed", "kid", "b", status="completed"))
    assert _results(reader) == [("cut" if drain == "spawn" else "finished", "interrupted", "original"),
                                ("finished", "completed", "successor")]
    assert subs.fates()[-1].restarted == (drain == "spawn")
    prompt = subs.turn_prompt("", "w")
    assert prompt.kind == (subagents.RESTART_TURN if drain == "spawn" else subagents.DONE_TURN)


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("first", ["a", "b"])
@pytest.mark.parametrize("checks", [(0,), (1,), (2,), (1, 2)])
@pytest.mark.parametrize("sent", [False, True])
def test_independent_successor_drain(reader_name, first, checks, sent):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    subs.interrupt_open(1)
    reader.on_event(anonymous("turn/completed", "a", status="interrupted"))
    reader.on_event(anonymous("turn/started", "b"))
    subs.interrupt_open(2)
    reader.on_event(link_record(first))
    if sent and first == "b":
        assert subs.pending_interrupts() == {"kid": "b"}
        subs.mark_interrupted("kid")
    for now in checks:
        subs.write_off(now)
    reader.on_event(link_record("b" if first == "a" else "a"))
    if checks[-1] < 2:
        if sent and first == "a":
            assert subs.pending_interrupts() == {"kid": "b"}
            subs.mark_interrupted("kid")
        assert subs.next_due() == 2
        assert subs.pending_interrupts() == ({} if sent else {"kid": "b"})
        subs.write_off(2)
    assert not subs.open_threads()
    assert _results(reader) == [("cut", "interrupted", ""), ("cut", "", "")]


@pytest.mark.parametrize("stage", ["live", "ended", "restarted"])
@pytest.mark.parametrize("sent", [False, True])
def test_interrupt_before_spawn_link(stage, sent):
    from llm_agents.codex import subagent_wait

    reader = _spawn_reader("worker")
    subs = reader.subs
    subs.interrupt_open(float("inf"))
    reader.on_event(anonymous("turn/completed", "a", status="interrupted"))
    subs.main_started()
    reader.on_event(turn("turn/started", "kid", "b"))
    if sent:
        server = Server("timeout")
        calls = []
        server.send_request = lambda method, params: calls.append((method, params))
        wait = subagent_wait.SubAgentWait(lambda _: None, None)
        subagent_wait.enforce_deadlines(server, reader, wait)
        assert calls == [("turn/interrupt", {"threadId": "kid", "turnId": "b"})]
    if stage == "live":
        reader.on_event(link_record())
        assert subs.being_cut() == sent
        assert not subs.pending_interrupts()
    reader.on_event(turn("turn/completed", "kid", "b", status="interrupted"))
    if stage == "restarted":
        reader.on_event(turn("turn/started", "kid", "c"))
    if stage != "live":
        reader.on_event(link_record())
    assert _results(reader)[1] == ("cut" if sent else "finished", "interrupted", "")


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("link", ["before", "after", "finished"])
def test_spawn_drain_inside_main(reader_name, link):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    subs.open_window(1)
    subs.interrupt_overdue(1, 2)
    reader.on_event(anonymous("turn/completed", "a", status="interrupted"))
    if link == "before":
        reader.on_event(link_record())
    subs.main_started()
    reader.on_event(turn("turn/started", "kid", "b"))
    if link == "after":
        reader.on_event(link_record())
    if link != "finished":
        assert subs.next_due() is None
        assert not subs.open_threads(late_only=True)
    reader.on_event(turn("turn/completed", "kid", "b", status="failed"))
    if link == "finished":
        reader.on_event(link_record())
    first, second = subs.fates()
    assert first.late and first.state == "cut"
    assert not second.late and second.state == "finished"
    assert second.status == "failed" and second.restarted


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("started", [False, True])
@pytest.mark.parametrize("link", ["direct", "before", "after"])
def test_verdict_only_answer_survives_late_completion(reader_name, started, link):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    if started:
        reader.on_event(turn("turn/started", "kid", "x"))
    reader.on_event(message("kid", "x", "original", phase="final_answer"))
    _stage(reader, "off")
    reader.on_event(message("kid", "", "successor", phase="final_answer"))
    if link == "direct":
        reader.on_event(turn("turn/completed", "kid", "b", status="completed"))
    else:
        reader.on_event(anonymous("turn/completed", "b", status="completed"))
        if link == "before":
            reader.on_event(link_record("b"))
    if link != "after":
        assert _results(reader) == [("cut", "", "original"),
                                    ("finished", "completed", "successor")]
        assert subs.turn_prompt("", "w").text.count("successor") == 1
        subs.main_started()
        subs.main_completed()
        subs.main_answered()
    reader.on_event(message("kid", "", "third", phase="final_answer"))
    reader.on_event(turn("turn/completed", "kid", "x", status="completed"))
    if link == "after":
        reader.on_event(link_record("b"))
    x, b = subs._children["kid"].reports()
    assert (x.text, b.text) == ("original", "successor")
    assert subs.turn_prompt("", "w").text.count("successor") == int(link == "after")
    reader.on_event(turn("turn/started", "kid", "c"))
    reader.on_event(turn("turn/completed", "kid", "c", status="completed"))
    kid = subs._children["kid"]
    assert next(r.text for r in kid.reports() if r.result is kid.last) == "third"


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("started", [False, True])
@pytest.mark.parametrize("before", [False, True])
@pytest.mark.parametrize("final", [False, True])
def test_late_completion_during_newer_write_off(reader_name, started, before, final):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    fields = {"phase": "final_answer"} if final else {}
    if started:
        reader.on_event(turn("turn/started", "kid", "x"))
    reader.on_event(message("kid", "x", "original", **fields))
    _stage(reader, "off")
    reader.on_event(turn("turn/started", "kid", ""))
    reader.on_event(message("kid", "", "first", **fields))
    _stage(reader, "off")
    assert "first" in subs.turn_prompt("", "w").text
    subs.main_started()
    subs.main_completed()
    subs.main_answered()
    if before:
        reader.on_event(message("kid", "", "second", **fields))
    reader.on_event(turn("turn/completed", "kid", "x", status="completed"))
    if not before:
        reader.on_event(message("kid", "", "second", **fields))
    expected = "first\n\nsecond" if final else "second"
    assert _results(reader) == [("finished", "completed", "original"), ("cut", "", expected)]
    assert subs.turn_prompt("", "w").text.count("second") == 1


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("link", ["successor", "live", "finished", "idle"])
@pytest.mark.parametrize("verdict", ["missing", "linked", "last"])
@pytest.mark.parametrize("named", [False, True])
def test_write_off_linked_after_successor_start(reader_name, link, verdict, named):
    reader = _spawn_reader(reader_name)
    if link == "successor":
        reader.on_event(turn("turn/started", "kid", "x"))
        reader.on_event(message("kid", "x", "original", phase="final_answer"))
        reader.subs.interrupt_open(1)
        reader.on_event(anonymous("turn/started", "b"))
        if not named:
            reader.on_event(turn("turn/started", "kid", ""))
        reader.on_event(link_record("b"))
    else:
        reader.on_event(anonymous("turn/started", "x"))
        reader.on_event(anonymous_message("x", "original", phase="final_answer"))
        reader.on_event(turn("turn/started", "kid", "b" if named else ""))
        reader.subs.interrupt_open(1)
        if link == "live":
            reader.on_event(link_record("x"))
    reader.on_event(message("kid", "", "second", phase="final_answer"))
    if verdict == "linked" and link in ("live", "successor"):
        reader.on_event(turn("turn/completed", "kid", "x", status="completed"))
    if link in ("live", "successor"):
        assert [f.answer for f in reader.subs.fates()] == ["original"]
    reader.on_event(turn("turn/completed", "kid", "b", status="completed"))
    if link == "finished":
        reader.on_event(link_record("x"))
    reader.on_event(message("kid", "", "third", phase="final_answer"))
    if link == "idle":
        reader.on_event(link_record("x"))
    if verdict == "linked" and link in ("finished", "idle"):
        reader.on_event(turn("turn/completed", "kid", "x", status="completed"))
    assert [f.answer for f in reader.subs.fates()] == ["original", "second"]
    reader.on_event(turn("turn/started", "kid", "c"))
    if verdict == "last":
        reader.on_event(turn("turn/completed", "kid", "x", status="completed"))
    reader.on_event(turn("turn/completed", "kid", "c", status="completed"))
    assert [f.answer for f in reader.subs.fates()] == ["original", "second", "third"]


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
def test_previous_answer_during_live_provisional_restart(reader_name):
    reader = _spawn_reader(reader_name)
    reader.on_event(turn("turn/started", "kid", "a"))
    reader.on_event(message("kid", "a", "answer A", phase="final_answer"))
    reader.on_event(turn("turn/completed", "kid", "a", status="completed"))
    reader.on_event(turn("turn/started", "kid", ""))
    reader.on_event(message("kid", "", "partial B", phase="final_answer"))
    _stage(reader, "off")
    reader.on_event(turn("turn/started", "kid", "b"))
    assert reader.subs.open_threads() == {"kid": "b"}
    assert _results(reader) == [("finished", "completed", "answer A")]
    prompt = reader.subs.retry_prompt("", "w", 0).text
    assert "answer A" in prompt and "partial B" not in prompt
    reader.on_event(turn("turn/completed", "kid", "b", status="completed"))
    assert _results(reader)[-1] == ("finished", "completed", "partial B")


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("tagged", [False, True])
def test_successor_link_after_idle_message(reader_name, tagged):
    reader = _spawn_reader(reader_name)
    reader.on_event(turn("turn/started", "kid", "x"))
    reader.on_event(message("kid", "x", "original", phase="final_answer"))
    reader.subs.interrupt_open(1)
    reader.on_event(anonymous("turn/started", "b"))
    reader.on_event(anonymous_message("b", "second", phase="final_answer") if tagged
                    else message("kid", "", "second", phase="final_answer"))
    reader.on_event(anonymous("turn/completed", "b", status="completed"))
    reader.on_event(message("kid", "", "third", phase="final_answer"))
    reader.on_event(link_record("b"))
    reader.on_event(turn("turn/started", "kid", "c"))
    reader.on_event(turn("turn/completed", "kid", "c", status="completed"))
    assert _results(reader) == [
        ("cut", "", "original"),
        ("finished", "completed", "second"),
        ("finished", "completed", "third"),
    ]


def _link_schedules():
    # Lowercase is the verdict, uppercase its identity link. Keep all
    # interleavings with the same turn order and a link after each verdict.
    for events in permutations("abcABC"):
        if (events.index("a") < events.index("b") < events.index("c")
                and all(events.index(n) < events.index(n.upper()) for n in "abc")):
            yield "".join(events)
    yield "abc"  # All verdicts addressed.
    yield "abcA"  # Only the first verdict delayed.


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("state", ["idle", "spawn", "off", "named", "quoted"])
@pytest.mark.parametrize("starts", range(8))
def test_three_turn_message_owners(reader_name, state, starts):
    for schedule in _link_schedules():
        reader = _spawn_reader(reader_name)
        subs = reader.subs
        expected = {}
        if state in ("idle", "named", "quoted"):
            if state != "quoted":
                reader.on_event(turn("turn/started", "kid", "previous"))
            reader.on_event(message("kid", "", "prior", phase="final_answer"))
            if state == "idle":
                reader.on_event(turn("turn/completed", "kid", "previous", status="completed"))
            expected["" if state == "quoted" else "previous"] = "prior"
        if state in ("off", "named", "quoted"):
            _stage(reader, "off")
        if state == "quoted":
            assert "prior" in subs.turn_prompt("", "w").text
            subs.main_started()
            if not starts & 1:
                # A verdict alone can identify the quoted spawn itself.
                expected.clear()
        for name in schedule:
            if name.isupper():
                reader.on_event(link_record(name.lower()))
                continue
            if name != "a":
                reader.on_event(message("kid", "", "before " + name, phase="final_answer"))
            if starts & (1 << "abc".index(name)):
                reader.on_event(anonymous("turn/started", name))
            reader.on_event(message("kid", "", name, phase="final_answer"))
            if name == "a":
                expected[name] = "prior\n\na" if state == "quoted" and not starts & 1 else "a"
            else:
                expected[name] = f"before {name}\n\n{name}"
            if name.upper() in schedule:
                reader.on_event(anonymous("turn/completed", name, status="completed"))
            else:
                reader.on_event(turn("turn/completed", "kid", name, status="completed"))
        kid = subs._children["kid"]
        actual = sorted((r.result.turn_id, r.text) for r in kid.reports())
        assert actual == sorted(expected.items()), schedule
        if "" in expected:
            previous, = (r for r in kid.results if not r.turn_id)
            assert previous in subs._carried
        assert not subs.open_threads()


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("idle", [False, True])
@pytest.mark.parametrize("tagged", [False, True])
def test_displaced_owner_prefix(reader_name, idle, tagged):
    reader = _spawn_reader(reader_name)
    if idle:
        reader.on_event(turn("turn/started", "kid", "previous"))
        reader.on_event(turn("turn/completed", "kid", "previous", status="completed"))
    reader.on_event(message("kid", "", "prefix"))
    if tagged and not idle:
        reader.on_event(message("kid", "x", "tag", phase="commentary"))
    else:
        reader.on_event(turn("turn/started", "kid", "x"))
        if tagged:
            reader.on_event(message("kid", "x", "tag", phase="commentary"))
    reader.on_event(turn("turn/started", "kid", ""))
    reader.on_event(turn("turn/completed", "kid", "b", status="completed"))
    assert _results(reader)[-1] == ("finished", "completed", "")
    reader.on_event(turn("turn/completed", "kid", "x", status="completed"))
    assert _results(reader)[-2:] == [("finished", "completed", ""),
                                    ("finished", "completed", "prefix")]


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("state", ["spawn", "idle", "off", "expired"])
@pytest.mark.parametrize("started", [False, True])
@pytest.mark.parametrize("link", ["direct", "before", "waiting", "running", "written_off", "ended"])
def test_verdict_message_boundary(reader_name, state, started, link):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    if state == "idle":
        reader.on_event(message("kid", "", "prior", phase="final_answer"))
        reader.on_event(turn("turn/started", "kid", "previous"))
        reader.on_event(turn("turn/completed", "kid", "previous", status="completed"))
    if state in ("off", "expired"):
        subs.interrupt_open(1)
    if state == "off":
        subs.write_off(1)
    if started:
        reader.on_event(anonymous("turn/started", "a"))
    reader.on_event(message("kid", "", "first", phase="final_answer"))
    if link == "direct":
        reader.on_event(turn("turn/completed", "kid", "a", status="completed"))
    else:
        reader.on_event(anonymous("turn/completed", "a", status="completed"))
    if link == "before":
        reader.on_event(link_record())
    reader.on_event(message("kid", "", "next", phase="final_answer"))
    if state == "expired":
        subs.write_off(1)
    if link == "waiting":
        reader.on_event(link_record())
    reader.on_event(turn("turn/started", "kid", "b"))
    if link == "running":
        reader.on_event(link_record())
    if link == "written_off":
        subs.interrupt_open(2)
        subs.write_off(2)
        reader.on_event(link_record())
    reader.on_event(turn("turn/completed", "kid", "b", status="completed"))
    if link == "ended":
        reader.on_event(link_record())
    answers = ["prior", "first", "next"] if state == "idle" else ["first", "next"]
    assert _results(reader) == [("finished", "completed", answer) for answer in answers]


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("link", ["verdict", "untagged", "tagged", "start", "end"])
@pytest.mark.parametrize("started", [False, True])
@pytest.mark.parametrize("prefix", [False, True])
@pytest.mark.parametrize("linked_message, early", [(False, True), (True, False), (True, True)])
def test_spawn_message_boundary(reader_name, link, started, prefix, linked_message, early):
    reader = _spawn_reader(reader_name)
    if started:
        reader.on_event(anonymous("turn/started", "a"))
    if prefix:
        reader.on_event(message("kid", "", "original", phase="final_answer"))
    reader.on_event(anonymous("turn/completed", "a", status="completed"))
    if link == "verdict":
        reader.on_event(link_record())
    if linked_message:
        reader.on_event(anonymous_message("b", "one", phase="final_answer"))
        reader.on_event(link_record("b"))
    if early:
        reader.on_event(message("kid", "", "early", phase="final_answer"))
    if link == "untagged":
        reader.on_event(link_record())
    reader.on_event(message("kid", "b", "two", phase="final_answer"))
    if link == "tagged":
        reader.on_event(link_record())
    reader.on_event(message("kid", "", "late", phase="final_answer"))
    reader.on_event(turn("turn/started", "kid", "b"))
    if link == "start":
        reader.on_event(link_record())
    reader.on_event(turn("turn/completed", "kid", "b", status="completed"))
    if link == "end":
        reader.on_event(link_record())
    expected = ("one\n\n" if linked_message else "") + ("early\n\n" if early else "") + "two\n\nlate"
    assert _results(reader) == [("finished", "completed", "original" if prefix else ""),
                                ("finished", "completed", expected)]


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("prefix", [False, True])
def test_spawn_drain_between_tag_and_start(reader_name, prefix):
    reader = _spawn_reader(reader_name)
    if prefix:
        reader.on_event(message("kid", "", "original", phase="final_answer"))
    reader.subs.interrupt_open(1)
    reader.on_event(anonymous("turn/completed", "a", status="interrupted"))
    reader.on_event(message("kid", "b", "successor", phase="final_answer"))
    reader.on_event(link_record())
    reader.on_event(turn("turn/started", "kid", "b"))
    assert not reader.subs.being_cut()
    reader.on_event(turn("turn/completed", "kid", "b", status="completed"))
    assert _results(reader) == [("cut", "interrupted", "original" if prefix else ""),
                                ("finished", "completed", "successor")]


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("order", ["started", "tagged", "between", "delivered"])
@pytest.mark.parametrize("late", [False, True])
def test_spawn_prefix_link_order(reader_name, order, late):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    reader.on_event(message("kid", "", "original", phase="final_answer"))
    if order == "started":
        reader.on_event(anonymous("turn/started", "a"))
    reader.on_event(anonymous("turn/completed", "a", status="completed"))
    if not late:
        reader.on_event(link_record())
    answer = message("kid", "b", "successor", phase="final_answer")
    if order in ("tagged", "between"):
        reader.on_event(answer)
    if order == "between" and late:
        reader.on_event(link_record())
    reader.on_event(turn("turn/started", "kid", "b"))
    if order not in ("tagged", "between"):
        reader.on_event(answer)
    reader.on_event(turn("turn/completed", "kid", "b", status="completed"))
    if order == "delivered":
        assert "successor" in subs.turn_prompt("", "w").text
        subs.main_started()
        subs.main_completed()
        subs.main_answered()
    if late and order != "between":
        reader.on_event(link_record())
    first, second = subs._children["kid"].reports()
    assert (first.text, second.text) == ("original", "successor")
    if order == "delivered":
        prompt = subs.turn_prompt("", "w")
        assert not prompt or "successor" not in prompt.text


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
def test_failed_quote_before_unidentified_start(reader_name):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    _stage(reader, "off")
    reader.on_event(message("kid", "x", "partial X"))
    assert "partial X" in subs.turn_prompt("", "w").text
    subs.main_started()
    subs.main_completed()
    reader.on_event(turn("turn/started", "kid", ""))
    reader.on_event(turn("turn/completed", "kid", "x", status="completed"))
    assert subs.open_threads() == {"kid": ""}
    assert _results(reader) == [("finished", "completed", "partial X")]
    reader.on_event(turn("turn/completed", "kid", "b", status="completed"))
    assert not subs.open_threads()
    assert subs.turn_prompt("", "w").text.count("partial X") == 1


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("answered", [False, True])
def test_spawn_interruption_keeps_quote_delivery(reader_name, late, answered):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    reader.on_event(message("kid", "", "original"))
    _stage(reader, "off")
    assert "original" in subs.turn_prompt("", "w").text
    subs.main_started()
    reader.on_event(anonymous("turn/completed", "a", status="interrupted"))
    if not late:
        reader.on_event(link_record())
    subs.main_completed()
    if answered:
        subs.main_answered()
    reader.on_event(turn("turn/started", "kid", ""))
    if late:
        reader.on_event(link_record())
    reader.on_event(turn("turn/completed", "kid", "b", status="completed"))
    prompt = subs.turn_prompt("", "w")
    assert prompt.kind == (subagents.DONE_TURN if answered else subagents.RESTART_TURN)
    assert prompt.text.count("original") == int(not answered)
    assert subs.fates()[-1].restarted


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("started", [False, True])
def test_spawn_answer_before_nested_write_off(reader_name, late, started):
    reader = _spawn_reader(reader_name)
    reader.on_event(message("kid", "", "original", phase="final_answer"))
    _stage(reader, "off")
    if started:
        reader.on_event(anonymous("turn/started", "a"))
    reader.on_event(anonymous("turn/completed", "a", status="completed"))
    if not late:
        reader.on_event(link_record())
    reader.on_event(turn("turn/started", "kid", ""))
    reader.on_event(message("kid", "", "later", phase="final_answer"))
    _stage(reader, "off")
    reader.on_event(turn("turn/started", "kid", "b"))
    if late:
        reader.on_event(link_record())
    reader.on_event(turn("turn/completed", "kid", "b", status="completed"))
    assert _results(reader) == [("finished", "completed", "original"),
                                ("finished", "completed", "later")]


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("link", ["before", "after", "finished"])
@pytest.mark.parametrize("stage", ["live", "off", "quoted"])
@pytest.mark.parametrize("named", [False, True])
@pytest.mark.parametrize("final", [False, True])
def test_spawn_answer_before_successor(reader_name, link, stage, named, final):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    fields = {"phase": "final_answer"} if final else {}
    reader.on_event(message("kid", "", "original", **fields))
    if stage != "live":
        _stage(reader, "off")
    reader.on_event(anonymous("turn/completed", "a", status="completed"))
    if stage == "quoted":
        assert "original" in subs.turn_prompt("", "w").text
        subs.main_started()
    if link == "before":
        reader.on_event(link_record())
    reader.on_event(turn("turn/started", "kid", "b" if named else ""))
    reader.on_event(message("kid", "b", "successor", **fields))
    if link == "after":
        reader.on_event(link_record())
    assert subs.open_threads() == {"kid": "b" if named else ""}
    reader.on_event(turn("turn/completed", "kid", "b", status="completed"))
    if link == "finished":
        reader.on_event(link_record())
    if stage == "quoted":
        subs.main_completed()
    assert not subs.open_threads()
    assert _results(reader) == [("finished", "completed", "original"),
                                ("finished", "completed", "successor")]
    assert [r.opened for r in subs._children["kid"].results] == [0, 1]
    prompt = subs.turn_prompt("", "w")
    assert prompt.kind == subagents.DONE_TURN
    assert prompt.text.count("original") == prompt.text.count("successor") == 1


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("previous", ["spawn", "named"])
def test_verdict_before_nameless_start(reader_name, late, previous):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    kid = subs._children["kid"]
    if previous == "named":
        reader.on_event(turn("turn/started", "kid", "x"))
    reader.on_event(anonymous("turn/completed", "a", status="completed"))
    if not late:
        reader.on_event(link_record())
    reader.on_event(turn("turn/started", "kid", ""))
    opening = subs._starts
    reader.on_event(message("kid", "b" if previous == "named" else "", "answer B"))
    if late:
        reader.on_event(link_record())
    assert kid.results[0].opened == 0
    assert subs.open_threads() == {"kid": ""}
    reader.on_event(turn("turn/completed", "kid", "b", status="completed"))
    assert kid.results[-1].opened == opening
    assert _results(reader) == [("finished", "completed", ""), ("finished", "completed", "answer B")]


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("late", [False, True])
def test_linked_verdict_keeps_original_opening(reader_name, late):
    reader = _spawn_reader(reader_name)
    reader.on_event(turn("turn/started", "kid", ""))
    kid = reader.subs._children["kid"]
    original = kid.opened
    reader.on_event(anonymous("turn/started", "a"))
    if not late:
        reader.on_event(link_record())
    reader.on_event(anonymous("turn/completed", "a", status="completed"))
    if late:
        reader.on_event(link_record())
    assert not reader.subs.open_threads()
    result, = kid.results
    assert result.opened == kid.opened == original


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("successor", [False, True])
def test_threadless_start_before_ambiguous_start(reader_name, successor):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    subs.open_window(1)
    reader.on_event(anonymous("turn/started", "a"))
    reader.on_event(turn("turn/started", "kid", ""))
    reader.on_event(link_record())
    reader.on_event(turn("turn/completed", "kid", "a", status="completed"))
    # Nothing identifies the second start as a replay. B can still answer.
    assert subs.open_threads() == {"kid": ""}
    if successor:
        reader.on_event(turn("turn/completed", "kid", "b", status="completed"))
        assert _results(reader) == [("finished", "completed", "")]
    else:
        assert subs.next_due() == 1
        assert subs.interrupt_overdue(1, 2) == ["kid"]
        assert subs.pending_interrupts() == {}
        subs.write_off(2)
        assert _results(reader) == [("cut", "", "")]
    assert not subs.open_threads()


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("scenario", ["before", "inside", "other_owner"])
def test_quoted_preview_before_restart(reader_name, late, scenario):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    if scenario != "other_owner":
        reader.on_event(message("kid", "", "original"))
    _stage(reader, "off")
    if scenario == "other_owner":
        reader.on_event(message("kid", "x", "original"))
    assert "original" in subs.turn_prompt("", "w").text
    if scenario == "inside":
        reader.on_event(turn("turn/started", "root", "restart"))
    reader.on_event(anonymous("turn/started", "a"))
    reader.on_event(anonymous("turn/completed", "a", status="completed"))
    if scenario != "inside":
        reader.on_event(turn("turn/started", "root", "restart"))
    if not late:
        reader.on_event(link_record())
    reader.on_event(turn("turn/started", "kid", "b"))
    if late:
        reader.on_event(link_record())
    reader.on_event(turn("turn/completed", "root", "restart", status="completed"))
    subs.main_answered()
    expected = [] if scenario == "inside" else [
        ("finished", "completed", "original" if scenario == "before" else "")]
    assert _results(reader) == expected
    reader.on_event(turn("turn/completed", "kid", "b", status="completed"))
    assert subs.fates()[-1].restarted == (scenario != "before")


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("late", [False, True])
def test_preview_reopened_before_answer(reader_name, late):
    reader = _spawn_reader(reader_name)
    reader.on_event(turn("turn/started", "root", "continuation"))
    reader.on_event(message("kid", "", "original"))
    _stage(reader, "off")
    reader.on_event(anonymous("turn/started", "a"))
    if not late:
        reader.on_event(link_record())
    reader.on_event(turn("turn/completed", "root", "continuation", status="completed"))
    reader.subs.main_answered()
    reader.on_event(turn("turn/started", "kid", "b"))
    if late:
        reader.on_event(link_record())
    assert reader.subs.turn_prompt("", "w") is None
    reader.on_event(turn("turn/completed", "kid", "b", status="completed"))
    assert reader.subs.turn_prompt("", "w").kind == subagents.DONE_TURN


def _request_transport(reader_name, server, reader):
    from llm_agents.codex import steer

    if reader_name == "worker":
        return steer.SteeringServer(server, None, reader, lambda _: None, fresh=False)
    return reader


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("direct", [True, False])
def test_request_event_filters_work_after_automatic_turn_ends(reader_name, direct):
    from unittest.mock import patch

    server = Server("completed")
    reader = _spawn_reader(reader_name, server)
    deliveries = []

    def work(name):
        return {"method": "item/completed", "params": {
            "threadId": "root", "turn": {"id": name},
            "item": {"type": "commandExecution", "command": "echo hello"}}}

    def request(*args, on_other=None, on_event=None, **kwargs):
        receive = on_event or on_other
        for event in (turn("turn/started", "root", "auto"),
                      turn("turn/completed", "root", "auto", status="completed")):
            if direct:
                params = event["params"]
                params["turnId"] = params["turn"].pop("id")
            receive(event)
        receive(work("auto"))
        receive(work("requested"))
        assert len(deliveries) == (2 if reader_name == "worker" else 0)
        return {"turn": {"id": "requested"}}

    def on_event(event):
        if event["method"] != "item/completed":
            reader.on_event(event)
            return
        # Replay already has an output filter, but both requests are still pending.
        assert reader.turns.awaiting_reply
        assert reader.turns.reported_id == ("requested" if reader_name == "loop" else None)
        pending = reader.turns._pending
        with patch.object(pending, "observe", wraps=pending.observe) as observed:
            reader.on_event(event)
            deliveries.append((event["params"]["turn"]["id"], observed.call_count))

    server.request = request
    transport = _request_transport(reader_name, server, reader)
    transport.request("turn/start", {"threadId": "root"}, on_event=on_event)
    assert deliveries == [("auto", 0), ("requested", 1)]
    assert not reader.turns.awaiting_reply


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("first", ["start", "message", "reply", "spawn", "work", "tool",
                                   "tool_start", "error"])
@pytest.mark.parametrize("direct", [True, False])
@pytest.mark.parametrize("before_reply", [True, False])
def test_child_between_main_turns(reader_name, first, before_reply, direct, monkeypatch):
    from unittest.mock import Mock

    server = Server("completed")
    reader = _spawn_reader(reader_name, server)
    subs = reader.subs
    _stage(reader, "off")
    prompt = subs.turn_prompt("", "w")
    spawn = link_record()
    spawn["params"]["turnId"] = "requested"
    spawn["params"]["item"].update(kind="started", agentThreadId="inside", agentPath="/root/inside")
    work = {"method": "item/completed", "params": {
        "threadId": "root", "turn": {"id": "requested"},
        "item": {"type": "commandExecution", "command": "echo hello"}}}

    def lifecycle(method, name, **fields):
        event = turn(method, "root", name, **fields)
        if direct:
            params = event["params"]
            params["turnId"] = params["turn"].pop("id")
        return event

    evidence = {
        "start": lifecycle("turn/started", "requested"),
        "tool_start": {**work, "method": "item/started"},
        "message": message("root", "requested", "answer"),
        "spawn": spawn,
        "work": work,
        "tool": {"method": "item/completed", "params": {
            "threadId": "root", "turn": {"id": "requested"},
            "item": {"type": "mcpToolCall", "status": "completed", "result": {}}}},
        "error": {"method": "error", "params": {
            "threadId": "root", "turnId": "requested", "error": {"message": "failed"}}},
    }

    def finish_inside(receive):
        if first != "spawn":
            receive(turn("turn/started", "inside", "i"))
        receive(turn("turn/completed", "inside", "i", status="completed"))

    completions = Mock(wraps=subs.on_turn_completed)
    monkeypatch.setattr(subs, "on_turn_completed", completions)

    def request(*args, on_other=None, on_event=None, **kwargs):
        receive = on_event or on_other
        receive(lifecycle("turn/started", "auto"))
        receive(lifecycle("turn/completed", "auto", status="completed"))
        receive({"method": "error", "params": {
            "threadId": "root", "turnId": "requested", "willRetry": True}})
        receive({"method": "item/completed", "params": {
            **work["params"], "turnId": "unrelated"}})
        receive({"method": "item/completed", "params": {
            **work["params"], "turn": {"id": "auto"}}})
        receive(turn("turn/started", "gap", "g"))
        receive(message("gap", "g", "gap result"))
        receive(turn("turn/completed", "gap", "g", status="completed"))
        if first != "reply":
            receive(evidence[first])
        if before_reply:
            finish_inside(receive)
        assert reader.turns.awaiting_reply
        delivered = 1 + int(before_reply) if reader_name == "worker" else 0
        assert completions.call_count == delivered
        return {"turn": {"id": "requested"}}

    server.request = request
    transport = _request_transport(reader_name, server, reader)
    transport.request("turn/start", {"threadId": "root", "input": [{"text": prompt.text}]},
                      on_event=reader.on_event)
    assert not reader.turns.awaiting_reply
    assert completions.call_count == 1 + int(before_reply)
    if not before_reply:
        finish_inside(reader.on_event)
    assert completions.call_count == 2
    reader.on_event(lifecycle("turn/completed", "requested", status="completed"))
    assert reader.done
    if reader_name == "loop":
        assert reader.extra_done
    elif first == "tool_start":
        assert reader.outcome.commands == 1  # Only the replayed completed command.
    subs.main_answered()
    fates = {f.thread_id: f for f in subs.fates({"inside", "gap"})}
    assert fates["kid"].told
    if first == "spawn":
        assert fates["inside"].path == "/root/inside"
    assert fates["inside"].maybe_read == (first != "reply" or not before_reply)
    assert not fates["gap"].maybe_read
    assert "gap result" in subs.turn_prompt("", "w").text


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("order", list(permutations(("start", "message", "reply"))) + [
    ("message", "end", "reply"), ("start", "message", "end", "reply"),
    ("message", "reply"), ("reply", "message"),
    ("start", "auto", "message", "reply"), ("message", "auto", "reply", "start"),
    ("reply", "auto", "message", "start"), ("message", "end", "auto", "reply")])
@pytest.mark.parametrize("scenario", ["answered", "failed", "restart_failed", "restart_answered"])
def test_carried_request_after_auto(reader_name, order, scenario):
    from llm_agents.codex import steer

    server = Server("completed")
    reader = _spawn_reader(reader_name, server)
    subs = reader.subs
    reader.on_event(message("kid", "", "partial A"))
    _stage(reader, "off")
    prompt = subs.retry_prompt("retry", "w", 1)
    assert "partial A" in prompt.text
    answered = scenario.endswith("answered")
    restart = scenario.startswith("restart")
    events = {
        "start": turn("turn/started", "root", "requested"),
        "message": message("root", "requested", "requested answer"),
        "end": turn("turn/completed", "root", "requested",
                    status="completed" if answered else "failed"),
    }
    sequence = []
    if "auto" not in order:
        order = ("auto", *order)
    for key in order:
        if key == "auto":
            sequence.extend([turn("turn/started", "root", "auto"),
                             turn("turn/completed", "root", "auto", status="completed")])
            continue
        sequence.append(None if key == "reply" else events[key])
        if key == "message" and restart:
            sequence.extend([anonymous("turn/started", "b"), message("kid", "", "answer B")])
    if "end" not in order:
        sequence.append(events["end"])
    split = sequence.index(None)

    def request(*args, on_other=None, on_event=None, **kwargs):
        for event in sequence[:split]:
            (on_event or on_other)(event)
        return {"turn": {"id": "requested"}}

    server.request = request
    transport = (steer.SteeringServer(server, None, reader, lambda _: None, fresh=False)
                 if reader_name == "worker" else reader)
    transport.request("turn/start", {"threadId": "root", "input": [{"text": prompt.text}]},
                      on_event=reader.on_event)
    for event in sequence[split + 1:]:
        reader.on_event(event)
    assert reader.done and reader.message() == "requested answer"
    assert (reader.main_verdict() is None) == answered
    if answered:
        subs.main_answered()
    if restart:
        reader.on_event(link_record("b"))
        subs.interrupt_open(1)
        subs.write_off(1)
        expected = [] if answered else [("cut", "", "partial A")]
        assert _results(reader) == expected + [("cut", "", "answer B")]
    else:
        fate, = subs.fates()
        assert fate.told == answered
        assert (subs.turn_prompt("", "w") is None) == answered


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
def test_failed_quote_not_acknowledged_by_later_turn(reader_name):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    reader.on_event(message("kid", "", "partial"))
    _stage(reader, "off")
    assert "partial" in subs.turn_prompt("", "w").text
    subs.main_started()
    subs.main_completed()
    # An automatic continuation received no prompt.
    subs.main_started()
    subs.main_completed()
    subs.main_answered()
    assert _results(reader) == [("cut", "", "partial")]
    assert subs.turn_prompt("", "w").kind == subagents.RESTART_TURN


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("events", [
    ("tag", "quote", "main", "start", "ack"),
    ("tag", "quote", "main", "ack", "start"),
    ("quote", "main", "ack", "nameless", "cut", "start"),
    ("quote", "main", "ack", "nameless", "cut", "nameless", "cut", "start"),
])
def test_cut_identity_history(reader_name, events):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    if "tag" not in events:
        reader.on_event(message("kid", "", "partial"))
    _stage(reader, "off")
    for event in events:
        if event == "tag":
            reader.on_event(message("kid", "a", "partial"))
        elif event == "quote":
            assert "partial" in subs.turn_prompt("", "w").text
        elif event == "main":
            subs.main_started()
        elif event == "ack":
            subs.main_completed()
            subs.main_answered()
        elif event == "cut":
            _stage(reader, "off")
        else:
            reader.on_event(turn("turn/started", "kid", "a" if event == "start" else ""))
    subs.interrupt_open(1)
    subs.write_off(1)
    fate, = subs.fates()
    assert fate.told and not fate.told_part and not fate.restarted
    assert subs.turn_prompt("", "w") is None


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("link", ["before_cut", "after_cut"])
@pytest.mark.parametrize("spawn_quote", [False, True])
def test_older_link_preserves_later_quote(reader_name, link, spawn_quote):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    if spawn_quote:
        reader.on_event(message("kid", "", "original"))
        _stage(reader, "off")
        assert "original" in subs.turn_prompt("", "w").text
        subs.main_started()
        subs.main_completed()
        subs.main_answered()
    reader.on_event(anonymous("turn/started", "a"))
    reader.on_event(turn("turn/started", "kid", "b"))
    reader.on_event(turn("turn/completed", "kid", "b", status="completed"))
    reader.on_event(turn("turn/started", "kid", ""))
    reader.on_event(message("kid", "", "later"))
    _stage(reader, "off")
    assert "later" in subs.turn_prompt("", "w").text
    subs.main_started()
    subs.main_completed()
    subs.main_answered()
    reader.on_event(turn("turn/started", "kid", "c"))
    if link == "before_cut":
        reader.on_event(link_record())
    subs.interrupt_open(1)
    subs.write_off(1)
    if link == "after_cut":
        reader.on_event(link_record())
    latest = subs.fates()[-1]
    assert latest.told and not latest.told_part and not latest.answer
    assert subs.turn_prompt("", "w") is None


def _stage(reader, stage):
    if stage != "live":
        reader.subs.interrupt_open(0)
        if stage == "off":
            reader.subs.write_off(0)
    assert not reader.subs.pending_interrupts()


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("stage", ["live", "draining", "off"])
@pytest.mark.parametrize("event", ["verdict", "start", "message"])
def test_threadless_owner(reader_name, stage, event):
    reader = _spawn_reader(reader_name)
    reader.on_event(turn("turn/started", "kid", "a"))
    reader.on_event(turn("turn/started", "kid", ""))
    _stage(reader, stage)
    if event == "start":
        reader.on_event(anonymous("turn/started", "a"))
        reader.on_event(message("kid", "a", "answer A"))
    elif event == "message":
        item = message("", "a", "answer A")
        del item["params"]["threadId"]
        item["params"]["turn"] = {"id": "a", "rootTurnId": "first"}
        reader.on_event(item)
    reader.on_event(anonymous("turn/completed", "a", status="completed"))
    assert not reader.subs.open_threads()
    assert _results(reader) == [("finished", "completed", "" if event == "verdict" else "answer A")]
    assert reader.subs.fates()[0].thread_id == "kid"


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("stage", ["live", "draining", "off"])
@pytest.mark.parametrize("route", ["direct", "linked", "start"])
def test_spawn_owner_competing_verdict(reader_name, stage, route):
    reader = _spawn_reader(reader_name)
    reader.on_event(message("kid", "a", "partial A", phase="final_answer"))
    reader.on_event(message("kid", "", "extra A", phase="final_answer"))
    _stage(reader, stage)
    if route == "start":
        reader.on_event(turn("turn/started", "kid", "b"))
        assert not reader.subs.being_cut()
        assert not reader.subs.pending_interrupts()
    if route == "linked":
        reader.on_event(anonymous("turn/completed", "b", status="completed"))
        reader.on_event(link_record("b"))
    else:
        reader.on_event(turn("turn/completed", "kid", "b", status="completed"))
    other = ("finished", "completed", "")
    partial = "partial A\n\nextra A"
    assert not reader.subs.pending_interrupts()
    if stage == "off" or (route == "start" and stage == "draining"):
        assert not reader.subs.open_threads()
        assert _results(reader) == [("cut", "", partial), other]
        prompt = reader.subs.turn_prompt("", "w")
        assert prompt.kind == subagents.RESTART_TURN and partial in prompt.text
    elif route == "start":
        assert not reader.subs.open_threads()
        assert _results(reader) == [other]
    else:
        assert reader.subs.open_threads() == {"kid": ""}
        assert _results(reader) == [other]
        reader.on_event(turn("turn/completed", "kid", "a", status="completed"))
        assert _results(reader) == [other, ("finished", "completed", partial)]
        assert not reader.subs.open_threads()


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("linked", [False, True])
@pytest.mark.parametrize("overdue", [False, True])
def test_spawn_drain_replacement_start(reader_name, linked, overdue):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    reader.on_event(message("kid", "a", "partial A"))
    if overdue:
        subs.open_window(0)
        subs.interrupt_overdue(0, 1)
    else:
        subs.interrupt_open(1)
    assert not subs.pending_interrupts()
    if linked:
        reader.on_event(anonymous("turn/started", "b"))
        reader.on_event(message("kid", "b", "answer B"))
    else:
        reader.on_event(message("kid", "b", "answer B"))
        reader.on_event(turn("turn/started", "kid", "b"))
    assert not subs.being_cut() and not subs.pending_interrupts()
    subs.write_off(1)
    assert subs.open_threads() == {"kid": "b"}
    reader.on_event(turn("turn/completed", "kid", "b"))
    assert _results(reader) == [("cut", "", "partial A"), ("finished", "completed", "answer B")]


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("link_after_write_off", [False, True])
@pytest.mark.parametrize("completed_before_drain", [False, True])
@pytest.mark.parametrize("replacement", [False, True])
def test_completed_turn_linked_across_drain(reader_name, link_after_write_off,
                                           completed_before_drain, replacement):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    if not replacement:
        reader.on_event(turn("turn/started", "kid", "a"))
    reader.on_event(message("kid", "a", "partial A"))
    if not completed_before_drain:
        subs.interrupt_open(0)
    if replacement:
        reader.on_event(anonymous("turn/started", "b"))
    item = message("kid", "b", "answer B")["params"]["item"]
    reader.on_event(anonymous("turn/completed", "b", status="completed", items=[item]))
    if completed_before_drain:
        subs.interrupt_open(0)
    if link_after_write_off:
        subs.write_off(0)
    reader.on_event(link_record("b"))
    if not link_after_write_off:
        assert subs.pending_interrupts() == ({} if replacement else {"kid": "a"})
        subs.write_off(0)

    cut = ("cut", "", "partial A")
    finished = ("finished", "completed", "answer B")
    assert not subs.open_threads()
    assert _results(reader) == ([cut, finished] if replacement else [finished, cut])
    assert [f.restarted for f in subs.fates()] == [False, replacement]
    prompt = subs.turn_prompt("", "w")
    assert "partial A" in prompt.text and "answer B" in prompt.text
    header, = (line for line in prompt.text.splitlines() if line.startswith("### Finished"))
    assert ("given another turn since" in header) == (not replacement)
    subs.main_started()
    subs.main_completed()
    subs.main_answered()
    fate, = subs.fates()
    assert (fate.state, fate.status) == (finished if replacement else cut)[:2]
    assert fate.restarted == replacement and fate.told and not fate.answer


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("linked", [False, True])
@pytest.mark.parametrize("started", ["absent", "named", "nameless"])
@pytest.mark.parametrize("completed", [False, True])
def test_unstarted_verdict_during_restart_prompt(reader_name, linked, started, completed):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    address = "a" if started == "named" else ""
    if started != "absent":
        reader.on_event(turn("turn/started", "kid", address))
    reader.on_event(message("kid", "a", "partial A"))
    assert subs.interrupt_open(0) == ["kid"]
    assert subs.pending_interrupts() == ({"kid": address} if address else {})
    subs.write_off(0)
    assert "partial A" in subs.turn_prompt("", "w").text
    subs.main_started()
    if linked:
        reader.on_event(anonymous("turn/completed", "b", status="completed"))
        reader.on_event(link_record("b"))
    else:
        reader.on_event(turn("turn/completed", "kid", "b", status="completed"))
    if completed:
        item = message("kid", "a", "final A", phase="final_answer")["params"]["item"]
        reader.on_event(turn("turn/completed", "kid", "a", status="completed", items=[item]))
    subs.main_completed()
    subs.main_answered()
    fate, = subs.fates()
    assert fate.late and not fate.restarted
    if completed:
        assert fate.state == "finished" and fate.maybe_read and fate.answer == "final A"
    else:
        assert fate.state == "cut" and fate.told


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("stage", ["live", "draining"])
def test_late_interruption_preserves_newer_nameless_start(reader_name, stage):
    reader = _spawn_reader(reader_name)
    reader.on_event(turn("turn/started", "kid", "a"))
    _stage(reader, "off")
    reader.on_event(turn("turn/started", "kid", "b"))
    reader.on_event(turn("turn/started", "kid", ""))
    _stage(reader, stage)
    reader.on_event(turn("turn/completed", "kid", "a", status="interrupted"))
    item = message("kid", "c", "answer C")["params"]["item"]
    reader.on_event(turn("turn/completed", "kid", "c", status="completed", items=[item]))
    assert not reader.subs.open_threads()
    expected = [("cut", "interrupted", "")]
    if stage == "draining":
        expected.append(("cut", "", ""))
    assert _results(reader) == expected + [("finished", "completed", "answer C")]


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("linked", [False, True])
@pytest.mark.parametrize("written_off", [False, True])
def test_confirmed_interruption_after_nameless_start(reader_name, linked, written_off):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    reader.on_event(message("kid", "a", "partial A"))
    reader.on_event(turn("turn/started", "kid", ""))
    subs.interrupt_open(0)
    if written_off:
        subs.write_off(0)
    reader.on_event(turn("turn/completed", "kid", "a", status="interrupted"))
    assert "partial A" in subs.turn_prompt("", "w").text
    subs.main_started()
    if linked:
        reader.on_event(anonymous("turn/completed", "b", status="completed"))
        reader.on_event(link_record("b"))
    else:
        reader.on_event(turn("turn/completed", "kid", "b", status="completed"))
    subs.main_completed()
    subs.main_answered()
    fate, = subs.fates()
    assert (fate.state, fate.status, fate.told, fate.restarted) == ("cut", "interrupted", True, False)


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("linked", [False, True])
@pytest.mark.parametrize("stage", ["draining", "off", "late"])
def test_spawn_identified_by_verdict(reader_name, linked, stage):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    assert subs.interrupt_open(0) == ["kid"]
    assert subs.pending_interrupts() == {}
    if stage != "draining":
        subs.write_off(0)
    if stage != "late":
        reader.on_event(turn("turn/completed", "kid", "a", status="interrupted"))
    assert subs.turn_prompt("", "w").kind == subagents.RESTART_TURN
    subs.main_started()
    if stage == "late":
        item = message("kid", "a", "final A", phase="final_answer")["params"]["item"]
        reader.on_event(turn("turn/completed", "kid", "a", status="completed", items=[item]))
    if linked:
        reader.on_event(anonymous("turn/completed", "b", status="completed"))
        reader.on_event(link_record("b"))
    else:
        reader.on_event(turn("turn/completed", "kid", "b", status="completed"))
    subs.main_completed()
    subs.main_answered()
    fate, = subs.fates()
    assert fate.late and not fate.restarted
    if stage == "late":
        assert fate.state == "finished" and fate.maybe_read and fate.answer == "final A"
    else:
        assert fate.state == "cut" and fate.status == "interrupted" and fate.told


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("late", [False, True])
def test_verdict_before_write_off_and_nameless_restart(reader_name, late):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    reader.on_event(turn("turn/started", "kid", "a"))
    reader.on_event(message("kid", "a", "partial A"))
    subs.interrupt_open(0)
    item = message("kid", "b", "answer B")["params"]["item"]
    reader.on_event(anonymous("turn/completed", "b", items=[item]))
    subs.write_off(0)
    if not late:
        reader.on_event(link_record("b"))
    reader.on_event(turn("turn/started", "kid", ""))
    reader.on_event(turn("turn/started", "other", "c"))
    reader.on_event(message("other", "c", "answer C"))
    reader.on_event(turn("turn/completed", "other", "c"))
    if late:
        reader.on_event(link_record("b"))
    assert subs.open_threads() == {"kid": ""}
    assert _results(reader) == [("finished", "completed", "answer B"), ("cut", "", "partial A"),
                                ("finished", "completed", "answer C")]
    prompt = subs.turn_prompt("", "w").text
    assert prompt.index("answer B") < prompt.index("answer C")
    reader.on_event(turn("turn/completed", "kid", "d"))
    assert not subs.open_threads()
    assert [r.opened for r in subs._children["kid"].results] == [0, 1, 2]


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("nameless", [False, True])
def test_restart_succession_keeps_quote_order(reader_name, nameless):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    if nameless:
        reader.on_event(turn("turn/started", "kid", "a"))
    reader.on_event(message("kid", "a", "partial A"))
    subs.interrupt_open(0)
    if nameless:
        reader.on_event(turn("turn/started", "kid", ""))
    else:
        reader.on_event(anonymous("turn/started", "b"))
    item = message("kid", "b", "answer B")["params"]["item"]
    reader.on_event(anonymous("turn/completed", "b", items=[item]))
    subs.write_off(0)
    reader.on_event(turn("turn/started", "other", "c"))
    reader.on_event(message("other", "c", "answer C"))
    reader.on_event(turn("turn/completed", "other", "c"))
    reader.on_event(link_record("b"))
    assert _results(reader) == [("cut", "", "partial A"), ("finished", "completed", "answer B"),
                                ("finished", "completed", "answer C")]
    prompt = subs.turn_prompt("", "w").text
    assert prompt.index("answer B") < prompt.index("answer C")
    assert all("given another turn since" not in line for line in prompt.splitlines()
               if line.startswith("### Finished"))
    subs.main_started()
    subs.main_completed()
    subs.main_answered()
    kid, = (f for f in subs.fates() if f.thread_id == "kid")
    assert kid.state == "finished" and kid.restarted and kid.told


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("stage", ["draining", "off"])
@pytest.mark.parametrize("link", ["direct", "before", "after"])
@pytest.mark.parametrize("during_main", [False, True])
def test_replacement_verdict_history(reader_name, stage, link, during_main):
    reader = _spawn_reader(reader_name)
    subs = reader.subs
    reader.on_event(turn("turn/started", "kid", "a"))
    reader.on_event(message("kid", "a", "partial A"))
    reader.on_event(turn("turn/started", "kid", ""))
    _stage(reader, stage)
    if during_main:
        if stage == "off":
            assert "partial A" in subs.turn_prompt("", "w").text
        subs.main_started()
    if link == "before":
        reader.on_event(link_record("b"))
    item = message("kid", "b", "answer B")["params"]["item"]
    if link == "direct":
        reader.on_event(turn("turn/completed", "kid", "b", items=[item]))
    else:
        reader.on_event(anonymous("turn/completed", "b", items=[item]))
    if link == "after":
        reader.on_event(link_record("b"))
    assert not subs.open_threads() and not subs.pending_interrupts()
    assert _results(reader) == [("cut", "", "partial A"), ("finished", "completed", "answer B")]
    if not during_main:
        prompt = subs.turn_prompt("", "w")
        assert "partial A" in prompt.text and "answer B" in prompt.text
        subs.main_started()
    subs.main_completed()
    subs.main_answered()
    if during_main and stage == "draining":
        assert _results(reader) == [("cut", "", "partial A"), ("finished", "completed", "answer B")]
        assert "partial A" in subs.turn_prompt("", "w").text
        subs.main_started()
        subs.main_completed()
        subs.main_answered()
    fate, = subs.fates()
    assert (fate.thread_id, fate.state, fate.status) == ("kid", "finished", "completed")
    assert (fate.late, fate.restarted, fate.maybe_read) == (True, True, during_main)
    assert fate.answer == ("answer B" if during_main else "")


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("link", ["direct", "before", "after"])
@pytest.mark.parametrize("stage", ["live", "draining", "off"])
def test_older_start_linked_after_nameless_restart(reader_name, link, stage):
    reader = _spawn_reader(reader_name)
    reader.on_event(anonymous("turn/started", "a"))
    _stage(reader, "off")
    reader.on_event(turn("turn/started", "kid", ""))
    reader.on_event(message("kid", "b", "answer B"))
    _stage(reader, stage)
    if link == "before":
        reader.on_event(link_record("a"))
    if link == "direct":
        reader.on_event(turn("turn/completed", "kid", "a", status="completed"))
    else:
        reader.on_event(anonymous("turn/completed", "a", status="completed"))
    if link == "after":
        reader.on_event(link_record("a"))
    assert reader.subs.open_threads() == ({} if stage == "off" else {"kid": ""})
    assert not reader.subs.pending_interrupts()
    reader.on_event(turn("turn/completed", "kid", "b", status="completed"))
    assert not reader.subs.open_threads()
    assert _results(reader) == [("finished", "completed", ""), ("finished", "completed", "answer B")]


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("stage", ["live", "draining", "off"])
@pytest.mark.parametrize("threadless", [False, True])
@pytest.mark.parametrize("tags", [("b", ""), ("", "b"), ("", "")])
def test_previous_write_off_pending_restart(reader_name, stage, threadless, tags):
    reader = _spawn_reader(reader_name)
    reader.on_event(turn("turn/started", "kid", "a"))
    reader.on_event(message("kid", "a", "answer A"))
    _stage(reader, "off")
    reader.on_event(turn("turn/started", "kid", ""))
    for tag, text in zip(tags, ("first B", "second B")):
        reader.on_event(message("kid", tag, text, phase="final_answer"))
    _stage(reader, stage)
    reader.on_event(anonymous("turn/completed", "a", status="completed") if threadless
                    else turn("turn/completed", "kid", "a", status="completed"))
    first = ("finished", "completed", "answer A")
    second = "first B\n\nsecond B"
    assert _results(reader) == [first] + ([("cut", "", second)] if stage == "off" else [])
    assert reader.subs.open_threads() == ({} if stage == "off" else {"kid": ""})
    assert not reader.subs.pending_interrupts()
    prompt = reader.subs.retry_prompt("", "w", 0)
    assert "answer A" in prompt.text and ("first B" in prompt.text) == (stage == "off")
    reader.on_event(turn("turn/completed", "kid", "b", status="completed"))
    assert not reader.subs.open_threads()
    assert _results(reader) == [first, ("finished", "completed", second)]
    prompt = reader.subs.turn_prompt("", "w")
    assert prompt.kind == subagents.DONE_TURN and second in prompt.text


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("off", [False, True])
def test_superseding_start_preserves_partial(reader_name, off):
    reader = _spawn_reader(reader_name)
    reader.on_event(message("kid", "a", "partial A"))
    reader.on_event(turn("turn/started", "kid", ""))
    reader.subs.interrupt_open(0)
    if off:
        reader.subs.write_off(0)
    reader.on_event(turn("turn/started", "kid", "b"))
    assert not reader.subs.being_cut()
    reader.subs.write_off(0)
    assert reader.subs.open_threads() == {"kid": "b"}
    assert "partial A" in reader.subs.retry_prompt("", "w", 0).text
    reader.on_event(message("kid", "b", "answer B"))
    reader.on_event(turn("turn/completed", "kid", "b", status="completed"))
    assert [(f.state, f.answer) for f in reader.subs.fates()] == [
        ("cut", "partial A"), ("finished", "answer B")]


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("verdict", ["a", None])
@pytest.mark.parametrize("final", [False, True])
@pytest.mark.parametrize("before, after, preview, identified", [
    ([None], ["a"], "first second", "first second"),
    ([], ["a", None], "first second", "first second"),
    ([], ["a"], "first", "first"),
    ([], ["a", "b"], "", "first"),
    ([], ["a", None, "b"], "second", "first second"),
    (["anonymous"], [None], "first second", "first second"),
])
def test_write_off_missing_ids(reader_name, verdict, final, before, after, preview, identified):
    reader = _spawn_reader(reader_name)
    for index, tag in enumerate(before + after):
        if index == len(before):
            reader.subs.interrupt_open(0)
            reader.subs.write_off(0)
        event = message("kid", tag, ("first", "second", "third")[index])
        if tag is None:
            del event["params"]["turnId"]
        elif tag == "anonymous":
            del event["params"]["threadId"]
            event["params"].update(turnId="a", turn={"id": "a", "rootTurnId": "first"})
        if final:
            event["params"]["item"]["phase"] = "final_answer"
        reader.on_event(event)
    if "anonymous" in before:
        reader.on_event(link_record())
    partial, = reader.subs.fates()
    end = turn("turn/completed", "kid", verdict, status="completed", items=[])
    if verdict is None:
        del end["params"]["turn"]["id"]
    reader.on_event(end)
    finished, = reader.subs.fates()
    assert (partial.state, finished.state) == ("cut", "finished")

    def expected(words):
        return "\n\n".join(words.split()) if final else words.split(" ")[-1]

    assert partial.answer == expected(preview)
    assert finished.answer == expected(identified if verdict else preview)


def test_linked_verdict_keeps_untagged_spawn_message():
    tracker = subagents.SubAgentTracker()
    tracker.on_record(dict(link_record()["params"]["item"], kind="started"))
    tracker.interrupt_open(0)
    tracker.write_off(0)
    live = message("kid", "", "live")
    del live["params"]["turnId"]
    tracker.on_child_message(live)
    tracker.on_child_message(anonymous("turn/completed", "a", items=[]))
    tracker.identity_record(link_record())
    fate, = tracker.fates()
    assert fate.state == "finished" and fate.answer == "live"


@pytest.mark.parametrize("order", list(permutations(("named", "verdict", "link"))))
def test_write_off_competing_turns(order):
    tracker = subagents.SubAgentTracker()
    tracker.on_record(dict(link_record()["params"]["item"], kind="started"))
    tracker.interrupt_open(0)
    tracker.write_off(0)
    for event in order:
        if event == "named":
            tracker.on_child_message(message("kid", "a", "only A", phase="final_answer"))
        elif event == "verdict":
            tracker.on_child_message(anonymous("turn/completed", "b", items=[]))
        else:
            tracker.identity_record(link_record("b"))
    assert [f.answer for f in tracker.fates()] == [""]
    tracker.on_child_message(anonymous("turn/completed", "a", items=[]))
    assert [(f.thread_id, f.answer) for f in tracker.fates()] == [("kid", ""), ("kid", "only A")]


@contextmanager
def _one_partition(monkeypatch, turns):
    partitions = []
    reads = []
    partition = subagents._Child.interval_messages
    read = subagents._Result._messages

    def intervals(child):
        partitions.append(child.thread)
        return partition(child)

    def messages(result, items):
        reads.append(result.turn_id)
        return read(result, items)

    with monkeypatch.context() as patch:
        patch.setattr(subagents._Child, "interval_messages", intervals)
        patch.setattr(subagents._Result, "_messages", messages)
        yield
    assert partitions == ["kid"]
    assert reads == list(turns)


@pytest.mark.parametrize("retry", [False, True])
def test_one_partition_per_query(monkeypatch, retry):
    tracker = subagents.SubAgentTracker()
    for name in "abc":
        tracker.on_turn_started("kid", name)
        tracker.on_item("kid", "", message("kid", "", name)["params"]["item"])
        tracker.on_turn_completed("kid", {"id": name})

    with _one_partition(monkeypatch, "abc"):
        if retry:
            assert tracker.retry_prompt("retry", "w", 0).finished
        else:
            assert tracker.turn_prompt("", "w")
    tracker.main_started()
    tracker.main_completed()
    with _one_partition(monkeypatch, "abc"):
        tracker.main_answered()
    with _one_partition(monkeypatch, "abc"):
        fate, = tracker.fates()
    assert fate.told and not fate.answer


@pytest.mark.parametrize("started", [False, True])
@pytest.mark.parametrize("announced", [False, True])
def test_failed_delivery_then_late_link(started, announced, monkeypatch):
    tracker = subagents.SubAgentTracker()
    tracker.on_record(dict(link_record()["params"]["item"], kind="started"))
    if started:
        tracker.on_turn_started("kid", "")
    tracker.interrupt_open(0)
    tracker.write_off(0)
    if announced:
        assert tracker.turn_prompt("", "w").cut
        tracker.main_started()
        tracker.main_completed()
        tracker.main_answered()
    item = message("", "a", "partial", phase="final_answer")["params"]["item"]
    tracker.on_child_message(anonymous("turn/completed", "a", status="failed", items=[item]))
    assert len(tracker.fates()) == 2
    assert "partial" in tracker.turn_prompt("", "w").text
    tracker.main_started()
    tracker.main_completed()  # No answer, so the quote is still owed.
    if started:
        with _one_partition(monkeypatch, "a"):
            tracker.identity_record(link_record())
    else:
        tracker.identity_record(link_record())
    pending, = tracker.fates()
    assert pending.state == "cut" and pending.told == announced and pending.answer == "partial"
    assert tracker.retry_prompt("retry", "w", 0).text.count("partial") == 1
    tracker.main_started()
    tracker.main_completed()
    tracker.main_answered()
    delivered, = tracker.fates()
    assert delivered.told and not delivered.told_part and not delivered.answer
    assert tracker.turn_prompt("", "w") is None


@pytest.mark.parametrize("capped", [False, True])
@pytest.mark.parametrize("separate", [False, True])
@pytest.mark.parametrize("after_answer", [False, True])
def test_write_off_delivered_text(separate, after_answer, capped):
    tracker = subagents.SubAgentTracker()
    tracker.on_record(dict(link_record()["params"]["item"], kind="started"))
    tracker.interrupt_open(0)
    if separate:
        tracker.write_off(0)
        assert tracker.turn_prompt("", "w").cut
        tracker.main_started()
        tracker.main_completed()
        tracker.main_answered()
    text = "live" + ("x" * subagents.ANSWER_CHARS if capped else "")
    item = message("", "a", text)["params"]["item"]
    tracker.on_child_message(anonymous("turn/completed", "a", status="failed", items=[item]))
    tracker.write_off(0)
    prompt = tracker.retry_prompt("retry", "w", 0)
    assert bool(prompt.cut) == (not separate) and prompt.finished and "live" in prompt.text
    tracker.main_started()
    if not after_answer:
        tracker.identity_record(link_record())
        pending, = tracker.fates()
        assert pending.told == separate and pending.answer == text
    tracker.main_completed()
    tracker.main_answered()
    if after_answer:
        tracker.identity_record(link_record())
    fate, = tracker.fates()
    assert fate.state == "cut" and fate.told and fate.told_part == capped and not fate.answer
    assert tracker.turn_prompt("", "w") is None


@pytest.mark.parametrize("status", ["completed", "failed"])
def test_spawn_write_off_carried(status):
    tracker = subagents.SubAgentTracker()
    tracker.on_record(dict(link_record()["params"]["item"], kind="started"))
    tracker.interrupt_open(0)
    tracker.write_off(0)
    tracker.turn_prompt("", "w")
    tracker.on_child_message(anonymous("turn/completed", "a", status=status))
    tracker.main_started()
    tracker.identity_record(link_record())
    tracker.main_completed()
    tracker.main_answered()
    fate, = tracker.fates()
    assert fate.told == (status == "failed")
    prompt = tracker.turn_prompt("", "w")
    if status == "completed":
        assert prompt.kind == subagents.DONE_TURN
    else:
        assert prompt is None


def test_spawn_write_off_both_carried():
    tracker = subagents.SubAgentTracker()
    tracker.on_record(dict(link_record()["params"]["item"], kind="started"))
    tracker.on_child_message(anonymous("turn/completed", "a", status="failed"))
    tracker.interrupt_open(0)
    tracker.write_off(0)
    prompt = tracker.retry_prompt("retry", "w", 0)
    assert prompt.cut and prompt.finished
    tracker.main_started()
    tracker.identity_record(link_record())
    tracker.main_completed()
    tracker.main_answered()
    fate, = tracker.fates()
    assert fate.state == "finished" and fate.told
    assert tracker.turn_prompt("", "w") is None


@pytest.mark.parametrize("reader_name", ["worker", "loop"])
@pytest.mark.parametrize("final", [False, True])
def test_address_at_drain_deadline(reader_name, final, monkeypatch):
    from llm_agents.codex import events, subagent_wait

    now = 5
    end = now + subagents.SUB_AGENT_INTERRUPT_S
    reader, server, calls = _deadline_reader(reader_name, monkeypatch, monotonic=lambda: now)
    spawn = link_record("b")
    spawn["params"]["item"].update(kind="started", agentThreadId="alpha", agentPath="/root/alpha")
    reader.on_event(spawn)
    reader.on_event(turn("turn/started", "alpha", "b"))
    logged = []
    wait = subagent_wait.SubAgentWait(logged.append, None)
    first = ("turn/interrupt", {"threadId": "alpha", "turnId": "b"})

    def confirm(due, receive):
        nonlocal now
        assert now < due == end
        assert calls == [first]
        now = end
        receive(turn("turn/started", "kid", "a"))

    if final:
        server.pump = confirm
        subagent_wait._cut_open(server, reader, wait)
    else:
        reader.subs.open_window(now)
        subagent_wait.enforce_deadlines(server, reader, wait)
        confirm(reader.subs.next_due(), reader.on_event)
        subagent_wait.enforce_deadlines(server, reader, wait)
    assert calls == [first, ("turn/interrupt", {"threadId": "kid", "turnId": "a"})]
    assert [line["cut"] for line in logged if line["phase"] == events.SUB_AGENTS_CUT] == [
        ["/root/kid", "/root/alpha"]]
    assert not reader.subs.open_threads()


@pytest.mark.parametrize("spawn", ["none", "start", "link", "ambiguous"])
@pytest.mark.parametrize("final", [False, True])
def test_late_identity_interrupt_once(final, spawn):
    from llm_agents.codex import subagent_wait, turn as worker

    runner = worker.TurnRunner()
    calls = []
    server = Server("timeout")
    server.send_request = lambda method, params: calls.append(params)
    subs = runner.subs
    if spawn != "none":
        subs.on_record(dict(link_record()["params"]["item"], kind="started"))
    if spawn == "ambiguous":
        for tag in ("stale", "a"):
            subs.on_child_message(message("kid", tag, tag))
    elif spawn != "start":
        subs.on_child_message(anonymous("turn/started", "a"))
    subs.open_window(5)
    for now in (5, 6, 7):
        targets = (subs.interrupt_open(now + 10) if final
                   else subs.interrupt_overdue(now, now + 10))
        subagent_wait._interrupt(server, runner, subagent_wait.SubAgentWait(lambda _: None, None),
                                 targets)
        if now == 5:
            assert not calls
            if spawn == "link":
                subs.identity_record(link_record())
            elif spawn in ("start", "ambiguous"):
                subs.on_turn_started("kid", "a")
            else:
                subs.on_child_message(message("kid", "a", "partial"))
        assert subs.next_due() == 15
    assert calls == [{"threadId": "kid", "turnId": "a"}]
    if spawn == "ambiguous":
        subs.write_off(15)
        assert [f.answer for f in subs.fates()] == ["a"]



@pytest.mark.parametrize("bad", [{"turnId": "requested"}, {"threadId": "unknown"},
                                 {"turn": {"id": "auto", "threadId": "unknown"}}])
def test_reject_conflicting_start_reply(bad):
    from llm_agents.codex import steer
    from llm_agents.codex.turn import TurnRunner

    reply = {"turn": {"id": "auto"}, **bad}
    server = Server("completed")

    def request(*args, on_other=None, on_event=None, **kwargs):
        receive = on_other or on_event
        receive(turn("turn/started", "root", "auto"))
        receive(turn("turn/completed", "root", "auto", status="completed"))
        return reply

    server.request = request
    proc = providers._CodexAppProcess(server, [], "root", "first")
    list(proc.stdout)
    wait = proc.stdout._wait
    assert wait.sub_agents.failure and not wait.sub_agents.late[0].told
    assert not wait.extra_turn_id
    worker = TurnRunner()
    worker.outcome.thread_id = "root"
    transport = steer.SteeringServer(server, None, worker, lambda _: None, fresh=False)
    with pytest.raises(RuntimeError, match="conflicting"):
        transport.request("turn/start", {"threadId": "root"}, on_event=worker.on_event)
    assert worker.turns.reported is None



@pytest.mark.parametrize("reply", ["early", "late", "unannounced"])
@pytest.mark.parametrize("restart_before_answer", [True, False])
@pytest.mark.parametrize("auto_done", [False, True])
def test_overlap_settles_only_the_answering_generation(auto_done, reply, restart_before_answer):
    from llm_agents.codex.turn import TurnRunner

    worker = TurnRunner()
    worker.outcome.thread_id = "root"
    subs = worker.subs
    subs.on_turn_started("cut", "old")
    subs.interrupt_open(0)
    subs.write_off(0)
    worker.turn_start_sent()
    if reply == "early":
        worker.turn_start_answered("ours")
    if reply != "unannounced":
        worker.on_event(turn("turn/started", "root", "ours"))
    subs.on_turn_started("early", "a")
    subs.on_turn_completed("early", {"id": "a"})
    worker.on_event(turn("turn/started", "root", "auto"))
    worker.on_event(turn("turn/completed", "root", "ours", status="completed"))
    assert worker.done == (reply == "early") and subs.main_running == (reply != "early")
    assert worker.active_turn == "auto"
    subs.on_turn_started("late", "b")
    subs.on_turn_completed("late", {"id": "b"})
    if restart_before_answer:
        subs.on_turn_started("cut", "restart")
    if auto_done:
        worker.on_event(turn("turn/completed", "root", "auto", status="failed"))
    if reply != "early":
        worker.turn_start_answered("ours")
    assert worker.done and not subs.main_running
    assert worker.active_turn == ("" if auto_done else "auto")
    subs.main_answered()
    if not auto_done:
        if not restart_before_answer:
            subs.on_turn_started("cut", "restart")
        worker.on_event(turn("turn/completed", "root", "auto", status="failed"))
    # The successful turn might have seen a, but its prompt carried neither.
    by_id = {f.thread_id: f for f in subs.fates({"early", "late"})}
    assert by_id["early"].maybe_read and not by_id["early"].told
    assert not by_id["late"].maybe_read and not by_id["late"].told
    assert "cut" in by_id and by_id["cut"].state == "cut"
    assert len(subs.turn_prompt("", "w").finished) == 1



@pytest.mark.parametrize("order", list(permutations(("reply", "child", "verdict"))))
def test_unannounced_verdict_boundary(order):
    from llm_agents.codex.turn import TurnRunner

    worker = TurnRunner()
    worker.outcome.thread_id = "root"
    worker.turn_start_sent()
    worker.subs.on_turn_started("kid", "a")
    for event in order:
        if event == "reply":
            worker.turn_start_answered("ours")
        elif event == "child":
            worker.subs.on_turn_completed("kid", {"id": "a"})
        else:
            worker.on_event(turn("turn/completed", "root", "ours", status="completed"))
    assert worker.done and not worker.subs.main_running
    worker.subs.main_answered()
    fate, = worker.subs.fates({"kid"})
    assert fate.maybe_read == (order.index("child") < order.index("verdict"))


def test_current_link_visible(monkeypatch):
    loop = providers._CodexAppProcess(Server("completed"), [], "root", "first").stdout._wait
    observed = []
    monkeypatch.setattr(loop.network, "observe", lambda event, *args: observed.append(event))
    assert loop.observe(link_record())["type"] == "item.completed"
    assert observed == [link_record()]


@pytest.mark.parametrize("bad", [{"turnId": "other"}, {"threadId": "other"},
                                 {"thread": {"id": "other"}}])
def test_initial_conflicting_reply(monkeypatch, bad):
    from contextlib import nullcontext

    server = Server("completed")
    replies = iter([{}, {"thread": {"id": "root"}}, {"turn": {"id": "ours"}, **bad}])
    server.request = lambda *args, **kwargs: next(replies)
    server.send = lambda body: None
    server.close = lambda: None
    monkeypatch.setattr(appserver, "connect", lambda *args, **kwargs: server)
    monkeypatch.setattr(providers, "ended_on_press", lambda proc: nullcontext(server))
    server.pressed = False
    monkeypatch.setattr(providers, "share_tree", lambda *args: None)
    with pytest.raises(RuntimeError, match="conflicting"):
        providers._start_codex_app_server(["codex"], "task", ".")


class Server:
    def __init__(self, outcome):
        self.proc = self
        self.finished = False
        self.input_closed = False
        self.returncode = 0
        self.outcome = outcome
        self.expected_child_text = "late finding"
        self.calls = []
        self.follow_up = [message("root", "follow-up", "combined answer")]
        self.events = deque([
            turn("turn/started", "child", "child-turn"),
            message("root", "first", "initial answer"),
            turn("turn/completed", "root", "first", status="completed"),
        ])
        if outcome != "timeout":
            self.events.extend([
                message("child", "child-turn", "late finding"),
                turn("turn/completed", "child", "child-turn", status="completed"),
            ])

    def take(self, deadline, what):
        assert not self.input_closed, "runner cut off a live child"
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError(what)
        if not self.events:
            self.finished = True
            raise appserver.Closed("fake server exited")
        return self.events.popleft()

    def resolve(self, event):
        return False

    def request(self, body, on_other=None, on_poll=None):
        if on_poll:
            on_poll()
        assert not self.input_closed
        self.calls.append(body)
        assert body["method"] == "turn/start"
        prompt = body["params"]["input"][0]["text"]
        assert self.expected_child_text in prompt or "interrupted" in prompt
        if self.outcome == "rejected":
            raise appserver.RpcError("turn/start", "rejected follow-up")
        # Events can precede the response to turn/start.
        on_other(turn("turn/started", "root", "follow-up"))
        for event in self.follow_up:
            on_other(event)
        if self.outcome == "failed":
            on_other(turn("turn/completed", "root", "follow-up", status="failed",
                          error={"message": "follow-up failed",
                                 "codexErrorInfo": "usageLimitExceeded"}))
        else:
            on_other(turn("turn/completed", "root", "follow-up", status="completed"))
        return {"turn": {"id": "follow-up"}}

    def send_request(self, body):
        assert not self.input_closed
        self.calls.append(body)
        assert body["method"] == "turn/interrupt"
        self.events.append(turn("turn/completed", "child", "child-turn",
                                status="interrupted"))
        return len(self.calls)

    def close_input(self):
        self.input_closed = True

    def fail_pending(self, reason):
        pass

    def poll(self):
        return 0

    def wait(self, timeout=None):
        assert self.input_closed
        return 0


def test_wrapper_starts_once_before_rpc():
    from unittest.mock import patch

    class EarlyReply(Server):
        def request(self, body, on_other=None, on_poll=None):
            started.assert_called_once_with()
            assert wait.subs.main_running and not wait.done
            on_other(message("root", "follow-up", "combined"))
            on_other(turn("turn/completed", "root", "follow-up", status="completed"))
            return {"turn": {"id": "follow-up"}}

    proc = providers._CodexAppProcess(EarlyReply("completed"), [], "root", "first")
    wait = proc.stdout._wait
    with patch.object(wait, "main_started", wraps=wait.main_started) as started:
        events = list(proc.stdout)
        started.assert_called_once_with()
    assert wait.done and not wait.subs.main_running
    assert wait.message() == "combined"
    assert events[-1]["type"] == "turn.completed"


@pytest.mark.parametrize("runner", ["sequential", "raw", "parallel"])
@pytest.mark.parametrize("notes", [True, False])
@pytest.mark.parametrize("outcome", ["completed", "rejected", "failed", "timeout"])
def test_runners_wait_for_children(monkeypatch, tmp_path, capsys,
                                   runner, notes, outcome):
    with isolated_run(monkeypatch, tmp_path):
        providers.set_live_messages(notes)
        if outcome == "timeout":
            monkeypatch.setattr(subagents, "SUB_AGENT_GRACE_S", 0)
        server = Server(outcome)
        proc = providers._CodexAppProcess(server, [], "root", "first")
        monkeypatch.setattr(streamrender, "start_agent_process", lambda *a: proc)
        monkeypatch.setattr(parallel, "start_agent_process", lambda *a: proc)
        if runner == "parallel":
            rc = parallel.run_job(1, AgentCommand("p", "", "job", "codex"))[0]
        else:
            rc = streamrender.run_agent_streaming(
                ["codex"], "codex", raw=runner == "raw")
        assert rc == 0
        assert server.input_closed
        assert sum(c["method"] == "turn/start" for c in server.calls) == 1
        assert sum(c["method"] == "turn/interrupt" for c in server.calls) == (
            1 if outcome == "timeout" else 0)
        output = capsys.readouterr().out
        expected = {"rejected": "rejected follow-up", "failed": "follow-up failed"}
        assert expected.get(outcome, "combined answer") in output
        if outcome in ("rejected", "failed"):
            assert proc.stdout._wait.text == "initial answer"
            assert "combined answer" not in output
            assert "consider pausing" not in output
            failure = proc.stdout._wait.sub_agents.failure
            assert failure.kind == ("usageLimitExceeded" if outcome == "failed" else "")
            assert expected[outcome] in failure.message
            assert proc.stdout._wait.main_verdict() is None


def initial_finals(server):
    server.events[1] = message("root", "first", "initial answer", phase="final_answer")
    server.events.insert(2, message("root", "first", "details", phase="final_answer"))
    server.events.insert(3, message("root", "first", "late note", phase="commentary"))


@pytest.mark.parametrize("outcome", [
    "completed", "failed", "unphased", "empty", "automatic_failure",
    "silent", "commentary", "blank"])
def test_child_summary_uses_kept_main_turn_finals(outcome):
    server = Server(outcome)
    initial_finals(server)
    if outcome == "automatic_failure":
        server.events.insert(5, turn("turn/started", "root", "automatic"))
        server.events.insert(6, message("root", "automatic", "partial", phase="final_answer"))
        server.events.insert(7, turn("turn/completed", "root", "automatic", status="failed"))
    elif outcome == "silent":
        server.follow_up = []
    elif outcome == "commentary":
        server.follow_up = [message("root", "follow-up", "progress", phase="commentary")]
    elif outcome == "blank":
        server.follow_up = [message("root", "follow-up", " \t")]
    elif outcome == "empty":
        server.follow_up.append(message("root", "follow-up", ""))
    elif outcome == "unphased":
        server.follow_up.insert(0, message("root", "follow-up", "draft"))
    else:
        server.follow_up = [
            message("root", "follow-up", text, phase="final_answer")
            for text in ("findings", "checks", "findings")]
        server.follow_up.extend([
            message("root", "first", "stale", phase="final_answer"),
            message("root", "follow-up", "progress", phase="commentary")])

    proc = providers._CodexAppProcess(server, [], "root", "first")
    assert next(proc.stdout)["item"]["text"] == "initial answer"
    assert next(proc.stdout)["item"]["text"] == "details"
    assert next(proc.stdout)["item"]["text"] == "late note"
    assert not server.calls
    messages = [e["item"]["text"] for e in proc.stdout
                if e.get("item", {}).get("type") == "agent_message"]
    expected = {"completed": "findings\n\nchecks", "unphased": "combined answer",
                "empty": "combined answer"}.get(outcome, "initial answer\n\ndetails")
    assert proc.stdout._wait.message() == expected
    assert messages[-1].startswith(expected + "\n\n")
    if outcome == "completed":
        assert messages[:-1] == ["findings", "checks", "findings", "progress"]
    elif outcome in ("failed", "automatic_failure"):
        assert len(messages) == 1
        assert proc.stdout._wait.sub_agents.failure
    elif outcome in ("silent", "blank", "commentary"):
        assert not proc.stdout._wait.sub_agents.reply


@pytest.mark.parametrize("source", ["live", "replay", "both", "overlap", "suffix"])
def test_late_child_finals_reach_prompt_and_failed_follow_up_summary(source):
    server = Server("failed")
    server.events.pop()
    server.events.pop()
    items = [message("child", "child-turn", text, phase="final_answer")
             for text in ("late finding", "child checks", "late finding")]
    items.append(message("child", "child-turn", "child progress", phase="commentary"))
    if source in ("overlap", "suffix"):
        server.events.append(items[1])
        if source == "suffix":
            server.events.append(items[2])
        server.events.append(message("child", "child-turn", "live only", phase="final_answer"))
    elif source != "replay":
        server.events.extend(items)
    replay = [] if source == "live" else [e["params"]["item"] for e in items]
    server.events.append(turn("turn/completed", "child", "child-turn", items=replay))
    proc = providers._CodexAppProcess(server, [], "root", "first")
    events = list(proc.stdout)
    prompt = server.calls[0]["params"]["input"][0]["text"]
    expected = "late finding\n\nchild checks"
    if source in ("overlap", "suffix"):
        expected += "\n\nlive only"
    assert proc.stdout._wait.sub_agents.late[0].answer == expected
    for text in (prompt, events[-2]["item"]["text"]):
        assert text.index("late finding") < text.index("child checks")
        assert text.count("late finding") == text.count("child checks") == 1
        assert "child progress" not in text


@pytest.mark.parametrize("status", ["completed", "failed", "interrupted"])
def test_child_commentary_is_only_a_partial_message(status):
    server = Server("failed")
    if status == "completed":
        server.expected_child_text = "(no message)"
    server.events.pop()
    server.events.pop()
    for text in ("earlier note", "late finding in progress", "  "):
        server.events.append(message("child", "child-turn", text, phase="commentary"))
    replay = [message("child", "child-turn", "earlier note",
                      phase="commentary")["params"]["item"]]
    server.events.append(turn("turn/completed", "child", "child-turn",
                              status=status, items=replay))
    proc = providers._CodexAppProcess(server, [], "root", "first")
    events = list(proc.stdout)
    prompt = server.calls[0]["params"]["input"][0]["text"]
    for text in (prompt, events[-2]["item"]["text"]):
        assert "earlier note" not in text
        assert ("late finding in progress" in text) == (status != "completed")
        assert ("PARTIAL" in text) == (status != "completed")


def test_notes_disabled_still_uses_controllable_transport(monkeypatch, tmp_path):
    with isolated_run(monkeypatch, tmp_path):
        providers.set_live_messages(False)
        argv = providers.build_agent_argv(
            AgentCommand("p", "model", sandbox_mode="read-only"), "codex", "/repo")
        assert argv == ["codex", "app-server", "--stdio"]
        assert argv.model == "model"
        assert argv.sandbox_mode == "read-only"


def test_nested_child_finishing_after_its_parent_is_in_follow_up():
    server = Server("completed")
    server.events.insert(3, turn("turn/started", "grandchild", "grandchild-turn"))
    server.events.extend([
        message("grandchild", "grandchild-turn", "nested finding"),
        turn("turn/completed", "grandchild", "grandchild-turn", status="completed"),
    ])
    proc = providers._CodexAppProcess(server, [], "root", "first")
    events = list(proc.stdout)
    prompt = server.calls[0]["params"]["input"][0]["text"]
    assert "late finding" in prompt and "nested finding" in prompt
    assert sum(e.get("type") == "turn.completed" for e in events) == 1
    assert server.input_closed


def test_server_death_during_child_wait_keeps_answer_and_names_cut_child():
    server = Server("completed")
    server.events = deque(list(server.events)[:3])
    proc = providers._CodexAppProcess(server, [], "root", "first")
    events = list(proc.stdout)
    assert events[-1]["type"] == "turn.completed"
    assert proc.stdout._wait.text == "initial answer"
    assert len(proc.stdout._wait.sub_agents.cut) == 1
    assert server.calls == []


def test_initial_answer_precedes_wait_and_last_message_is_answer():
    server = Server("failed")
    proc = providers._CodexAppProcess(server, [], "root", "first")
    initial = next(proc.stdout)
    assert initial["item"]["text"] == "initial answer"
    assert not server.calls
    assert server.events[0]["method"] == "turn/completed"
    events = list(proc.stdout)
    answers = [e["item"]["text"] for e in events
               if e.get("item", {}).get("type") == "agent_message"]
    assert answers[-1].startswith("initial answer\n")
    assert "late finding" in answers[-1]


@pytest.mark.parametrize("runner", ["sequential", "raw", "parallel"])
def test_progress_is_immediate_in_row_output_and_log(monkeypatch, tmp_path, capsys,
                                                    status_row, runner):
    from llm_loop import diaglog
    records = []
    monkeypatch.setattr(diaglog, "record", lambda *args, **kwargs: records.append(args))
    with isolated_run(monkeypatch, tmp_path):
        server = Server("completed")
        proc = providers._CodexAppProcess(server, [], "root", "first")
        job = status_row()
        job.start(item="work")
        original = server.take
        checked = False

        def take(deadline, what):
            nonlocal checked
            if not checked and deadline:
                checked = True
                assert "waiting" in job.snapshot().progress
                assert "waiting" in capsys.readouterr().out
                assert any("waiting" in str(record) for record in records)
            return original(deadline, what)

        server.take = take
        monkeypatch.setattr(streamrender, "start_agent_process", lambda *a: proc)
        monkeypatch.setattr(parallel, "start_agent_process", lambda *a: proc)
        with statusline.describing(job):
            if runner == "parallel":
                parallel.run_job(1, AgentCommand("p", "", "job", "codex"))
            else:
                streamrender.run_agent_streaming(["codex"], "codex", raw=runner == "raw")
        assert any("follow_up" in str(record) for record in records)
        assert any('"phase": "end"' in str(record) for record in records)


def test_stop_during_wait_cuts_children_without_follow_up(monkeypatch):
    server = Server("timeout")
    server.events.insert(1, message("child", "child-turn", "cut notes", phase="commentary"))
    proc = providers._CodexAppProcess(server, [], "root", "first")
    stopped = False
    def progress(event):
        nonlocal stopped
        stopped = True
    proc.stdout.progress = progress
    proc.stdout.stop_requested = lambda: stopped
    events = list(proc.stdout)
    assert [c["method"] for c in server.calls] == ["turn/interrupt"]
    assert proc.stdout._wait.sub_agents.cut
    assert events[-1]["type"] == "turn.completed"
    assert "initial answer" in events[-2]["item"]["text"]
    assert "PARTIAL" in events[-2]["item"]["text"]
    assert "cut notes" in events[-2]["item"]["text"]


def test_a_stop_before_the_wait_does_not_call_a_read_child_unread():
    """The child ended inside the turn that answered; the stop skipped the wait
    that says so, and its whole message was quoted under the answer as UNREAD."""
    server = Server("timeout")
    server.events.insert(1, message("child", "child-turn", "early finding"))
    server.events.insert(2, turn("turn/completed", "child", "child-turn",
                                 status="completed"))
    proc = providers._CodexAppProcess(server, [], "root", "first")
    proc.stdout.stop_requested = lambda: True
    events = list(proc.stdout)
    assert server.calls == [] and events[-1]["type"] == "turn.completed"
    assert proc.stdout._wait.stopped and proc.stdout._wait.sub_agents.late == []
    assert "UNREAD" not in str(events) and "early finding" not in str(events)


@pytest.mark.parametrize("outcome", ["failed", "rejected", "request_timeout"])
def test_failed_follow_up_keeps_command_and_file_events(outcome):
    server = Server(outcome)
    original = server.request
    def request(body, on_other=None, **kwargs):
        on_other(turn("turn/started", "root", "follow-up"))
        for item in ({"type": "commandExecution", "command": "test", "exitCode": 1},
                     {"type": "fileChange", "changes": [{"path": "edited.py", "kind": "update"}]}):
            on_other({"method": "item/completed", "params": {
                "threadId": "root", "turnId": "follow-up", "item": item}})
        if outcome == "request_timeout":
            raise TimeoutError("turn/start timed out")
        return original(body, on_other=on_other, **kwargs)
    server.request = request
    proc = providers._CodexAppProcess(server, [], "root", "first")
    events = list(proc.stdout)
    kinds = [e.get("item", {}).get("type") for e in events]
    assert "command_execution" in kinds and "file_change" in kinds
    assert all("combined answer" not in str(e) for e in events)


def test_loop_child_text_is_not_truncated():
    server = Server("rejected")
    whole = "late finding" + "x" * (subagents.PROMPT_CHARS + 100)
    server.events[3] = message("child", "child-turn", whole)
    proc = providers._CodexAppProcess(server, [], "root", "first")
    events = list(proc.stdout)
    assert whole in server.calls[0]["params"]["input"][0]["text"]
    assert whole in events[-2]["item"]["text"]
    assert "logs loop" not in str(events)


def test_continuous_notifications_cannot_extend_request_deadline(monkeypatch):
    from types import SimpleNamespace
    clock = [0.0]
    monkeypatch.setattr(appserver.time, "monotonic", lambda: clock[0])
    pending = appserver.Pending(1, "turn/start")
    forgotten = []
    def take(deadline, what):
        clock[0] += 1
        assert clock[0] < 20, "request ignored its monotonic deadline"
        return {"method": "notification"}
    connection = SimpleNamespace(start_request=lambda body, deadline: pending,
                                 take=take, resolve=lambda item: False,
                                 forget=forgotten.append)
    with pytest.raises(TimeoutError):
        appserver.Connection.request(connection, {}, timeout=3, on_other=lambda e: None)
    assert clock[0] == 3
    assert forgotten == [pending]


def test_idle_deadline_cuts_child_with_fake_clock(monkeypatch):
    clock = [1.0]
    monkeypatch.setattr(appserver.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(subagents, "SUB_AGENT_GRACE_S", 2)
    server = Server("timeout")
    server.events.insert(1, message("child", "child-turn", "cut notes", phase="commentary"))
    original = server.take
    deadlines = []
    def take(deadline, what):
        if not server.events:
            deadlines.append(deadline)
            clock[0] = deadline
            raise TimeoutError(what)
        return original(deadline, what)
    server.take = take
    proc = providers._CodexAppProcess(server, [], "root", "first")
    list(proc.stdout)
    assert deadlines and max(deadlines) == 3.0
    assert proc.stdout._wait.sub_agents.cut
    assert proc.stdout._wait.sub_agents.wait_s == 2.0
    prompt = server.calls[-1]["params"]["input"][0]["text"]
    assert "PARTIAL" in prompt and "cut notes" in prompt


@pytest.mark.parametrize("accepted", [True, False])
def test_note_typed_during_wait_is_acknowledged(monkeypatch, accepted):
    from llm_loop import operator
    server = Server("completed")
    proc = providers._CodexAppProcess(server, [], "root", "first")
    pending = appserver.Pending(90, "turn/steer")
    sent = []
    def start_request(body, deadline=None):
        sent.append(body)
        response = {"result": {}} if accepted else {"error": {"message": "no active turn"}}
        server.events.appendleft({"id": 90, **response})
        return pending
    def resolve(event):
        if event.get("id") == 90:
            pending.settle(event)
            return True
        return False
    server.start_request = start_request
    server.resolve = resolve
    def wait(self, timeout):
        # Model the reader servicing the acknowledgement while the note sender
        # waits, without starting a thread or sleeping.
        proc.stdout._wait.pump(time.monotonic() + timeout, proc.stdout._wait.on_event)
        return self.done
    monkeypatch.setattr(appserver.Pending, "wait", wait)
    mailbox = operator.Mailbox()
    channel = operator.AgentChannel(proc.stdin, mailbox)
    def progress(event):
        if event["phase"] == "waiting":
            delivery = mailbox.submit("include the late finding")
            assert delivery.live == accepted
            assert pending.done
    proc.stdout.progress = progress
    list(proc.stdout)
    assert sent[0]["method"] == "turn/steer"
    assert sent[0]["params"]["expectedTurnId"] == "first"
    assert mailbox.take_queued() == ([] if accepted else ["include the late finding"])
    channel.close()


@pytest.mark.parametrize("source", ["key", "file"])
def test_bound_run_stop_is_seen_during_idle_poll(monkeypatch, tmp_path, status_row,
                                                source):
    from types import SimpleNamespace
    clock = [1.0]
    monkeypatch.setattr(appserver.time, "monotonic", lambda: clock[0])
    app = SimpleNamespace(stop_requested_here=False, stop_file=str(tmp_path / "stop"))
    server = Server("timeout")
    original = server.take
    def take(deadline, what):
        if not server.events:
            if source == "key":
                app.stop_requested_here = True
            else:
                (tmp_path / "stop").touch()
            clock[0] = deadline
            raise TimeoutError(what)
        return original(deadline, what)
    server.take = take
    row = status_row()
    with statusline.describing(row, app):
        proc = providers._CodexAppProcess(server, [], "root", "first")
        list(proc.stdout)
    assert [c["method"] for c in server.calls] == ["turn/interrupt"]
    assert proc.stdout._wait.sub_agents.cut
    assert clock[0] < 2


@pytest.mark.parametrize("phase", ["waiting", "cut", "end"])
def test_raising_progress_does_not_skip_interrupts_or_account(monkeypatch, phase):
    from llm_loop import diaglog
    monkeypatch.setattr(subagents, "SUB_AGENT_GRACE_S", 0)
    logged = []
    monkeypatch.setattr(diaglog, "record", lambda *args: logged.append(args))
    server = Server("timeout")
    proc = providers._CodexAppProcess(server, [], "root", "first")
    calls = []
    def progress(event):
        calls.append(event["phase"])
        if event["phase"] == phase:
            raise OSError("display unavailable")
    proc.stdout.progress = progress
    events = list(proc.stdout)
    assert any(call["method"] == "turn/interrupt" for call in server.calls)
    assert proc.stdout._wait.sub_agents.cut
    assert events[-1]["type"] == "turn.completed"
    assert "CUT" in events[-2]["item"]["text"]
    assert calls[-1] == phase
    assert logged == [("codex.sub_agents.progress_failed", "display unavailable")]


def test_sequential_progress_runs_on_console_owner(monkeypatch, tmp_path):
    import sys
    import threading
    from llm_loop import console, ownership
    with isolated_run(monkeypatch, tmp_path):
        server = Server("completed")
        proc = providers._CodexAppProcess(server, [], "root", "first")
        monkeypatch.setattr(streamrender, "start_agent_process", lambda *a: proc)
        writes = []
        original = sys.stdout
        class RecordingOutput:
            def write(self, text):
                if '"_meta": "subagents"' in text:
                    writes.append(threading.current_thread().name)
                return original.write(text)

            def __getattr__(self, name):
                return getattr(original, name)
        monkeypatch.setattr(sys, "stdout", RecordingOutput())
        owner = ownership.OwnerThread("wait-progress-owner").start()
        try:
            with console.route_through(owner, post_timeout=10.0):
                streamrender.run_agent_streaming(["codex"], "codex", raw=True)
                # Same handshake bound as test_output_owner: 0.49 s measured
                # for that file on 2026-09-25, with ample scheduling headroom.
                assert owner.drain(10.0)
        finally:
            owner.close(10.0)
        assert writes and set(writes) == {"wait-progress-owner"}


@pytest.mark.parametrize("when", ["before_response", "unknown_id", "after_response", "conflict"])
@pytest.mark.parametrize("responds", [True, False])
@pytest.mark.parametrize("continuation", [False, True])
def test_stop_interrupts_dispatched_follow_up(monkeypatch, when, responds, continuation):
    clock = [1.0]
    monkeypatch.setattr(appserver.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(subagents, "SUB_AGENT_INTERRUPT_S", 2.0)
    server = Server("completed")
    if continuation:
        server.events.insert(3, turn("turn/started", "root", "continuation"))
        server.events.insert(4, message("root", "continuation", "automatic continuation"))
        server.events.insert(5, turn("turn/completed", "root", "continuation", status="completed"))
    initial_finals(server)
    stopped = [False]
    pending = {}
    requested = [False]
    real_take = server.take

    def item(kind, **fields):
        return {"method": "item/completed", "params": {
            "threadId": "root", "turnId": "follow-up", "item": {"type": kind, **fields}}}

    def start_request(body, deadline=None):
        server.calls.append(body)
        requested[0] = True
        reply = appserver.Pending(99, body["method"])
        pending[99] = reply
        start = [turn("turn/started", "root", "follow-up"),
                 turn("turn/started", "new-child", "new-child-turn"),
                 item("commandExecution", command="before stop", exitCode=0)]
        response = {"id": 99, "result": {"turn": {"id": "follow-up"}}}
        stop = {"method": "test/stop"}
        if when in ("unknown_id", "conflict"):
            if when == "conflict":
                response["result"]["turnId"] = "other"
            unrelated = {"id": 98, "result": {"turn": {"id": "unrelated"}}}
            server.events.extend([stop, unrelated, response, *start])
        else:
            server.events.extend([*start, *([stop, response] if when == "before_response"
                                          else [response, stop])])
        return reply

    def resolve(event):
        reply = pending.pop(appserver.response_id(event), None)
        if reply:
            reply.settle(event)
        return reply is not None

    def take(deadline, what):
        if server.events:
            event = real_take(deadline, what)
            if event.get("method") == "test/stop":
                stopped[0] = True
            return event
        assert requested[0]
        clock[0] = deadline
        raise TimeoutError(what)

    def send_request(body):
        server.calls.append(body)
        thread = body["params"]["threadId"]
        if thread == "root":
            server.events.extend([
                item("fileChange", changes=[{"path": "during-stop.py", "kind": "update"}]),
                message("root", "follow-up", "partial follow-up")])
        if responds or thread != "root":
            server.events.append(turn("turn/completed", thread,
                                      body["params"]["turnId"], status="interrupted"))
        return len(server.calls)

    server.start_request = start_request
    server.forget = lambda reply: pending.pop(reply.id, None)
    server.resolve = resolve
    server.take = take
    server.send_request = send_request
    server.request = lambda body, **kwargs: appserver.Connection.request(server, body, **kwargs)
    proc = providers._CodexAppProcess(server, [], "root", "first")
    proc.stdout.stop_requested = lambda: stopped[0]
    events = list(proc.stdout)
    interrupts = [call["params"] for call in server.calls if call["method"] == "turn/interrupt"]
    assert [p for p in interrupts if p["threadId"] == "root"] == (
        [] if when == "conflict" else [{"threadId": "root", "turnId": "follow-up"}])
    assert {"threadId": "new-child", "turnId": "new-child-turn"} in interrupts
    assert any(fate.thread_id == "new-child" for fate in proc.stdout._wait.sub_agents.cut)
    kinds = [event.get("item", {}).get("type") for event in events]
    assert "command_execution" in kinds
    if when != "conflict":
        assert "file_change" in kinds
    assert "partial follow-up" not in str(events)
    assert proc.stdout._wait.sub_agents.failure.kind == ""
    assert proc.stdout._wait.main_verdict() is None
    assert events[-2]["item"]["text"].startswith("initial answer\n\ndetails\n\n")
    assert events[-1]["type"] == "turn.completed"
    assert clock[0] <= 3.0
    assert not pending


def test_wait_stream_does_not_expose_provider_storage():
    proc = providers._CodexAppProcess(Server("completed"), [], "root", "first")
    assert not hasattr(proc.stdout, "owner")
    assert not hasattr(proc.stdout, "usage_by_thread")
    proc.stdout.follow_turn("next")
    assert proc.turn_id == proc.stdout.turn_id == "next"
    proc.stdout.observe_usage({"method": "thread/tokenUsage/updated", "params": {
        "threadId": "root", "tokenUsage": {"total": {"inputTokens": 9}}}})
    usage = proc.stdout.aggregate_usage()
    usage["input_tokens"] = 1000
    assert proc.stdout.aggregate_usage()["input_tokens"] == 9


def test_wait_stream_deadline_bounds_buffered_events(monkeypatch):
    monkeypatch.setattr(appserver.time, "monotonic", lambda: 3.0)
    proc = providers._CodexAppProcess(Server("completed"), [{"method": "buffered"}], "root", "first")
    with pytest.raises(TimeoutError):
        proc.stdout.next_event(3.0)
