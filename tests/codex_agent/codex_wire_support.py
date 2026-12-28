"""Fixtures and message helpers shared by the offline Codex wire tests."""

import time
from types import SimpleNamespace

import pytest

from llm_agents.codex import cli, events, protocol, steer, subagent_wait, turn
from llm_agents.codex.store import AgentStore
from llm_agents.codex.testing import wire
from llm_agents.codex.testing.wire import NETWORK_WAIT_TIMES
from llm_agents.codex.turn import TurnRunner
from llm_loop import appserver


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


@pytest.fixture
def servers(monkeypatch, windows_reap_budget):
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
        observed = [gone for proc, gone in closed if proc is server]
        assert observed == [True], (
            f"expected one close with the server stopped, got {observed}")


def _event(method: str, params: dict) -> dict:
    return {"jsonrpc": "2.0", "method": method, "params": params}


def _completed_item(item: dict) -> dict:
    return _event("item/completed", {"item": item})


@pytest.fixture
def network_clock_base():
    """Where the virtual clock starts: the real monotonic reading by default.

    Kept large and arbitrary on purpose, like production uptimes: credit is
    computed from differences of such readings. Parametrize this name to pin
    a base that once broke the accounting.
    """
    return time.monotonic()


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
        if deadline is not None and deadline <= now[0]:
            # ready_for_resend drains only what is ready. An empty poll
            # must time out immediately, and a stale deadline must not
            # rewind the clock when a future event is pending.
            deadline = now[0]
            if message is None:
                message = original_take(server, deadline, what)
        if message is None:
            # A virtual steer poll can be arbitrarily short. Give the real
            # pipe at least the startup budget, keeping longer request limits.
            # A real timeout cannot be retried: the frozen clock would never
            # reach the caller's deadline. Only a future stamp below can
            # simulate a timeout.
            limit = now[0] + protocol.STARTUP_TIMEOUT_S
            if deadline is not None:
                limit = max(limit, deadline)
            try:
                message = original_take(server, limit, what)
            except TimeoutError:
                pytest.fail(f"fake app-server silent for {limit - now[0]:g}s during {what}")
        if "emittedAtMs" in message:
            if not hasattr(server, "_test_network_epoch"):
                server._test_network_epoch = now[0]
            arrives = (server._test_network_epoch
                       + (message["emittedAtMs"] - NETWORK_WAIT_TIMES[0]) / 1000)
            if deadline is not None and arrives > deadline:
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
            trace = store.last_turn()
            progress.append(cli._progress_suffix(cli._turn_in_progress(store, trace), trace))

    monkeypatch.setattr(TurnRunner, "on_event", timed_event)
    return progress
