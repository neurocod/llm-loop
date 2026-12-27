"""Adapt the loop provider's connection to the shared sub-agent wait phase."""

# The Protocol's `X | None` annotations would be evaluated at import on 3.9.
from __future__ import annotations

import time
from typing import Callable, Protocol

from llm_loop import wire, stopchannel

from .events import CompletedWork, completed_item, event_turn_id, is_work_item
from .main_turns import MainTurns
from .steer import start_reply_id
from .service import NetworkWait
from .subagent_report import SubAgentAccount, TurnFailure
from .subagents import SubAgentTracker
from .subagent_wait import (MainAttempt, SubAgentWait, await_main_and_sub_agents,
                            enforce_deadlines, settle_sub_agents)
from . import subagents


class WaitStream(Protocol):
    """The provider-owned transport lent to the wait adapter on its reader thread.

    IDs are read-only; follow_turn also updates the operator-note target.
    next_event consumes one record before an absolute monotonic deadline,
    resolves pending replies (returning None), and returns notifications,
    diagnostics, or unmatched replies. It raises TimeoutError on expiry and
    RuntimeError/OSError on transport failure. request has its own bounded
    response deadline, dispatches intervening records to on_event, calls
    on_poll even while idle, and propagates its exception after unregistering
    the pending reply; a later reply can therefore appear in next_event.
    send_request does not await a reply. aggregate_usage returns a fresh sum,
    never mutable provider storage. The provider owns process/pipe lifetime;
    the adapter neither closes them nor accesses the connection directly.
    progress is cosmetic and may raise; stop_requested is the run's policy.
    """

    @property
    def thread_id(self) -> str: ...

    @property
    def turn_id(self) -> str: ...

    @property
    def finished(self) -> bool: ...

    def follow_turn(self, turn_id: str) -> None: ...
    def drain_initial(self, before_next: Callable, on_event: Callable) -> None: ...
    def next_event(self, deadline: float) -> dict | str | None: ...
    def request(self, method: str, params: dict, *,
                on_event: Callable, on_poll: Callable) -> dict: ...
    def send_request(self, method: str, params: dict | None = None) -> int: ...
    def observe_usage(self, message: dict, *, late: bool = False,
                      visible: bool = False) -> dict | None: ...
    def aggregate_usage(self) -> dict: ...
    def progress(self, event: dict) -> None: ...
    def stop_requested(self) -> bool: ...


class WaitStopped(RuntimeError):
    """The run requested an end after its initial answer."""


class LoopWait(MainAttempt):
    """Keep terminal events private until children and the follow-up settle.

    The initial turn still streams normally. Only the phase after its answer
    is buffered, so neither renderer can close stdin on an intermediate
    completion or mistake a failed follow-up for a failed initial answer.
    """

    def __init__(self, stream: WaitStream, *, buffered: bool = False):
        self.stream = stream
        self.subs = SubAgentTracker()
        self.main_started()
        self.sub_agents = SubAgentAccount()
        self.network = NetworkWait()
        self.terminal = None
        self.terminal_kind = ""
        self.text = ""
        self.turns = MainTurns(unattributed_error=self._unattributed_error)
        self.turns.answered(stream.turn_id, buffered=buffered)
        self.events = []
        self.last_success = ("", 0)
        self.early_messages = {}
        self.completed_work = set()
        self._main_work = CompletedWork()
        self._accounted_turns = {stream.turn_id}
        self.settling = False
        self.stopped = False
        self.stop_deadline = None
        self.replaying = False
        self.extra_dispatched = False
        self.extra_turn_id = ""
        self.extra_done = False
        self.progress_failed = False
        self.wait = SubAgentWait(self.progress, None)

    @staticmethod
    def _unattributed_error():
        from llm_loop import diaglog
        diaglog.record("codex.unattributed_pre_reply_error")

    def progress(self, event):
        if self.progress_failed:
            return
        try:
            self.stream.progress(event)
        except Exception as exc:
            # A broken display must not prevent CUT from sending interrupts.
            self.progress_failed = True
            try:
                from llm_loop import diaglog
                diaglog.record("codex.sub_agents.progress_failed", str(exc))
            except Exception:
                pass  # Even the diagnostic sink may be the failed display.

    def check_stop(self):
        if not self.settling and self.stream.stop_requested():
            self.stopped = True
            raise WaitStopped("stop requested during sub-agent wait")

    @property
    def finished(self):
        return self.stream.finished

    def pump(self, deadline, on_event):
        if self.turns.awaiting_reply and not self.settling:
            # Even the last child's verdict cannot make the stream idle
            # halfway through the buffer. Only a turn still running at the
            # reply needs the normal continuation wait and steer target.
            def before_next():
                self.check_stop()
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError("codex app-server event deadline expired")
                if not self.subs.main_running and self.main_verdict() is None:
                    self.begin_child_wait()
                due = self.subs.next_due()
                if due is not None and time.monotonic() >= due:
                    enforce_deadlines(self, self, self.wait)
                    self.check_stop()

            self.stream.drain_initial(before_next, on_event)
            return
        while True:
            self.check_stop()
            limit = min(deadline, time.monotonic() + stopchannel.STOP_RECHECK_SECONDS)
            try:
                message = self.stream.next_event(limit)
                break
            except TimeoutError:
                if time.monotonic() >= deadline:
                    raise
        if isinstance(message, dict):
            on_event(message)
            if not self.done and not self.subs.main_running and not self.settling:
                self.begin_child_wait()
        elif message is not None:
            self.events.append(message)

    def request(self, method, params, *, on_event=None):
        self.check_stop()
        self.extra_dispatched = True
        # An automatic continuation may have completed before this request.
        self.extra_turn_id = ""
        self.extra_done = False
        self.early_messages.clear()
        self.turns.asked(self.subs)
        # Resolve identity before folding the interleaved notifications.
        # Even the verdict may precede both the reply and turn/started.
        pending = []

        def poll():
            # Keep the transport's pending request registered while discovering
            # the target. Unmatched responses never identify our turn.
            if not self.stopped and self.stream.stop_requested():
                self.stopped = True
                self.stop_deadline = time.monotonic() + subagents.SUB_AGENT_INTERRUPT_S
            if self.stopped and time.monotonic() >= self.stop_deadline:
                raise WaitStopped("stop requested during follow-up start")

        try:
            result = self.stream.request(
                method, params, on_event=pending.append, on_poll=poll)
            turn_id = start_reply_id(result, self.stream.thread_id)
            if not turn_id or self.turns.ended(turn_id):
                raise RuntimeError("follow-up reply did not identify a new turn")
            self._follow_request(turn_id)
            if self.stopped:
                raise WaitStopped("stop requested during follow-up start")
        finally:
            # On cancellation or RPC error still count work and children.
            self.replaying = True
            try:
                for message in pending:
                    on_event(message)
            finally:
                self.replaying = False
                self.turns.finish_request(self.extra_turn_id)
        return result

    def _follow_request(self, turn_id):
        self._accounted_turns.add(turn_id)
        self.extra_done = self.turns.answered(turn_id, buffered=True).ended
        self.extra_turn_id = turn_id
        self.stream.follow_turn(turn_id)

    def send_request(self, method, params=None):
        return self.stream.send_request(method, params)

    def on_sub_agent_event(self, message):
        if wire.codex_app_from_sub_agent(message, self.stream.thread_id):
            self.observe(message)
        elif event_turn_id(message.get("params")) is not None:
            self.subs.identity_record(message)

    def on_event(self, message):
        if not isinstance(message, dict):
            self.events.append(message)
            return
        event = self.observe(message, continuing=True)
        if event is not None and wire.event_type(event) not in (
                wire.TURN_COMPLETED, wire.TURN_FAILED, wire.ERROR):
            self.events.append(event)

    def _record_work(self, message, item, linked, name, *, late=False):
        if item and is_work_item(item):
            if self._main_work.replay(message, item, main=self.stream.thread_id):
                return False
        elif name and item and item.get("type") != "agentMessage":
            item_id = item.get("id")
            if isinstance(item_id, str) and item_id:
                key = name, item_id
                if late and key in self.completed_work:
                    return False
                self.completed_work.add(key)
        if item and not linked:
            self.subs.on_record(item)
        return True

    def _observe_unselected(self, message, name, item, linked, continuing):
        method = message.get("method")
        announced = self.turns.announced(name)
        if method == wire.APP_TURN_STARTED and name:
            self.early_messages.pop(name, None)
        if method == wire.APP_TURN_COMPLETED and name:
            self.turns.heard(method, message["params"], name)
            self.early_messages.pop(name, None)
            selected = self.turns.reported
            if continuing and not self.turns.awaiting_reply and selected and selected.ended:
                if self.turns.active:
                    self.stream.follow_turn(self.turns.active)
                else:
                    self.done = True
        agent_message = item and item.get("type") == "agentMessage"
        if name and agent_message:
            if not announced:
                self.early_messages.setdefault(name, []).append(message)
            return None
        pinned = self.extra_turn_id and (self.replaying or not self.extra_done)
        # A tool may first identify its turn during the drain. Admit its
        # deliveries without making it a steer target or extending the wait.
        if continuing and name and method == wire.APP_ITEM_STARTED:
            started = message["params"].get("item")
            kind = started.get("type") if isinstance(started, dict) else None
            if kind and kind != wire.APP_AGENT_MESSAGE:
                self._accounted_turns.add(name)
        if (not announced and name not in self._accounted_turns
                and not (continuing and (pinned or self.turns.awaiting_reply))):
            return None
        # An automatic continuation cannot acknowledge the prompt. Keep
        # its usage, work and spawn records without publishing its answer.
        if method == wire.APP_TOKEN_USAGE_UPDATED:
            late = self.turns.usage_late(name, resuming=False, done=self.done)
            self.stream.observe_usage(message, late=late)
            if name and wire.codex_app_token_usage(message):
                self._accounted_turns.add(name)
            return None
        if agent_message:
            item = None
        if item and self._record_work(message, item, linked, name):
            if name:
                self._accounted_turns.add(name)
            return wire.codex_app_event(message, self.stream.aggregate_usage())
        return None

    def observe(self, message, continuing=False):
        name = event_turn_id(message.get("params"))
        if name is None:
            return None
        params = message.get("params") or {}
        method = message.get("method")
        child = wire.codex_app_from_sub_agent(message, self.stream.thread_id)
        item = completed_item(message)
        if child:
            self.network.observe(message, time.monotonic(), "", self.stream.thread_id)
            self.subs.on_child_message(message)
            return None
        self.turns.request_event(name, method, params, item)
        # An untagged error belongs to the active main turn even though it
        # cannot itself pass the stream's ID filter or close that turn.
        if method == wire.APP_ERROR and not params.get("willRetry"):
            self.turns.heard(method, params, name)
        linked = self.subs.identity_record(message)
        if self.turns.ended(name):
            # A request retires old announcements, but deliveries from a
            # known turn still count. A stray verdict alone proves no work.
            selected = self.turns.reported_id
            if name != selected and name not in self._accounted_turns:
                return None
            if method == wire.APP_TOKEN_USAGE_UPDATED:
                return self.stream.observe_usage(message, late=True, visible=name == selected)
            if (item and item.get("type") != "agentMessage" and
                    self._record_work(message, item, linked, name, late=True)):
                return wire.codex_app_event(message)
            return None
        # Track every main start even when the stream stays on the requested
        # turn. Only the continuing reader can follow another turn's output.
        starting = method == wire.APP_TURN_STARTED and name
        previous = self.turns.reported_id
        if starting and not self.turns.started(name):
            return None
        if starting:
            self._accounted_turns.add(name)
        if name and name == self.turns.network_owner:
            self.network.observe(message, time.monotonic(), "", self.stream.thread_id)
        # Steering follows the running turn. Only the selected turn can
        # supply the answer, even while we wait out an older sibling.
        target = self.turns.reported_id or ""
        if not wire.codex_app_in_turn(message, target):
            return self._observe_unselected(message, name, item, linked, continuing)
        if continuing and starting:
            if previous != name:
                self._discard_draft()
            self.stream.follow_turn(name)
            self.main_started()
            for early in self.early_messages.pop(name, []):
                self.on_event(early)
        if method == wire.APP_TOKEN_USAGE_UPDATED:
            return self.stream.observe_usage(message, visible=True)
        if not self._record_work(message, item, linked, name):
            return None
        if method == wire.APP_TURN_COMPLETED or (item and item.get("type") == "agentMessage"):
            # A follow-up may speak before its RPC reply. Keep the previous
            # answer through silent turns and ignore replays after completion.
            heard = self.turns.heard(method, params, name)
            if heard is None:
                return None
            if heard.text:
                self.text = heard.text
        event = wire.codex_app_event(message, self.stream.aggregate_usage())
        if method == wire.APP_TURN_COMPLETED:
            if self.extra_turn_id and name == self.extra_turn_id:
                self.extra_done = True
            if heard.error:
                event = {"type": wire.TURN_FAILED, wire.ERROR: heard.error}
            self.terminal = event
            self.terminal_kind = heard.error_kind
            self.main_completed()
            if self.main_verdict() is None:
                # Return to the shared wait loop to credit this generation
                # and save the answer before resuming any older sibling.
                self.last_success = self.text, len(self.events)
            elif continuing and not heard.named and self.turns.active:
                # Another continuation may supersede this failure while
                # we drain. Keep its verdict, but never inherit its text.
                self._discard_draft()
                self.resume_main()
        return event

    def main_verdict(self):
        if self.terminal and wire.event_type(self.terminal) == wire.TURN_COMPLETED:
            return None
        return TurnFailure(str(wire.codex_error(self.terminal or {}) or "main turn failed"),
                           self.terminal_kind)

    def answer(self):
        return self.terminal, self.terminal_kind, self.text, len(self.events)

    def restore_answer(self, kept):
        self.terminal, self.terminal_kind, self.text, count = kept
        self._discard_draft_after(count)

    def _discard_draft(self):
        self.text, count = self.last_success
        self._discard_draft_after(count)

    def _discard_draft_after(self, count):
        self.events[count:] = [event for event in self.events[count:]
                               if not (isinstance(event, dict) and
                                       wire.codex_item_type(wire.codex_item(event))
                                       == wire.AGENT_MESSAGE)]

    def message(self):
        return self.text

    def interrupt_follow_up(self):
        """Cancel even a start whose reply arrived after request cancellation.

        Only the request reply identifies the target: a start notification
        may announce an automatic turn. Discovery and the drain share the existing
        interrupt budget; an unresponsive start gets no extra turn timeout.
        Drain through on_event so edits/commands and newly spawned children
        are counted, then finish restores the answer without discarding them.
        """
        if not self.extra_dispatched or self.extra_done:
            return
        deadline = self.stop_deadline or time.monotonic() + subagents.SUB_AGENT_INTERRUPT_S
        interrupted = False
        try:
            while not self.extra_done and not self.finished:
                if time.monotonic() >= deadline:
                    break
                if self.extra_turn_id and self.stream.thread_id and not interrupted:
                    self.send_request("turn/interrupt", {
                        "threadId": self.stream.thread_id,
                        "turnId": self.extra_turn_id})
                    interrupted = True

                self.pump(deadline, self.on_event)
        except (TimeoutError, RuntimeError, OSError, ValueError):
            pass  # Child settling and answer restoration still have to run.

    def begin_child_wait(self):
        if self.wait.started is None and self.subs.open_threads(late_only=True):
            self.wait.begin(self.subs)

    def resume_main(self):
        if not self.turns.active:
            return False
        self.begin_child_wait()
        self.stream.follow_turn(self.turns.active)
        # Only a selected start can open a generation that might read
        # child results. Draining siblings leaves the verdict boundary intact.
        self.done = False
        return True

    def finish(self):
        # Reuse the named worker's existing turn budget for the one follow-up.
        from .turn import DEFAULT_TURN_TIMEOUT_S

        wait = self.wait
        initial = self.answer()
        if self.main_verdict() is None:
            # Before a stop can skip the wait: what ended inside the answered
            # turn is not unread.
            self.subs.main_answered()
        try:
            self.check_stop()
            # The finite reply buffer belongs to the stream even when no
            # child remains to keep the shared idle pump running.
            if self.main_verdict() is None:
                self.begin_child_wait()
            if self.turns.awaiting_reply:
                self.pump(None, self.on_event)
            await_main_and_sub_agents(
                self, self, {"threadId": self.stream.thread_id},
                DEFAULT_TURN_TIMEOUT_S, None, wait, resume_main=self.resume_main)
        except WaitStopped as exc:
            self.sub_agents.failure = TurnFailure(str(exc))
        finally:
            self.settling = True
            try:
                if self.stopped:
                    try:
                        self.interrupt_follow_up()
                    finally:
                        self.restore_answer(initial)
            finally:
                settle_sub_agents(self, self, wait)
        account = self.sub_agents.under_answer(self.text, None) or self.sub_agents.block
        if account and (self.sub_agents.late or self.sub_agents.note):
            self.events.append({"type": wire.ITEM_COMPLETED, "item": {
                "type": wire.AGENT_MESSAGE, "text": account}})
        if self.terminal is not None:
            if wire.event_type(self.terminal) == wire.TURN_COMPLETED:
                usage = self.stream.aggregate_usage()
                if usage:
                    self.terminal["usage"] = usage
            self.events.append(self.terminal)
        return self.events
