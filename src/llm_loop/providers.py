"""LLM provider adapters used by the shared loop engine.

A run's shape is provider-neutral; this module owns the two parts that are not,
and the second is the larger half:

  * WHAT to run — executable names, non-interactive flags, argv construction,
    and which quota source answers for a provider.
  * THE CHILD PROCESS ITSELF, from `Popen` to the ending owed to it:
    `start_agent_process`, `note_channel`, `ended_on_press`,
    `reap_agent_process`. Whoever starts
    a process owes it an ending, and it is started here — so both runners take
    the whole lifecycle from this module rather than keeping a copy each. That
    is not a preference: the copies had already drifted, in a way that left
    workers unable to end the CLIs they had started (see `note_channel`), and
    the sequential runner aimed its ending at the wrong process on Windows (see
    `ask_agent_process_to_end`).
"""

from contextlib import contextmanager
from dataclasses import dataclass
import os
import shutil
import subprocess
import time
from typing import Iterator, Optional, Protocol

from . import appserver, ctrlc, operator, wire
from .codex_usage import CodexUsageSource
from .operator import user_message_line
from .procend import (Launch, ask_agent_process_to_end, end_after_grace,
                      end_unless_exited, share_tree, start_tree)
from .usage import UsageSource


class AgentCommandLike(Protocol):
    prompt: str
    model: str
    sandbox_mode: str


# Whether a claude iteration is started with its stdin open for more user
# messages (`--input-format stream-json`), which is what lets the console send
# the agent a note mid-iteration. Off, the prompt travels in argv exactly as it
# did before and a note waits for the next iteration instead.
#
# A module-level switch rather than a parameter because it is a property of the
# RUN, and both runners plus every wrapper build their argv through the two
# functions below; the environment variable is the same escape hatch shape as
# LLM_LOOP_STATUSLINE, for a terminal or a CLI build where the transport
# misbehaves.
LIVE_MESSAGES_ENV = "LLM_LOOP_LIVE_MESSAGES"
_LIVE_MESSAGES = os.environ.get(LIVE_MESSAGES_ENV, "1") not in ("0", "false", "no")


def set_live_messages(enabled: bool) -> None:
    """Turn the streaming-input transport on or off for this process."""
    global _LIVE_MESSAGES
    _LIVE_MESSAGES = bool(enabled)


def live_messages_enabled(provider: str) -> bool:
    """Whether `provider`'s process will accept notes while it works.

    Claude uses streaming input; Codex uses app-server's active-turn steering.
    """
    return _LIVE_MESSAGES and provider in ("claude", "codex")


def prompt_on_stdin(provider: str) -> bool:
    """Whether this provider's prompt travels on stdin rather than in argv.

    True for codex always (as an app-server request),
    and for claude whenever the live-message transport is on. Claude's
    `--input-format stream-json` ignores an argv prompt (measured: the session
    did not start until the first stdin message arrived), so its two switches go
    together.
    """
    return provider == "codex" or live_messages_enabled(provider)


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    display_name: str
    executable: str
    supports_usage_limits: bool


PROVIDERS = {
    "claude": ProviderSpec("claude", "Claude Code", "claude", True),
    "codex": ProviderSpec("codex", "Codex CLI", "codex", True),
}
PROVIDER_NAMES = tuple(PROVIDERS)


class _CodexArgv(list):
    """A real app-server argv carrying thread options that are not CLI flags."""

    def __init__(self, values, *, model: str, sandbox_mode: str):
        super().__init__(values)
        self.model = model
        self.sandbox_mode = sandbox_mode


# The bound on a note's acknowledgement (`turn/steer`): the server answers it
# at once while the turn runs, so a longer wait is a turn already ending.
APP_SERVER_RESPONSE_TIMEOUT = 15.0


class _CodexSteerStream:
    """The stdin-like endpoint consumed by ``operator.AgentChannel``."""

    def __init__(self, owner):
        self._owner = owner

    @property
    def closed(self) -> bool:
        return self._owner.input_closed

    def send_user_message(self, text: str, message_id: str = "") -> None:
        self._owner.steer(text, message_id)

    def close(self) -> None:
        self._owner.close_input()


class _CodexEventStream:
    """Turn app-server JSON-RPC notifications into normalized loop events.

    An event is yielded as the decoded ``dict``, not re-serialized: both
    renderers would only parse the line straight back. A line that is not a
    JSON object stays the ``str`` it arrived as, so diagnostics keep the
    renderers' string path. Consumers therefore take ``dict | str`` items.
    """

    def __init__(self, owner, buffered: list):
        from . import statusline
        self._owner = owner
        # Each thread's latest cumulative reading (`wire.codex_app_token_usage`)
        # — the main thread's and every sub-agent's: the turn's usage is their
        # sum, so a review that delegated half its work bills that half too.
        self._usage_by_thread = {}
        self._visible_context = None
        self.progress = lambda event: None
        self.stop_requested = statusline.stream_stop_requested
        from llm_agents.codex.loop_wait import LoopWait
        self._wait = LoopWait(self, buffered=bool(buffered))
        self._buffered = self._before_reply(buffered, self.turn_id)
        self._ending = None

    def _before_reply(self, buffered, turn_id):
        yield from buffered
        if buffered:
            self._wait.turns.finish_request(turn_id)

    def drain_initial(self, before_next, on_event):
        """Consume only the finite startup buffer, including its reply boundary."""
        while True:
            # Settling still needs the next notification if either check fails.
            before_next()
            try:
                item = next(self._buffered)
            except StopIteration:
                return
            if not self._owner.connection.resolve(item):
                on_event(item)

    def __iter__(self):
        return self

    @property
    def thread_id(self):
        return self._owner.thread_id

    @property
    def turn_id(self):
        return self._owner.turn_id

    @property
    def finished(self):
        return self._owner.connection.finished

    def follow_turn(self, turn_id):
        self._owner.turn_id = turn_id

    def request(self, method, params, *, on_event, on_poll):
        return self._owner.connection.request(
            appserver.message(method, params), on_other=on_event, on_poll=on_poll)

    def send_request(self, method, params=None):
        return self._owner.connection.send_request(appserver.message(method, params))

    def next_event(self, deadline):
        if time.monotonic() >= deadline:
            raise TimeoutError("codex app-server event deadline expired")
        item = self.next_item(deadline)
        return None if self._owner.connection.resolve(item) else item

    def aggregate_usage(self):
        return wire.codex_app_usage_sum(self._usage_by_thread.values())

    def next_item(self, deadline=None):
        try:
            return next(self._buffered)
        except StopIteration:
            pass
        connection = self._owner.connection
        try:
            return connection.take(deadline, "turn")
        except appserver.Closed:
            connection.fail_pending("codex app-server closed")
            if deadline is not None:
                raise
            # A server that closed its output alone still waits for this one.
            self._owner.close_input()
            raise StopIteration from None

    def __next__(self):
        if self._ending is not None:
            try:
                return next(self._ending)
            except StopIteration:
                self._owner.close_input()
                raise
        while True:
            message = self.next_item()
            if not isinstance(message, dict):
                return message
            if appserver.response_id(message) is not None:
                # A note's acknowledgement (`steer`), or a stale reply.
                self._owner.connection.resolve(message)
                continue
            event = self._wait.observe(message)
            if self._wait.done:
                self._ending = iter(self._wait.finish())
                return next(self._ending)
            if event is not None:
                return event

    def observe_usage(self, message: dict, *, late: bool = False,
                      visible: bool = False) -> Optional[dict]:
        """Update the thread's bill and return any selected usage event to publish."""
        thread = wire.codex_app_event_thread(message)
        if wire.codex_app_from_sub_agent(message, self.thread_id):
            name = wire.codex_app_event_turn(message.get("params")) or ""
            thread = self._wait.subs.usage_key(thread, name, self._usage_by_thread)
        prior = self._usage_by_thread.get(thread)
        usage = wire.codex_app_token_usage(message, prior)
        if usage is None:
            return None
        if late and usage and prior and any(usage[key] < prior[key] for key in prior):
            return None
        if usage:
            self._usage_by_thread[thread] = usage
        if not visible:
            return None
        # Compaction can change occupancy without advancing billing.
        # Compare only with the last reading shown for the selected turn.
        event = wire.codex_app_event(message)
        context = wire.codex_context_usage(event)
        changed = context is not None and context != self._visible_context
        if changed:
            self._visible_context = context
        if late and not changed and (not usage or usage == prior):
            return None
        return event

    def close(self) -> None:
        """Nothing to close: the connection's pump owns the read end and
        closes it at EOF (`appserver.Connection._pump_stdout`). It also keeps
        the pipe drained, so the child is never left blocked on a write."""


class _CodexAppProcess:
    """Popen-compatible app-server process with a steering channel."""

    def __init__(self, connection: appserver.Connection, buffered: list,
                 thread_id: str, turn_id: str):
        self.connection = connection
        self._proc = connection.proc
        self.thread_id = thread_id
        self.turn_id = turn_id
        self.stdin = _CodexSteerStream(self)
        self.stdout = _CodexEventStream(self, buffered)

    @property
    def input_closed(self) -> bool:
        return self.connection.input_closed

    @property
    def pid(self):
        return self._proc.pid

    @property
    def returncode(self):
        return self._proc.returncode

    def poll(self):
        return self._proc.poll()

    def wait(self, timeout=None):
        return self._proc.wait(timeout=timeout)

    def terminate(self):
        return self._proc.terminate()

    def kill(self):
        return self._proc.kill()

    def steer(self, text: str, message_id: str = "") -> None:
        """Send a note into the running turn; `OSError` when it did not land.

        Sent from the console's thread while the renderer reads: the
        acknowledgement is settled by that reader (`_CodexEventStream`)."""
        connection = self.connection
        try:
            pending = connection.start_request(wire.codex_app_turn_steer(
                None, self.thread_id, self.turn_id, text, message_id))
        except appserver.InputClosed:
            raise OSError("the turn is over") from None
        if not pending.wait(APP_SERVER_RESPONSE_TIMEOUT):
            connection.forget(pending)
            raise OSError("codex app-server did not acknowledge the note")
        if pending.failure:
            raise OSError(pending.failure)

    def close_input(self) -> None:
        self.connection.close_input()
        self.connection.fail_pending("the turn is over")


def _console_isolation() -> dict:
    """Popen options that keep a provider CLI off the runner's console.

    A Windows console's input buffer is ONE queue for every process attached to
    it, and a child inherits the console even when all three of its stdio are
    pipes. `claude.exe` then reads that queue itself: measured 2026-09-30, the
    `m` editor took the first key of a note and every later one went to the
    agent — the key reader alive in its poll, `kbhit()` False, and the console
    shared by exactly the runner, its launcher, its parent shell and
    `claude.exe` (`diaglog.console_snapshot`). CREATE_NO_WINDOW gives the child
    a console of its own, never shown, which its descendants (the tool shells)
    inherit in turn — so nothing it starts writes into our region or reads our
    keys, and a console program among them still has a console to run in
    (DETACHED_PROCESS would leave it none, and it would open a window).

    What it costs: Ctrl+C here no longer reaches the child as a console event.
    It never had to — but only because every turn ends its own tree from the
    press (its job, `procend.start_tree`): its stream is read through
    `ended_on_press`. POSIX needs no option for it: `start_tree` puts the
    child in a process group of its own, off the terminal's foreground
    group, which costs the terminal's Ctrl+C the same way and is paid back
    by the same hook.
    """
    if os.name != "nt":
        return {}
    return {"creationflags": subprocess.CREATE_NO_WINDOW}


class _StartupInterrupted(RuntimeError):
    """The run's Ctrl+C was heard while the app-server was opening the turn."""


def _start_codex_app_server(argv: list, prompt: str, project_dir: str):
    """Open the app-server's thread and turn; return the process streaming it.

    Every startup reply is awaited within `appserver.STARTUP_TIMEOUT_S`
    (`thread/start`: `appserver.THREAD_OPEN_TIMEOUT_S`), and whatever the
    server says meanwhile is kept, in order, for the renderer.

    The run's Ctrl+C raises nothing, so the startup listens for it itself, from
    the moment there is a connection: the press ends the server
    (`ended_on_press`), which frees a blocked write, and is looked for between
    reads as well, since a process outside the server's tree may hold its
    stdout open. The process is then returned already ended, and the runner's
    own `ended_on_press`, which asks for presses made before it, takes the
    interrupt ending. A press between the two is heard there too."""
    options = argv if isinstance(argv, _CodexArgv) else None
    app_argv = [argv[0], "app-server", "--stdio"]
    connection = None
    launch = Launch()  # until `connection` holds it (`appserver.connect`)
    buffered = []
    thread_id = turn_id = ""
    interrupt = ctrlc.current()

    def heed_press() -> None:
        if interrupt.requested:
            raise _StartupInterrupted("interrupted by Ctrl+C")

    def opener(body: dict, timeout: Optional[float] = None) -> dict:
        heed_press()
        return connection.request(
            body, appserver.STARTUP_TIMEOUT_S if timeout is None else timeout,
            on_other=buffered.append, on_poll=heed_press)

    try:
        connection = appserver.connect(
            runtime_argv(app_argv, "codex"), cwd=project_dir,
            merge_stderr=True, owned=True, launch=launch, **_console_isolation())
        with ended_on_press(connection.proc) as startup:
            try:
                opener(wire.codex_app_initialize(None))
                connection.send(wire.codex_app_initialized())
                thread = opener(wire.codex_app_thread_start(
                    None, project_dir,
                    options.model if options is not None else "",
                    options.sandbox_mode if options is not None else "",
                ), appserver.THREAD_OPEN_TIMEOUT_S)
                thread_id = wire.codex_app_thread_id(thread)
                if not thread_id:
                    raise RuntimeError("codex app-server returned no thread id")
                turn = opener(wire.codex_app_turn_start(None, thread_id, prompt))
                from llm_agents.codex.steer import start_reply_id
                turn_id = start_reply_id(turn, thread_id)
                if not turn_id:
                    raise RuntimeError("codex app-server returned no turn id")
            except (OSError, RuntimeError):
                if not startup.pressed:
                    raise
                connection.close()
        process = _CodexAppProcess(connection, buffered, thread_id, turn_id)
        share_tree(process, connection.proc)
        return process
    except BaseException:
        # Not `reap_agent_process`: it closes stdout first, and with the pump
        # inside `readline` that close blocks (`appserver._pump_stdout`).
        for end in (connection.close if connection is not None else None, launch.end):
            try:
                if end is not None:
                    end()
            except KeyboardInterrupt:
                pass
        raise


def provider_spec(name: str) -> ProviderSpec:
    try:
        return PROVIDERS[name]
    except KeyError as exc:
        expected = ", ".join(PROVIDER_NAMES)
        raise ValueError(
            f"Unknown LLM provider {name!r}; expected one of: {expected}"
        ) from exc


def model_selection(value: str, default_provider: str) -> tuple[str, str]:
    """Resolve a state step's provider/model selector.

    A provider alone leaves its CLI's configured model untouched. A slash
    separates the provider from its model (split once, so model IDs may contain
    slashes). Bare model names and an empty string retain the driver's default
    provider for existing wrappers; an explicit provider always wins over it.
    """
    value = value.strip()
    provider, separator, model = value.partition("/")
    if separator:
        provider_spec(provider)
        if not model.strip():
            raise ValueError("Expected a model after the provider slash")
        return provider, model.strip()
    if value in PROVIDERS:
        return value, ""
    provider_spec(default_provider)
    return default_provider, value


def usage_source_for(provider: str):
    """Return the selected provider's quota source."""
    spec = provider_spec(provider)
    if not spec.supports_usage_limits:
        return None
    if provider == "claude":
        return UsageSource()
    if provider == "codex":
        return CodexUsageSource()
    raise NotImplementedError(f"No usage source adapter for {spec.display_name}")


def runtime_argv(argv: list[str], provider: str) -> list[str]:
    """Resolve a provider shim (notably npm's ``codex.cmd`` on Windows)."""
    spec = provider_spec(provider)
    executable = shutil.which(spec.executable) or spec.executable
    return [executable, *argv[1:]]


def start_agent_process(argv: list[str], provider: str, prompt: str,
                        project_dir: str):
    """Start a provider CLI with its provider-specific prompt transport.

    The provider chooses its transport; the live-message switch controls notes:

      * claude with live messages - the prompt is the first JSON line on a stdin
        that STAYS OPEN, so the console can send more user messages while the
        turn runs. A pipe left open that way is a session that never ends, so
        every caller must hand the process to ``note_channel`` below rather than
        arrange the closing itself.
      * claude without them - the prompt sits in argv, stdin is inherited, and
        the process exits on its own when the turn is done.
      * codex - app-server keeps children alive after the main answer and
        accepts active-turn steering when live messages are enabled.

    The returned process's ``stdout`` yields ``str`` lines (JSONL or plain
    diagnostics) for every shape, plus already-decoded ``dict`` events for the
    codex app-server shape; a consumer must accept both item types.

    The child is started by `procend.start_tree`, so its whole tree is ended
    by identity — its job, or its process group's keeper — and within a
    stop budget.

    Everything from the launch on is inside a guard of its own, ending the
    child if the function does not get to return. Both runners wrap their whole
    render loop in `try/finally: reap_agent_process`, but that guard begins
    where THIS function ends — so the few lines below are the one stretch in
    which a live provider has no reaper anywhere, and an exception in them (a
    Ctrl+C, a `ValueError` on a pipe closed under us, a `UnicodeEncodeError`
    from the payload) would orphan the CLI before any caller had a handle to
    reap.

    A CLI that does not read a prompt longer than the pipe blocks its write;
    the run's Ctrl+C frees it, and the process is returned already ended, as
    `_start_codex_app_server` does.
    """
    if provider == "codex":
        return _start_codex_app_server(argv, prompt, project_dir)

    kwargs = {
        "cwd": project_dir,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "bufsize": 1,
        **_console_isolation(),
    }
    on_stdin = prompt_on_stdin(provider)
    if on_stdin:
        kwargs["stdin"] = subprocess.PIPE

    launch = Launch()
    try:
        proc = start_tree(runtime_argv(argv, provider), launch=launch, **kwargs)
        if on_stdin:
            payload = user_message_line(prompt)
            with ended_on_press(proc):
                try:
                    proc.stdin.write(payload)
                    proc.stdin.flush()
                except (BrokenPipeError, OSError):
                    # The CLI may reject its flags before reading stdin. Its
                    # stdout/stderr still carries the useful diagnostic, so let
                    # the renderer show it.
                    pass
    except BaseException:
        # Re-raised, not swallowed: the caller asked for a running CLI and did
        # not get one, so it must hear why. All this guard owes the child is an
        # ending before the news travels.
        try:
            launch.end()
        except KeyboardInterrupt:
            pass
        if launch.proc is not None:
            reap_agent_process(launch.proc)  # its pipe, and a cut-short ending
        raise
    return proc


@contextmanager
def note_channel(proc, provider: str, mailbox: Optional[object] = None,
                 progress=None):
    """The live-note pipe of one process, closed however the caller leaves.

    The other half of `start_agent_process`: it decided to leave stdin open, so
    the same module owns the closing rather than lending the obligation to a
    runner. Both runners had their own copy of this before, and the copies were
    not the same one - the parallel one closed the pipe only when a mailbox
    existed, which `-j 2+` did not have then, so its workers started CLIs they
    could never end (the turn finished in 2.7 s; the call returned when the
    process was killed at 90 s).

    Yields something with `.close()` in every case, including "this run has no
    transport" - so a caller closing at the turn's `result` event needs no
    None-check, and the guard that caused the bug has nowhere to come back.

    The caller must still close before `TurnStream.wait`: waiting on a process whose
    stdin is open is the same hang seen from the other end. The context manager
    covers the paths a caller cannot - an exception, KeyboardInterrupt, a stream
    that ends without ever reporting a result.
    """
    if isinstance(proc, _CodexAppProcess):
        def report(event):
            import json
            from . import diaglog, statusline
            text = json.dumps(event, ensure_ascii=True)
            diaglog.record("codex.sub_agents", text)
            statusline.stream_progress(event["phase"])
            if progress is not None:
                progress(text)
        proc.stdout.progress = report
    if live_messages_enabled(provider) and proc.stdin is not None:
        channel = operator.AgentChannel(proc.stdin, mailbox)
    else:
        channel = operator.NullChannel()
    try:
        yield channel
    finally:
        channel.close()


class TurnStream:
    """A provider's output lines, read until the run's Ctrl+C.

    Iterating stops at the first item read after a press; `pressed` then says
    why, and `wait` answers None, so the runner takes its interrupt ending.
    `proc.stdout` is not touched until the iteration starts, nor at all after a
    press made by then.
    """

    def __init__(self, proc, interrupt: ctrlc.Interrupt) -> None:
        self._proc = proc
        self._interrupt = interrupt

    @property
    def pressed(self) -> bool:
        return self._interrupt.heard

    def __iter__(self) -> Iterator:
        if self.pressed:
            return
        for item in self._proc.stdout:
            if self.pressed:
                return
            yield item

    def wait(self) -> Optional[int]:
        """The CLI's exit code; None for a turn the press cut short.

        For inside the `ended_on_press` block: a CLI may close its stdout and
        stay alive, and then only the press's hook ends this wait. The caller
        closes the note channel first (`note_channel`). A CLI that exits 0 has
        finished its turn, press or no press. One that had failed by itself,
        its output still being read when the press came, also answers None: a
        press during the start hands over a CLI it has already ended
        (`start_agent_process`), so an exit found at the press proves nothing."""
        if self.pressed:
            return None
        returncode = self._proc.wait()
        return None if returncode != 0 and self.pressed else returncode


@contextmanager
def ended_on_press(proc) -> Iterator[TurnStream]:
    """A turn's stream, with the run's Ctrl+C ending the CLI from the press.

    The child is started off the runner's console (`_console_isolation`) and
    never hears Ctrl+C itself, so every caller of `start_agent_process` inside
    a run reads its stream through this, or its child outlives the run: a
    run that gives up joining a worker exits under it, and a daemon thread
    dies without its `finally`. The press's hook runs
    `ask_agent_process_to_end` at once — a press read as a key by the status
    line then ends the stream from the key reader's thread — and a press made
    before the hook went in is asked for once it is in (`Interrupt.on_press`).

    The ask alone is not the ending: a CLI that ignores SIGTERM and prints
    nothing leaves the stream blocked in its read, where neither the press
    nor the runner's own reaping (`reap_agent_process`) is ever reached. So the
    press also arms `procend.end_after_grace`, which kills the tree once
    the grace has passed; the killing closes the stream.

    Opened INSIDE `note_channel`, and kept until the CLI has exited
    (`TurnStream.wait`).
    """
    interrupt = ctrlc.current()
    stream = TurnStream(proc, interrupt)

    def end():
        ask_agent_process_to_end(proc)
        end_after_grace(proc)

    with interrupt.on_press(end, wake=True):
        if stream.pressed:
            end()
        yield stream


def reap_agent_process(proc) -> None:
    """End and collect a provider child whose reader is not coming back.

    Both runners have exactly one reaping exit — `TurnStream.wait`, after the
    stream ends — and every step above it can raise while the CLI runs: the
    console write behind each rendered line, `note_channel`'s close, a decoder
    error on the child's own stream, a Ctrl+C. Without this the exception
    unwinds past that wait and the provider is simply left ALIVE — nothing has
    asked it to stop, and it goes on writing into the same terminal, over the
    output of whatever the run does next.

    Here rather than in either runner because the obligation belongs to whoever
    started the process, and that is `start_agent_process` above: the sequential
    runner used to spell its half as a bare `proc.terminate()` under
    `except KeyboardInterrupt`, which on Windows aims at the shim and leaves
    exactly the child being complained about (see `ask_agent_process_to_end`).

    Safe on a child that has already exited (only the pipe is closed) and
    bounded on every other path: told to end, then killed if it will not be.

    NOTHING HERE MAY RAISE, and that is enforced call by call rather than
    asserted. It runs from a `finally`, so an exception escaping this function
    REPLACES the one being unwound — the `BrokenPipeError` that the whole seam
    exists to survive would reach the caller as a `PermissionError` from the
    reaper, and the guard above it would report the wrong cause. `poll()` and
    `wait()` are guarded against `OSError` for that reason and not a theoretical
    one: on Windows both raise it on a handle the OS has already reclaimed.

    KeyboardInterrupt is caught here too, and only here. Inside a runner
    Ctrl+C raises nothing (`ctrlc`); outside one — an embedder calling
    `streamrender.run_agent_streaming` itself — this runs on the MAIN thread,
    the one Ctrl+C lands on, inside the handler for the first Ctrl+C, and the
    ending it performs can take a few seconds (`procend.REAP_GRACE_S` twice
    over outside a stop budget). A second press during that window would otherwise escape the
    `finally` and replace the first press's interrupt with a traceback — while
    the child it interrupted stays alive, which is precisely what the
    impatient second press was asking to end. So it is absorbed: the caller is
    already leaving, and the press only asks it to leave faster.
    """
    try:
        _reap(proc)
    except KeyboardInterrupt:
        pass


def _reap(proc) -> None:
    """The body of `reap_agent_process`; see there for the no-raise contract."""
    # Before the poll, not after it: the read end is a descriptor the caller
    # would otherwise leak until GC even on the common path (an exception raised
    # while printing the LAST lines, after the CLI has already exited), and a
    # child blocked writing into a pipe nobody will read again cannot act on
    # anything it is told until that pipe is gone.
    if proc.stdout is not None:
        try:
            proc.stdout.close()
        except OSError:
            pass
    try:
        if isinstance(proc, _CodexAppProcess):
            # Its writer waits for the next message until told there is none.
            # Nobody else tells it when a turn without live notes is cut short.
            proc.close_input()
    finally:
        end_unless_exited(proc)


def build_agent_argv(command: AgentCommandLike, provider: str,
                     project_dir: str) -> list[str]:
    """Build one unattended JSONL-producing provider invocation."""
    spec = provider_spec(provider)
    if provider == "claude":
        argv = [spec.executable, "-p"]
        if not live_messages_enabled(provider):
            argv.append(command.prompt)
        if command.model:
            argv += ["--model", command.model]
        argv += [
            "--permission-mode", "acceptEdits",
            "--allowedTools", "Bash Edit Write Read Glob Grep WebFetch WebSearch",
            "--output-format", "stream-json",
            "--verbose",
            "--include-partial-messages",
        ]
        if live_messages_enabled(provider):
            argv += [
                "--input-format", "stream-json",
                # The delivery receipt: every message we write comes back on the
                # event stream, which is how a note reaches the console log and
                # the run record at the moment the agent actually got it, rather
                # than at the moment the console thread wrote to a pipe.
                "--replay-user-messages",
            ]
        return argv

    return _CodexArgv(
        [spec.executable, "app-server", "--stdio"],
        model=command.model,
        sandbox_mode=getattr(command, "sandbox_mode", ""),
    )
