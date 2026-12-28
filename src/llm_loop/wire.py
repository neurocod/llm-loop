"""The provider stream-json vocabulary, written once.

Both runners parse the SAME stream. The sequential one renders it live into a
terminal (`streamrender`), the parallel one renders one atomic line per key
event so N workers can print at once (`parallel.run_job`), and two more modules
touch the same wire from the edges: `operator.user_message_line` WRITES a user
message onto it, and `usage.rate_limit_event_from` reads one event's payload out
of it. The SHAPES of the printed lines were made common long ago
(`compactline`), but the dispatch and the key names were not — measured
2026-08-24 over both renderer bodies, 32 of the wire's literals were spelled in
`cyclecore` and in `parallel` both, `agent_message` and `total_cost_usd` and
`cached_input_tokens` among them. A new field of the stream therefore had to be
added in two places, and nothing said so: the second renderer simply went on
printing what it had always printed.

So the words live here and nowhere else, and `tests/test_wire_vocabulary.py`
keeps that true by reading THIS module's own `VOCABULARY` and failing on any
package module that spells one of them itself.

Two kinds of name are declared, and the difference is not stylistic:

  * a CONSTANT for every value the stream is dispatched ON — event types, item
    types, block types, the subtypes. Those are the words a reader greps for;
  * a FUNCTION for every field the stream is read THROUGH. The key names behind
    them ("message", "content", "text", "usage", …) are ordinary English, so
    they are deliberately NOT constants — policing `"text"` package-wide would
    report a dozen innocent strings. Kept inside these bodies they exist once
    anyway, which is the property that matters.

What is NOT here: the tool-INPUT schema (`Bash`'s `command`, `Grep`'s `path`,
…). That is a layer deeper — the tools' own vocabulary rather than the
stream's — and it already lives in one place, `compactline.describe_tool`.
"""

import json
from typing import Any, Optional, Union

from . import compactline

# --- Claude stream-json: event types --------------------------------------
SYSTEM = "system"
SUBTYPE_INIT = "init"
ASSISTANT = "assistant"
USER = "user"
RESULT = "result"
STREAM_EVENT = "stream_event"
MESSAGE_START = "message_start"
RATE_LIMIT_EVENT = "rate_limit_event"
SUBTYPE_SUCCESS = "success"

# --- Claude stream-json: content-block types ------------------------------
BLOCK_TEXT = "text"
BLOCK_TOOL_USE = "tool_use"
BLOCK_TOOL_RESULT = "tool_result"
BLOCK_IS_ERROR = "is_error"

# --- Claude stream-json: the partial-message deltas -----------------------
CONTENT_BLOCK_START = "content_block_start"
CONTENT_BLOCK_DELTA = "content_block_delta"
CONTENT_BLOCK_STOP = "content_block_stop"
TEXT_DELTA = "text_delta"

# --- Claude stream-json: the result event's figures -----------------------
TOTAL_COST_USD = "total_cost_usd"
DURATION_MS = "duration_ms"

# --- Codex events normalized from app-server -------------
THREAD_STARTED = "thread.started"
ITEM_STARTED = "item.started"
ITEM_COMPLETED = "item.completed"
TURN_COMPLETED = "turn.completed"
TURN_FAILED = "turn.failed"
TOKEN_USAGE_UPDATED = "thread.token_usage.updated"
ERROR = "error"

# --- Codex: item types ----------------------------------------------------
AGENT_MESSAGE = "agent_message"
COMMAND_EXECUTION = "command_execution"
FILE_CHANGE = "file_change"
USER_MESSAGE = "user_message"

# --- Codex app-server JSON-RPC methods and item types ---------------------
APP_INITIALIZE = "initialize"
APP_INITIALIZED = "initialized"
APP_THREAD_START = "thread/start"
APP_THREAD_STARTED = "thread/started"
APP_TURN_START = "turn/start"
APP_TURN_STARTED = "turn/started"
APP_TURN_STEER = "turn/steer"
APP_ITEM_STARTED = "item/started"
APP_ITEM_COMPLETED = "item/completed"
APP_TURN_COMPLETED = "turn/completed"
APP_TOKEN_USAGE_UPDATED = "thread/tokenUsage/updated"
APP_RATE_LIMITS_READ = "account/rateLimits/read"
APP_ERROR = "error"
APP_AGENT_MESSAGE = "agentMessage"
APP_COMMAND_EXECUTION = "commandExecution"
APP_FILE_CHANGE = "fileChange"
APP_USER_MESSAGE = "userMessage"

# --- Codex: the fields worth naming ---------------------------------------
EXIT_CODE = "exit_code"
AGGREGATED_OUTPUT = "aggregated_output"
INPUT_TOKENS = "input_tokens"
CACHED_INPUT_TOKENS = "cached_input_tokens"
OUTPUT_TOKENS = "output_tokens"


# Two of the words above are ordinary English, and two modules that have
# nothing to do with this stream spell them for their own reasons:
# `drivers.StateFileDriver.error_token` is a word looked for in a state FILE; and
# `providers` passes `text=True` to `subprocess.Popen`, which is about decoding a
# pipe. Naming those sites here rather than dropping the two words from the
# guarded set is what keeps another copy of `et == "result"` a violation. The
# gate also fails on an entry that has gone stale, so this cannot quietly turn
# into an amnesty list: an exemption survives only while its module still says
# the word.
SPELLED_ELSEWHERE = {
    "drivers": frozenset({ERROR}),
    "providers": frozenset({BLOCK_TEXT}),
}

# Every word this module owns — the set the gate polices. Derived from the
# module's own globals rather than typed out again: a constant added above joins
# it by existing, which is the only way a list like this stays true.
VOCABULARY = frozenset(
    value for name, value in list(globals().items())
    if name.isupper() and isinstance(value, str)
)


# --- reading one event ----------------------------------------------------

def decode_stream_item(
        item: Union[dict, str]) -> tuple[Optional[dict], Optional[str]]:
    """One item of a provider's stdout as ``(event, line)``.

    Both renderers iterate the same ``dict | str`` stream
    (`providers._CodexEventStream` yields app-server events already decoded,
    every other item is a raw line) and differ only in where a diagnostic
    goes, so the decoding lives here once:

      * ``(event, None)`` — an object that arrived decoded;
      * ``(event, line)`` — a JSON object parsed from ``line`` (newline
        stripped), which raw mode prints back as it arrived;
      * ``(None, line)`` — not an event: not JSON, or JSON that is not an
        object (a scalar or array is CLI diagnostic output too). The caller
        routes ``line`` to its own diagnostic sink;
      * ``(None, None)`` — an empty line, skipped.
    """
    if isinstance(item, dict):
        return item, None
    line = item.rstrip("\n")
    if not line:
        return None, None
    try:
        ev = json.loads(line)
    except json.JSONDecodeError:
        return None, line
    if not isinstance(ev, dict):
        return None, line
    return ev, line


def event_type(ev: dict) -> Optional[str]:
    """The event's own type — the value every dispatch below switches on."""
    return ev.get("type")


def session_model(ev: dict) -> str:
    """The model named by Claude's `system`/`init` event."""
    return ev.get("model", "?")


def result_context_window(ev: dict, model: str) -> Optional[int]:
    """`model`'s context window as a `result` event's `modelUsage` reports it.

    The init event names the model with the CLI's `[1m]` tag when that alias was
    asked for (`claude-opus-5-5[1m]`), while `modelUsage` keys the same model
    bare (`claude-opus-5-5`) — measured 2026-09-22 — so the tag is stripped for
    the second lookup. Canonical matches must agree on capacity; a lone entry
    for a different model can be an auxiliary call and is not our window.
    """
    usage = ev.get("modelUsage")
    if not isinstance(usage, dict) or not usage:
        return None
    base = model.split("[", 1)[0]
    entry = usage.get(model) or usage.get(base)
    if entry is None:
        matches = [row for row in usage.values() if isinstance(row, dict)
                   and row.get("canonicalModel") == base]
        windows = [row.get("contextWindow") for row in matches]
        if windows:
            first = windows[0]
            return (first if type(first) is int and first > 0
                    and all(type(w) is int and w == first for w in windows)
                    else None)
    if entry is None and not model and len(usage) == 1:
        entry = next(iter(usage.values()))
    window = entry.get("contextWindow") if isinstance(entry, dict) else None
    return window if type(window) is int and window > 0 else None


def is_session_start(ev: dict) -> bool:
    """True for the one event that opens a Claude session."""
    return event_type(ev) == SYSTEM and ev.get("subtype") == SUBTYPE_INIT


def is_root_claude_event(ev: dict) -> bool:
    """Subagent usage, init and compaction cannot change the main job's row."""
    return not ev.get("parent_tool_use_id")


def claude_context_compacting(ev: dict) -> bool:
    return event_type(ev) == SYSTEM and (
        ev.get("subtype") == "compact_boundary" or
        (ev.get("subtype") == "status" and ev.get("status") == "compacting"))


def claude_context_usage(ev: dict) -> Optional[tuple]:
    """Latest request's (model, input occupancy), not result billing totals.

    Claude's statusline formula is input + cache creation + cache reads, with
    no output tokens: https://code.claude.com/docs/en/statusline#context-window-fields
    Both message_start and repeated assistant blocks carry this snapshot, so
    callers replace it rather than accumulating it. Missing cache fields are
    zero; an invalid count makes occupancy unknown. Output-only deltas do not
    replace the input reading. Capacity is only reported later in modelUsage.
    """
    kind = event_type(ev)
    message = ev.get("message") if kind == ASSISTANT else None
    if kind == STREAM_EVENT:
        inner = ev.get("event")
        if isinstance(inner, dict) and inner.get("type") == MESSAGE_START:
            message = inner.get("message")
    if not isinstance(message, dict):
        return None
    # CLI-authored error/interruption messages have zero usage but did not
    # make a model request. They must not erase the last real measurement.
    if message.get("model") == "<synthetic>":
        return None
    usage = message.get("usage")
    if not isinstance(usage, dict) or INPUT_TOKENS not in usage:
        return None
    counts = [usage.get(key, 0) for key in (
        INPUT_TOKENS, "cache_creation_input_tokens", "cache_read_input_tokens")]
    tokens = (sum(counts) if all(type(n) is int and n >= 0 for n in counts)
              else None)
    model = message.get("model")
    return model if isinstance(model, str) else "", tokens


# --- assistant / user content blocks --------------------------------------

def message_blocks(ev: dict) -> list:
    """The content blocks of an `assistant` or `user` event.

    `content` is a list of typed blocks on most events, but a bare STRING on a
    `user` event the CLI writes itself — the echo of a note typed into a running
    turn arrives as `{"message": {"content": "…"}}`. Both renderers iterate what
    this returns, and over a string that iteration yields characters, so the
    string is wrapped here into the one text block it means. Anything else
    (None, a number) has no blocks in it.
    """
    content = ev.get("message", {}).get("content", [])
    if isinstance(content, str):
        return [{"type": BLOCK_TEXT, "text": content}]
    if not isinstance(content, list):
        return []
    return [block for block in content if isinstance(block, dict)]


def block_type(block: dict) -> Optional[str]:
    """A content block's type — `text`, `tool_use`, `tool_result`, …"""
    return block.get("type")


def block_text(block: dict) -> str:
    """A text block's text."""
    return block.get("text", "")


def tool_use_name(block: dict) -> str:
    """The tool a `tool_use` block calls."""
    return block.get("name", "?")


def tool_use_input(block: dict) -> dict:
    """A `tool_use` block's arguments (never None — an absent one is empty)."""
    return block.get("input", {}) or {}


def tool_result_failed(block: dict) -> bool:
    """Whether a `tool_result` block reports an error."""
    return bool(block.get(BLOCK_IS_ERROR))


def tool_result_text(block: dict) -> str:
    """A `tool_result` block's content as one string.

    The field is a string on some turns and a list of typed parts on others, and
    both renderers flattened it the same way; the shape is the wire's, so the
    flattening is this module's.
    """
    content = block.get("content", "")
    if isinstance(content, list):
        return "\n".join(part.get(BLOCK_TEXT, "") for part in content
                        if isinstance(part, dict) and BLOCK_TEXT in part)
    return content


# --- the partial-message deltas (Claude, --include-partial-messages) -------

def stream_inner(ev: dict) -> dict:
    """The Anthropic streaming event wrapped inside a `stream_event`."""
    return ev.get("event", {})


def stream_block_index(inner: dict) -> Any:
    """Which content block this delta belongs to."""
    return inner.get("index")


def stream_block_is_text(inner: dict) -> bool:
    """Whether a `content_block_start` opened a TEXT block."""
    return inner.get("content_block", {}).get("type") == BLOCK_TEXT


def stream_text_delta(inner: dict) -> Optional[str]:
    """The text carried by a `content_block_delta`, or None if it carries none.

    None and "" are different answers: a delta of another kind has no text at
    all, while a text delta may legitimately carry an empty string.
    """
    delta = inner.get("delta", {})
    if delta.get("type") != TEXT_DELTA:
        return None
    return delta.get(BLOCK_TEXT, "")


# --- the result event -----------------------------------------------------

def result_cost(ev: dict, default: Any = None) -> Any:
    """The session's running cost total as of this `result`, or `default`.

    A running TOTAL, not this turn's share — see the caller that differences it.
    The default is the caller's for the same reason as `codex_exit_code`'s: the
    parallel runner passes the figure it already has, because a second `result`
    without one must not erase the first.
    """
    return ev.get(TOTAL_COST_USD, default)


def result_duration_ms(ev: dict) -> Optional[float]:
    """This turn's duration in milliseconds (None if absent)."""
    return ev.get(DURATION_MS)


def result_subtype(ev: dict) -> str:
    """How the turn ended, as the wire words it."""
    return ev.get("subtype", ERROR)


def result_failed(ev: dict) -> bool:
    """Whether this `result` reports a failed turn."""
    return ev.get("subtype") != SUBTYPE_SUCCESS or bool(ev.get(BLOCK_IS_ERROR))


# --- Codex ----------------------------------------------------------------

class CodexOutcome:
    """Reduce the root turn's events without treating retries as its verdict.

    A later completion clears earlier error diagnostics (including reconnects),
    but an explicit failed turn and a nonzero process exit remain failures.
    An error with no later completion still fails, including a truncated stream.
    App-server child notifications are filtered before reaching this reducer.
    """

    def __init__(self):
        self._pending_error = False
        self._failed_turn = False
        self._completed = False

    def observe(self, ev: dict) -> None:
        kind = event_type(ev)
        if kind == ERROR:
            self._pending_error = True
        elif kind == TURN_FAILED:
            self._failed_turn = True
        elif kind == TURN_COMPLETED:
            self._pending_error = False
            self._completed = True

    @property
    def failed(self) -> bool:
        return self._failed_turn or self._pending_error

    def exit_code(self, process_rc: int) -> int:
        return process_rc or int(self.failed)

    def describe(self, process_rc: int) -> str:
        if self._failed_turn:
            status = "failed"
        elif self._pending_error:
            status = "error without later completion"
        elif self._completed:
            status = "completed"
        else:
            status = "no terminal event"
        return f"provider outcome: process exit {process_rc}; Codex turn {status}"


def codex_item(ev: dict) -> dict:
    """The item an `item.*` event is about (never None — an absent one is empty)."""
    return ev.get("item") or {}


def codex_item_type(item: dict) -> Optional[str]:
    """What kind of item it is — `agent_message`, `command_execution`, …"""
    return item.get("type")


def codex_thread_id(ev: dict) -> str:
    """The thread a `thread.started` event opened."""
    return ev.get("thread_id") or "?"


def codex_message_text(item: dict) -> str:
    """An `agent_message` item's text."""
    return str(item.get(BLOCK_TEXT) or "")


def codex_user_message_id(item: dict) -> str:
    """The id its sender gave the message (`codex_app_turn_steer`)."""
    return str(item.get("clientId") or "")


def codex_user_message_text(item: dict) -> str:
    """Text replayed by an app-server ``userMessage`` item."""
    return str(item.get(BLOCK_TEXT) or "")


def codex_command(item: dict) -> str:
    """A command summary shared by both runners' outcome lines."""
    name, command = codex_command_tool(item)
    return f"{name}: {command}" if name != "Shell" else command


def codex_command_tool(item: dict) -> tuple[str, str]:
    """The actual shell's display name and command, before width truncation."""
    return compactline.command_tool(str(item.get("command", "")))


def codex_exit_code(item: dict, default: Any = None) -> Any:
    """A finished `command_execution`'s exit code, or `default` if it carried none.

    The two renderers want different absences and both are deliberate: the live
    one asks for None so it can drop the whole "exit N: " prefix, the compact one
    asks for "" so its fixed head keeps an empty slot. Same read, so one place.
    """
    return item.get(EXIT_CODE, default)


def codex_output(item: dict) -> str:
    """A finished `command_execution`'s captured output."""
    return item.get(AGGREGATED_OUTPUT, "")


def codex_changed_paths(item: dict) -> list:
    """The paths a `file_change` item touched."""
    changes = item.get("changes") or []
    return [str(change.get("path")) for change in changes
            if isinstance(change, dict) and change.get("path")]


def codex_token_counts(ev: dict) -> Optional[tuple]:
    """`turn.completed`'s (input, cached, output) token counts, or None.

    None means the turn reported no usage block at all, which both renderers
    treat as "print no token line" — as opposed to a block of zeroes, which is a
    turn that really did use nothing.
    """
    return _codex_counts(ev.get("usage"))


def _codex_counts(usage: Optional[dict]) -> Optional[tuple]:
    if not usage:
        return None
    return (usage.get(INPUT_TOKENS, 0),
            usage.get(CACHED_INPUT_TOKENS, 0),
            usage.get(OUTPUT_TOKENS, 0))


def codex_context_usage(ev: dict) -> Optional[tuple]:
    """Latest request occupancy and reported window, never cumulative billing.

    `last.totalTokens` includes cached input and output; `total.totalTokens`
    sums requests and can exceed the window. Replace the reading even when it
    decreases after compaction. An absent count leaves the row alone. An
    explicitly invalid count clears occupancy, as in the named worker.
    """
    if event_type(ev) != TOKEN_USAGE_UPDATED:
        return None
    usage = ev.get("tokenUsage")
    if not isinstance(usage, dict):
        return None
    last = usage.get("last")
    if not isinstance(last, dict) or "totalTokens" not in last:
        return None
    tokens = last["totalTokens"]
    window = usage.get("modelContextWindow")
    tokens = tokens if type(tokens) is int and tokens >= 0 else None
    window = window if type(window) is int and window > 0 else None
    return tokens, window


def codex_error(ev: dict) -> Any:
    """What an `error` / `turn.failed` event says went wrong.

    Falls back to the event itself, because a provider that fails in a way this
    list does not cover must still print SOMETHING. The two renderers spelled
    this chain differently — the sequential one looked in the item as well, the
    parallel one did not — and the longer chain is the one kept: an item's own
    error is more specific than the whole event dumped as a dict.
    """
    item = codex_item(ev)
    return ev.get("message") or ev.get(ERROR) or item.get(ERROR) or ev


# --- Codex app-server -----------------------------------------------------
# A request builder's `request_id` may be None: `appserver.Connection` then
# numbers the request itself.

def _rpc(method: str, request_id: Optional[int] = None,
         params: Optional[dict] = None) -> dict:
    message = {"method": method}
    if request_id is not None:
        message["id"] = request_id
    if params is not None:
        message["params"] = params
    return message


def codex_app_initialize(request_id: Optional[int]) -> dict:
    return _rpc(APP_INITIALIZE, request_id, {"clientInfo": {
        "name": "llm_loop",
        "title": "llm-loop",
        "version": "1.0.0",
    }})


def codex_app_initialized() -> dict:
    return _rpc(APP_INITIALIZED, params={})


def codex_app_rate_limits_read(request_id: Optional[int]) -> dict:
    return _rpc(APP_RATE_LIMITS_READ, request_id)


def codex_app_thread_start(request_id: Optional[int], project_dir: str,
                           model: str, sandbox_mode: str) -> dict:
    explicit_sandbox = bool(sandbox_mode)
    params = {
        "cwd": project_dir,
        "model": model or None,
        "sandbox": sandbox_mode or "workspace-write",
        # This is the app-server spelling of `exec --approve-for-me`: requests
        # stay enabled, but their reviewer is Codex's automatic reviewer.
        "approvalPolicy": "never" if explicit_sandbox else "on-request",
        "approvalsReviewer": None if explicit_sandbox else "auto_review",
    }
    return _rpc(APP_THREAD_START, request_id, params)


def codex_app_turn_start(request_id: Optional[int], thread_id: str,
                         prompt: str) -> dict:
    return _rpc(APP_TURN_START, request_id, {
        "threadId": thread_id,
        "input": [{"type": BLOCK_TEXT, "text": prompt}],
    })


def codex_app_turn_steer(request_id: Optional[int], thread_id: str,
                         turn_id: str, text: str, message_id: str = "") -> dict:
    return _rpc(APP_TURN_STEER, request_id, {
        "threadId": thread_id,
        "expectedTurnId": turn_id,
        "input": [{"type": BLOCK_TEXT, "text": text}],
        **({"clientUserMessageId": message_id} if message_id else {}),
    })


def codex_rpc_response_id(message: dict) -> Optional[int]:
    value = message.get("id")
    return value if isinstance(value, int) else None


def codex_rpc_result(message: dict) -> dict:
    value = message.get("result")
    return value if isinstance(value, dict) else {}


def codex_rpc_error(message: dict) -> str:
    value = message.get(ERROR)
    if not value:
        return ""
    if isinstance(value, dict):
        return str(value.get("message") or value)
    return str(value)


def codex_app_thread_id(result: dict) -> str:
    thread = result.get("thread") or {}
    return str(thread.get("id") or "")


def codex_app_turn_id(result: dict) -> str:
    turn = result.get("turn") or {}
    return str(turn.get("id") or "")


# --- Codex app-server: the main thread's events, and its sub-agents' -------
#
# One app-server connection reports the work of every sub-agent Codex spawns
# inside a turn (`subAgentActivity` items naming `/root/<name>`), each on its
# own thread, and a child's `turn/completed` is shaped exactly like the main
# thread's. Read as the main thread's, it ends the caller's turn with the
# CHILD's answer: a census of one host's logs on 2026-10-24 found 315
# attempts ended at a child's completion. Every reader of this stream — the
# provider adapter here, and hosts that drive the app-server themselves — tells
# the two apart with these functions, so a new Codex format is fixed once.


def codex_app_params_error(params: object) -> str:
    """Legacy nulls mean absent, including an optional turn next to a
    direct turnId. Other non-objects must not fall back to an empty verdict."""
    if params is None:
        return ""
    if not isinstance(params, dict):
        return "non-object params"
    for field in ("turn", "item", "thread", "tokenUsage"):
        if params.get(field) is not None and not isinstance(params[field], dict):
            return f"non-object {field}"
    usage = params.get("tokenUsage")
    if usage:
        for field in ("total", "last"):
            if usage.get(field) is not None and not isinstance(usage[field], dict):
                return f"non-object tokenUsage.{field}"
    return ""


def codex_app_parse_event_turn(params: object) -> tuple[Optional[str], str]:
    """Resolve the ID and the diagnostic together so log views explain every rejection."""
    issue = codex_app_params_error(params)
    if issue:
        return None, issue
    if not isinstance(params, dict):
        return "", ""
    nested = str((params.get("turn") or {}).get("id") or "")
    direct = str(params.get("turnId") or "")
    if direct and nested and direct != nested:
        return None, "conflicting turn IDs"
    return direct or nested, ""


def codex_app_event_turn(params: object) -> Optional[str]:
    """Return the turn ID, "" if absent, or None for unusable notifications."""
    return codex_app_parse_event_turn(params)[0]


def codex_app_event_thread(message: dict) -> str:
    """The thread a notification declares (``params.threadId``, else the
    ``params.thread.id`` of a ``thread/started``), or "" when it names none."""
    params = message.get("params") or {}
    if not isinstance(params, dict):
        return ""
    thread = params.get("thread")
    declared = params.get("threadId") or (
        thread.get("id") if isinstance(thread, dict) else "")
    return str(declared or "")


def codex_app_from_sub_agent(message: dict, main_thread: str) -> bool:
    """Whether a notification belongs to a sub-agent rather than to the MAIN
    thread — the one ``thread/start`` or ``thread/resume`` answered with, or ""
    for a reader of a log that has not learnt it yet
    (`codex_app_learn_main_thread`).

    A declared thread decides when the main one is known: equal to
    ``main_thread`` it is the main thread's, whatever else the event says (a
    ``rootTurnId`` mark overriding it would leave a main ``turn/completed``
    unread and the turn running out its timeout; no main-thread turn carried a
    foreign root in the logs of 2026-10-27, so this is the safe order, not a
    seen case). Only an
    event that declares no thread, or a reader that does not know the main one
    yet, falls back to the two stateless marks: a turn whose ``rootTurnId`` is
    not its own ``id`` (a child's turn names the main turn there; children of
    older Codex versions carry no ``rootTurnId`` at all, and only the thread
    tells them apart), and a ``thread/started`` with a ``parentThreadId``.

    A notification that declares nothing and has neither mark is the main
    thread's: the account-wide notifications (``account/rateLimits/updated``,
    ``skills/changed``) have that shape, and so do stand-in servers of tests.
    Whether it belongs to the caller's TURN is a separate question
    (`codex_app_in_turn`).
    """
    thread = codex_app_event_thread(message)
    if thread and main_thread:
        return thread != main_thread
    params = message.get("params") or {}
    if not isinstance(params, dict):
        return False
    turn = params.get("turn")
    if isinstance(turn, dict):
        root, own = str(turn.get("rootTurnId") or ""), codex_app_event_turn(params)
        if root and own and root != own:
            return True
    started = params.get("thread")
    return isinstance(started, dict) and bool(started.get("parentThreadId"))


def codex_app_learn_main_thread(message: dict, main: str) -> str:
    """``main`` once known; until then the thread of the first
    ``thread/started`` or ``turn/started`` that is not a sub-agent's.

    This is a fallback for notification logs. On resume an unmarked child
    start can arrive first, so pass the requested thread as soon as known."""
    if main or message.get("method") not in (APP_THREAD_STARTED,
                                             APP_TURN_STARTED):
        return main
    if codex_app_from_sub_agent(message, main):
        return main
    return codex_app_event_thread(message)


def codex_app_in_turn(message: dict, turn_id: str) -> bool:
    """Whether a main-thread notification belongs to the turn ``turn_id``.

    Asked only by a reader that owns exactly ONE turn and ends at its
    completion (the provider stream, `providers._CodexEventStream`): every turn
    id the notification declares must be ``turn_id``, and one must be declared,
    so a ``turn/completed`` of another turn — or one naming none — cannot
    finish the job. ``thread/started`` is the exception, having no turn.

    A reader that follows the main thread across turns it did not start does
    not ask it: Codex resumes the main thread by itself after a sub-agent
    reports, and a host that waits for that continuation reads it as the main
    thread's.
    """
    if message.get("method") == APP_THREAD_STARTED:
        return True
    declared = codex_app_event_turn(message.get("params"))
    return bool(declared) and declared == turn_id


_CODEX_COUNTERS = {"inputTokens": INPUT_TOKENS, "cachedInputTokens": CACHED_INPUT_TOKENS,
                   "outputTokens": OUTPUT_TOKENS}


def codex_app_merge_usage(prior: dict, reading: dict, *, late: bool,
                          floor: Optional[dict] = None) -> Optional[dict]:
    """Reject the entire snapshot if any supplied counter regresses against
    the binding floor or, for late updates, the most recent bill. Replace
    the dictionary so saved bills stay fixed during replay."""
    for key, value in reading.items():
        if (floor and value < floor.get(key, 0)) or (late and value < prior.get(key, 0)):
            return None
    return {**prior, **reading}


def codex_app_total_usage(params: dict, prior: Optional[dict], *, late: bool,
                          sparse: bool = False) -> Optional[dict]:
    """Return {} for no valid counters, None for a rejected snapshot.
    Anonymous children must preserve omissions until their thread is known."""
    total = (params.get("tokenUsage") or {}).get("total")
    if not isinstance(total, dict):
        return {}
    reading = {}
    for field, key in _CODEX_COUNTERS.items():
        value = total.get(field)
        if type(value) is int and value >= 0:
            reading[key] = value
    if not reading or (sparse and not prior):
        return reading
    base = prior or {}
    if not sparse:
        base = {key: base.get(key, 0) for key in _CODEX_COUNTERS.values()}
    return codex_app_merge_usage(base, reading, late=late)


def codex_app_token_usage(message: dict, prior: Optional[dict] = None, *,
                          sparse: bool = False, late: bool = False) -> Optional[dict]:
    """One thread's cumulative token counts so far (``tokenUsage.total``), in
    the normalized loop event shape; None for another notification or a stale snapshot, {}
    for one that carries no total.

    ``total`` and not ``last``: ``last`` is the latest REQUEST alone — what the
    thread occupies in the window (`codex_context_usage`) — while a turn's
    usage is what the turn cost. The main
    thread and each sub-agent report their own totals, so the turn's usage is
    their sum (`codex_app_usage_sum`)."""
    if message.get("method") != APP_TOKEN_USAGE_UPDATED:
        return None
    if codex_app_params_error(message.get("params")):
        return {}
    return codex_app_total_usage(message.get("params") or {}, prior, late=late, sparse=sparse)


def codex_app_usage_sum(readings) -> Optional[dict]:
    """The sum of `codex_app_token_usage` readings (one per thread), or None
    when there are none — a turn that reported no usage prints no token line.

    Summing is right only while a child's ``total`` starts at zero. A child
    forked with the parent's history (MultiAgentV2's default, ``fork_turns``
    "all") is seeded with the parent's last ``TokenCount`` and counts on from
    it — unless the thread is paginated, when the fork drops those events
    (codex rust-v0.164.0: core/src/agent/control/spawn.rs
    ``prepare_forked_history``; seeding in core/src/session/mod.rs, the
    ``InitialHistory::Forked`` arm). ``thread/start`` without ``historyMode``
    makes a non-ephemeral thread paginated (app-server
    request_processors/thread_processor.rs), and `codex_app_thread_start`
    passes neither; measured on a full-history fork: the child's first
    ``total`` equals its own ``last``. Adding ``historyMode: "legacy"`` or
    ``ephemeral`` there would bill the parent's tokens twice."""
    readings = [reading for reading in readings if reading]
    if not readings:
        return None
    return {key: sum(reading.get(key, 0) for reading in readings)
            for key in _CODEX_COUNTERS.values()}


def _codex_app_text(content: Any) -> str:
    if not isinstance(content, list):
        return ""
    return "\n".join(
        str(part.get(BLOCK_TEXT) or "")
        for part in content
        if isinstance(part, dict) and part.get("type") == BLOCK_TEXT
    )


def _codex_app_item(item: Any) -> dict:
    if not isinstance(item, dict):
        return {}
    normalised = dict(item)
    item_type = item.get("type")
    if item_type == APP_AGENT_MESSAGE:
        normalised["type"] = AGENT_MESSAGE
    elif item_type == APP_COMMAND_EXECUTION:
        normalised["type"] = COMMAND_EXECUTION
        normalised[EXIT_CODE] = item.get("exitCode")
        normalised[AGGREGATED_OUTPUT] = item.get("aggregatedOutput") or ""
    elif item_type == APP_FILE_CHANGE:
        normalised["type"] = FILE_CHANGE
    elif item_type == APP_USER_MESSAGE:
        normalised["type"] = USER_MESSAGE
        normalised[BLOCK_TEXT] = _codex_app_text(item.get("content"))
    return normalised


def codex_app_turn_payload(params: dict) -> dict:
    """Legacy completions carry verdict fields directly, even without an ID.
    The caller decides whether the notification belongs to its turn."""
    turn = params.get("turn")
    payload = params if turn is None else turn
    # A malformed snapshot cannot invalidate the verdict or the live stream.
    if "items" in payload and not isinstance(payload["items"], list):
        return {**payload, "items": []}
    return payload


def codex_app_verdict(params: dict, *, prior_error: bool = False, child: bool = False) -> dict:
    turn = codex_app_turn_payload(params)
    # Child reports retain diagnostics alongside an explicit successful
    # status. Reclassifying them as failed can turn a finished child into a cut.
    if child and turn.get("status"):
        return turn
    status = turn.get("status") or "completed"
    if status == "completed" and (prior_error or turn.get(ERROR)):
        status = "failed"
    return {**turn, "status": status}


def codex_app_event(message: dict, usage: Optional[dict] = None) -> Optional[dict]:
    """Translate one app-server notification to the existing Codex event wire.

    Keeping this adapter at the wire boundary lets both renderers and the old
    result parsers continue to consume exactly one provider-neutral Codex shape.
    JSON-RPC responses and notifications with no loop event counterpart
    return ``None``.
    """
    method = message.get("method")
    if codex_app_params_error(message.get("params")):
        return None
    params = message.get("params") or {}
    if method == APP_TOKEN_USAGE_UPDATED:
        return {"type": TOKEN_USAGE_UPDATED,
                "tokenUsage": params.get("tokenUsage")}
    if method == APP_THREAD_STARTED:
        thread = params.get("thread") or {}
        return {"type": THREAD_STARTED,
                "thread_id": str(thread.get("id") or "?")}
    if method in (APP_ITEM_STARTED, APP_ITEM_COMPLETED):
        return {
            "type": ITEM_STARTED if method == APP_ITEM_STARTED else ITEM_COMPLETED,
            "item": _codex_app_item(params.get("item")),
        }
    if method == APP_ERROR:
        error = params.get(ERROR) or {}
        detail = error.get("message") if isinstance(error, dict) else error
        return {"type": ERROR, "message": str(detail or params)}
    if method == APP_TURN_COMPLETED:
        turn = codex_app_verdict(params)
        status = turn.get("status")
        if status != "completed":
            error = turn.get(ERROR) or {}
            detail = error.get("message") if isinstance(error, dict) else error
            return {"type": TURN_FAILED,
                    ERROR: str(detail or status or "turn failed")}
        event = {"type": TURN_COMPLETED}
        if usage:
            event["usage"] = usage
        return event
    return None


# --- writing one event ----------------------------------------------------

def user_message_id(ev: dict) -> str:
    """The id of a `user` event: its sender's, in a replay of `user_message`
    (seen with Claude Code 2.1.356)."""
    return str(ev.get("uuid") or "")


def user_message(text: str, message_id: str = "") -> dict:
    """One `--input-format stream-json` user message, as a dict. `message_id`
    has to be a UUID.

    The WRITE half of the `user` event `message_blocks` reads back: a note typed
    at the console goes out in this shape and the CLI replays it in that one, so
    the two halves are one fact and belong in one file. `operator` serialises it.
    """
    return {
        "type": USER,
        "message": {"role": "user",
                    "content": [{"type": BLOCK_TEXT, "text": text}]},
        **({"uuid": message_id} if message_id else {}),
    }
