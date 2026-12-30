"""Subagent-shaped commands; ordinary output excludes provider transcripts."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import time
from ..status import STATUS_IDLE_LIMIT, STATUS_RECENT_DAYS, status_window

from .. import host_policy
from ..answer_contract import (
    LIMIT_ADVICE, checked_expect, coverage_expect, followed_up_note,
    incomplete_note, reports_usage_limit)

from . import activity, denials, protocol
from .protocol import invocation_root
from .state import Store, UnknownAgent, WorkerTarget, is_busy, registry_deadline
from .worker import entered, entry_point, launch, work

# The model a spawned Claude runs on when `--model` names none (see the flag).
DEFAULT_MODEL = "opus"

# User-requested progress reminder, not a task deadline: long read-only reviews
# may leave the working tree unchanged. The waiter and worker keep running.
WAIT_REMINDER_SECONDS = 30 * 60

# Recovery cadence, not a task timeout: retry once per minute so an abandoned
# running turn cannot strand an unlimited waiter. The worker's OS lock keeps
# retries from starting a second provider while the original worker is alive.
WAIT_RECOVERY_SECONDS = 60
# Allow a third launch attempt, but a stale SQLite owner must not keep
# an unlimited waiter alive through permanent launch failures.
MAX_RECOVERY_FAILURES = 3


def read_message(args) -> str:
    if args.message_file:
        message = Path(args.message_file).read_text(encoding="utf-8-sig")
    elif args.message == "-":
        message = sys.stdin.read()
    else:
        message = args.message or ""
    if not message.strip():
        raise ValueError("Empty prompt. Use --prompt or --prompt-file")
    return message


def expected_answer(profile: str, explicit: str | None, prompt: str) -> str:
    """Resolve `--expect` at the CLI boundary, per turn, from the persisted profile.

    Mirrors `llm_agents.codex.roles.expected_answer`: an explicit flag wins, the
    empty string included; an omitted one takes the review contract's
    `coverage_expect` of THIS turn's message. `configured` is a free-form
    profile with no answer contract, so it expects nothing by default.
    """
    return checked_expect(explicit if explicit is not None else (
        coverage_expect(prompt) if profile == "review" else ""))


def seconds(value: str) -> float:
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("Expected finite non-negative seconds")
    return value


class _ExactParser(argparse.ArgumentParser):
    """A parser, and subparsers (built with the parent's class), that refuse
    abbreviated long options: `spawn w --turn 5` was read as `--turn-timeout
    5`, `--turn` being a flag of `wait`/`result`/`logs` only."""

    def __init__(self, *args, allow_abbrev: bool = False, **kwargs) -> None:
        super().__init__(*args, allow_abbrev=allow_abbrev, **kwargs)


def build_parser() -> argparse.ArgumentParser:
    parser = _ExactParser(description=__doc__, epilog=(
        "spawn returns immediately. send queues a followup in the same Claude "
        "session. wait returns only the final answer; an expired wait leaves "
        "the worker running and exits successfully with pending status. "
        "Use wait --until-done in one background command/session for a final result. "
        "Use --json on commands for structured output. "
        "Exit codes: 0 successful command/completed turn (including expired "
        "wait), 1 failed/interrupted turn or command error, 2 result still pending. "
        "Requires Claude Code 2.1.259 or newer (permission-prompts)."))
    parser.add_argument("--state-dir", type=Path,
                        help="Registry/log root (default CLAUDE_AGENTS_DIR or checkout/.claude-agents)")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, aliases in [("spawn", ["spawn_agent"]),
                          ("send", ["send_message", "followup_task"])]:
        cmd = sub.add_parser(name, aliases=aliases)
        cmd.set_defaults(action=name)
        cmd.add_argument("name")
        message = cmd.add_mutually_exclusive_group(required=True)
        message.add_argument("--prompt", "--message", dest="message", metavar="PROMPT",
                             help="Task text, or '-' for stdin")
        message.add_argument("--prompt-file", "--message-file", dest="message_file",
                             type=Path, metavar="PROMPT_FILE", help="Read the prompt from this file")
        if name == "spawn":
            cmd.add_argument("--cwd", type=Path)
            # opus unless named (operator's choice, 2026-11-03): left to the
            # CLI, 49 of 69 reviews ran on sonnet (the init events kept in
            # .claude-agents/, counted from 2026-10-02 on).
            cmd.add_argument("--model", default=DEFAULT_MODEL,
                             help=f"Default {DEFAULT_MODEL}; name another to override")
            cmd.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"])
            cmd.add_argument("--profile", choices=["review", "configured"], default="review",
                             help="review (default): read-only reviewer with read/git tools. "
                                  "configured: local permission rules and hooks decide what it may "
                                  "do, writing included; there is no interactive prompt, so a request "
                                  "that would need approval is refused, while Claude's built-in "
                                  "read-only access still works. It has no reviewer briefing: to test "
                                  "a review finding, use a separate clone or free worktree as --cwd "
                                  "and state the reviewer role and commit in the prompt")
            cmd.add_argument("--turn-timeout", type=seconds,
                             help="Optional caller deadline per turn; default unlimited, 0 disables")
        cmd.add_argument("--expect", default=None, metavar="REGEX",
                         help="The answer must match this regex (multiline); one that does not "
                              "is followed up once in the same session. Default for the review "
                              "profile: ## Coverage with a line per numbered question of the "
                              "message; none for configured. --expect= (empty) disables it")
        cmd.add_argument("--wait", type=seconds, metavar="SECONDS",
                         help="Wait briefly for this submitted turn before returning")
        cmd.add_argument("--json", action="store_true")
    for name, aliases in [("wait", ["wait_agent"]), ("result", []),
                          ("interrupt", ["interrupt_agent"])]:
        cmd = sub.add_parser(name, aliases=aliases)
        cmd.set_defaults(action=name)
        cmd.add_argument("name")
        if name != "interrupt":
            cmd.add_argument("--turn", type=int, help="Turn returned by spawn/send (default latest)")
        if name == "wait":
            waiting = cmd.add_mutually_exclusive_group()
            waiting.add_argument("--timeout", type=seconds, default=90,
                                 help="Wait window in seconds, not a task deadline (default 90)")
            waiting.add_argument("--until-done", dest="timeout", action="store_const", const=None,
                                 help="Wait without a deadline with reminders every 30 minutes. "
                                      "Repeated launch failures without progress end the wait without "
                                      "cancelling the turn. Use the printed command to resume.")
        cmd.add_argument("--json", action="store_true")
    cmd = sub.add_parser("status", aliases=["list_agents"],
                         help="List recent and active agents and recover abandoned workers")
    cmd.set_defaults(action="status")
    cmd.add_argument("name", nargs="?", help="Look up one agent regardless of age")
    cmd.add_argument("--all", action="store_true", help="Show the full history")
    cmd.add_argument("--days", type=float,
                     help="Show all idle agents updated within N days (0 for all history, "
                          f"text default: newest {STATUS_IDLE_LIMIT} from {STATUS_RECENT_DAYS} days)")
    cmd.add_argument("--running", action="store_true",
                     help="Only queued, running or still owned agents")
    cmd.add_argument("--json", action="store_true",
                     help="Return a JSON array (no age limit unless --days is given)")
    cmd = sub.add_parser("logs")
    cmd.set_defaults(action="logs")
    cmd.add_argument("name")
    cmd.add_argument("--turn", type=int)
    cmd.add_argument("--tail", type=activity.tail_size, metavar="N",
                     help=f"Show up to N recent tool activity summaries (1-{activity.MAX_TAIL})")
    cmd.add_argument("--json", action="store_true")
    cmd = sub.add_parser("_worker")
    cmd.set_defaults(action="_worker")
    cmd.add_argument("name")
    return parser


def brief(agent: dict, store: Store) -> dict:
    result = {key: agent.get(key) for key in
              ("name", "status", "turn", "completed_turn", "session_id", "cwd", "error", "updated", "context")}
    # Stream mtime is cheap and includes thinking/retry activity without reading
    # or exposing those messages. Queued followups may not have a log yet.
    logs = (store.root / agent["name"]).glob("turn-*/events.jsonl")
    try:
        last_event = max((path.stat().st_mtime for path in logs), default=None)
    except OSError:
        # Activity is optional. A disappearing log must not block recovery.
        last_event = None
    result["last_activity_s"] = round(max(0, time.time() - last_event), 1) if last_event else None
    return result


def show_status(store: Store, args) -> int:
    # JSON defaults to full history, including idle agents.
    days, cutoff, sample = status_window(
        now=time.time(), days=0 if args.json and args.days is None else args.days,
        named=bool(args.name), all_history=args.all, running=args.running)
    hidden = idle = 0
    recent = 0

    def active(row):
        # Even an interrupted turn can still have an owner awaiting recovery.
        # Only the worker's OS lock can establish liveness, never the timestamp.
        return row["status"] in {"queued", "running"} or bool(row["owner"])

    def order_key(row):
        updated = row["updated"]
        # Undated idle records fill any remaining slots after dated ones.
        stamp = updated if isinstance(updated, (int, float)) and updated > 0 else 0
        return (not active(row), -stamp)

    def include(row):
        nonlocal hidden, idle, recent
        if active(row):
            return True
        if args.running:
            idle += 1
            return False
        updated = row["updated"]
        # Unknown age alone never excludes a legacy placeholder.
        if (cutoff is not None and isinstance(updated, (int, float))
                and 0 < updated < cutoff):
            hidden += 1
            return False
        if sample:
            recent += 1
            return recent <= STATUS_IDLE_LIMIT
        return True

    if args.name:
        agent = store.get(args.name)
        agents = [agent] if include(agent) else []
    else:
        agents = store.list(include=include, order_key=order_key if sample else None)
    rows = []
    failed = False
    for agent in agents:
        row = brief(agent, store)
        if active(agent):
            try:
                launch(store, agent["name"], cwd=agent["cwd"])
            except OSError as exc:
                row["recovery_error"] = str(exc)
                failed = True
        rows.append(row)
    emit(rows, args.json)
    if not args.json:
        if idle:
            print(f"({idle} idle agent(s) not listed)")
        if recent > STATUS_IDLE_LIMIT:
            print(f"({recent - STATUS_IDLE_LIMIT} more idle agent(s) not listed. "
                  f"Use status --days {days:g} for the full window or status --all for all history.)")
        if hidden:
            print(f"({hidden} agent(s) idle for over {days:g} day(s) not listed. "
                  "Use status --all to see them.)")
    return 1 if failed else 0


def turn_result(store: Store, name: str, turn: int | None = None) -> tuple[dict, WorkerTarget]:
    result, target = store.turn_snapshot(name, turn, include_session=True)
    result.pop("prompt", None)
    return _with_defaults(store, result), target


def _with_defaults(store, result):
    defaults = {"answer": "", "error": "", "duration_s": None,
                "usage": {}, "total_cost_usd": None, "permission_denials": [],
                "context": None, "session_id": None,
                "log_dir": str(store.root / result["name"] / f"turn-{result['turn']:04d}")}
    return defaults | result


def wait_result(store: Store, name: str, turn: int | None, timeout: float | None, *, queued=False) -> dict:
    started = time.monotonic()
    deadline = None if timeout is None else started + timeout
    with registry_deadline(deadline):
        return _wait_result(store, name, turn, started, deadline, queued=queued)


def _wait_and_emit(store, agent, args):
    result = wait_result(store, agent["name"], agent["turn"], args.wait, queued=True)
    return emit_result(store, result, args.json, waiting=True,
                       profile=agent["options"].get("profile", ""))


class _WaitLaunchError(RuntimeError):
    def __init__(self, name, turn, message):
        super().__init__(message)
        self.name = name
        self.turn = turn


class _WaitRecovery:
    def __init__(self):
        self.failures = 0
        self.error = None
        self.busy = False
        self.status = None
        self.activity = {}

    def observe(self, store, result, target):
        # Only inspect logs after launch trouble. Keep a high-water mark so
        # a disappearing stream cannot repeatedly reset the failure limit.
        self.busy = False
        progress = False
        running = target.running_turn
        if running is not None:
            directory = store.root / result["name"]
            prefix = f"turn-{running:04d}"
            logs = [directory / prefix / "events.jsonl"]
            try:
                logs.extend(directory.glob(f"{prefix}-follow-up-*/events.jsonl"))
            except OSError:
                pass
            for log in logs:
                try:
                    info = log.stat()
                except OSError:
                    continue
                # Windows can defer mtime updates until the writer closes.
                stamp, size = self.activity.get(log, (0, 0))
                if info.st_mtime_ns > stamp or info.st_size > size:
                    self.activity[log] = max(stamp, info.st_mtime_ns), max(size, info.st_size)
                    progress = True
        if progress or self.status != result["status"]:
            self.status = result["status"]
            self.failures = 0
            self.error = None


def _recover_wait(store, result, *, target, recovery, unlimited):
    name, turn = result["name"], result["turn"]
    try:
        launch(store, name, cwd=target.cwd)
    except OSError as exc:
        # Probing the worker lock can turn away a starting worker. A recorded
        # owner may be stale, but can also be draining an earlier turn.
        try:
            result, snapshot = turn_result(store, name, turn)
        except sqlite3.OperationalError as busy:
            if not is_busy(busy):
                raise
            snapshot = None
        if result["status"] not in {"queued", "running"}:
            return result
        recovery.observe(store, result, snapshot or target)
        recovery.failures += 1
        failures = recovery.failures
        unowned = snapshot is not None and not snapshot.has_owner and result["status"] == "queued"
        if unowned or failures >= MAX_RECOVERY_FAILURES:
            reason = ("No owner recorded" if unowned else
                      f"Worker state unknown after {failures} consecutive launch failures")
            raise _WaitLaunchError(
                name, turn, f"{name} turn {turn} accepted. Worker launch failed: {exc}. {reason}. "
                f"Do not resubmit. After fixing the launch error, retry: {_wait_command(store.root, name, turn)}"
            ) from exc
        detail = ("Registry busy, owner unknown." if snapshot is None else
                  "The recorded worker may have exited.")
        retry = f" Retrying in {WAIT_RECOVERY_SECONDS}s." if unlimited else ""
        print(f"[claude:{name}] Turn {turn} accepted. Worker launch failed: {exc}; "
              f"waiting continues. {detail}{retry} Fix persistent launch errors. Do not resubmit.",
              file=sys.stderr, flush=True)
        recovery.error = str(exc)
        recovery.busy = snapshot is None
    else:
        recovery.failures = 0
        recovery.error = None
    return result


def _wait_result(store, name, turn, started, deadline, *, queued=False):
    recovery = _WaitRecovery()
    try:
        result, target = turn_result(store, name, turn)
        if not queued and result["status"] in {"queued", "running"}:
            result = _recover_wait(store, result, target=target, recovery=recovery, unlimited=deadline is None)
    except sqlite3.OperationalError as exc:
        # Only a successful create/enqueue proves this exact turn exists.
        if not queued or not is_busy(exc):
            raise
        target = None
        result = _with_defaults(store, {"name": name, "turn": turn, "status": "queued"})
    next_reminder = started + WAIT_REMINDER_SECONDS
    next_recovery = started + WAIT_RECOVERY_SECONDS
    while result["status"] in {"queued", "running"} and (deadline is None or time.monotonic() < deadline):
        time.sleep(1 if deadline is None else min(0.1, max(0, deadline - time.monotonic())))
        try:
            result, target = turn_result(store, name, result["turn"])
            if recovery.failures:
                recovery.observe(store, result, target)
        except sqlite3.OperationalError as exc:
            if not is_busy(exc):
                raise
            # Keep the last known pending result and the same turn number.
            # The ordinary polling cadence and deadline still apply.
            print(f"[claude:{name}] Registry busy during wait: {exc}", file=sys.stderr)
        if deadline is None and result["status"] in {"queued", "running"}:
            now = time.monotonic()
            if now >= next_recovery and target is not None:
                result = _recover_wait(store, result, target=target, recovery=recovery, unlimited=True)
                if result["status"] not in {"queued", "running"}:
                    return result
                next_recovery = now + WAIT_RECOVERY_SECONDS
            if now >= next_reminder:
                print(f"[claude:{name}] Progress reminder: turn {result['turn']} is still "
                      f"{result['status']} after {(now - started) / 60:.0f} minutes of waiting. "
                      "Check recent log activity and task progress; inspect working-tree changes "
                      "if edits are expected. Read-only reviews may leave the tree unchanged. "
                      f"Waiting continues. Logs: {result['log_dir']}", file=sys.stderr, flush=True)
                next_reminder = now + WAIT_REMINDER_SECONDS
    if recovery.error is not None and result["status"] in {"queued", "running"}:
        result["recovery_error"] = recovery.error + (". Registry busy, owner unknown." if recovery.busy else "")
    return result


def result_code(result: dict, *, waiting: bool) -> int:
    if result["status"] in {"queued", "running"}:
        return 0 if waiting else 2
    return 0 if result["status"] == "completed" else 1


def emit_result(store: Store, result: dict, structured: bool, *, waiting: bool, profile=None) -> int:
    # Only a known review profile opts into printing tool arguments and refusal text.
    if profile is None and not structured and result.get("permission_denials"):
        try:
            profile = store.get(result["name"])["options"].get("profile")
        except sqlite3.OperationalError as exc:
            if not is_busy(exc):
                raise
    emit(result, structured, wait_hint=store.root, profile=profile or "")
    # Historical status rows omit the expect pattern needed to interpret follow-up errors.
    if (not structured and result.get("error")
            and reports_usage_limit(result["error"], result.get("expect"))):
        print(LIMIT_ADVICE)
    return result_code(result, waiting=waiting)


def _registry_command(root: Path) -> str:
    # PowerShell needs a call operator before a quoted executable.
    quote = protocol.shell_quote
    launcher = ("& " if os.name == "nt" else "") + quote(sys.executable)
    script = quote(str(entry_point()))
    return f"{launcher} {script} --state-dir {quote(str(root))}"


def _wait_command(root: Path, name: str, turn: int) -> str:
    return f"{_registry_command(root)} wait_agent --turn {turn} --until-done -- {name}"


def emit(value, structured: bool, *, wait_hint: Path | None = None, profile: str = "") -> None:
    if structured:
        print(json.dumps(value, ensure_ascii=False))
        return
    if isinstance(value, list):
        for item in value:
            emit(item, False, profile=profile)
        return
    activity = value.get("last_activity_s")
    suffix = f" · stream active {activity:g}s ago" if activity is not None else ""
    context = value.get("context") or {}
    if context.get("input_tokens") is not None:
        window = context.get("context_window")
        suffix += f" · ctx {context['input_tokens']:,}/{window if window else '?'}"
        if context.get("used_percent") is not None:
            suffix += f" ({context['used_percent']:.1f}%)"
    print(f"[claude:{value['name']}] {value['status']} · turn {value['turn']}{suffix}")
    if "recovery_error" in value:
        print(f"[claude:{value['name']}] Worker recovery failed: {value['recovery_error']}")
    if context.get("warning"):
        print("Warning: context is at least 45% full. Give new large tasks to a "
              "fresh spawn_agent; keep send_message for this task's followups.")
    if value.get("answer"):
        print(value["answer"].rstrip())
    if value.get("follow_ups"):
        print(followed_up_note(value.get("expect"), value["follow_ups"]))
    if value.get("expect_met") is False:
        print(incomplete_note(value.get("expect"), value.get("follow_ups", 0)))
    if value.get("error"):
        print(f"Error: {value['error']}")
    for line in denials.summary(value.get("permission_denials"), profile=profile):
        print(line)
    if value.get("log_dir"):
        print(f"Logs: {value['log_dir']}")
    for directory in value.get("follow_up_log_dirs") or []:
        print(f"Follow-up logs: {directory}")
    for summary in value.get("activity", []):
        print(summary)
    if wait_hint is not None and value["status"] in {"queued", "running"}:
        print(f"Wait once: {_wait_command(wait_hint.resolve(), value['name'], value['turn'])}")
        print("Run this in one background command/session. "
              "If the runner returns a session ID, resume that session instead of starting another wait. "
              "Chat completion notifications depend on the runner, not this CLI.")


# What a call without a host still does (`host_policy.announce_empty`).
EMPTY_STILL = ("the review profile refuses to start (it needs the host's gate "
               "hook), other profiles run unchanged")


def main(argv=None, *, policy=None, root=None, entry=None, review_hint=None) -> int:
    """Optional `review_hint(registry, cwd)` appends recovery advice on gate
    failure. The cwd is the spawn directory, or None for a follow-up.

    A host entry point passes its `policy` and `root`,
    and as `entry` the path `python <entry>` runs it by, which starts the
    detached worker and is what the wait hint prints (default: this
    package's directory); all three hold for this call only
    (`host_policy.installed`, `worker.entered`). Without a policy the call
    runs under `EMPTY` and says so on stderr."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    if policy is not None and root is None:
        raise ValueError("a host policy comes with the host root it names")
    with host_policy.installed(policy or host_policy.EMPTY, root), entered(entry):
        host_policy.announce_empty("claude_agent", EMPTY_STILL)
        return _run(build_parser().parse_args(argv), review_hint)


def _check_profile(profile: str, state: Path, cwd: Path | None, review_hint) -> None:
    """Fail before waiting for input and recheck before writing the queue.

    Gate sources can change while the caller is still writing to stdin.
    """
    if profile != "review":
        return
    try:
        protocol.verify_review_gate()
    except (OSError, RuntimeError) as exc:
        if review_hint is None:
            raise
        raise RuntimeError(f"{exc}{review_hint(state, cwd)}") from exc


def _emit_error(structured, message, **fields) -> int:
    if structured:
        emit({"status": "error", "error": message, **fields}, True)
    else:
        print(f"claude_agent: {message}", file=sys.stderr)
    return 1


def _interrupt_error(store, receipt, structured, failure):
    detail = ("Interrupt request recorded" if receipt.recorded else
              "No queued or running turns to interrupt")
    message = (f"{receipt.name}: {detail}. {failure}\n"
               f"Check status: {_registry_command(store.root)} status -- {receipt.name}")
    return _emit_error(structured, message, name=receipt.name, interrupt_recorded=receipt.recorded)


def _run(args, review_hint=None) -> int:
    try:
        root = args.state_dir or os.environ.get("CLAUDE_AGENTS_DIR")
        invoking = None
        if root:
            state = Path(root).resolve()
        else:
            invoking = invocation_root()
            state = invoking / ".claude-agents"
        if args.action == "spawn":
            cwd = args.cwd.resolve() if args.cwd else (invoking or invocation_root())
            _check_profile(args.profile, state, cwd, review_hint)
        if args.action == "wait":
            started = time.monotonic()
            deadline = None if args.timeout is None else started + args.timeout
            with registry_deadline(deadline):
                store = Store(state)
                result = _wait_result(store, args.name, args.turn, started, deadline)
                return emit_result(store, result, args.json, waiting=True)
        store = Store(state)
        if args.action == "_worker":
            work(store, args.name)
            return 0
        if args.action == "spawn":
            message = read_message(args)
            if not cwd.is_dir():
                raise ValueError(f"Not a directory: {cwd}")
            options = {key: getattr(args, key) for key in
                       ("model", "effort", "profile", "turn_timeout")}
            expected = expected_answer(args.profile, args.expect, message)
            _check_profile(args.profile, state, cwd, review_hint)
            agent = store.create(args.name, str(cwd), options, message, expected)
        elif args.action == "send":
            agent = store.get(args.name)
            profile = agent["options"].get("profile", "review")
            _check_profile(profile, store.root, None, review_hint)
            message = read_message(args)
            expected = expected_answer(profile, args.expect, message)
            _check_profile(profile, store.root, None, review_hint)
            agent = store.enqueue_snapshot(args.name, message, expected)
        if args.action in {"spawn", "send"}:
            # Both writes have committed. An existing worker may already own
            # this turn, and --wait 0 leaves no budget for a registry read.
            name = agent["name"]
            turn = agent["turn"]
            try:
                launch(store, name, cwd=agent["cwd"])
            except OSError as exc:
                message = (f"{name} turn {turn} accepted. Worker launch failed: {exc}\n"
                           f"Do not resubmit. Wait once: {_wait_command(store.root, name, turn)}")
                return _emit_error(args.json, message, accepted=True, name=name, turn=turn)
            if args.wait is not None:
                return _wait_and_emit(store, agent, args)
            value = brief(agent, store)
            # The accepted turn is queued even if an earlier turn is running.
            value["status"] = "queued"
            emit(value, args.json, wait_hint=store.root)
        elif args.action == "status":
            return show_status(store, args)
        elif args.action == "interrupt":
            receipt = store.request_interrupt(args.name)
            # Recover a crashed owner too; active owners observe the flag.
            try:
                launch(store, receipt.name, cwd=receipt.cwd)
            except OSError as exc:
                return _interrupt_error(store, receipt, args.json, f"Worker launch failed: {exc}")
            try:
                agent = store.get(receipt.name)
            except sqlite3.Error as exc:
                return _interrupt_error(store, receipt, args.json, f"Status refresh failed: {exc}")
            value = brief(agent, store)
            if receipt.recorded and agent["owner"] and agent["cancelled"]:
                value["status"] = "interrupt_requested"
            emit(value, args.json)
        elif args.action in {"result", "logs"}:
            result, _ = turn_result(store, args.name, args.turn)
            if args.action != "logs":
                return emit_result(store, result, args.json, waiting=False)
            directory = store.root / result["name"] / f"turn-{result['turn']:04d}"
            metadata = {"name": result["name"], "turn": result["turn"],
                        "status": result["status"], "log_dir": str(directory),
                        "follow_up_log_dirs": result.get("follow_up_log_dirs") or []}
            if args.tail is not None:
                metadata["activity"] = activity.tail(directory, args.tail)
            emit(metadata, args.json)
        return 0
    except (ValueError, KeyError, OSError, RuntimeError, sqlite3.Error) as exc:
        message = str(exc.args[0]) if isinstance(exc, KeyError) else str(exc)
        if isinstance(exc, UnknownAgent):
            message += (f" in {store.root}. For another checkout, pass "
                        "--state-dir <absolute path to the spawn registry> before the command.")
        fields = {}
        if isinstance(exc, _WaitLaunchError):
            fields.update(accepted=True, name=exc.name, turn=exc.turn)
        return _emit_error(getattr(args, "json", False), message, **fields)
