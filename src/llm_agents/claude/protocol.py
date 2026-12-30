"""Claude print/SDK transport, independent of the worker registry.

The CLI can emit several results before EOF. Process exit 0 alone is insufficient:
budget/turn limits and API failures can arrive as result.is_error. Conversely,
a successful result followed by a failing process is retained but not reported
as a successful turn. Never expose assistant/thinking/tool events as answers.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Callable
import uuid

from functools import partial

from llm_loop import procend

from .. import host_policy
from ..answer_contract import REVIEWER_BRIEFING, reports_usage_limit
from ..child_job import ChildJob
from ..gitlib import git
from .denials import Denials, LITERAL_SEARCH
from .review_git import EXPERIMENT, SNAPSHOT_READS

# Outside a work tree `git` answers non-zero, and that is an answer here (the
# cwd stands in), not a failure to report — so the returncode is read rather
# than raised on.
git = partial(git, check=False)


def invocation_root() -> Path:
    """The Git worktree containing the cwd, or the cwd itself."""
    try:
        result = git(["rev-parse", "--show-toplevel"])
        if result.returncode == 0:
            return Path(result.stdout.strip()).resolve()
    except OSError:
        pass
    return Path.cwd().resolve()

from .context import ContextTracker


REVIEW_TOOLS = "Read,Glob,Grep,Bash"
REVIEW_GRANTS = ("Read", "Glob", "Grep", "Bash(git *)")


class ReviewUnavailable(RuntimeError):
    """The review profile cannot start: no host names its gate hook."""


def review_profile() -> host_policy.ReviewProfile:
    """The host's review profile, or `ReviewUnavailable` naming why there is
    none: without the host's gate hook a review would run with only Claude's
    own classifier, which is not what this profile promises."""
    profile = host_policy.active().review
    if profile is None:
        raise ReviewUnavailable(
            "the review profile needs the host's gate hook (HostPolicy.review) "
            "and this run has none; run through an entry point whose host policy "
            "sets HostPolicy.review, or spawn a new agent with --profile configured "
            "to work under the local permission rules and hooks without the "
            "reviewer briefing")
    return profile


def review_instructions() -> str:
    """The read-only role, checkout guidance and shared review contract."""
    profile = host_policy.active().review
    note = profile.note if profile else ""
    submodule = profile.submodule if profile else ""
    return (
        "You are a delegated code reviewer. Read the exact hashes the caller gives. "
        "Use Read, Glob, Grep or one read-only Git command per Bash call, "
        "e.g. `git diff --no-textconv A B`, `git ls-tree HASH PATH`. "
        f"{LITERAL_SEARCH} No pipes, redirects or temporary files. "
        f"{SNAPSHOT_READS} "
        + (f"Inspect the submodule with `git -C {submodule} show HASH`. " if submodule else "")
        + (note + " " if note else "") +
        "Do not edit files, commit, push, or delegate further. "
        "Distinguish confirmed defects from plausible risks, and state "
        "which checks were actually run. Do not run tests, builds or "
        "scripts: report a gate the task asks you to run as not run. "
        f"{EXPERIMENT}\n" + REVIEWER_BRIEFING
    )


def _root() -> Path:
    """The host root (`host_policy.installed`), else the caller's checkout."""
    return host_policy.root() or invocation_root()


def review_settings() -> str:
    """Reuse the project's compiled gate without its broad Bash permissions."""
    profile = review_profile()
    project = json.loads((_root() / profile.settings).read_text(encoding="utf-8"))
    command_text = f'"$CLAUDE_PROJECT_DIR/{profile.gate}/hooks/ask_user_gate.exe"'
    expected = {"matcher": "Bash|PowerShell|Monitor", "hooks": [
        {"type": "command", "command": command_text}]}
    # A project setting also grants unrestricted Bash. Copy only the known
    # deny-only hook; fail if its entry changes rather than importing grants.
    if expected not in project["hooks"]["PreToolUse"]:
        raise ValueError("Project settings no longer contain the compiled ask_user_gate hook")
    # CLAUDE_PROJECT_DIR follows the child cwd, which may be another worktree.
    # Bind the hook to the executable verified by verify_review_gate().
    expected["hooks"][0]["command"] = f'"{review_gate_path().as_posix()}"'
    script = Path(__file__).resolve().with_name("review_git.py")
    command = f'"{Path(sys.executable).as_posix()}" -I "{script.as_posix()}"'
    review = {"matcher": "Bash", "hooks": [{"type": "command", "command": command}]}
    return json.dumps({"hooks": {"PreToolUse": [expected, review]}})


def review_gate_path() -> Path:
    return _root() / review_profile().gate / "hooks" / "ask_user_gate.exe"


# PowerShell also ends single-quoted strings at smart apostrophes. Mirror
# llm_loop.cmdline._PS_SINGLE_QUOTES without loading the loop's CLI spec.
_PS_QUOTE_ESCAPES = str.maketrans({ch: ch * 2 for ch in "'\u2018\u2019\u201a\u201b"})


def shell_quote(value: str) -> str:
    if os.name == "nt":
        return "'" + value.translate(_PS_QUOTE_ESCAPES) + "'"
    return shlex.quote(value)


def verify_review_gate() -> None:
    """Fail before Claude starts if its configured gate cannot run; without
    a host, `ReviewUnavailable` (`review_profile`)."""
    gate_root = _root() / review_profile().gate
    gate = review_gate_path()
    build = shell_quote((gate_root / "cpp" / "build.py").as_posix())
    if not gate.is_file():
        raise FileNotFoundError(f"Review gate is missing: {gate}; build it with "
                                f"python {build}")
    cpp = gate_root / "cpp"
    sources = [gate_root / "hooks" / "ask_user_gate.py"]
    # Keep the compiled-source set aligned with parity_check.newer_sources.
    sources.extend(path for path in cpp.iterdir() if path.suffix in {".cpp", ".inc", ".h", ".hpp"})
    sources.extend(path for path in (cpp / "third_party").rglob("*") if path.is_file())
    if any(source.stat().st_mtime > gate.stat().st_mtime for source in sources):
        raise RuntimeError(f"Review gate is older than its source: {gate}; rebuild it with "
                           f"python {build}")


def command(agent: dict, resume: bool) -> list[str]:
    """Review is a tool permission policy, not an OS filesystem sandbox.

    Ignore ambient permission grants and MCP servers for this profile; a broad
    user Bash allow rule would otherwise silently widen the review policy.
    Claude's built-in read-only command classification also remains active.
    Authentication is still loaded by the CLI (do not use --bare with OAuth).

    `configured` adds nothing: the settings of its cwd and user decide, and
    dontAsk refuses what would need approval. Claude's built-in read-only
    access still works. The role is the prompt's to state.
    """
    executable = shutil.which("claude")
    if not executable:
        raise FileNotFoundError("claude executable not found on PATH")
    opts = agent["options"]
    argv = [executable, "-p", "--input-format", "stream-json",
            "--output-format", "stream-json", "--verbose",
            "--permission-mode", "dontAsk", "--permission-prompts", "none",
            "--resume" if resume else "--session-id", agent["session_id"]]
    if opts.get("model"):
        argv += ["--model", opts["model"]]
    if opts.get("effort"):
        argv += ["--effort", opts["effort"]]
    if opts.get("profile", "review") == "review":
        argv += ["--tools", REVIEW_TOOLS, "--allowedTools",
                 *REVIEW_GRANTS,
                 "--setting-sources", "", "--settings", review_settings(),
                 "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
                 "--disable-slash-commands", "--append-system-prompt", review_instructions()]
    return argv


def child_environment(*, review: bool = False) -> dict[str, str]:
    env = os.environ.copy()
    # A delegated process is a separate session, even when its caller is Claude.
    env.pop("CLAUDECODE", None)
    env.pop("CLAUDE_CODE_ENTRYPOINT", None)
    env.pop("CLAUDE_AGENT_REVIEW_GATE", None)
    if review:
        # The compiled gate suppresses an interactive escape hint in dontAsk.
        env["CLAUDE_AGENT_REVIEW_GATE"] = "1"
    env.update(PYTHONIOENCODING="utf-8", PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    return env


# Whether the CLI child leads a session of its own, ended by `killpg`
# (`_start_child`, `_end_child`).
_LEADS_SESSION = os.name != "nt" and not procend.POSIX_GROUPS


def _start_child(argv, launch: procend.Launch, **options):
    """Start the CLI child: `(proc, job)`.

    Windows: in a `ChildJob`, off the console (CREATE_NO_WINDOW). POSIX:
    `procend.start_tree`'s kept process group, which ends the tree by the
    keeper's membership — the leader may be reaped any number of times
    first (`run_turn` polls it) — and on this process's death. It used to
    lead a session of its own (`start_new_session`) for a `killpg` by the
    leader's pid, which named a group that the leader's reaping had already
    released. The kept group is off the terminal's foreground group the same
    way, and the worker runs in its own session anyway (`worker.launch`).
    A Python without kept groups (`procend.POSIX_GROUPS`, before 3.11) keeps
    the old session start (`_LEADS_SESSION`) and its `killpg`, with that race
    (`_end_child`). `launch` is the caller's hold on a POSIX child whatever
    interrupts this call, its return included."""
    if os.name == "nt":
        job = ChildJob()
        return (job.start(argv, creationflags=subprocess.CREATE_NO_WINDOW, **options),
                job)
    if _LEADS_SESSION:
        options["start_new_session"] = True
    return procend.start_tree(argv, launch=launch, **options), None


def _end_child(proc: subprocess.Popen) -> None:
    """End the CLI child owned by this live Popen, never a persisted PID:
    bounded and never raising (`finally` blocks call it), safe to call
    again. An owned tree (`procend.start_tree`) is ended by identity — a tool
    holding stdout after its leader exited included — through
    `procend.end_unless_exited`. On Windows the job object (`ChildJob`)
    ends the descendants. The pre-3.11 POSIX child leads a session
    (`_LEADS_SESSION`), and `killpg` by its pid reaches the group — but
    only while no process has the leader's pid as its group id afresh, which
    an earlier reaping of the leader no longer guarantees."""
    if _LEADS_SESSION:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass  # the group is gone, or was never ours to signal
    procend.end_unless_exited(proc)


RATE_LIMIT_EVENT = "rate_limit_event"


def week_used_percent(event: dict) -> tuple[float | None, str]:
    """The account's weekly utilisation in percent from a `rate_limit_event`,
    or (None, why) when the event does not carry it.

    The CLI writes one such event per turn, near its start (6 of 6 sampled
    turns in `.claude-agents/`, 2026-11-06), shaped
    `{"rate_limit_info": {..., "unifiedWindows": {"seven_day":
    {"utilization": 0.18, "resetsAt": 1794402000, "status": "allowed"}}}}`.
    `utilization` is a FRACTION there (0.81 stood beside
    `"surpassedThreshold": 0.75`), unlike the percent of `/api/oauth/usage`.

    Read off the stream rather than from that endpoint (`llm_loop.usage`):
    the stream is parsed anyway, needs no OAuth token, and puts no request on
    the agent's start path. Undocumented, so a missing field is a `why`, not
    an error — `agent_counter.Beacon` turns it into one log line.
    """
    info = event.get("rate_limit_info")
    windows = info.get("unifiedWindows") if isinstance(info, dict) else None
    week = windows.get("seven_day") if isinstance(windows, dict) else None
    used = week.get("utilization") if isinstance(week, dict) else None
    if isinstance(used, (int, float)) and not isinstance(used, bool):
        return float(used) * 100.0, ""
    return None, f"{RATE_LIMIT_EVENT} without unifiedWindows.seven_day.utilization"


def add_usage(first: dict, followed: dict) -> dict:
    """Two results' `result.usage`, summed; either one missing makes it `{}`.

    Usage resets even within a single invocation (measured 2026-12-18:
    18291 then 547 output tokens), while total_cost_usd is cumulative.
    Nested counters recurse, lists (`iterations`) concatenate, labels
    (`service_tier`, `speed`) keep the later result's. A missing measurement
    stays missing rather than passing one result off as the total.
    """
    if not first or not followed:
        return {}
    merged = dict(followed)
    for key, value in first.items():
        other = followed.get(key)
        if key not in followed:
            merged[key] = value
        elif isinstance(value, dict) and isinstance(other, dict):
            merged[key] = add_usage(value, other)
        elif isinstance(value, list) and isinstance(other, list):
            merged[key] = [*value, *other]
        elif all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (value, other)):
            merged[key] = value + other
    return merged


def _result_error(result: dict) -> str:
    if not result.get("is_error") and result.get("subtype") == "success":
        return ""
    text = result.get("result")
    reason = str(result.get("errors") or text or result.get("subtype") or "Unknown Claude error")
    # A generic errors list can hide the provider's actual refusal in result.
    if not reports_usage_limit(reason) and reports_usage_limit(str(text or "")):
        reason += " (usage limit reached)"
    return reason


def run_turn(agent: dict, turn: dict, directory: Path,
             cancelled: Callable[[], bool], *,
             on_session: Callable[[str], None] | None = None,
             on_context: Callable[[dict], None] | None = None,
             on_week_used: Callable[[float | None, str], None] | None = None,
             deadline: float | None = None) -> dict:
    """`deadline` is an absolute `time.monotonic()` bound for a caller that
    spends one logical turn on several invocations (the worker's follow-up):
    the later call gets what is left of `turn_timeout`, not a fresh one.
    Omitted, the bound is `turn_timeout` from this call's start.

    `on_week_used(percent, why)` receives each `rate_limit_event`'s weekly
    figure (`week_used_percent`), for the on-screen counter."""
    directory.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    result = None
    usage = {}
    result_errors: list[str] = []
    answer_parts: list[str] = []
    failure = ""
    status = "failed"
    session_id = ""
    proc = None
    reader = None
    writer = None
    write_errors = []
    job = None
    launch = procend.Launch()
    events: queue.Queue = queue.Queue()
    context = ContextTracker(agent.get("context"))
    denials = Denials()
    opts = agent["options"]
    timeout = opts.get("turn_timeout")  # No model deadline unless requested.
    if deadline is None and timeout:
        deadline = started + timeout
    with (directory / "events.jsonl").open("w", encoding="utf-8") as log, \
            (directory / "stderr.log").open("w", encoding="utf-8") as stderr:
        try:
            if opts.get("profile", "review") == "review":
                verify_review_gate()
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(f"Turn exceeded caller deadline ({timeout or 0:g}s)")
            argv = command(agent, turn["resume"])
            env = child_environment(review=opts.get("profile", "review") == "review")
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(f"Turn exceeded caller deadline ({timeout or 0:g}s)")
            proc, job = _start_child(
                argv, launch, cwd=agent["cwd"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
                env=env)

            def read_stream():
                try:
                    for line in proc.stdout:
                        log.write(line)
                        log.flush()
                        events.put(line)
                finally:
                    events.put(None)

            reader = threading.Thread(target=read_stream, daemon=True)
            reader.start()
            envelope = {"type": "user", "uuid": str(uuid.uuid4()),
                        "session_id": agent["session_id"], "parent_tool_use_id": None,
                        "message": {"role": "user", "content": turn["prompt"]}}
            def write_message():
                try:
                    proc.stdin.write(json.dumps(envelope, ensure_ascii=False) + "\n")
                    proc.stdin.close()
                except (OSError, ValueError) as exc:
                    write_errors.append(exc)

            # A brief can exceed pipe capacity while Claude is still starting.
            # Keep cancellation/deadline polling independent of stdin draining.
            writer = threading.Thread(target=write_message, daemon=True)
            writer.start()
            eof = False
            reaped_descendants = False
            while not eof or proc.poll() is None:
                if proc.poll() is not None and not reaped_descendants:
                    # A finished CLI can leave a tool holding stdout open.
                    # Release descendants before waiting for the reader's EOF,
                    # otherwise the default unlimited turn never completes.
                    _end_child(proc)
                    if job:
                        job.close()
                    reaped_descendants = True
                if cancelled():
                    status, failure = "interrupted", "Interrupted by caller"
                    break
                if deadline is not None and time.monotonic() >= deadline:
                    failure = f"Turn exceeded caller deadline ({timeout or 0:g}s)"
                    break
                if write_errors:
                    failure = f"Could not deliver message: {write_errors[0]}"
                    break
                try:
                    wait = 0.1 if deadline is None else min(0.1, max(0, deadline - time.monotonic()))
                    line = events.get(timeout=wait)
                except queue.Empty:
                    continue
                if line is None:
                    eof = True
                    continue
                try:
                    event = json.loads(line)
                except (ValueError, TypeError):
                    continue  # Preserve diagnostics in the raw log.
                if not isinstance(event, dict):
                    continue
                denials.observe(event)
                snapshot = context.observe(event)
                if snapshot is not None and on_context:
                    on_context(snapshot)
                if on_week_used and event.get("type") == RATE_LIMIT_EVENT:
                    on_week_used(*week_used_percent(event))
                if event.get("session_id") and event["session_id"] != session_id:
                    session_id = event["session_id"]
                    if on_session:
                        on_session(session_id)
                if event.get("type") == "result":
                    # Background tools can prompt another answer in the same
                    # invocation. Keep reading even after a provider error.
                    counters = event.get("usage", {})
                    usage = counters if result is None else add_usage(usage, counters)
                    result = event
                    reason = _result_error(result)
                    part = result.get("result")
                    if reason:
                        result_errors.append(reason)
                    elif isinstance(part, str) and part:
                        answer_parts.append(part)
            if not failure:
                code = proc.wait()
                if result is None:
                    failure = f"Claude exited {code} without a result event; see stderr.log"
                elif code:
                    failure = f"Claude returned a result but exited {code}; see stderr.log"
                elif not result_errors:
                    status = "completed"
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"
        finally:
            proc = proc or launch.proc  # interrupted on its way here
            if proc is not None:
                _end_child(proc)
                launch.end()  # a tree the start did not get to tie to `proc`
                if job:
                    job.close()
                if writer:
                    writer.join()
                if reader:
                    reader.join()
                for stream in (proc.stdin, proc.stdout):
                    if stream and not stream.closed:
                        stream.close()
            else:
                launch.end()
    if result_errors:
        failure = "\n".join(filter(None, [failure, *result_errors]))
    answer = "\n\n".join(answer_parts) if answer_parts else (result or {}).get("result", "")
    outcome = {"status": status, "answer": answer,
               "error": failure, "session_id": session_id,
               "duration_s": round(time.monotonic() - started, 3),
               "usage": usage,
               "total_cost_usd": (result or {}).get("total_cost_usd"),
               "permission_denials": denials.finish(result or {}),
               "context": context.snapshot(),
               "log_dir": str(directory)}
    save_outcome(directory, outcome)
    return outcome


def save_outcome(directory: Path, outcome: dict) -> None:
    """A turn's artifacts in its log directory: `result.json` and `answer.md`."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "result.json").write_text(
        json.dumps(outcome, ensure_ascii=False, indent=2), encoding="utf-8")
    (directory / "answer.md").write_text(outcome.get("answer") or "", encoding="utf-8")
