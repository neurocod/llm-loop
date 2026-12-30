"""Join Claude Code's permission decisions to the tool requests they stopped."""
from __future__ import annotations

from collections import Counter
import shlex


LITERAL_SEARCH = (
    "Try a plain fragment without backticks: `git grep -n -F 'word' HASH -- path`. "
    "Preserve `git -C <directory>` if present. Use Grep only in a verified checkout of that revision."
)


CONFIGURED_REFUSAL = (
    "The configured profile follows local permission rules and hooks, with no interactive prompt. "
    "Work within those rules or ask their owner to allow the action. An experiment can run "
    "in a separate clone or free worktree, subject to that copy's own permissions."
)


def _quoted_search(command: str) -> bool:
    if "`" not in command:
        return False
    try:
        words = shlex.split(command)
    except ValueError:
        return False
    if words[:1] != ["git"]:
        return False
    i = 1
    while i < len(words) and words[i].startswith("-C"):
        i += 2 if words[i] == "-C" else 1
    if words[i:i + 1] != ["grep"]:
        return False
    for arg in words[i + 1:]:
        if arg == "--":
            break
        if "`" in arg:
            return True
    return False


def _rows(value):
    if isinstance(value, list):
        yield from (item for item in value if isinstance(item, dict))


def _text(value) -> str:
    return value if isinstance(value, str) else ""


def _reply(content) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(_text(block.get("text")) for block in _rows(content)
                     if block.get("type") == "text")


def _target(name, data) -> dict:
    # A tool input may also contain a whole file, replacement text or credentials.
    field = {"Bash": "command", "PowerShell": "command", "Read": "file_path",
             "Edit": "file_path", "Write": "file_path", "Glob": "path", "Grep": "path",
             "NotebookEdit": "notebook_path"}.get(name)
    value = _text(data.get(field)) if field and isinstance(data, dict) else ""
    return {field: value} if value else {}


def merge_denials(*groups) -> list[dict]:
    """A resumed turn may repeat an earlier decision. Without an ID, two
    identical commands could be separate requests, so preserve both."""
    rows = []
    by_id = {}
    for group in groups:
        for row in _rows(group):
            key = _text(row.get("tool_use_id"))
            if key and key in by_id:
                current = by_id[key]
                for field, value in row.items():
                    if not current.get(field):
                        current[field] = value
            else:
                record = dict(row)
                rows.append(record)
                if key:
                    by_id[key] = record
    return rows


class Denials:
    """The result lists denied calls but can omit a PreToolUse rejection.
    Its advice is in the user tool result. Only permission metadata makes
    such a block a denial: an executed command can also return is_error."""

    def __init__(self):
        self.requests = {}
        self.decisions = []

    def observe(self, event: dict) -> None:
        kind = event.get("type")
        if kind == "system" and event.get("subtype") == "permission_denied":
            self.decisions.append({field: event[field] for field in (
                "tool_use_id", "tool_name", "decision_reason_type", "message") if field in event})
            return
        message = event.get("message")
        if not isinstance(message, dict):
            return
        blocks = _rows(message.get("content"))
        if kind == "assistant":
            for block in blocks:
                key = _text(block.get("id"))
                if key and block.get("type") == "tool_use":
                    name = _text(block.get("name"))
                    self.requests[key] = (name, _target(name, block.get("input")))
        elif kind == "user":
            replies = {_text(block.get("tool_use_id")): _reply(block.get("content"))
                       for block in blocks if block.get("type") == "tool_result"}
            for meta in _rows(event.get("tool_result_meta")):
                if meta.get("non_execution_kind") != "permission-rule":
                    continue
                decision = meta.get("permission_decision")
                decision = decision if isinstance(decision, dict) else {}
                key = _text(meta.get("id"))
                source = decision.get("reason_type") or meta.get("refused_by")
                self.decisions.append({"tool_use_id": key, "decision_reason_type": source,
                                       "message": replies.get(key, "") if key else ""})

    def finish(self, result: dict) -> list[dict]:
        rows = merge_denials(self.decisions, result.get("permission_denials"))
        for row in rows:
            name, target = self.requests.get(_text(row.get("tool_use_id")), ("", {}))
            if name and not row.get("tool_name"):
                row["tool_name"] = name
            if target and not row.get("tool_input"):
                row["tool_input"] = target
        return rows


def _compact(text: str, limit: int) -> str:
    # Hook advice often follows the echoed command.
    line = " ".join(text.split())
    if len(line) <= limit:
        return line
    half = (limit - 5) // 2
    return f"{line[:half]} ... {line[-half:]}"


def summary(denials, *, profile: str) -> list[str]:
    """Only a known `review` shows details, only a known `configured` its hint.
    Pass "" for an unknown profile."""
    counts: Counter = Counter()
    details = []
    for row in merge_denials(denials):
        source = _compact(_text(row.get("decision_reason_type")), 50) or "unknown"
        if source == "hook":
            source = "PreToolUse"
        counts[source] += 1
        # Configured tools may echo sensitive arguments in the refusal itself.
        if profile != "review":
            continue
        name = _text(row.get("tool_name")) or "unknown tool"
        target = _target(name, row.get("tool_input"))
        request = _compact(next(iter(target.values()), "(target unavailable)"), 160)
        reason = _text(row.get("message")) or "reason unavailable"
        # The mode message can end with a long, repeated list of generic
        # instructions. Keep the full message in the structured result.
        if source == "mode":
            reason = reason.partition(" IMPORTANT:")[0]
            if name == "Bash" and _quoted_search(target.get("command", "")):
                details.append(f"  [{source}] Bash git grep — {_compact(reason, 300)} {LITERAL_SEARCH}")
                continue
        details.append(f"  [{source}] {_compact(name, 80)} {request} — {_compact(reason, 300)}")
    if not counts:
        return []
    if profile == "configured":
        details.append(CONFIGURED_REFUSAL)
    totals = ", ".join(f"{source}: {count}" for source, count in counts.items())
    return [f"Tool requests denied: {sum(counts.values())} ({totals})", *details]
