"""Join Claude Code's permission decisions to the tool requests they stopped."""
from __future__ import annotations

from collections import Counter


def _rows(value):
    if isinstance(value, list):
        yield from (item for item in value if isinstance(item, dict))


def _text(value) -> str:
    return value if isinstance(value, str) else ""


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
                    data = block.get("input")
                    command = _text(data.get("command")) if isinstance(data, dict) else ""
                    self.requests[key] = (_text(block.get("name")), command)
        elif kind == "user":
            replies = {_text(block.get("tool_use_id")): _text(block.get("content"))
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
            name, command = self.requests.get(_text(row.get("tool_use_id")), ("", ""))
            if name and not row.get("tool_name"):
                row["tool_name"] = name
            if command and not row.get("tool_input"):
                row["tool_input"] = {"command": command}
        return rows


def summary(denials) -> list[str]:
    counts: Counter = Counter()
    details = []
    for row in merge_denials(denials):
        source = _text(row.get("decision_reason_type")) or "unknown"
        if source == "hook":
            source = "PreToolUse"
        counts[source] += 1
        data = row.get("tool_input")
        command = _text(data.get("command")) if isinstance(data, dict) else ""
        name = _text(row.get("tool_name")) or "unknown tool"
        reason = _text(row.get("message")) or "reason unavailable"
        # The mode message can end with a long, repeated list of generic
        # instructions. Keep the full message in the structured result.
        if source == "mode":
            reason = reason.partition(" IMPORTANT:")[0]
        details.append(f"  [{source}] {name} {command or '(command unavailable)'} — {reason}")
    if not details:
        return []
    totals = ", ".join(f"{source}: {count}" for source, count in counts.items())
    return [f"Tool requests denied: {len(details)} ({totals})", *details]
