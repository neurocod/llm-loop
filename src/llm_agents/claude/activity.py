"""Bounded public summaries of a Claude turn's private event streams."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..answer_contract import MAX_EXPECT_FOLLOWUPS

MAX_TAIL = 100
_SCAN_BYTES = 1024 * 1024
# Even plausible identifiers can contain secrets. Only emit local literals.
_TOOLS = {name: name for name in (
    "Bash", "Read", "Write", "Edit", "Glob", "Grep", "Agent", "WebFetch", "WebSearch")}


def tail_size(value: str) -> int:
    size = int(value)
    if not 1 <= size <= MAX_TAIL:
        raise argparse.ArgumentTypeError(f"expected 1 to {MAX_TAIL}")
    return size


def _summaries(line: bytes):
    try:
        event = json.loads(line.decode("utf-8"))
    except (ValueError, RecursionError):
        return
    if not isinstance(event, dict):
        return
    message = event.get("message")
    blocks = message.get("content") if isinstance(message, dict) else None
    if not isinstance(blocks, list):
        return
    if event.get("type") == "assistant":
        for block in reversed(blocks):
            if isinstance(block, dict) and block.get("type") == "tool_use":
                name = block.get("name")
                label = _TOOLS.get(name, "other") if isinstance(name, str) else "other"
                yield f"Tool request: {label}"
    elif event.get("type") == "user":
        count = sum(isinstance(b, dict) and b.get("type") == "tool_result" for b in blocks)
        if count:
            yield f"Tool results: {count}"


def tail(directory: Path, size: int) -> list[str]:
    """Read newest first, including follow-ups still absent from the stored outcome."""
    recent = []
    for index in range(MAX_EXPECT_FOLLOWUPS, -1, -1):
        source = directory.with_name(f"{directory.name}-follow-up-{index}") if index else directory
        try:
            with (source / "events.jsonl").open("rb") as stream:
                # Include the preceding delimiter if the window starts on a record.
                start = max(0, stream.seek(0, 2) - _SCAN_BYTES - 1)
                stream.seek(start)
                data = stream.read(_SCAN_BYTES + 1)
        except OSError:
            continue
        # Discard both a clipped first record and an unflushed final line.
        if start:
            data = data.partition(b"\n")[2]
        for line in reversed(data.split(b"\n")[:-1]):
            for summary in _summaries(line):
                recent.append(summary)
                if len(recent) == size:
                    return recent[::-1]
    return recent[::-1]
