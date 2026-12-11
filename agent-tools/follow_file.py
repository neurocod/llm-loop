#!/usr/bin/env python3
r"""Print a growing file (existing content first) until a pattern shows up or a timeout.

    python agent-tools/follow_file.py <task output file> --preset task --quiet --tail 80
    python agent-tools/follow_file.py server.log --until "listening on \d+" --timeout 120
    python agent-tools/follow_file.py run.txt --define-preset batch "=== summary ===" \
        --preset batch --timeout 580
    python agent-tools/follow_file.py probe.log --until "^VERDICT" --grep "^FAIL" --timeout 580

Do not pipe the output into grep -- use --grep. A `| grep` (and the `2>&1`
before it) makes the call a chain, which shell gates such as ask-user-gate
stop on and ask the human about, every time.

What it is for: an LLM agent that has started a long job in the background
needs to wait for it, and the obvious ways to wait are the ones an agent harness
keeps stopping on. A `while ...; do sleep 1; done` line is refused by shell
gates such as this repository's ask-user-gate plugin, and a waiter script the
agent writes into a scratch directory asks the human for permission every time
it runs, because nobody ever approved that script. Agents wrote such waiters
again and again (a bash `for ... sleep 1` loop over `wc`/`sed`/`grep`, then two
Python variants), each one a prompt. One reviewed script that the human allows
once is the same wait without the prompt.

Siblings for the simpler cases: `wait_file_appears.py` (a file exists, or
matches once) and `wait_file_gone.py` (a stop file disappears).

Exit codes: 0 -- a pattern matched (and stayed matched for --settle polls);
1 -- --timeout ran out first; 3 -- --idle-timeout ran out first; 130 --
interrupted. A file that does not exist yet is waited for, not an error. Keep
--timeout under the calling tool's foreground cap (600 s for Claude Code's shell
tool) so the wait ends by itself rather than being killed.

--idle-timeout ends the wait once the file has not grown for that many seconds.
A job's TOTAL time says little -- a long build can run for minutes and still be
healthy -- while a writer that has gone silent has either finished with a last
line the end pattern does not match, or hung. Waiting out --timeout then costs
the whole cap and reports "no end marker", which reads as the job's failure; the
idle exit says what was seen instead (measured: a typecheck that ended in
"82 jobs ok in 417.2 s" was followed to a 540 s timeout by a pattern that never
matched that line). Any growth counts, a partial line included, so a progress
bar without newlines keeps the wait alive.

Named end markers (`--preset`) save the caller from re-deriving a pattern per
run. A host project names its own with `--define-preset`, typically from a
wrapper script that passes them on every call, so the project's markers live in
the project rather than here.
"""
from __future__ import annotations

import argparse
import math
import os
import re
import sys
import time

# The presets that are true wherever this script runs:
# - task: the Claude Code harness appends `[exited with code N]` to a background
#   task's output file (`Exit code:` in older trailers).
PRESETS: dict[str, list[str]] = {
    "task": [r"\[exited with code -?\d+\]", r"^Exit code:"],
}


def read_from(path: str, offset: int) -> tuple[str, int]:
    """Text appended since `offset` and the new offset; ("", offset) when absent or unchanged."""
    try:
        size = os.path.getsize(path)
    except OSError:
        return "", offset
    if size < offset:
        offset = 0  # truncated or rewritten: start over rather than miss lines
    if size == offset:
        return "", offset
    with open(path, "rb") as handle:
        handle.seek(offset)
        data = handle.read()
    # Hold back a trailing partial line: the writer may be mid-line.
    cut = data.rfind(b"\n") + 1
    if cut == 0:
        return "", offset
    return data[:cut].decode("utf-8", errors="replace"), offset + cut


def unfinished(path: str, offset: int) -> str:
    """The bytes past `offset` that `read_from` holds back as a partial line."""
    try:
        with open(path, "rb") as handle:
            handle.seek(offset)
            return handle.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("path", help="file to follow (may not exist yet)")
    ap.add_argument("--until", action="append", default=[], metavar="REGEX",
                    help="stop once any line matches this regex (repeatable; multiline mode)")
    ap.add_argument("--preset", action="append", default=[], metavar="NAME",
                    help="add a named set of end patterns (repeatable); built in: "
                         + ", ".join(sorted(PRESETS)))
    ap.add_argument("--define-preset", nargs=2, action="append", default=[],
                    metavar=("NAME", "REGEX"),
                    help="add REGEX to the preset NAME, creating it if new; it extends "
                         "a preset and never replaces one (repeatable). An invalid REGEX "
                         "exits 2 at once. A REGEX starting with '-': write it as "
                         "[-]... or \\-...")
    ap.add_argument("--settle", type=int, default=1,
                    help="polls the match must persist before exiting, so trailing lines "
                         "after the marker are printed too (default 1)")
    ap.add_argument("--poll", type=float, default=1.0, help="seconds between reads (default 1)")
    ap.add_argument("--timeout", type=float, default=None,
                    help="give up after this many seconds (exit 1)")
    ap.add_argument("--idle-timeout", type=float, default=None,
                    help="give up once the file has not grown for this many seconds "
                         "(exit 3): the writer finished without the end marker, or hung")
    ap.add_argument("--grep", action="append", default=[], metavar="REGEX",
                    help="stream only the lines matching this regex (repeatable), plus the "
                         "lines the end match spans; the --tail lines still print "
                         "unfiltered at exit. Do not pipe into grep -- use --grep")
    ap.add_argument("--quiet", action="store_true",
                    help="do not stream lines; print only the last --tail lines at the end "
                         "(the --grep lines and end-marker lines still stream; an "
                         "--idle-timeout exit without --tail prints the last 10)")
    ap.add_argument("--tail", type=int, default=0,
                    help="at exit, print the last N lines of the file (default 0)")
    args = ap.parse_args()
    # A nan bound compares false forever and never ends the wait; a zero or
    # negative idle bound ends it on the first poll, however fast the file grows.
    for flag, value in (("--timeout", args.timeout), ("--idle-timeout", args.idle_timeout)):
        if value is not None and not (math.isfinite(value) and value > 0):
            ap.error(f"{flag} must be a finite number of seconds above 0, not {value}")

    presets = {name: list(patterns) for name, patterns in PRESETS.items()}
    for name, pattern in args.define_preset:
        try:
            re.compile(pattern, re.MULTILINE)
        except (re.error, OverflowError, RecursionError) as exc:
            ap.error(f"--define-preset {name}: invalid regex {pattern!r}: {exc}")
        presets.setdefault(name, []).append(pattern)
    unknown = [name for name in args.preset if name not in presets]
    if unknown:
        ap.error(f"unknown preset {', '.join(unknown)}; known: {', '.join(sorted(presets))}")

    patterns = []
    for pattern in args.until:
        try:
            patterns.append(re.compile(pattern, re.MULTILINE))
        except (re.error, OverflowError, RecursionError) as exc:
            ap.error(f"--until: invalid regex {pattern!r}: {exc}")
    for name in args.preset:
        patterns += [re.compile(p, re.MULTILINE) for p in presets[name]]
    if not patterns and args.timeout is None and args.idle_timeout is None:
        ap.error("give --until/--preset, --timeout, --idle-timeout, or several: "
                 "otherwise this never ends")
    greps = []
    for pattern in args.grep:
        try:
            greps.append(re.compile(pattern))
        except (re.error, OverflowError, RecursionError) as exc:
            ap.error(f"--grep: invalid regex {pattern!r}: {exc}")

    def marker_lines(text: str) -> list[int]:
        """Start offsets of the lines the end match spans in `text` -- the
        very match that ends the wait, read over the accumulated text, so a
        marker needing its newline (`pass\\n`) or spanning lines is printed
        whole. Empty while no end pattern matches."""
        match = next((m for m in (p.search(text) for p in patterns) if m), None)
        if match is None:
            return []
        start = text.rfind("\n", 0, match.start()) + 1
        end = max(match.end(), match.start() + 1)
        lines = []
        while start < end and start < len(text):
            lines.append(start)
            start = text.find("\n", start) + 1
            if start == 0:
                break
        return lines

    printed: set[int] = set()  # start offsets of the lines --grep has printed

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    path = os.path.abspath(args.path)
    started = time.monotonic()
    last_beat = started
    last_growth = started  # when the file last changed size (--idle-timeout)
    last_size = -1         # -1: not seen yet
    offset = 0
    seen = ""          # everything read so far, for patterns spanning old lines
    matched_polls = 0
    code = 1
    try:
        while True:
            chunk, offset = read_from(path, offset)
            # One line end for matching and printing: `$` does not match before
            # "\r", so `^done$` would miss a CRLF writer's `done` (or a "\r\r\n"
            # one's, written through a second text-mode layer).
            # The lookbehind starts a match only at a run's first "\r": a long
            # run followed by text would otherwise be rescanned from each "\r".
            chunk = re.sub(r"(?<!\r)\r+\n", "\n", chunk)
            if chunk:
                base = len(seen)
                seen += chunk
                if greps:
                    keep = set()
                    at = base
                    for line in chunk.splitlines(keepends=True):
                        if any(g.search(line.rstrip("\r\n")) for g in greps):
                            keep.add(at)
                        at += len(line)
                    keep.update(marker_lines(seen))
                    # A kept line goes out with a bare "\n": its own "\r\n"
                    # would print as "\r\r\n" through Windows' text-mode stdout.
                    out = "".join(seen[at:seen.index("\n", at)].rstrip("\r") + "\n"
                                  for at in sorted(keep - printed))
                    printed |= keep
                else:
                    out = "" if args.quiet else chunk
                if out:
                    sys.stdout.write(out)
                    sys.stdout.flush()
                last_beat = time.monotonic()
            if patterns and any(p.search(seen) for p in patterns):
                matched_polls += 1
                # A later settling poll does not outrun an expired --timeout; a
                # match seen on the first poll still wins, as it always did.
                late = (matched_polls > 1 and args.timeout is not None
                        and time.monotonic() - started >= args.timeout)
                if matched_polls >= args.settle and not late:
                    code = 0
                    break
            else:
                # A match that went away (`done\n\Z` followed by more lines)
                # settles nothing -- and would hold off the idle exit forever.
                matched_polls = 0
            now = time.monotonic()
            try:
                size = os.path.getsize(path)
            except OSError:
                size = -1
            if size != last_size:
                last_size = size
                last_growth = now
            # A match still settling is not a silent writer; when both bounds are
            # overdue, the one whose deadline came first names the exit.
            idle_due = (args.idle_timeout is not None and matched_polls == 0
                        and now - last_growth >= args.idle_timeout)
            total_due = args.timeout is not None and now - started >= args.timeout
            if idle_due and not (total_due and started + args.timeout
                                 <= last_growth + args.idle_timeout):
                state = "absent" if size < 0 else f"{size} bytes"
                print(f"[follow_file] idle after {now - last_growth:.0f} s with no size change "
                      f"({now - started:.0f} s total, {state}): no end marker in {path} -- "
                      f"the writer finished without one, or hung", flush=True)
                # Streamed output already shows the last lines; a filtered or
                # quiet wait has not, and they are what tells the two apart. The
                # unfinished last line (a progress bar, a final status) is read
                # too: the streaming holds it back.
                if args.tail <= 0 and (args.quiet or greps):
                    print("\n".join((seen + unfinished(path, offset)).splitlines()[-10:]))
                code = 3
                break
            if total_due:
                what = (f"the end marker in {path} was still settling" if matched_polls
                        else f"no end marker in {path}")
                print(f"[follow_file] timeout after {now - started:.0f} s: {what}", flush=True)
                break
            if now - last_beat >= 60:
                print(f"[follow_file] no new lines for {int(now - last_beat)} s "
                      f"({int(now - started)} s total)", flush=True)
                last_beat = now
            time.sleep(args.poll)
    except KeyboardInterrupt:
        print("[follow_file] interrupted")
        return 130
    if args.tail > 0:
        lines = (seen + unfinished(path, offset)).splitlines()
        print("\n".join(lines[-args.tail:]))
    return code


if __name__ == "__main__":
    sys.exit(main())
