#!/usr/bin/env python3
"""Whole-repo text search for a bare identifier.

Wraps `git grep` so the flags are not re-derived each time:
 -w   whole word, so `foo` does not match `foobar` (drop it with --substring)
 -I   skip binaries, which also means Git LFS pointer files
 --untracked   a brand-new script is not staged yet but still calls you
 and .gitignore is honoured for free, keeping node_modules/dist/logs out.

TWO passes, because git refuses to do it in one: `--untracked` and
`--recurse-submodules` are mutually exclusive ("fatal: --untracked not
supported with --recurse-submodules"), and dropping either one buys a silent
hole. Without `--recurse-submodules` a submodule is a gitlink, so `git grep`
walks straight past its contents -- measured 2026-08-24: an earlier one-pass
version printed "no live references" for a name a submodule held 24 times.
For a script whose whole job is to catch what a typed search cannot see,
answering "clean" about a directory it never opened is the worst failure it
has. So: pass 1 tracked+untracked in the superproject, pass 2 tracked
everywhere including submodules, both started at once, union. What still
escapes is an UNTRACKED file inside a submodule -- git offers no way to reach
it, and this is the note saying so rather than a gap someone has to
rediscover.

The search is always rooted at the top level of `--repo` (default: the
repository holding the current directory), not at the current directory.

A host repository passes its own layout as arguments, usually from a small
wrapper script of its own:
  --aside PREFIX=WHAT   hits under PREFIX are listed and counted as WHAT, but
                        never block: notes that describe the past, vendored
                        code whose names are not yours
  --exclude GLOB        a git glob pathspec never searched: stale copies of
                        files, never a reference

This is the search half of a two-script pair sharing one implementation:
  find_refs.py     search -- hits are information, the exit code stays 0
                   (>1 only when git grep itself failed or no repo was found)
  rename_gate.py   post-rename commit gate -- see its docstring

Usage:
  python find_refs.py someName
  python find_refs.py --substring PREFIX_    # partial/concatenated names
  python find_refs.py nameA nameB            # union of several names
  python find_refs.py -g src/render drawCar  # narrow to a subtree
  python find_refs.py -g '*.ts' handleWheel  # ... or to a file type

A NAME is a pattern of git grep's configured dialect here, so the dot of
`mod.name` matches any character; the gate reads it literally.
"""
from __future__ import annotations

import argparse
import heapq
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from itertools import groupby, islice
from pathlib import Path
from typing import Sequence

# Exit code of a search that could not run at all (no git, no repository):
# inside the docstring's ">1 = the search failed" range, never a finding's 1.
NO_REPO_EXIT = 2
_WINDOWS = os.name == "nt"


def _aside(text: str) -> tuple[str, str]:
    prefix, sep, what = text.partition("=")
    if not sep or not prefix or not what:
        raise argparse.ArgumentTypeError(f"expected PREFIX=WHAT, got {text!r}")
    return prefix, what


def _exclusion_file(path: str) -> list[str]:
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    if "\0" in text:
        raise argparse.ArgumentTypeError(f"{path}: unexpected NUL in exclusion list")
    return [line for line in text.split("\n") if line]


def build_parser(description: str, with_glob: bool) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "names", nargs="+", metavar="NAME",
        help="identifier(s) to look for; several names are OR-ed",
    )
    parser.add_argument(
        "--substring", action="store_true",
        help="match inside longer words too (default is whole-word)",
    )
    parser.add_argument(
        "--all", action="store_true",
        help="list the non-blocking (--aside) hits in full instead of just counting them",
    )
    parser.add_argument(
        "--repo", metavar="DIR", default=None,
        help="search the repository holding DIR (default: the current directory's); "
             "a later --repo overrides an earlier one",
    )
    parser.add_argument(
        "--aside", action="append", type=_aside, default=[], metavar="PREFIX=WHAT",
        help="repeatable: hits whose path starts with PREFIX are listed as WHAT and never block",
    )
    parser.add_argument(
        "--exclude", action="append", default=[], metavar="GLOB",
        help="repeatable: a git glob pathspec left out of the search",
    )
    parser.add_argument(
        "--exclude-from", action="extend", dest="exclude", type=_exclusion_file, metavar="FILE",
        help="read additional --exclude globs from a UTF-8 file, one per line; "
             "empty lines ignored, spaces and # are literal (use for long command lines)",
    )
    if with_glob:
        parser.add_argument(
            "-g", "--glob", action="append", metavar="PATHSPEC", default=[],
            help="limit the search to a git pathspec (repeatable): a subtree "
                 "'src/render' or a wildcard '*.ts'",
        )
    return parser


def repo_top(start: str | None) -> str | None:
    """The top level of the repository holding <start> (the cwd when None), or
    None after printing why there is none. A missing `git` is answered like a
    missing work tree, not with a traceback: whoever reads the output wants the
    tool and the fix named, which `FileNotFoundError` from a subprocess is not.
    A <start> that is no directory is named as such first: otherwise the same
    OSError reads as a missing git."""
    if start is not None and not os.path.isdir(start):
        print(f"find_refs: --repo is not a directory: {start}", file=sys.stderr)
        return None
    try:
        out = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=start,
                             capture_output=True, text=True, encoding="utf-8",
                             errors="replace", check=False)
    except OSError as exc:
        print(f"find_refs: cannot run git to locate the repository: {exc}", file=sys.stderr)
        return None
    if out.returncode != 0:
        print("find_refs: not inside a git work tree: " + out.stderr.strip(), file=sys.stderr)
        return None
    return out.stdout.strip()


def _batches(excludes: Sequence[str], budget: int):
    """Git grep has no --pathspec-from-file. Leave room in CreateProcess's
    32767 UTF-16 units for Git's own submodule commands. Count the quoting
    Python adds and one separating space per extra argument."""
    batch = []
    used = 0
    for glob in excludes:
        arg = f":(exclude,glob){glob}"
        cost = len(subprocess.list2cmdline([arg]).encode("utf-16-le", "surrogatepass")) // 2 + 1
        # A glob cannot be split. On POSIX the Windows budget is only a
        # batching hint, so let the OS handle a longer single argument.
        if _WINDOWS and cost > budget:
            raise ValueError(f"one --exclude glob needs {cost} UTF-16 units, "
                             f"but only {budget} remain in the git grep command-line budget")
        if batch and used + cost > budget:
            yield batch
            batch = []
            used = 0
        batch.append(arg)
        used += cost
    yield batch


def _records(stream):
    # git grep -n --null emits PATH NUL NUMBER NUL TEXT LF. A filename
    # may itself contain LF or colons. Universal newline decoding would
    # also turn embedded CRs into apparent record boundaries.
    for data in stream:
        if b"\0" not in data:
            parts = [data]
            for part in stream:
                parts.append(part)
                if b"\0" in part:
                    break
            data = b"".join(parts)
        if not data.endswith(b"\n"):
            raise ValueError("unterminated record")
        path, number, text = data.split(b"\0", 2)
        if not number.isdigit() or not path:
            raise ValueError("missing path or line number")
        yield path, number + b":" + text.removesuffix(b"\n").removesuffix(b"\r")


def _collect(stream, spool):
    # git grep emits a file's matches together, in line order. Store only
    # offsets and counts in RAM. Earlier exclusion batches need paths alone.
    index = {}
    offset = 0
    with stream:
        for path, hits in groupby(_records(stream), key=lambda hit: hit[0]):
            if path in index:
                raise ValueError("non-contiguous file matches")
            start = offset
            count = 0
            for _, record in hits:
                if spool is not None:
                    offset += spool.write(record + b"\n")
                count += 1
            index[path] = start, count
    if spool is not None:
        spool.flush()
    return index


def _union(path, indexes, spools):
    sources = []
    for index, spool in zip(indexes, spools):
        if path in index:
            offset, count = index[path]
            spool.seek(offset)
            sources.append(islice(spool, count))
    # Both passes normally agree. Keep distinct texts even at the same
    # line number when a file changes during the two walks.
    previous = None
    for record in heapq.merge(*sources, key=lambda r: int(r[:r.index(b":")])):
        if record != previous:
            yield record[:-1]
            previous = record


def _batch(commands, root, spools):
    # Drain both pipes while git walks. Writing through Python makes a
    # full scratch volume an explicit failure even if git exits successfully.
    with ExitStack() as stack:
        errors = [stack.enter_context(tempfile.TemporaryFile()) for _ in commands]
        passes = []
        with ThreadPoolExecutor(max_workers=len(commands)) as pool:
            for cmd, error, spool in zip(commands, errors, spools):
                proc = stack.enter_context(subprocess.Popen(
                    cmd, cwd=root, stdout=subprocess.PIPE, stderr=error))
                passes.append((proc, pool.submit(_collect, proc.stdout, spool)))
        indexes = []
        failure = 0
        for (proc, result), error in zip(passes, errors):
            status = proc.wait()
            if status not in (0, 1):
                print(f"git grep failed (status {status})", file=sys.stderr)
                try:
                    error.seek(0)
                    for line in error:
                        sys.stderr.write(line.decode("utf-8", "replace"))
                except OSError as exc:
                    print(f"failed to replay git grep stderr: {exc}", file=sys.stderr)
            # Parsing or writing the spool can close the pipe early. Report
            # that cause even when git also failed (e.g. SIGPIPE).
            try:
                indexes.append(result.result())
            except (ValueError, OSError) as exc:
                label = ("malformed git grep output" if isinstance(exc, ValueError)
                         else "failed to read or spool git grep output")
                print(f"{label}: {exc}", file=sys.stderr)
                if status in (0, 1):
                    status = 2
            # Keep the first failing pass's status, but report both failures.
            if status not in (0, 1):
                failure = failure or (status if status > 1 else 2)
        if failure:
            # Drain the stack here so a failed close cannot replace Git's
            # status. On success a close error must still fail the search.
            try:
                stack.close()
            except OSError as exc:
                print(f"git grep cleanup failed: {exc}", file=sys.stderr)
            return failure, []
        return 0, indexes


def run(names, substring: bool, list_all: bool, globs, gate: bool, *,
        repo: str | None = None, asides: Sequence[tuple[str, str]] = (),
        excludes: Sequence[str] = (), dialect: str | None = None,
        moved_to: Sequence[str] = ()) -> int:
    """`dialect`: git grep's `-F` or `-P`, None for the configured one.
    `moved_to`: files whose hits are listed apart and never block."""
    # A hit in a document may be in any script, and a Windows console defaults
    # stdout to a code page that cannot encode most of them: UnicodeEncodeError
    # mid-listing, measured on Cyrillic hits under cp1252.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    # Search from the top level whatever the caller's cwd is: git grep would
    # otherwise cover only the subtree below it, and print paths relative to
    # it, which would also break the --aside prefix match below.
    root = repo_top(repo)
    if root is None:
        return NO_REPO_EXIT
    places = {}
    for path in moved_to:
        if (name := _listed_name(path, root)) is None:
            print(f"--defined-in {path}: no such file in {root}", file=sys.stderr)
            return 2
        places[name] = path

    # With separate -e patterns, git grep's lookahead can search the entire
    # remaining file for every absent name again at each candidate line.
    # POSIX -E is leftmost-longest. With plain identifiers a shorter prefix
    # of a longer match could never satisfy -w at that position anyway.
    # Leave arbitrary patterns in the user's configured grep dialect.
    # Keep large POSIX invocations split across argv entries: a single
    # argument or a compiled regex may hit its own size limit.
    if (len(names) > 1 and sum(map(len, names)) <= 4096
            and all(re.fullmatch(r"[A-Za-z0-9_]+", n) for n in names)):
        pattern_args = ["-E", "-e", "|".join(names)]
    else:
        # PCRE takes the first alternative that matches, and -w only judges
        # what it took: `foo|fooBar` would miss fooBar. With the edges inside
        # the pattern it goes on to the longer one. An edge stands only beside
        # a word character of the match (`name\(` has none at its end), and
        # `\w` would count letters of any script, which -w does not.
        inside = dialect == "-P" and not substring
        before, after = "(?<![A-Za-z0-9_])", "(?![A-Za-z0-9_])"
        pattern_args = [dialect] if dialect else []
        pattern_args += [arg for name in names
                         for arg in ("-e", f"(?:{before}|{after})(?:{name})(?:{after}|{before})"
                                     if inside else name)]
        substring = substring or inside
    word = [] if substring else ["-w"]
    # Pathspecs go after the `--` separator, so a name and a path can never be
    # confused for one another.
    paths = ["--", *globs]
    scopes = ("--untracked", "--recurse-submodules")

    def command(scope_flag: str):
        return ["git", "grep", "-n", "-I", "--null", "--no-color", "--no-column",
                "--no-heading", scope_flag, *word, *pattern_args, *paths]

    base = len(subprocess.list2cmdline(command(scopes[1])).encode("utf-16-le", "surrogatepass")) // 2
    budget = 24000 - base
    if budget < 0 and _WINDOWS:
        print("git grep names and globs alone exceed the command-line budget", file=sys.stderr)
        return 2
    if budget <= 0 and not _WINDOWS:
        budget = 24000
    try:
        batches = list(_batches(excludes, budget))
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2

    status = 0
    try:
        with ExitStack() as stack:
            spools = [stack.enter_context(tempfile.TemporaryFile()) for _ in scopes]
            matched = None
            for i, batch in enumerate(batches):
                commands = [[*command(flag), *batch] for flag in scopes]
                status, indexes = _batch(commands, root, spools if i == len(batches) - 1
                                         else [None] * len(scopes))
                if status:
                    return status
                seen = {path: None for index in indexes for path in index}
                matched = seen if matched is None else {p: None for p in matched if p in seen}
            return _report(matched, indexes, spools, asides, list_all, globs, gate, places)
    except (OSError, ValueError) as exc:
        print(f"git grep search failed: {exc}", file=sys.stderr)
        # Closing a spool may retry a failed flush during the return above.
        return status or 2


def _listed_name(path: str, root: str) -> str | None:
    """How the listing spells the file `path`, given from the current directory
    or from `root`; None when neither holds it."""
    top = Path(root).resolve()
    for file in (Path(path).resolve(), (top / path).resolve()):
        if file.is_file() and file.is_relative_to(top):
            return file.relative_to(top).as_posix()
    return None


def _report(matched, indexes, spools, asides, list_all, globs, gate, places):
    live = []
    moved = []
    aside_hits = {aside: [] for aside in asides}
    for path in matched:
        name = path.decode("utf-8", "replace")
        target = next((aside_hits[a] for a in asides if name.startswith(a[0])),
                      moved if name in places else live)
        target.append((path, name))
    if empty := places.keys() - {name for _, name in moved}:
        print(f"--defined-in {places[min(empty)]}: the file holds no searched hit, so no name moved there",
              file=sys.stderr)
        return 2

    def hits(files):
        for path, name in files:
            for record in _union(path, indexes, spools):
                yield name, record

    def display(name, record, indent=""):
        line = indent + name + ":" + record.decode("utf-8", "replace")
        print(line.replace("\n", r"\n").replace("\r", r"\r"))

    total = 0
    for name, record in hits(live):
        display(name, record)
        total += 1
    if moved:
        print(f"\n{sum(1 for _ in hits(moved))} hit(s) where --defined-in says the name is now -- not blocking:")
        for name, record in hits(moved):
            display(name, record, "  ")
    for (prefix, what), files in aside_hits.items():
        if not files:
            continue
        rows = hits(files)
        sample = list(islice(rows, 3))
        count = len(sample) + sum(1 for _ in rows)
        print(f"\n{count} hit(s) in {prefix} ({what}) -- not blocking:")
        for name, record in hits(files) if list_all else sample:
            display(name, record, "  ")
        if not list_all and count > 3:
            print(f"  ... and {count - 3} more (--all to list)")

    scope = f" within {' '.join(globs)}" if globs else ""
    if not live:
        aside = ["the files of --defined-in"] if moved else []
        aside += [what for (_, what), lines in aside_hits.items() if lines]
        if aside:
            print(f"\nclean{scope}: nothing outside {' and '.join(aside)}")
        else:
            print(f"clean{scope}: no live references")
        return 0
    if not gate:
        # Search mode: report, do not judge. Exit 0 so a successful search
        # does not read as a failed command in a shell chain or a tool runner.
        print(f"\n{total} hit(s){scope}")
        return 0
    print(f"\n{total} live hit(s) -- check each is intentional before committing")
    return 1


def main() -> int:
    parser = build_parser(
        "Find every textual mention of a name across the repo.", with_glob=True,
    )
    options = parser.parse_args()
    return run(options.names, options.substring, options.all, options.glob,
               gate=False, repo=options.repo, asides=options.aside,
               excludes=options.exclude)


if __name__ == "__main__":
    sys.exit(main())
