#!/usr/bin/env python3
"""In-place text replacement in one file -- the checked stand-in for `sed -i`.

Why not `sed -i`: it is silent about the one thing that matters. A pattern that
matches nothing edits nothing and still exits 0, so a script that mutates a
constant and runs a test reports a confident PASS against unmutated code. This
refuses to write unless the number of occurrences is exactly what the caller
said it would be, so "my pattern was wrong" and "the edit landed" are different
outcomes rather than the same one.

Two more differences that matter on this repo:
 - literal by default (--regex opts in), because most edits are a constant or
   an identifier, and a literal needs no escaping of . ( ) [ ] * / $
 - line endings are preserved: a uniformly-CRLF file is written back as CRLF.
   Under --regex the text is normalised to LF for matching first, so ^...$
   anchors work on such a file -- in Python's MULTILINE mode `$` sits before
   the \\n but AFTER the \\r, so anchored patterns silently fail to match a
   CRLF file otherwise. That silent no-match is exactly the failure above.

Runs from anywhere; FILE is resolved against the current directory.

Examples are spelled with the BARE script name here and in --help, never with a
directory. There is no one true directory to name: this file ships as a plugin
(`bin/`), and the repository it grew up in reaches it through a stand-in under
`tools/`, so either spelling is a path that does not exist for half the readers
-- the failure the gate's own `tool_path()` exists to avoid. The caller already
knows how they spelled it; argparse says the same by printing `%(prog)s`.

Usage:
  python replace_in_file.py FILE --old TEXT --new TEXT
  python replace_in_file.py --file FILE --old TEXT --new TEXT   # as try_patch.py spells it
  python replace_in_file.py FILE --old X --new Y --count 3   # expect 3
  python replace_in_file.py FILE --old X --new Y --count any # any number
  python replace_in_file.py FILE --regex --old '^const A = 1;$' --new 'const A = 0;'
  python replace_in_file.py FILE --old X --new Y --dry-run
  python replace_in_file.py FILE --remove 'guard();'          # delete it

To mutate a file, run something, and put it back, use try_patch.py (its
neighbour in this directory) -- it restores even when the command crashes or is
interrupted.
"""

import argparse
import os
import re
import sys
from pathlib import Path

CRLF = "\r\n"

# The report prints the changed lines, and on this repo those lines are often
# Cyrillic (docs) or carry box-drawing characters. A Windows console hands
# Python a cp1252 stdout, whose encoder RAISES on them -- after the file has
# already been written. The caller then reads exit 1 and a UnicodeEncodeError
# traceback for an edit that landed, and the obvious response (run it again)
# applies it twice. Printing is not worth failing over: degrade the characters,
# never the exit code.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):  # not a reconfigurable text stream
        pass


class EditError(Exception):
    """A refusal to write: the file, the pattern or the count is wrong."""


def read_text(path: Path) -> tuple[str, bool]:
    """Return (text, was_uniformly_crlf). Reads bytes so nothing is normalised."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise EditError(f"cannot read {path}: {exc}") from exc
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise EditError(f"{path} is not UTF-8: {exc}") from exc
    return text, is_uniform_crlf(text)


def is_uniform_crlf(text: str) -> bool:
    return CRLF in text and text.count("\n") == text.count(CRLF)


def apply_replacement(text: str, old: str, new: str, regex: bool,
                      count: "int | None", crlf: bool) -> tuple[str, int]:
    """Return (new_text, hits). `count` None means "any number, but > 0".

    An empty `old` is refused here, in the engine, and not only by a CLI: it
    matches between every two characters, so `--count any` turns `ab` into
    `XaXbX` -- and an empty `old` is exactly what a value lost on the way looks
    like (`--old=$x`, `--old "$x"` with $x unset). try_patch bypassed the CLI
    check and certified such a run under --expect-fail (2026-09-27).

    A regex loses its value into something that is not the empty string: the
    wrapper the caller typed around it survives -- `"($x)"` leaves `()`,
    `"(?i)$x"` leaves `(?i)`, `"^$x"` leaves `^`. So under --regex the rule is
    "does on THIS text exactly what the empty pattern does": every match is
    empty and there are len(text) + 1 of them, one at every position. That is
    the empty pattern's own signature, and it is refused whatever the count
    says -- `()`, `(?:)`, `(?i)`, `(?x)`, and `x*` on a text without an x.
    Zero-width patterns that pick positions stay allowed, because inserting is
    their use: `^`, `$`, `\\b` and lookaheads hit some positions, not all.
    The price, named: a lost value that leaves `^` is one of those, and under
    `--count any` it inserts at every line start; only the default count of 1
    stands in its way. Conversely, a typed `^` on a text of blank lines, or
    anything zero-width on the empty file (one position, one match), is
    refused -- there it does what the empty pattern does, and nothing on that
    text could tell the two apart.
    """
    if not old:
        raise EditError(
            "the text to find is empty, and an empty pattern matches between "
            "every two characters (a value lost on the way looks the same); "
            "nothing written")
    body = text.replace(CRLF, "\n") if crlf else text
    if regex:
        try:
            pattern = re.compile(old, re.MULTILINE)
        except re.error as exc:
            raise EditError(f"bad --regex pattern: {exc}") from exc
        spans = [match.span() for match in pattern.finditer(body)]
        hits = len(spans)
        if hits == len(body) + 1 and all(start == end for start, end in spans):
            raise EditError(
                f"the regex {old!r} matches the empty string at every position "
                "of the text, which is what an empty pattern does (a value "
                "lost inside `(...)` or after `(?i)` leaves exactly that); "
                "nothing written")
        replaced = pattern.sub(new, body)
    else:
        hits = body.count(old)
        replaced = body.replace(old, new)

    if hits == 0:
        raise EditError(
            f"pattern not found, nothing written: {old!r}\n"
            "  (a silent no-op here is what makes `sed -i` dangerous in a "
            "mutate-and-test script)"
        )
    if count is not None and hits != count:
        raise EditError(
            f"expected {count} occurrence(s), found {hits}; nothing written. "
            "Narrow the pattern, or pass --count to say how many you mean."
        )
    if replaced == body:
        raise EditError("the replacement is identical to the original text")
    return (replaced.replace("\n", CRLF) if crlf else replaced), hits


def changed_lines(before: str, after: str, limit: int = 10) -> list[str]:
    """Line-numbered view of what moved, for the caller's log."""
    old_lines = before.replace(CRLF, "\n").split("\n")
    new_lines = after.replace(CRLF, "\n").split("\n")
    out = []
    for i, (a, b) in enumerate(zip(old_lines, new_lines), start=1):
        if a != b:
            out.append(f"  {i}: - {a}")
            out.append(f"  {i}: + {b}")
            if len(out) >= limit * 2:
                out.append("  ...")
                break
    if len(old_lines) != len(new_lines):
        out.append(f"  (line count {len(old_lines)} -> {len(new_lines)})")
    return out


def write_text(path: Path, text: str) -> None:
    try:
        path.write_bytes(text.encode("utf-8"))
    except OSError as exc:
        raise EditError(f"cannot write {path}: {exc}") from exc


def parse_count(value: str) -> "int | None":
    if value == "any":
        return None
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("--count takes a number or 'any'")
    if n < 1:
        raise argparse.ArgumentTypeError("--count must be at least 1")
    return n


def add_edit_arguments(parser: argparse.ArgumentParser) -> None:
    """The edit half of the CLI; resolve_edit() turns it into (old, new).

    Deletion has ONE spelling, --remove TEXT, and an empty --new in any form --
    bare, `--new ""`, `--new=` -- is a usage error that names it. The obvious
    `--new ""` never reaches us from Windows PowerShell 5.1 anyway (it drops an
    empty argument to a native program; agent transcript 2026-09-12), and every
    empty spelling of --new is ALSO what a value lost on the way looks like:
    `--new $x` with $x unset arrives bare from PowerShell and from an unquoted
    bash word, `--new "$x"` arrives as "", `--new=$x` as `--new=`. Nothing here
    can tell those from a deletion that was meant, and this script writes the
    file for good, so a lost replacement would become a permanent deletion
    reported as success (exit 0). --remove says the operation by name, and a
    lost --remove value is a bare --remove, which argparse refuses.

    try_patch.py refuses it too, for its own reason -- see its --new
    add_argument. So does the gate's `--check` -- ask_user_gate.py, at its
    add_argument.

    Every flag is collected with action="append" so that a repeat is refused in
    resolve_edit(); argparse's default keeps only the last one, and
    `--remove a --remove b` would then delete b alone and exit 0.
    """
    parser.add_argument("--old", metavar="TEXT", action="append",
                        help="text to find (literal unless --regex)")
    # nargs="?" with const None only so that a bare --new reaches
    # resolve_edit(), whose refusal names --remove; it is never a value.
    parser.add_argument("--new", metavar="TEXT", action="append", nargs="?",
                        const=None,
                        help="text to put in its place; never empty -- to "
                             "delete, use --remove")
    parser.add_argument("--remove", metavar="TEXT", action="append",
                        help="delete TEXT: the edit --old TEXT with an empty "
                             "replacement (a regex under --regex)")
    parser.add_argument("--regex", action="store_true",
                        help="treat --old as a regex (MULTILINE; \\1 in --new)")
    parser.add_argument("--count", type=parse_count, default=1, metavar="N",
                        help="occurrences required, or 'any' (default: 1)")


def path_converted(text: str) -> bool:
    """Whether Git Bash may have rewritten a slash of `text` on its way here.

    It converts whatever looks like a POSIX path in an argument of a native
    program, in the middle of the text too: `a=//x` arrives as `a=/x`, `{/x` as
    `{X:/`. What arrived does not say what was typed: an --old that lost a slash
    can still match (`// x` as `/ x`, inside the comment), and a changed --new is
    written as it came. So any slash counts, `a/b` that was left alone included.

    A path LIST (`/:/x`) arrives with backslashes instead, seen here by the folder
    under a drive it is turned into. Not seen: a few list-like texts that arrive
    with neither, `x/:.:` as `x\\;.;` (17 of 6000 random ones, 2026-12-25). A
    PowerShell started FROM Git Bash inherits MSYSTEM and is judged as Git Bash.
    """
    return ("MSYSTEM" in os.environ and "MSYS_NO_PATHCONV" not in os.environ
            and re.search(r"/|\b[A-Za-z]:\\[^\\;]+\\", text) is not None)


def refuse_path_conversion(parser: argparse.ArgumentParser, *texts: str) -> None:
    if any(path_converted(text) for text in texts):
        parser.error("a TEXT holds a slash, and Git Bash rewrites slashes in the "
                     "arguments of a native program (`// x` arrives as `/ x`, `/x` "
                     "as `X:/`), so the edit may not be the one typed; put "
                     "MSYS_NO_PATHCONV=1 before the command, and spell file paths "
                     "C:/..., since /c/... is then not converted either")


def resolve_edit(parser: argparse.ArgumentParser,
                 options: argparse.Namespace) -> "tuple[str, str]":
    """(old, new) from either spelling, or a usage error (exit 2).

    Refused rather than resolved, because a guess here writes a file: a flag
    given twice, --remove mixed with --old/--new, an empty --new (see
    add_edit_arguments), and an empty TEXT to find. The last one is
    apply_replacement's rule and it refuses on its own; it is checked here as
    well only so that this CLI calls it a usage error (exit 2, like its
    siblings) and names the flag that came empty, --old or --remove.
    """
    for name in ("old", "new", "remove"):
        given = getattr(options, name) or []
        if len(given) > 1:
            parser.error(f"--{name} given {len(given)} times; one edit per "
                         "run -- run the script once for each")
    old = options.old[0] if options.old else None
    remove = options.remove[0] if options.remove else None
    if options.remove:
        if options.old or options.new:
            parser.error("--remove TEXT is a whole edit; do not combine it "
                         "with --old/--new")
        old = remove
        new = ""
    elif options.new:
        new = options.new[0]
        if not new:
            parser.error("--new got no text (a value lost on the way looks "
                         "the same); to delete, use --remove TEXT")
    else:
        new = None
    if old is None or new is None:
        parser.error("give --old TEXT --new TEXT, or --remove TEXT to delete")
    if not old:
        parser.error(f"--{'remove' if remove is not None else 'old'} got no "
                     "text; an empty pattern matches everywhere")
    refuse_path_conversion(parser, old, new)
    return old, new


# No read-edit-write-in-one helper lives here on purpose. The obvious one
# returns the text it read as "the original", which is only true for the FIRST
# edit of a file; a caller stacking two edits on one file would keep the second
# call's `before` -- a text that already carries the first mutation -- and use
# it to "restore". try_patch.py shipped exactly that and left mutations behind
# (see Touched there). Callers that need to put a file back must snapshot it
# once, before any edit, and keep that snapshot per FILE.


def main() -> int:
    # `prog` is left to argparse: it is the basename of argv[0], so the help
    # names the script the way the caller reached it (the stand-in sets argv[0]
    # to the real file). Examples below reuse it via %(prog)s rather than
    # hard-coding a directory -- see the header for why there is no right one.
    parser = argparse.ArgumentParser(
        description="Replace text in one file, refusing to write on a "
                    "surprising number of matches.",
        epilog="examples:\n"
               "  python %(prog)s FILE --old TEXT --new TEXT\n"
               "  python %(prog)s --file FILE --old TEXT --new TEXT   # the same\n"
               "  python %(prog)s FILE --old X --new Y --count 3   # expect 3\n"
               "  python %(prog)s FILE --old X --new Y --count any # any number\n"
               "  python %(prog)s FILE --regex --old '^const A = 1;$' "
               "--new 'const A = 0;'\n"
               "  python %(prog)s FILE --old X --new Y --dry-run\n"
               "  python %(prog)s FILE --remove 'guard();'          "
               "# delete it\n",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    # One of the two spellings is the parser's, chosen by the command line: a
    # positional of nargs="?" beside options is consumed empty before the FILE
    # that follows them, so `--old X --new Y FILE` would stop working. A FILE
    # beside --file is then an unrecognized argument, not a guess.
    if any(word == "--file" or word.startswith("--file=") for word in sys.argv[1:]):
        parser.add_argument("--file", type=Path, metavar="FILE", action="append", required=True)
    else:
        parser.add_argument("file", type=Path, metavar="FILE", nargs=1,
                            help="the file to edit; --file FILE names it too")
    add_edit_arguments(parser)
    parser.add_argument("--dry-run", action="store_true",
                        help="report what would change, write nothing")
    options = parser.parse_args()
    old, new = resolve_edit(parser, options)
    if len(options.file) > 1:
        parser.error(f"--file given {len(options.file)} times; one file per run")
    file = options.file[0]

    try:
        before, crlf = read_text(file)
        after, hits = apply_replacement(before, old, new,
                                        options.regex, options.count, crlf)
        if not options.dry_run:
            write_text(file, after)
    except EditError as exc:
        print(f"replace_in_file: {exc}", file=sys.stderr)
        return 1

    verb = "would change" if options.dry_run else "changed"
    print(f"{file}: {verb} {hits} occurrence(s)")
    for line in changed_lines(before, after):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
