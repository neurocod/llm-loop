#!/usr/bin/env python3
"""Mutate a file, run a command, put the file back -- in ONE shell call.

The thing this replaces is a chain: sed -i the constant, run the test, sed -i
it back. That chain has three problems, and only the first is about typing.

 1. It is a chain, so the permission layer cannot match an allow-rule against
    it and the run parks on a dialog until a human notices. One call to one
    script is one rule.
 2. The restore is just the next link. If the command crashes, hangs and is
    killed, or the run is interrupted, the restore never happens and the file
    is left mutated -- silently, because the shell reports the failure of the
    command, not the state of your tree. Here the restore is a `finally` and
    runs on exceptions and Ctrl-C alike, and the restored bytes are compared
    against the original.
 3. `sed -i` with a pattern that matches nothing edits nothing and exits 0, so
    the test runs against UNMUTATED code and passes. That reads as "the pin
    holds" when nothing was ever pinned. replace_in_file refuses to write
    unless the match count is what you said, so a wrong pattern fails here
    instead of lying there.

--expect-fail is the point of the usual case: verifying that a pin actually
fails without its fix. It inverts the exit code, so a test that passes with
the fix removed -- a pin that pins nothing -- comes back as a failure of THIS
command rather than a line of output somebody has to notice.

Runs from anywhere. Use --cwd for the command's directory instead of `cd X &&`
(on Windows a cd-compound also defeats the permission classifier).

DO NOT PIPE THIS INTO `Select-Object -First N`. That cmdlet stops the upstream
process the moment it has its N objects, and stopping it is stopping THIS one:
the `finally` never runs and the file is left mutated -- the exact silent
half-state the script exists to prevent (paid for once, 2026-08-20). The
restore contract only covers deaths this process survives long enough to
handle. `-Last N` reads the stream to the end and is safe; so is redirecting to
a file and reading that. Same caution for any consumer that closes the pipe
early (`| head` under a shell that turns SIGPIPE into a kill).

Examples are spelled with the BARE script name here and in --help, never with a
directory. There is no one true directory to name: this file ships as a plugin
(`bin/`), and the repository it grew up in reaches it through a stand-in under
`tools/`, so either spelling is a path that does not exist for half the readers
-- the failure the gate's own `tool_path()` exists to avoid. The caller already
knows how they spelled it; argparse says the same by printing `%(prog)s`.

Usage:
  python try_patch.py --file app/src/main.py \\
      --old 'MAX_RETRIES = 3' --new 'MAX_RETRIES = 0' \\
      --cwd app --expect-fail \\
      -- python -m pytest tests/test_main.py

  # several edits in one go: repeat --file/--old/--new as a triple
  python try_patch.py --file a.ts --old X --new Y \\
                      --file b.ts --old P --new Q -- npm test

  # several edits of the SAME file are fine too: each is applied on top of the
  # previous one, and the file is restored to its pre-run bytes exactly once
  python try_patch.py --file a.ts --old X --new Y \\
                      --file a.ts --old P --new Q -- npm test

  # deleting a line: --remove TEXT (an empty --new is refused)
  python try_patch.py --file a.ts --remove 'guard();' --expect-fail -- npm test

  python try_patch.py --selftest   # pins the restore contract, no repo

  python try_patch.py --recover    # undo what a KILLED run left (see
                                   # JOURNAL_DIR_NAME in try_patch_journal.py)

  # a gate with its own "could not judge" codes: name each, or a typo'd suite
  # (5), a mutation that did not compile (65), a refusal (2) or a crash (70)
  # reads as the mutation caught. None of these is a default: what a code
  # means is the gate's word, not this script's
  python try_patch.py --file a.h --old X --new Y --expect-fail \\
      --reject-exit 2 --reject-exit 5 --reject-exit 65 --reject-exit 70 \\
      -- python run_suites.py physics

Exit codes of its own: 2 bad edit, 3 restore failed, 4 refused by the journal,
6 the command refused for a reason named by --reject-exit; under --expect-fail
a command's 6 is also refused, so nested runs cannot count it as a caught mutation;
a command's 75 (EX_TEMPFAIL, e.g. a probe that found the machine busy) is
passed through as "judged nothing, rerun", never counted as the pin firing;
and a command that wrote a line into the file $TRY_PATCH_VOID_FILE names (see
VOID_FILE_ENV) judged nothing whatever it exited: 6, with that line. 127 is a
command that never started: no such program, or an interpreter given a script
that is not there (missing_script; refused before anything is mutated).
"""

import argparse
import errno
import json
import os
import re
import secrets
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from replace_in_file import (  # noqa: E402  (needs the path line above)
    EditError, apply_replacement, changed_lines, is_uniform_crlf, parse_count,
    read_text, refuse_path_conversion,
)
# The journal is its own module because commit.py reads it without this CLI;
# the selftest below reaches its private helpers through the module name.
import try_patch_journal  # noqa: E402
from try_patch_journal import (  # noqa: E402
    JOURNAL_DIR_NAME, JournalError, RunJournal, invalidate_bytecode,
    journal_dir, preflight, report, scan_journal,
)

# Test-only: set to N, die after writing the N-th file, the way TaskStop kills
# -- no `finally`. "1" on a one-file run is "after mutating".
SELFTEST_DIE_ENV = "TRY_PATCH_SELFTEST_DIE_AFTER_MUTATION"
SELFTEST_DIE_CODE = 86

# --expect-fail met an exit named by --reject-exit: the gate refused for its own
# reason (a suite runner's 5 for an unknown suite name, say), so the run proved
# nothing about the pin. Not 1: 1 is "the pin pins nothing", a verdict about the
# TEST that sends the caller to rewrite it; this one is about the RUN and sends
# them to fix the command. Not the gate's own code passed through either: a
# rejected 2 would then read as this script's "bad edit". The other exits this
# script ends with: 0, 1 (pin pins nothing), 2 (bad command line or edit), 3
# (command rewrote the file), 4 (journal refused), 127 (command not found),
# SELFTEST_DIE_CODE (selftest only); without --expect-fail, the command's own
# code, 130 if interrupted.
EXIT_GATE_REFUSED = 6

# `EX_TEMPFAIL` of BSD `sysexits.h`, "a temporary failure; the user is invited
# to retry": a command that exits it ran nothing worth judging -- the case it is
# here for is a probe that waited for a quiet machine, never got one and never
# started -- so under --expect-fail it is never "the pin fired", with or without
# --reject-exit, and the run ends with it unchanged: rerun later, as is. Not
# opt-in like --reject-exit, because the word is the standard one and every
# recipe that forgot to name it read a busy machine as a mutation caught.
EXIT_TEMPFAIL = 75

# The command's own way to say "I judged nothing": the outer run creates an
# empty file and nested runs reuse it. Bytes appended during a run mean "refused for
# its own reason" -- under --expect-fail the run ends EXIT_GATE_REFUSED with the
# file's first line, whatever the exit code; without it the code passes through
# and the line is shown. Protocol for a refusal anywhere under the command:
# append one line saying why (`open(os.environ[VOID_FILE_ENV], "a")`), then
# exit as it would anyway.
#
# Why a file and not one more exit code or a marker line in the output:
# - an exit code dies on the way up. The refusal this is for -- a run refused
#   for want of a shared-machine resource broker -- sits under npm, test
#   runners and gate aggregators that end 1 for "something failed", so its
#   code reaches this script as an ordinary failure, i.e. "the pin fired";
#   and it is a host's word, which no default set here can know (the reason
#   --reject-exit is opt-in);
# - a marker line would need this script to read the command's output, which
#   it hands to the terminal untouched on purpose: piped, a child loses its
#   tty (colours, progress, line buffering), and a tee is one more process
#   that can die holding the restore hostage;
# - an environment variable reaches every descendant, so the deepest refusal
#   can say it, and a file is written before the process exits, so nothing
#   races the verdict.
VOID_FILE_ENV = "TRY_PATCH_VOID_FILE"
# An inner run may lose both read and append access to the verdict file.
# Report that failure through a separate file even if a runner masks its exit.
VOID_ERROR_ENV = "TRY_PATCH_VOID_ERROR_FILE"

# A fresh random token per patch application, nested runs included, in the
# command's environment: what a host's "built under this very patch" word can
# carry and compare EXACTLY. Not the void file, which nested runs share by
# design: a word a build step wrote under the outer patch says nothing about
# the inner one, and a timestamp compared against the shared file cannot tell
# the two apart.
PROOF_ID_ENV = "TRY_PATCH_PROOF_ID"


class Triple(argparse.Action):
    """Collect --file/--old/--new into ordered edit triples.

    argparse has no notion of "these three flags belong together", so each is
    appended to its own list and zipped at the end; a caller who passes an
    unequal number of them gets told, rather than getting the wrong pairing.
    """

    def __call__(self, parser, namespace, values, option_string=None):
        order = getattr(namespace, "_order")
        key = option_string.lstrip("-")
        if key != "file" and values:
            refuse_path_conversion(parser, values)
        if key == "remove":
            # `--remove X` is filed as the pair (X, "") so the zip in
            # collect_edits keeps pairing by position -- the one way an empty
            # replacement gets in (see the --new add_argument).
            order.setdefault("old", []).append(values)
            order.setdefault("new", []).append("")
            return
        if key == "new" and not values:
            # A bare --new (None) is also `--new -x`: argparse takes a token
            # starting with '-' for the next flag, so the caller's text never
            # arrives and the refusal must not claim they gave none.
            dash = ("; a value starting with '-' needs --new=TEXT"
                    if values is None else "")
            parser.error("--new got no text (a value lost on the way looks "
                         f"the same); to delete, use --remove TEXT{dash}")
        order.setdefault(key, []).append(values)


def collect_edits(namespace) -> list[tuple[Path, str, str]]:
    order = namespace._order
    files = order.get("file", [])
    olds = order.get("old", [])
    news = order.get("new", [])
    if not files:
        raise EditError("no --file given")
    if not (len(files) == len(olds) == len(news)):
        raise EditError(
            f"--file/--old/--new (or --file/--remove) must come in triples "
            f"(got {len(files)} file, {len(olds)} old, {len(news)} new)")
    return [(Path(f), o, n) for f, o, n in zip(files, olds, news)]


@dataclass
class Touched:
    """Everything needed to put ONE file back, however many edits hit it.

    `original` is the file as it was before this run and is snapshotted the
    FIRST time a path is edited -- never reassigned. That "never" is the whole
    class: with several --file/--old/--new triples aimed at the SAME file, each
    later edit necessarily reads a text that already carries the earlier
    mutations, so keeping a per-EDIT "before" makes the last restore write a
    half-mutated text over the good one. This is not hypothetical -- it shipped:
    three edits of one file printed three "restored" lines and left two of the
    three mutations in the working tree, silently disabling two guards. Hence
    one entry per file, keyed by the resolved path so `a.ts` and `./a.ts` are
    the same file, and hence the selftest below.

    `expected` is what we last wrote, i.e. what the file should still hold when
    the command is done; a mismatch means the command rewrote the file itself
    and is reported before those changes are discarded.
    """

    display: Path   # the path as the caller spelled it, for messages
    original: str
    expected: str
    identity: os.stat_result
    diagnostics: list[str] = field(default_factory=list)
    truncate_attempted: bool = False
    write_started: bool = False
    write_complete: bool = False


WINDOWS = sys.platform == "win32"


def _retry_identity(path: Path) -> "os.stat_result | None":
    if not WINDOWS:
        return None
    try:
        info = path.lstat()
    except OSError:
        return None
    if (not stat.S_ISREG(info.st_mode) or not info.st_ino or info.st_nlink != 1
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        return None
    return info


def _same_target(plan: Touched, key: Path) -> bool:
    current = _retry_identity(plan.display)
    return (current is not None and os.path.samestat(plan.identity, current)
            and plan.display.resolve(strict=True) == key)


def _write_payload(plan: Touched, stream) -> None:
    stream.seek(0)
    plan.truncate_attempted = True
    stream.truncate()
    plan.write_started = True
    data = plan.expected.encode("utf-8")
    if stream.write(data) != len(data):
        raise OSError("short write")
    stream.flush()
    plan.write_complete = True


def _write_mutation(plan: Touched, key: Path, journal: RunJournal) -> None:
    failure = None
    for attempt in range(2):
        try:
            if attempt and not _same_target(plan, key):
                raise EditError(f"{failure}; cannot confirm original file identity")
            with plan.display.open("r+b") as stream:
                if (not os.path.samestat(plan.identity, os.fstat(stream.fileno()))
                        or plan.display.resolve(strict=True) != key
                        or stream.read() != plan.original.encode("utf-8")):
                    raise EditError(f"cannot write {plan.display}: target changed before write")
                if attempt:
                    report(f"try_patch: {failure}; retrying once", file=sys.stderr)
                # A refused open or a foreign edit must not leave a recovery
                # claim on a file we never attempted to change.
                journal.record(key, plan.original, plan.expected, plan.identity)
                # The journal fsync can block while another writer saves.
                stream.seek(0)
                if (not os.path.samestat(plan.identity, plan.display.stat())
                        or stream.read() != plan.original.encode("utf-8")):
                    raise EditError(f"cannot write {plan.display}: target changed during journaling")
                _write_payload(plan, stream)
            return
        except OSError as cause:
            if attempt:
                raise EditError(f"{failure}; retry check or write failed: {cause}") from cause
            failure = f"cannot write {plan.display}: {cause}"
            if plan.truncate_attempted or cause.errno != errno.EINVAL or not WINDOWS:
                raise EditError(failure) from cause


def main() -> int:
    # Looked for before argparse, and only ahead of the bare `--`, so that a
    # command containing the word (`-- grep --selftest`) is still a command.
    argv = sys.argv[1:]
    head = argv[:argv.index("--")] if "--" in argv else argv
    if "--selftest" in head:
        return selftest()

    # `prog` is left to argparse: it is the basename of argv[0], so the help
    # names the script the way the caller reached it (the stand-in sets argv[0]
    # to the real file). Examples below reuse it via %(prog)s rather than
    # hard-coding a directory -- see the header for why there is no right one.
    # The description, not the epilog, carries the traps: argparse prints it
    # right under the usage, and --help is how most callers meet this script
    # (185 of 404 transcripts that used it started with --help, often through
    # `| head -25`, which never reaches an epilog).
    parser = argparse.ArgumentParser(
        description=(
            "Apply edits, run a command, always restore the files.\n"
            "\n"
            "While a run is live, do NOT edit its --file files: the restore "
            "writes the\n"
            "whole pre-run text back, and your edit is lost with only a \"was "
            "changed by\n"
            "the command\" line in THIS run's output to say so.\n"
            "Do not pipe a run into `head` / `Select-Object -First`: closing "
            "the pipe\n"
            "kills this process before its restore.\n"
            "A killed run is undone by the next run or --recover, from the "
            "journal at\n"
            f"the tree root: {JOURNAL_DIR_NAME}/"),
        epilog="examples:\n"
               "  python %(prog)s --file app/src/main.py \\\n"
               "      --old 'MAX_RETRIES = 3' --new 'MAX_RETRIES = 0' \\\n"
               "      --cwd app --expect-fail -- python -m pytest "
               "tests/test_main.py\n"
               "  python %(prog)s --file a.ts --old X --new Y \\\n"
               "                      --file b.ts --old P --new Q -- npm test\n"
               "  python %(prog)s --file a.ts --remove 'guard();' "
               "--expect-fail -- npm test\n"
               "  python %(prog)s --selftest   # pins the restore contract\n",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", action=Triple, metavar="FILE",
                        help="file to edit (repeatable, with --old/--new)")
    parser.add_argument("--old", action=Triple, metavar="TEXT")
    # An empty --new -- bare, `--new ""`, `--new=` -- is refused; deleting is
    # --remove TEXT. A bare --new used to delete, because PowerShell 5.1 drops
    # the "" of `--new ""` and argparse then refused --new followed by the next
    # flag (13 such runs in three days of the agent loop's logs, 2026-09-25..27).
    # But every empty spelling is also what a value lost on the way looks like
    # (`--new $x`, $x unset), and this script's usual run is --expect-fail:
    # the lost replacement deletes, the deletion breaks the command, and the
    # run reports "failed as expected" -- a pin certified by a mutation nobody
    # chose. The restore does not undo that; the file comes back, the verdict
    # stays. Refusing only under --expect-fail was declined: that is the main
    # use, and a spelling that works until the flag is added teaches the wrong
    # one. --remove names the operation and cannot be lost quietly (a bare
    # --remove is argparse's error), so the price is one retry after a refusal
    # that names it. nargs="?" with const None only so that a bare --new
    # reaches Triple's refusal instead of argparse's vaguer one.
    parser.add_argument("--new", action=Triple, metavar="TEXT", nargs="?",
                        const=None,
                        help="replacement; never empty -- to delete, use "
                             "--remove")
    parser.add_argument("--remove", action=Triple, metavar="TEXT",
                        help="delete TEXT (a regex under --regex)")
    parser.add_argument("--regex", action="store_true",
                        help="treat every --old as a regex (MULTILINE)")
    parser.add_argument("--count", type=parse_count, default=1, metavar="N",
                        help="occurrences required per edit, or 'any'")
    parser.add_argument("--cwd", type=Path, default=None, metavar="DIR",
                        help="run the command here (instead of `cd DIR &&`)")
    parser.add_argument("--expect-fail", action="store_true",
                        help="succeed only if the command FAILS (pin check)")
    parser.add_argument("--reject-exit", type=int, action="append", default=[],
                        metavar="N",
                        help="with --expect-fail: exit N is the command "
                             "refusing for its own reason, not the pin firing "
                             f"-- end with {EXIT_GATE_REFUSED} (repeatable)")
    parser.add_argument("--keep", action="store_true",
                        help="leave the edits in place (debugging this script)")
    parser.add_argument("--selftest", action="store_true",
                        help="run this script's own restore tests and exit")
    parser.add_argument("--recover", action="store_true",
                        help="undo the mutations of killed runs in this tree "
                             "and exit (every run also does it first)")
    parser.add_argument("command", nargs=argparse.REMAINDER, metavar="-- CMD",
                        help="the command to run, after a bare --")
    parser.set_defaults(_order={})
    options = parser.parse_args()

    # Without --expect-fail the command's code is passed through untouched, so
    # the flag would do nothing -- refused rather than silently ignored. A 0 is
    # a pass, which --expect-fail already refuses. Checked before --recover,
    # which would otherwise act on a command line it calls wrong.
    if options.reject_exit and not options.expect_fail:
        parser.error("--reject-exit needs --expect-fail")
    if 0 in options.reject_exit:
        parser.error("--reject-exit 0 makes no sense: a passing command "
                     "already fails --expect-fail")

    if options.recover:
        folder = journal_dir(Path.cwd() / "_")
        return 0 if preflight(folder, set()) else 4

    command = options.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("no command given; put it after a bare --")

    try:
        edits = collect_edits(options)
    except EditError as exc:
        print(f"try_patch: {exc}", file=sys.stderr)
        return 2

    # Leave no unprotected setup between mutation and the restore scope.
    status = 1
    started = False
    restored = True
    markers: dict[str, Path] = {}
    offsets: dict[Path, int] = {}
    voided = ""
    preparing = True
    void_file = None
    keys = (VOID_FILE_ENV, VOID_ERROR_ENV)

    def inherited_paths() -> dict[str, Path]:
        return {key: Path(inherited_void) for key in keys
                if (inherited_void := os.environ.get(key))}

    gone = missing_script(command, options.cwd or Path.cwd())
    if gone is not None:
        where = f" in {options.cwd}" if options.cwd else ""
        reason = (f"the command never RAN: its script {gone} does not exist"
                  f"{where}, so it proves nothing about the pin")
        print(f"try_patch: {reason}; nothing was mutated", file=sys.stderr)
        _propagate_void(reason, None, dict.fromkeys(inherited_paths().values(), 0))
        return 127

    # Claim, then scan (RunJournal.claim says why), and both before any original
    # is snapshotted: a killed run's mutation recovered AFTER this run read the
    # file would become this run's "original".
    journal = RunJournal(command, options.cwd)
    try:
        journal.claim([path for path, _, _ in edits])
        targets = {path.resolve() for path, _, _ in edits}
        for folder in journal.folders():
            if not preflight(folder, targets, journal.own_entries()):
                journal.finish(remove=True)
                return 4
    except JournalError as exc:
        print(f"try_patch: {exc}", file=sys.stderr)
        journal.finish(remove=True)
        return 2
    except BaseException:
        journal.finish(remove=True)
        raise

    # Every edit is worked out in memory first, and each file is written ONCE
    # with its final text. Written edit by edit, a death between two edits of
    # one file left an intermediate text that was neither the journalled
    # original nor the journalled mutation, so recovery refused it; and a bad
    # pattern now fails before anything is written at all.
    # Keyed by resolved path, so repeated edits of one file share one snapshot
    # of its pre-run bytes; insertion-ordered, so restore reports files in the
    # order the caller named them.
    plans: dict[Path, Touched] = {}
    try:
        for number, (path, old, new) in enumerate(edits, start=1):
            key = path.resolve()
            plan = plans.get(key)
            if plan is None:
                try:
                    identity = path.stat()
                except OSError as exc:
                    raise EditError(f"cannot read {path}: {exc}") from exc
                if not identity.st_ino or not stat.S_ISREG(identity.st_mode):
                    raise EditError(f"cannot verify regular file identity for {path}")
                original, _ = read_text(path)
                plan = plans[key] = Touched(path, original, original, identity)
            # `before` already carries any earlier edit of the same file, which
            # is what makes stacked edits compose.
            before = plan.expected
            try:
                after, hits = apply_replacement(before, old, new, options.regex,
                                                options.count,
                                                is_uniform_crlf(before))
            except EditError as exc:
                # The engine's refusal names no flag, and with stacked edits
                # "the text to find is empty" does not say WHICH. An empty
                # replacement only ever comes from --remove (an empty --new is
                # refused by Triple), so `new` tells the two spellings apart.
                flag = "--remove" if not new else "--old"
                raise EditError(
                    f"edit {number} ({flag} in {path}): {exc}") from exc
            plan.expected = after
            plan.diagnostics.append(f"try_patch: {path}: {hits} occurrence(s) mutated")
            plan.diagnostics.extend(changed_lines(before, after, limit=4))
    except EditError as exc:
        print(f"try_patch: {exc}", file=sys.stderr)
        journal.finish(remove=True)
        return 2
    except BaseException:
        journal.finish(remove=True)
        raise

    # Apply every file before running anything: a half-applied mutation would
    # test a state that neither branch of the comparison describes.
    touched: dict[Path, Touched] = {}
    try:
        for key, plan in plans.items():
            touched[key] = plan
            _write_mutation(plan, key, journal)
            journal.written(key)
            invalidate_bytecode(plan.display)
            for line in plan.diagnostics:
                report(line)
            if os.environ.get(SELFTEST_DIE_ENV) == str(len(touched)):
                # The selftest's stand-in for TaskStop: gone without a `finally`
                # after that many files were written.
                os._exit(SELFTEST_DIE_CODE)
    except (EditError, JournalError) as exc:
        report(f"try_patch: {exc}", file=sys.stderr)
        restored = restore(touched, journal, applying=True)
        return 2 if restored else 3
    except BaseException:
        # Ctrl-C between two files would otherwise leave the earlier ones
        # mutated: the `finally` below only covers the command.
        restore(touched, journal, applying=True)
        raise

    try:
        # Allocation can fail after mutation, so it belongs to the restore
        # scope too. Nested runs share the marker; only its creator removes it.
        # Discover both paths before touching either file. Even a failed
        # stat must reach the owner through the other inherited marker.
        inherited = {key: path.absolute() for key, path in inherited_paths().items()}
        offsets = dict.fromkeys(inherited.values(), 0)
        for void_file in offsets:
            offsets[void_file] = void_file.stat().st_size
        markers.update(inherited)
        for key in keys:
            if key not in markers:
                void_file = None
                void_handle, void_name = tempfile.mkstemp(prefix="try_patch_void_", suffix=".txt")
                markers[key] = Path(void_name)
                os.close(void_handle)
        preparing = False
        print(f"try_patch: running {' '.join(command)}", flush=True)
        status = subprocess.call([resolve_program(command[0]), *command[1:]],
                                 cwd=options.cwd, shell=False,
                                 env={**os.environ, **{k: str(v) for k, v in markers.items()},
                                      PROOF_ID_ENV: secrets.token_hex(16)})
        started = True
    except (KeyboardInterrupt, OSError) as exc:
        interrupted = isinstance(exc, KeyboardInterrupt)
        status = 130 if interrupted else 127
        if preparing:
            location = f" {void_file}" if void_file is not None else ""
            detail = "interrupted" if interrupted else str(exc)
            reason = f"cannot prepare verdict marker{location}: {detail}"
            report(f"try_patch: {reason}", file=sys.stderr)
            # An interrupt can precede even the first offset lookup.
            targets = offsets or dict.fromkeys(inherited_paths().values(), 0)
            _propagate_void(reason, void_file, targets)
        elif interrupted:
            report("try_patch: interrupted", file=sys.stderr)
        else:
            report(f"try_patch: cannot run the command: {exc}", file=sys.stderr)
    finally:
        if options.keep:
            # Asked for, so not a mutation to undo behind the caller's back.
            restored = journal.finish(remove=True, keep=True)
            if restored:
                report("try_patch: --keep, files left mutated")
        else:
            restored = restore(touched, journal)
        for void_file in markers.values():
            if preparing and void_file in offsets:
                continue
            reason = _read_void(void_file, offsets)
            voided = voided or reason

    if voided:
        report(f"try_patch: the command said it judged nothing ({VOID_FILE_ENV}): "
              f"{voided}", file=sys.stderr)
    if not restored:
        # A failed restore outranks whatever the command reported: the tree is
        # wrong, and that is the thing the caller must act on.
        return 3
    if preparing:
        return status
    if options.expect_fail:
        # A command that never STARTED is not a pin that fired. Windows makes
        # this the likely outcome rather than an exotic one: `npx`, `npm` and
        # friends are .cmd shims, and shell=False cannot launch them, so
        # `--expect-fail -- npx vitest run` used to report "failed as expected"
        # having run no test at all. That reads as a green mutation table --
        # every row of it -- which is worse than no table, and it has already
        # been believed once (2026-08-18, slice U2). Say it instead.
        if not started:
            print("try_patch: the command never RAN, so it proves nothing about "
                  "the pin. On Windows a .cmd shim (npx, npm, tsc) needs its "
                  "real name -- npx.cmd -- because the command is spawned "
                  "without a shell.", file=sys.stderr)
            return 127
        if voided:
            # Ahead of the 0 check too: a run that judged nothing passed
            # nothing either.
            print("try_patch: so it proves nothing about the pin -- fix what "
                  "it names and rerun", file=sys.stderr)
            return EXIT_GATE_REFUSED
        if status == 0:
            print("try_patch: the command PASSED without the fix -- the pin "
                  "does not pin anything", file=sys.stderr)
            return 1
        if status == EXIT_TEMPFAIL:
            print(f"try_patch: the command exited {EXIT_TEMPFAIL} (EX_TEMPFAIL: "
                  "a temporary failure, e.g. a probe that found the machine "
                  "busy), so it judged nothing and proves nothing about the "
                  "pin -- rerun", file=sys.stderr)
            return EXIT_TEMPFAIL
        if status == EXIT_GATE_REFUSED:
            print(f"try_patch: the command exited {EXIT_GATE_REFUSED}, so it "
                  "judged nothing -- fix the command and rerun", file=sys.stderr)
            return EXIT_GATE_REFUSED
        if status in options.reject_exit:
            print(f"try_patch: the command refused for its own reason (exit "
                  f"{status}, named by --reject-exit), so it proves nothing "
                  "about the pin -- fix the command and rerun",
                  file=sys.stderr)
            return EXIT_GATE_REFUSED
        print(f"try_patch: the command failed as expected (exit {status})")
        return 0
    return status


def _read_void(path: Path, inherited: dict[Path, int]) -> str:
    """The first non-blank refusal after a byte offset, or an empty string;
    only the owning run removes the file."""
    owned = path not in inherited
    try:
        with path.open("rb") as handle:
            # Ignore earlier siblings' refusals. The owner reads all rows.
            void_offset = inherited.get(path, 0)
            handle.seek(void_offset)
            text = handle.read().decode("utf-8", errors="replace")
    except OSError as exc:
        text = f"cannot read verdict marker {path}: {exc}"
        _propagate_void(text, path, inherited)
    else:
        # A caller that supplied only one marker cannot see this file.
        # Relay even a successfully read refusal before removing our copy.
        text = next((line.strip() for line in text.splitlines() if line.strip()), "")
        if owned and text and inherited:
            _propagate_void(text, path, inherited)
    if owned:
        try:
            path.unlink()
        except OSError:
            pass
    return text


def _propagate_void(text: str, path: "Path | None", inherited: dict[Path, int]) -> None:
    # Prefer the other file. A single inherited marker may still allow
    # appends, but never recreate a missing marker and hide its loss.
    for target in sorted(inherited, key=lambda candidate: candidate == path):
        try:
            with open(target, "a", encoding="utf-8", errors="backslashreplace",
                      opener=lambda name, flags: os.open(name, flags & ~os.O_CREAT)) as marker:
                marker.write(f"\n{text}\n")
            break
        except OSError as write_error:
            print(f"try_patch: cannot propagate refusal to {target}: {write_error}",
                  file=sys.stderr)


# The options missing_script() can step over. An option of node named in neither
# set may take the next word as its value, so it ends the search.
PYTHON_VALUED = ("--check-hash-based-pycs",)
NODE_VALUED = frozenset((
    "-r", "--require", "--import", "--loader", "--experimental-loader",
    "-C", "--conditions", "--tsconfig"))
NODE_BARE = frozenset((
    "-c", "--check", "--no-warnings", "--no-deprecation", "--no-cache", "--expose-gc", "--inspect",
    "--inspect-brk", "--enable-source-maps", "--trace-warnings",
    "--trace-uncaught", "--trace-deprecation", "--throw-deprecation"))
# Node runs what these hold: the next word is an argument, no script.
NODE_INLINE = ("--eval", "--print", "--run")


def missing_script(command: list[str], cwd: Path) -> "str | None":
    """The script `command` hands to Python, node or tsx when no such file is
    there, else None.

    The interpreter starts and refuses, so the OSError guard in main() does not
    see it, and its exit code cannot tell: Python's 2 and node's 1 are also what
    a check says when it catches the mutation. Hence the file is looked for up
    front, and only when the command line names it beyond doubt -- a wrong
    refusal costs a true proof. A script behind a runner (npm, a wrapper) is the
    runner's to report, through VOID_FILE_ENV.
    """
    program, *rest = command
    name = re.sub(r"\.(exe|cmd)$", "", re.split(r"[\\/]", program)[-1].lower())
    if name == "npx" and rest:
        name, *rest = rest
    python = re.fullmatch(r"py|python[\d.]*", name) is not None
    if not python and name not in ("node", "tsx"):
        return None
    words = iter(rest)
    for word in words:
        if word == "--":
            # The end of the options: the next word is the script, or stdin.
            word = next(words, "-")
            if word == "-":
                return None
            break
        if word == "-":
            return None
        if not word.startswith("-"):
            break
        if python:
            if word in PYTHON_VALUED:
                next(words, None)
            elif not word.startswith("--") and not (
                    name == "py" and re.match(r"-(\d|V:)", word)):
                # A cluster of letters: -Im is -I -m, and -Werror is -W error.
                taking = re.search(r"[cmWX]", word)
                if taking and taking.group() in "cm":
                    return None
                if taking and taking.end() == len(word):
                    next(words, None)
        elif word in NODE_VALUED:
            next(words, None)
        elif word not in NODE_BARE:
            option, valued, _ = word.partition("=")
            if not (valued and option.startswith("--")) or option in NODE_INLINE:
                return None
    else:
        return None
    # `tsx watch x.ts`: a word with no extension may be a subcommand, and
    # node finds `x` as x.js.
    if not python and (not re.search(r"\.[cm]?[jt]sx?$", word) or "://" in word):
        return None
    return None if (cwd / word).exists() else word


def resolve_program(name: str) -> str:
    """Turn a bare command name into something CreateProcess can launch.

    The command is spawned WITHOUT a shell (a shell would re-parse the caller's
    quoting), and on Windows that means the name is not resolved through
    PATHEXT: `npx`, `npm`, `tsx`, `vitest` are .cmd shims, so the obvious
    spelling raised WinError 2 and -- before the guard above -- read as a pin
    that fired. Resolving here lets the natural spelling work instead of
    demanding `npx.cmd` from every caller.

    Two traps this walks around, both measured rather than assumed:

    - since 3.12 `shutil.which` can answer with an EXTENSIONLESS file
      (cpython#109590), and `node_modules/.bin` is full of exactly those --
      bash shims CreateProcess cannot start. So a PATHEXT match is preferred
      over which()'s first answer, and only then does its answer stand;
    - once the name resolves to a .cmd, CreateProcess implicitly starts
      cmd.exe, whose escaping rules are not the ones Python quoted for
      (CVE-2024-24576, "BatBadBut"). Harmless here because the arguments are
      the caller's own command line -- but do NOT grow this into passing file
      contents or anything else untrusted through it.

    Anything unresolvable is handed back untouched: the OSError that follows is
    a better message than a guess, and non-Windows needs none of this.
    """
    if os.name != "nt" or os.path.dirname(name):
        return name
    exts = [ext for ext in os.environ.get("PATHEXT", "").split(os.pathsep) if ext]
    for ext in exts:
        found = shutil.which(name + ext)
        if found:
            return found
    return shutil.which(name) or name


def _rollback_apply(entry: Touched, key: Path, journal: RunJournal) -> bool:
    """Return whether we wrote the original. Leave ambiguous bytes for recovery."""
    if not entry.truncate_attempted:
        return False
    path = entry.display
    if path.resolve(strict=True) != key or not os.path.samestat(entry.identity, path.stat()):
        raise EditError("cannot confirm original file identity")
    original = entry.original.encode("utf-8")
    current = path.read_bytes()
    if current == original:
        return False
    expected = entry.expected.encode("utf-8")
    # Only a write that actually began and failed can explain a truncated
    # prefix (including an empty file or half a UTF-8 character).
    partial = (not entry.write_complete and expected.startswith(current)
               and (entry.write_started or not current))
    if not partial and current != expected:
        raise EditError("unexpected contents during apply; left untouched, journal retained")
    try_patch_journal.restore_verified(
        path, [entry.identity.st_dev, entry.identity.st_ino], current, original,
        journal.restore_item(key))
    return True


def restore(touched: "dict[Path, Touched]", journal: RunJournal, *, applying: bool = False) -> bool:
    """Put every touched file back. Returns False if any file is left wrong.

    One pass per FILE, never per edit: writing a file more than once here is
    how the old version undid its own restore (see Touched). The write is
    followed by a read-back compared byte for byte, because a write that lands
    on a read-only or externally-held file is exactly the case where a silent
    "restored" line would be a lie.

    A file that no longer holds the mutation we wrote was edited by the command
    itself -- a formatter, a codegen step, a test that rewrites a snapshot. The
    restore below discards that work as requested and names the change.
    """
    pending = journal.guard_restore()
    for key, entry in touched.items():
        if key in pending:
            continue
        path = entry.display
        try:
            if applying:
                if _rollback_apply(entry, key, journal):
                    report(f"try_patch: restored {path}")
                continue
            current, _ = read_text(path)
            if current not in (entry.expected, entry.original):
                report(f"try_patch: {path} was changed by the command; "
                      "those changes are being discarded with the mutation",
                      file=sys.stderr)
            item = journal.restore_item(key)
            with path.open("wb") as stream:
                # A successful open already truncated the file.
                item["manual"] = True
                stream.write(entry.original.encode("utf-8"))
            invalidate_bytecode(path)
            check, _ = read_text(path)
            if check != entry.original:
                pending.add(key)
                report(f"try_patch: RESTORE FAILED for {path}", file=sys.stderr)
            else:
                report(f"try_patch: restored {path}")
        except (EditError, OSError) as exc:
            pending.add(key)
            report(f"try_patch: RESTORE FAILED for {path}: {exc}",
                  file=sys.stderr)
    journal.finish(remove=not pending, pending=pending)
    return not pending


# --------------------------------------------------------------------------
# selftest
#
# There is no test runner under tools/, and this script must keep working when
# the repo it edits does not build, so its regression lives in the script:
# `python try_patch.py --selftest`, no arguments, no fixtures, nothing touched
# outside a temp directory.
#
# Edit and restore cases run THIS FILE as a subprocess, except for write
# fault injection, which calls main() with a patched Path.open. That is
# deliberate: the defect these pin -- several edits of one file restoring the
# file to a half-mutated state -- lived in the seam between collecting edits
# and restoring them, and an in-process call to a helper would have stepped
# straight over it. What is asserted is the only thing a caller can see: the
# exit code, and the bytes on disk afterwards.
# --------------------------------------------------------------------------

GUARDS = b"guardA = true;\nguardB = true;\nguardC = true;\n"

# `pass` and a non-zero exit, spelled with this interpreter so the selftest
# needs nothing on PATH.
CMD_OK = ["--", sys.executable, "-c", "pass"]
CMD_FAIL = ["--", sys.executable, "-c", "raise SystemExit(7)"]
CMD_COUNT_FALSE = [
    "--", sys.executable, "-c",
    "import pathlib, sys;"
    "sys.exit(0 if pathlib.Path('victim.cpp').read_text().count('false') == 3"
    " else 9)",
]
CMD_REWRITE = [
    "--", sys.executable, "-c",
    "import pathlib; pathlib.Path('victim.cpp').write_text('the command '"
    "'was here\\n')",
]


class SelftestFailure(Exception):
    pass


def _expect(condition: bool, message: str) -> None:
    if not condition:
        raise SelftestFailure(message)


def _selftest_env() -> dict[str, str]:
    # A selftest may itself be a mutation judge. Its fixtures must not write
    # refusals into that caller's marker or inherit another fixture's refusal.
    return {key: value for key, value in os.environ.items()
            if key not in (VOID_FILE_ENV, VOID_ERROR_ENV)}


def _run(work: Path, *args: str,
         env: "dict[str, str] | None" = None) -> "subprocess.CompletedProcess[str]":
    return subprocess.run([sys.executable, str(Path(__file__).resolve()), *args],
                          cwd=work, capture_output=True, text=True,
                          env=_selftest_env() if env is None else env)


def _victim(work: Path, body: bytes = GUARDS) -> Path:
    path = work / "victim.cpp"
    path.write_bytes(body)
    return path


def _expect_bytes(path: Path, expected: bytes, result) -> None:
    actual = path.read_bytes()
    _expect(actual == expected,
            f"file not restored: {actual!r} != {expected!r}\n"
            f"--- exit {result.returncode}\n{result.stdout}{result.stderr}")


def _flip(name: str) -> list[str]:
    return ["--file", "victim.cpp",
            "--old", f"{name} = true;", "--new", f"{name} = false;"]


def _case_stacked_edits_of_one_file(work: Path) -> None:
    """The incident: three edits of one file left two of them behind."""
    victim = _victim(work)
    result = _run(work, *_flip("guardA"), *_flip("guardB"), *_flip("guardC"),
                  *CMD_OK)
    _expect(result.returncode == 0, f"exit {result.returncode}: {result.stderr}")
    _expect_bytes(victim, GUARDS, result)
    _expect_no_journal(work)


def _case_stacked_edits_all_reach_the_command(work: Path) -> None:
    """...and the restore must not be bought by dropping the later edits."""
    victim = _victim(work)
    result = _run(work, *_flip("guardA"), *_flip("guardB"), *_flip("guardC"),
                  *CMD_COUNT_FALSE)
    _expect(result.returncode == 0,
            f"the command did not see all 3 mutations (exit "
            f"{result.returncode})\n{result.stdout}{result.stderr}")
    _expect_bytes(victim, GUARDS, result)


def _case_same_file_spelled_two_ways(work: Path) -> None:
    victim = _victim(work)
    result = _run(work,
                  "--file", "victim.cpp",
                  "--old", "guardA = true;", "--new", "guardA = false;",
                  "--file", str(victim.resolve()),
                  "--old", "guardB = true;", "--new", "guardB = false;",
                  *CMD_OK)
    _expect(result.returncode == 0, f"exit {result.returncode}: {result.stderr}")
    _expect_bytes(victim, GUARDS, result)


def _expect_refused_unrun(work: Path, victim: Path, args: "list[str]",
                          names: str) -> None:
    """`args` under --expect-fail with a FAILING command: exit 2, nothing run.

    The failing command is the point: it is what made the vacuous pin pass --
    a mutation nobody chose broke the command, and the run said "failed as
    expected".
    """
    result = _run(work, "--expect-fail", *args, *CMD_FAIL)
    shown = f"{args}: exit {result.returncode}\n{result.stdout}{result.stderr}"
    _expect(result.returncode == 2, f"not refused -- {shown}")
    _expect("try_patch: running" not in result.stdout,
            f"the command ran -- {shown}")
    _expect(names in " ".join(result.stderr.split()),
            f"the refusal does not say {names!r} -- {shown}")
    _expect_bytes(victim, GUARDS, result)
    _expect_no_journal(work)


def _case_an_empty_new_is_refused(work: Path) -> None:
    """Every empty --new, including the bare one PowerShell 5.1 makes of
    `--new ""` -- before the next flag and before the bare `--`, the two places
    it lands. Deleting is --remove (see the --new add_argument).
    """
    victim = _victim(work)
    old = ["--file", "victim.cpp", "--old", "guardA = true;"]
    for args in ([*old, "--new", *_flip("guardB")],
                 [*_flip("guardB"), *old, "--new"],
                 [*old, "--new="],
                 [*old, "--new", ""]):
        _expect_refused_unrun(work, victim, args, "use --remove TEXT")


def _case_a_dash_new_value_names_the_equals_spelling(work: Path) -> None:
    """`--new -x` arrives bare -- argparse takes `-x` for a flag -- so the
    refusal must say how to pass it, not only that the text was missing.
    """
    victim = _victim(work)
    _expect_refused_unrun(
        work, victim,
        ["--file", "victim.cpp", "--old", "guardA = true;", "--new", "-x"],
        "a value starting with '-' needs --new=TEXT")


def _case_a_text_git_bash_may_have_rewritten_is_refused(work: Path) -> None:
    """`--remove "// x"` arrives from Git Bash as `/ x`, matches inside the comment
    and leaves a lone slash: the command breaks, and that is no caught mutation.
    Nor is `--new "a=//x"`, which arrives as `a=/x`. An edit with no slash runs.
    """
    victim = _victim(work)
    edit = ["--file", "victim.cpp"]
    kept = {name: os.environ.pop(name, None) for name in ("MSYSTEM", "MSYS_NO_PATHCONV")}
    try:
        os.environ["MSYSTEM"] = "MINGW64"
        for args in ([*edit, "--remove", "/ note"],
                     [*edit, "--old", "/ note", "--new", "X"],
                     [*edit, "--old", "guardA = true;", "--new", "/ guardA"],
                     [*edit, "--old", "guardA = true;", "--new", "guardA =/x"]):
            _expect_refused_unrun(work, victim, args, "MSYS_NO_PATHCONV=1")
        plain = _run(work, *_flip("guardA"), *CMD_OK)
        _expect(plain.returncode == 0, f"exit {plain.returncode}: {plain.stderr}")
    finally:
        for name, value in kept.items():
            os.environ.pop(name, None)
            if value is not None:
                os.environ[name] = value


def _case_an_empty_old_is_refused(work: Path) -> None:
    """The measured repro: `--old= --new X --count any` made `ab` `XaXbX`.

    Refused by apply_replacement itself, so every spelling that ends in an
    empty pattern is covered, --regex and --remove included; the refusal
    names the edit, because with stacked edits the engine's words alone do
    not say which one came empty.
    """
    victim = _victim(work)
    edit = ["--file", "victim.cpp"]
    for args, which in (
            ([*edit, "--old=", "--new", "X", "--count", "any"], "edit 1 (--old"),
            ([*edit, "--regex", "--old=", "--new", "X", "--count", "any"],
             "edit 1 (--old"),
            ([*edit, "--remove=", "--count", "any"], "edit 1 (--remove"),
            ([*_flip("guardA"), *edit, "--old", "", "--new", "X"],
             "edit 2 (--old")):
        _expect_refused_unrun(work, victim, args,
                              f"{which} in victim.cpp): the text to find is "
                              "empty")


def _case_a_regex_residue_of_a_lost_value_is_refused(work: Path) -> None:
    """What a lost value leaves inside a typed regex: `"($x)"` -> `()`,
    `"(?i)$x"` -> `(?i)`. Each matches empty at every position -- the empty
    pattern's signature, which apply_replacement refuses -- and under
    --count any --expect-fail each used to be a vacuous "failed as expected".
    """
    victim = _victim(work)
    for residue in ("()", "(?:)", "(?i)", "(?x)"):
        _expect_refused_unrun(
            work, victim,
            ["--file", "victim.cpp", "--regex", "--old", residue,
             "--new", "X", "--count", "any"],
            "matches the empty string at every position")


def _case_remove_pairs_with_its_own_file(work: Path) -> None:
    """--remove between two ordinary triples must not shift their pairing."""
    victim = _victim(work)
    result = _run(work, *_flip("guardA"),
                  "--file", "victim.cpp", "--remove", "guardB = true;\n",
                  *_flip("guardC"), "--", sys.executable, "-c",
                  "import pathlib, sys; t = pathlib.Path('victim.cpp').read_text();"
                  " sys.exit(0 if t == 'guardA = false;\\nguardC = false;\\n'"
                  " else 9)")
    _expect(result.returncode == 0,
            f"exit {result.returncode}\n{result.stdout}{result.stderr}")
    _expect_bytes(victim, GUARDS, result)


def _case_failing_command_restores_and_reports(work: Path) -> None:
    victim = _victim(work)
    result = _run(work, *_flip("guardA"), *_flip("guardB"), *CMD_FAIL)
    _expect(result.returncode == 7,
            f"command exit not passed through: {result.returncode}")
    _expect_bytes(victim, GUARDS, result)


def _case_expect_fail_accepts_a_failing_command(work: Path) -> None:
    victim = _victim(work)
    result = _run(work, "--expect-fail", *_flip("guardA"), *_flip("guardB"),
                  *CMD_FAIL)
    _expect(result.returncode == 0, f"exit {result.returncode}: {result.stderr}")
    _expect_bytes(victim, GUARDS, result)


def _case_expect_fail_rejects_a_passing_command(work: Path) -> None:
    victim = _victim(work)
    result = _run(work, "--expect-fail", *_flip("guardA"), *_flip("guardB"),
                  *CMD_OK)
    _expect(result.returncode == 1,
            f"a pin that pins nothing must fail: exit {result.returncode}")
    _expect_bytes(victim, GUARDS, result)


def _case_reject_exit_voids_the_proof(work: Path) -> None:
    """A gate's own refusal code (a typo'd suite name, a missing exe) must not
    read as the mutation caught: --reject-exit names it, and the run ends
    EXIT_GATE_REFUSED with the reason, not "failed as expected".
    """
    victim = _victim(work)
    result = _run(work, "--expect-fail", "--reject-exit", "5",
                  "--reject-exit", "7", *_flip("guardA"), *CMD_FAIL)
    shown = f"exit {result.returncode}\n{result.stdout}{result.stderr}"
    _expect(result.returncode == EXIT_GATE_REFUSED, f"not refused -- {shown}")
    _expect("failed as expected" not in result.stdout, f"counted -- {shown}")
    _expect("refused for its own reason (exit 7," in result.stderr,
            f"the reason is not named -- {shown}")
    _expect_bytes(victim, GUARDS, result)


def _case_tempfail_judges_nothing_by_default(work: Path) -> None:
    """EX_TEMPFAIL (a probe that waited out a busy machine and never started)
    is not the mutation caught, though no --reject-exit names it: the run ends
    EXIT_TEMPFAIL, saying "rerun", and "failed as expected" is never printed.
    """
    victim = _victim(work)
    result = _run(work, "--expect-fail", "--reject-exit", "5", *_flip("guardA"),
                  "--", sys.executable, "-c",
                  f"raise SystemExit({EXIT_TEMPFAIL})")
    shown = f"exit {result.returncode}\n{result.stdout}{result.stderr}"
    _expect(result.returncode == EXIT_TEMPFAIL, f"not passed through -- {shown}")
    _expect("failed as expected" not in result.stdout, f"counted -- {shown}")
    _expect("judged nothing" in result.stderr and "rerun" in result.stderr,
            f"the reason is not named -- {shown}")
    _expect_bytes(victim, GUARDS, result)


def _case_void_file_voids_the_proof(work: Path) -> None:
    """A refusal deep under the command (a runner that turned it into an
    ordinary 1) writes its line into VOID_FILE_ENV's file: under --expect-fail
    that is EXIT_GATE_REFUSED with the line, never "failed as expected" -- nor
    "pin pins nothing" for a 0; without --expect-fail the code passes through.
    The file is gone afterwards."""
    victim = _victim(work)
    say = (f"import os; void = os.environ[{VOID_FILE_ENV!r}]; "
           "open(void, 'a').write('no broker; refused\\n'); "
           "open('seen.txt', 'w').write(void)")
    for code, flags, expected in ((1, ["--expect-fail"], EXIT_GATE_REFUSED),
                                  (0, ["--expect-fail"], EXIT_GATE_REFUSED),
                                  (1, [], 1)):
        result = _run(work, *flags, *_flip("guardA"), "--", sys.executable, "-c",
                      f"{say}; raise SystemExit({code})")
        shown = f"{flags} {code}: exit {result.returncode}\n{result.stdout}{result.stderr}"
        _expect(result.returncode == expected, f"wrong verdict -- {shown}")
        _expect("failed as expected" not in result.stdout, f"counted -- {shown}")
        _expect("judged nothing" in result.stderr and "no broker; refused" in result.stderr,
                f"the line is not named -- {shown}")
        _expect(not Path((work / "seen.txt").read_text()).exists(),
                f"the void file is left behind -- {shown}")
        _expect_bytes(victim, GUARDS, result)
    plain = _run(work, "--expect-fail", *_flip("guardA"), *CMD_FAIL)
    _expect(plain.returncode == 0, "an untouched void file voided the proof -- "
            f"exit {plain.returncode}\n{plain.stdout}{plain.stderr}")


def _case_nested_void_file_voids_the_outer_proof(work: Path) -> None:
    """A nested refusal survives both try_patch and a runner rewriting exits."""
    victim = _victim(work)
    other = work / "other.cpp"
    other.write_bytes(GUARDS)
    say = (f"import os; void = os.environ[{VOID_FILE_ENV!r}]; "
           "open(void, 'a').write('no core broker; refused\\n'); "
           "open('seen.txt', 'w').write(void); raise SystemExit(1)")
    for inner_flags, outer_flags, expected in (
            (["--expect-fail"], ["--expect-fail"], EXIT_GATE_REFUSED),
            ([], ["--expect-fail"], EXIT_GATE_REFUSED),
            ([], [], 1)):
        inner = [sys.executable, str(Path(__file__).resolve()), *inner_flags,
                 "--file", str(other), "--old", "guardB = true;",
                 "--new", "guardB = false;", "--", sys.executable, "-c", say]
        # An aggregator hides the inner exit code: the marker must survive.
        runner = (f"import subprocess; subprocess.call({inner!r}); "
                  "raise SystemExit(1)")
        result = _run(work, *outer_flags, *_flip("guardA"),
                      "--", sys.executable, "-c", runner)
        shown = f"exit {result.returncode}\n{result.stdout}{result.stderr}"
        _expect(result.returncode == expected, f"wrong verdict -- {shown}")
        _expect("failed as expected" not in result.stdout, f"counted -- {shown}")
        _expect(result.stderr.count("no core broker; refused") == 2,
                f"both runs must report judged nothing -- {shown}")
        _expect(not Path((work / "seen.txt").read_text()).exists(),
                f"the outer marker outlived its owner -- {shown}")
        _expect_bytes(victim, GUARDS, result)
        _expect_bytes(other, GUARDS, result)
        _expect_no_journal(work)


def _case_nested_run_gets_a_proof_id_of_its_own(work: Path) -> None:
    """PROOF_ID_ENV: the outer command and a nested run's command see two
    different fresh tokens, though they share the void file."""
    _victim(work)
    other = work / "other.cpp"
    other.write_bytes(GUARDS)
    record = ("import os, sys; from pathlib import Path; "
              f"Path(sys.argv[1]).write_text(os.environ[{PROOF_ID_ENV!r}] + ' ' + os.environ[{VOID_FILE_ENV!r}])")
    inner = [sys.executable, str(Path(__file__).resolve()), "--file", str(other), "--old", "guardB = true;",
             "--new", "guardB = false;", "--", sys.executable, "-c", record, "inner.txt"]
    runner = (f"import subprocess, sys; subprocess.check_call([sys.executable, '-c', {record!r}, 'outer.txt']); "
              f"raise SystemExit(subprocess.call({inner!r}))")
    result = _run(work, *_flip("guardA"), "--", sys.executable, "-c", runner)
    shown = f"exit {result.returncode}\n{result.stdout}{result.stderr}"
    _expect(result.returncode == 0, f"the runs failed -- {shown}")
    outer_id, outer_void = (work / "outer.txt").read_text().split(" ", 1)
    inner_id, inner_void = (work / "inner.txt").read_text().split(" ", 1)
    _expect(len(outer_id) == 32 and len(inner_id) == 32, f"not a fresh token: {outer_id!r} {inner_id!r}")
    _expect(outer_id != inner_id, f"the nested run reused the outer proof id {outer_id}")
    _expect(Path(outer_void).resolve() == Path(inner_void).resolve(), "the nested run did not share the void file")


def _case_sibling_nested_runs_ignore_prior_refusals(work: Path) -> None:
    """A refused row must not poison the next row in a mutation table."""
    victim = _victim(work)
    other = work / "other.cpp"
    other.write_bytes(GUARDS)
    inner = [sys.executable, str(Path(__file__).resolve()), "--expect-fail",
             "--file", str(other), "--old", "guardB = true;",
             "--new", "guardB = false;", "--", sys.executable, "-c"]
    refuse = ("import os; from pathlib import Path; "
              f"Path(os.environ[{VOID_FILE_ENV!r}]).write_bytes("
              "'refused: \\u00e9\\n'.encode('utf-8')); raise SystemExit(1)")
    caught = ("from pathlib import Path; "
              "raise SystemExit(7 if 'guardB = false;' in "
              "Path('other.cpp').read_text() else 0)")
    runner = (
        "import subprocess\nfrom pathlib import Path\n"
        f"for index, command in enumerate({[inner + [refuse], inner + [caught]]!r}):\n"
        "    result = subprocess.run(command, capture_output=True, text=True)\n"
        "    Path(f'row{index}.txt').write_text("
        "str(result.returncode) + '\\n' + result.stdout + result.stderr, encoding='utf-8')\n"
        "raise SystemExit(1)\n")
    result = _run(work, "--expect-fail", *_flip("guardA"),
                  "--", sys.executable, "-c", runner)
    first = (work / "row0.txt").read_text(encoding="utf-8")
    second = (work / "row1.txt").read_text(encoding="utf-8")
    _expect(first.startswith(f"{EXIT_GATE_REFUSED}\n") and "judged nothing" in first,
            f"first row was not refused: {first}")
    _expect(second.startswith("0\n") and "failed as expected" in second,
            f"second row was not caught: {second}")
    _expect("judged nothing" not in second, f"stale refusal leaked: {second}")
    _expect(result.returncode == EXIT_GATE_REFUSED and "judged nothing" in result.stderr,
            f"owner lost the refusal: {result.stdout}{result.stderr}")
    _expect_bytes(victim, GUARDS, result)
    _expect_bytes(other, GUARDS, result)
    _expect_no_journal(work)


def _case_selftest_with_inherited_void_file(work: Path) -> None:
    """Run every other case with a caller-owned marker, without recursing."""
    marker = work / "parent-void.txt"
    original = b"earlier sibling refused\n"
    marker.write_bytes(original)
    env = dict(_selftest_env(), **{VOID_FILE_ENV: str(marker)})
    runner = (
        f"import sys; sys.path.insert(0, {str(Path(__file__).resolve().parent)!r}); "
        "import try_patch; "
        "try_patch.SELFTEST_CASES = tuple(case for case in try_patch.SELFTEST_CASES "
        f"if case.__name__ != {_case_selftest_with_inherited_void_file.__name__!r}); "
        "sys.argv = [try_patch.__file__, '--selftest']; "
        "raise SystemExit(try_patch.main())")
    result = subprocess.run([sys.executable, "-c", runner], cwd=work,
                            capture_output=True, text=True, env=env)
    _expect(result.returncode == 0,
            f"inherited marker broke selftest: {result.stdout}{result.stderr}")
    _expect(f"{len(SELFTEST_CASES) - 1} cases passed" in result.stdout,
            f"child suite did not finish: {result.stdout}{result.stderr}")
    _expect_bytes(marker, original, result)


def _case_nested_exit_six_is_not_a_caught_mutation(work: Path) -> None:
    """An inner --reject-exit can return 6 without writing a marker."""
    victim = _victim(work)
    other = work / "other.cpp"
    other.write_bytes(GUARDS)
    for flags, expected in ((["--expect-fail"], EXIT_GATE_REFUSED),
                            ([], EXIT_GATE_REFUSED)):
        result = _run(work, *flags, *_flip("guardA"), "--", sys.executable,
                      str(Path(__file__).resolve()), "--expect-fail",
                      "--reject-exit", "5", "--file", str(other),
                      "--old", "guardB = true;", "--new", "guardB = false;",
                      "--", sys.executable, "-c", "raise SystemExit(5)")
        shown = f"exit {result.returncode}\n{result.stdout}{result.stderr}"
        _expect(result.returncode == expected, f"wrong verdict -- {shown}")
        _expect("failed as expected" not in result.stdout, f"counted -- {shown}")
        if flags:
            _expect("judged nothing" in result.stderr, f"not explained -- {shown}")
        _expect_bytes(victim, GUARDS, result)
        _expect_bytes(other, GUARDS, result)
        _expect_no_journal(work)


def _case_deleted_void_file_refuses_proof(work: Path) -> None:
    victim = _victim(work)
    command = ("import os; from pathlib import Path; "
               f"marker = Path(os.environ[{VOID_FILE_ENV!r}]); "
               "marker.write_bytes(b'refused\\n'); marker.unlink(); raise SystemExit(1)")
    for flags, expected in ((["--expect-fail"], EXIT_GATE_REFUSED), ([], 1)):
        result = _run(work, *flags, *_flip("guardA"), "--", sys.executable, "-c", command)
        shown = f"exit {result.returncode}\n{result.stdout}{result.stderr}"
        _expect(result.returncode == expected, f"wrong verdict -- {shown}")
        _expect("cannot read verdict marker" in result.stderr, f"silent loss -- {shown}")
        _expect_bytes(victim, GUARDS, result)
        _expect_no_journal(work)


def _case_missing_inherited_marker(work: Path) -> None:
    # Before offsets exist, the fallback writes to the first inherited path.
    _check_nested_marker_loss(work, "early_interrupt", VOID_ERROR_ENV)
    for key in (VOID_FILE_ENV, VOID_ERROR_ENV):
        for failure in ("missing", "stat", "interrupt"):
            _check_nested_marker_loss(work, failure, key)
    victim = _victim(work)
    absent = work / "stale.txt"
    env = dict(_selftest_env(), **{VOID_FILE_ENV: str(absent)})
    result = _run(work, "--expect-fail", *_flip("guardA"), *CMD_FAIL, env=env)
    shown = f"exit {result.returncode}\n{result.stdout}{result.stderr}"
    _expect(result.returncode == 127 and "try_patch: running" not in result.stdout,
            f"ran without an inherited marker -- {shown}")
    _expect(not absent.exists(), f"recreated a missing marker -- {shown}")
    _expect_bytes(victim, GUARDS, result)
    _expect_no_journal(work)


def _case_nested_void_read_denied(work: Path) -> None:
    for failure in ("delete", "read", "both"):
        _check_nested_marker_loss(work, failure)


def _case_mixed_marker_ownership(work: Path) -> None:
    # The middle run alone owns the file that receives the deepest refusal.
    for key in (VOID_FILE_ENV, VOID_ERROR_ENV):
        _check_nested_marker_loss(work, "stat", key, mixed=True)


def _check_nested_marker_loss(work: Path, failure: str, key: str = VOID_FILE_ENV,
                              *, mixed: bool = False) -> None:
    victim = _victim(work)
    other = work / "other.cpp"
    other.write_bytes(GUARDS)
    script = str(Path(__file__).resolve())
    command = CMD_FAIL
    setup_failure = failure in ("missing", "stat", "interrupt", "early_interrupt")
    if setup_failure:
        command = ["--", sys.executable, "-c", "from pathlib import Path; Path('ran').touch()"]
    elif failure == "delete":
        command = ["--", sys.executable, "-c",
                   "import os; from pathlib import Path; "
                   f"Path(os.environ[{VOID_FILE_ENV!r}]).unlink(); raise SystemExit(1)"]
    argv = [script, "--expect-fail", "--file", str(other), "--old", "guardB = true;",
            "--new", "guardB = false;", *command]
    runner = (
        "import os, runpy, sys\nfrom pathlib import Path\n"
        f"marker = Path(os.environ[{VOID_FILE_ENV!r}])\n"
        f"errors = Path(os.environ[{VOID_ERROR_ENV!r}])\n"
        "Path('seen.txt').write_text(str(marker) + '\\n' + str(errors))\n"
        f"failure = {failure!r}\n"
        f"target = Path(os.environ[{key!r}])\n"
        "peer = errors if target == marker else marker\n"
        "absolute = Path.absolute\n"
        "def interrupt_once(path):\n"
        "    if path == target:\n"
        "        Path.absolute = absolute\n"
        "        raise KeyboardInterrupt\n"
        "    return absolute(path)\n"
        "if failure == 'early_interrupt': Path.absolute = interrupt_once\n"
        "stat = Path.stat\n"
        "def deny_stat(path, *args, **kwargs):\n"
        "    if path == target and failure == 'interrupt': raise KeyboardInterrupt\n"
        "    if path == target: raise PermissionError('injected stat denial')\n"
        "    return stat(path, *args, **kwargs)\n"
        "if failure == 'missing': target.unlink()\n"
        "if failure in ('stat', 'interrupt'): Path.stat = deny_stat\n"
        "def deny(event, args):\n"
        "    if event == 'open' and args[0] == str(marker):\n"
        "        if failure == 'both' or failure == 'read' and args[1] == 'r':\n"
        "            raise PermissionError('injected read denial')\n"
        "sys.addaudithook(deny)\n"
        f"sys.argv = {argv!r}\n"
        "try:\n"
        f"    runpy.run_path({script!r}, run_name='__main__')\n"
        "except SystemExit as exc:\n"
        "    print('inner exit', exc.code)\n"
        "Path.stat = stat\n"
        "print('markers remain', target.exists(), peer.exists())\n"
        "print('peer received refusal', 'cannot prepare verdict marker' in peer.read_text(encoding='utf-8'))\n"
        "raise SystemExit(1)\n")
    if mixed:
        local_key = VOID_ERROR_ENV if key == VOID_FILE_ENV else VOID_FILE_ENV
        middle = work / "middle.cpp"
        middle.write_bytes(GUARDS)
        args = [sys.executable, script, "--expect-fail", "--file", str(middle),
                "--old", "guardA = true;", "--new", "guardA = false;",
                "--", sys.executable, "-c", runner]
        runner = (
            "import os, subprocess\n"
            f"del os.environ[{local_key!r}]\n"
            f"print('middle exit', subprocess.call({args!r}))\n"
            "raise SystemExit(1)\n")
    result = _run(work, "--expect-fail", *_flip("guardA"), "--", sys.executable, "-c", runner)
    shown = f"exit {result.returncode}\n{result.stdout}{result.stderr}"
    inner_exit = 127 if setup_failure else EXIT_GATE_REFUSED
    if failure in ("interrupt", "early_interrupt"):
        inner_exit = 130
    if mixed:
        _expect_bytes(middle, GUARDS, result)
        _expect(f"middle exit {EXIT_GATE_REFUSED}" in result.stdout, f"middle counted -- {shown}")
        _expect(result.stderr.count("injected stat denial") == 3, f"lost reason -- {shown}")
    _expect(f"inner exit {inner_exit}" in result.stdout, f"inner counted -- {shown}")
    _expect(result.returncode == EXIT_GATE_REFUSED, f"outer counted -- {shown}")
    reason = "cannot read verdict marker" if failure == "delete" else "injected read denial"
    if setup_failure:
        _expect("peer received refusal True" in result.stdout, f"peer missed refusal -- {shown}")
        _expect("cannot prepare verdict marker" in result.stderr and ".cmd" not in result.stderr,
                f"wrong setup diagnostic -- {shown}")
        _expect(not (work / "ran").exists(), f"inner command ran -- {shown}")
    else:
        _expect(result.stderr.count(reason) == 2, f"lost reason -- {shown}")
    _expect(f"markers remain {failure not in ('delete', 'missing')} True" in result.stdout,
            f"inner changed marker ownership -- {shown}")
    for name in (work / "seen.txt").read_text().splitlines():
        _expect(not Path(name).exists(), f"owner leaked {name} -- {shown}")
    _expect_bytes(victim, GUARDS, result)
    _expect_bytes(other, GUARDS, result)
    _expect_no_journal(work)


def _case_mutation_write_failures(work: Path) -> None:
    """Inject at the first write and count actual writes and command calls."""
    _exercise_write_faults(work, (
        "initial_interrupt", "retry_interrupt", "initial_race", "initial_edit",
        "transient", "persistent", "partial", "unreadable", "other_errno",
        "posix", "replaced", "open_race", "command", "concurrent",
        "preopen_prefix", "later", "journal_edit"))


def _case_retained_journal_recovery(work: Path) -> None:
    _exercise_write_faults(work, (
        "earlier", "empty_edit", "rollback_race", "rollback_denied",
        "recovery_race", "recovery_edit"), retained=True)


def _exercise_write_faults(work: Path, faults, *, retained: bool = False) -> None:
    import io
    from contextlib import redirect_stderr, redirect_stdout
    from unittest.mock import patch

    original = b"one two\r\n"
    mutated = "x \u00e9\r\n".encode()
    prefix = mutated[:3]  # Stops inside the second replacement.
    foreign = b"independent edit\r\n"
    real_open = Path.open
    for fault in faults:
        folder = work / fault
        folder.mkdir()
        (folder / ".git").mkdir()
        victim = folder / "input.txt"
        victim.write_bytes(original)
        first = folder / "first.txt"
        first.write_bytes(original)
        denied_rollback = fault in ("rollback_denied", "recovery_race", "recovery_edit")
        stacked = retained or fault == "later"
        attempts = []
        commands = []

        def inject(path, mode="r", *args, **kwargs):
            if path == victim and mode == "r+b" and not attempts:
                attempts.append("initial")
                if fault == "journal_edit":
                    return real_open(path, mode, *args, **kwargs)
                if fault == "initial_edit":
                    victim.write_bytes(foreign)
                    return real_open(path, mode, *args, **kwargs)
                if fault == "initial_race":
                    victim.rename(folder / "previous")
                    victim.write_bytes(original)
                    return real_open(path, mode, *args, **kwargs)
                if fault == "initial_interrupt":
                    return interrupt_after_truncate(real_open(path, mode, *args, **kwargs))
                if fault == "partial":
                    stream = real_open(path, mode, *args, **kwargs)
                    write = stream.write

                    def partial(data):
                        write(data[:3])
                        raise OSError(errno.EINVAL, "interrupted write")

                    stream.write = partial
                    return stream
                if fault in ("concurrent", "later"):
                    victim.write_bytes(foreign)
                if fault == "preopen_prefix":
                    victim.write_bytes(prefix)
                if fault in ("earlier", "empty_edit"):
                    first.write_bytes(b"x" if fault == "earlier" else b"")
                if fault == "replaced":
                    victim.rename(folder / "previous")
                    victim.write_bytes(original)
                denied = fault == "other_errno" or stacked and fault != "later"
                code = errno.EACCES if denied else errno.EINVAL
                raise OSError(code, "injected write failure")
            if path == victim and mode == "r+b" and fault == "unreadable":
                raise OSError(errno.EACCES, "cannot verify bytes")
            if path == first and attempts and mode == "r+b" and denied_rollback:
                raise OSError(errno.EACCES, "transient rollback denial")
            if mode == "r+b" and ((path == victim and fault == "open_race")
                                  or (path == first and attempts and fault == "rollback_race")):
                path.rename(folder / "displaced")
                path.write_bytes((folder / "displaced").read_bytes())
            stream = real_open(path, mode, *args, **kwargs)
            if path == victim and mode == "r+b":
                if fault == "retry_interrupt" and "retry" not in attempts:
                    attempts.append("retry")
                    return interrupt_after_truncate(stream)
                write = stream.write

                def retry(data):
                    if data == original:
                        return write(data)
                    attempts.append("retry")
                    if fault == "persistent":
                        raise OSError(errno.EINVAL, "persistent failure")
                    return write(data)

                stream.write = retry
            return stream

        def interrupt_after_truncate(stream):
            truncate = stream.truncate

            def interrupt():
                truncate()
                raise KeyboardInterrupt

            stream.truncate = interrupt
            return stream

        def run(*args, **kwargs):
            commands.append(victim.read_bytes())
            if fault == "command":
                raise OSError(errno.EINVAL, "command launch failed")
            return 0

        out, err = io.StringIO(), io.StringIO()
        append = try_patch_journal._append_state

        def journal_append(*args):
            if fault == "rollback_race" and attempts:
                raise JournalError("journal unavailable after replacement")
            append(*args)
            if fault == "journal_edit" and attempts:
                victim.write_bytes(foreign)

        earlier = ["--file", str(first), "--old", "one", "--new", "x"] if stacked else []
        argv = [__file__, *earlier, "--file", str(victim), "--old", "one", "--new", "x",
                "--file", str(victim), "--old", "two", "--new", "\u00e9", *CMD_OK]
        with patch.dict(os.environ, _selftest_env(), clear=True), patch.object(sys, "argv", argv), \
                patch.dict(globals(), WINDOWS=fault != "posix"), patch.object(Path, "open", inject), \
                patch.object(try_patch_journal, "_append_state", journal_append), \
                patch.object(subprocess, "call", run), redirect_stdout(out), redirect_stderr(err):
            try:
                status = main()
            except KeyboardInterrupt:
                status = "interrupted"
        log = out.getvalue()
        errors = err.getvalue()
        shown = f"{fault}: exit {status}\n{log}{errors}"
        success = fault in ("transient", "command")
        interrupted = fault in ("initial_interrupt", "retry_interrupt")
        expected_status = {"transient": 0, "command": 127}.get(fault, 3 if retained else 2)
        _expect(status == ("interrupted" if interrupted else expected_status), shown)
        _expect(commands == ([mutated] if success else []), shown)
        _expect(log.count("occurrence(s) mutated") == (2 if success else int(stacked)), shown)
        _expect(("1: -" in log) == (success or stacked), shown)
        _expect((interrupted or "cannot write" in errors) and "changed by the command" not in errors, shown)
        retried = success or fault in ("persistent", "retry_interrupt")
        _expect(errors.count("retrying once") == int(retried), shown)
        _expect(attempts == (["initial", "retry"] if retried else ["initial"]), shown)
        wanted = {"concurrent": foreign, "later": foreign, "preopen_prefix": prefix,
                  "initial_edit": foreign, "journal_edit": foreign}
        _expect(victim.read_bytes() == wanted.get(fault, original), shown)
        prior = {"earlier": b"x", "empty_edit": b"", "rollback_race": b"x two\r\n"}
        if denied_rollback:
            prior[fault] = b"x two\r\n"
        _expect(first.read_bytes() == prior.get(fault, original), shown)
        if retained:
            _expect("RESTORE FAILED" in errors, shown)
            journals = list((folder / JOURNAL_DIR_NAME).glob("*.jsonl"))
            _expect(len(journals) == 1, shown)
            state = try_patch_journal._last_state(journals[0].read_bytes())
            _expect(state and len(state["files"]) == 1, shown)
            if fault == "rollback_denied":
                result = _run(folder, "--recover")
                _expect(result.returncode == 0, result.stderr)
                _expect_bytes(first, original, result)
                _expect_no_journal(folder)
            elif fault in ("recovery_race", "recovery_edit"):
                def swap(path, mode="r", *args, **kwargs):
                    if path == first.resolve() and mode == "r+b":
                        if fault == "recovery_race":
                            first.rename(folder / "displaced")
                            first.write_bytes(prior[fault])
                        else:
                            first.write_bytes(foreign)
                    return real_open(path, mode, *args, **kwargs)

                with patch.object(Path, "open", swap), redirect_stderr(err):
                    _expect(not preflight(journals[0].parent, set()), shown)
                expected = foreign if fault == "recovery_edit" else prior[fault]
                _expect(first.read_bytes() == expected and journals[0].exists(), shown)
            else:
                for args in (("--file", "first.txt", "--old", "two", "--new", "z", *CMD_OK),
                             ("--recover",)):
                    result = _run(folder, *args)
                    _expect(result.returncode == 4 and journals[0].exists(),
                            f"{fault} {args}: {result.stderr}")
                    _expect_bytes(first, prior[fault], result)
        else:
            _expect_no_journal(folder)


def _case_partial_settlement(work: Path) -> None:
    """Only outstanding writes survive each pass, even with identical later edits."""
    work = work.resolve()
    import io
    from contextlib import redirect_stderr, redirect_stdout
    from unittest.mock import patch

    files = [work / name for name in ("restored", "denied", "edited", "unwritten")]
    restored, denied, edited, unwritten = files
    argv = [__file__]
    for path in files:
        path.write_bytes(b"old")
        argv.extend(["--file", str(path), "--old", "old", "--new", "new"])
    append = try_patch_journal._append_state
    real_open = Path.open

    def concurrent_save(handle, state, path):
        append(handle, state, path)
        if len(state["files"]) == 4 and unwritten.read_bytes() == b"old":
            unwritten.write_bytes(b"new")
            edited.write_bytes(b"independent")

    def deny_rollback(path, mode="r", *args, **kwargs):
        if path == denied and mode == "r+b" and unwritten.read_bytes() == b"new":
            raise PermissionError("rollback denied")
        return real_open(path, mode, *args, **kwargs)

    errors = io.StringIO()
    with patch.object(sys, "argv", argv + CMD_OK), patch.object(Path, "open", deny_rollback), \
            patch.object(try_patch_journal, "_append_state", concurrent_save), \
            patch.object(subprocess, "call") as command, redirect_stdout(io.StringIO()), \
            redirect_stderr(errors):
        _expect(main() == 3 and not command.called, errors.getvalue())
    folder = work / JOURNAL_DIR_NAME
    journal, = folder.glob("*.jsonl")

    def outstanding():
        state = try_patch_journal._last_state(journal.read_bytes())
        return [Path(item["path"]) for item in state["files"]]

    _expect(outstanding() == [denied, edited], f"stale apply records: {outstanding()}")
    _expect(restored.read_bytes() == b"old" and denied.read_bytes() == b"new", errors.getvalue())
    restored.write_bytes(b"new")
    snapshot = journal.read_bytes()
    finding, = scan_journal(folder, recover=False)
    _expect(finding.pending == [denied, edited] and journal.read_bytes() == snapshot
            and denied.read_bytes() == b"new", "inspection changed recovery state")
    result = _run(work, "--recover")
    _expect(result.returncode == 4 and outstanding() == [edited], result.stderr)
    _expect_bytes(denied, b"old", result)
    denied.write_bytes(b"new")
    result = _run(work, "--recover")
    _expect(result.returncode == 4 and outstanding() == [edited], result.stderr)
    for path in (restored, denied, unwritten):
        _expect_bytes(path, b"new", result)
    _expect_bytes(edited, b"independent", result)


def _case_interrupted_settlement(work: Path) -> None:
    """A failed final append must leave no authority to replay a restored file."""
    from unittest.mock import patch

    victim = _victim(work)
    other = work / "other.cpp"
    other.write_bytes(GUARDS)
    _kill_mid_run(work, *_flip("guardA"), "--file", "other.cpp",
                  "--old", "guardB = true;", "--new", "guardB = false;", after_files=2)
    mutated = victim.read_bytes()
    other.write_bytes(b"independent")
    journal, = (work / JOURNAL_DIR_NAME).glob("*.jsonl")
    with journal.open("ab") as stream:
        stream.write(b'{"files":[')
    append = try_patch_journal._append_state

    def fail_after_restore(handle, state, path):
        if victim.read_bytes() == GUARDS:
            raise JournalError("cannot persist settlement")
        append(handle, state, path)

    with patch.object(try_patch_journal, "_append_state", fail_after_restore):
        scan_journal(work / JOURNAL_DIR_NAME, recover=True)
    _expect(victim.read_bytes() == GUARDS, "first recovery did not restore the mutation")
    victim.write_bytes(mutated)
    result = _run(work, "--recover")
    _expect(result.returncode == 4, result.stderr)
    _expect_bytes(victim, mutated, result)
    _expect_bytes(other, b"independent", result)


def _case_last_sibling_guard(work: Path) -> None:
    """A stale open journal must not replay the final restored sibling."""
    from unittest.mock import patch

    victim = _victim(work)
    other = work / "other.cpp"
    other.write_bytes(GUARDS)
    _kill_mid_run(work, *_flip("guardA"), "--file", "other.cpp",
                  "--old", "guardB = true;", "--new", "guardB = false;", after_files=2)
    folder = work / JOURNAL_DIR_NAME
    journal, = folder.glob("*.jsonl")
    mutated = victim.read_bytes()
    other.write_bytes(b"other edit")
    victim.write_bytes(b"victim edit")
    snapshot = journal.read_bytes()
    for _ in range(2):
        result = _run(work, "--recover")
        _expect(result.returncode == 4 and journal.read_bytes() == snapshot,
                f"unchanged journal grew: {result.stderr}")
    other.write_bytes(GUARDS)
    scan_journal(folder, recover=True)
    state = try_patch_journal._last_state(journal.read_bytes())
    _expect(len(state["files"]) == 1, "settled sibling retained")
    victim.write_bytes(mutated)
    append = try_patch_journal._append_state

    def fail_settlement(handle, state, path):
        if not state["files"]:
            raise JournalError("settlement denied")
        append(handle, state, path)

    with patch.object(try_patch_journal, "_append_state", fail_settlement), \
            patch.object(try_patch_journal, "_remove_entry") as remove:
        finding, = scan_journal(folder, recover=True)
        _expect(remove.called and not finding.unresolved and not finding.pending
                and victim.read_bytes() == GUARDS, "verified recovery reported unresolved")
    victim.write_bytes(mutated)
    result = _run(work, "--recover")
    _expect(result.returncode == 4, result.stderr)
    _expect_bytes(victim, mutated, result)


def _case_live_guard_disk_full(work: Path) -> None:
    """Even with no space to append, restore what we can without replay."""
    import io
    from contextlib import ExitStack, redirect_stderr, redirect_stdout
    from unittest.mock import patch

    append = try_patch_journal._append_state
    class FullLog(io.StringIO):
        def write(self, text):
            raise OSError(errno.ENOSPC, "log full")

    for phase in ("record", "command", "keep", "blocked", "keep_blocked", "keep_failed"):
        folder = work / phase
        folder.mkdir()
        (folder / ".git").mkdir()
        first, second = folder / "first", folder / "second"
        argv = [__file__]
        for path in (first, second):
            path.write_bytes(b"old")
            argv.extend(["--file", str(path), "--old", "old", "--new", "new"])
        full = False
        torn = False
        emergency = False
        if phase.startswith("keep"):
            argv.append("--keep")

        def no_space(handle, state, path):
            nonlocal full
            if phase == "record" and len(state["files"]) == 2:
                full = True
            if not full or torn:
                return append(handle, state, path)
            write = handle.write

            def partial(data):
                nonlocal torn, emergency
                if not torn:
                    torn = True
                    return write(data[:7])
                if data == b"\t":
                    emergency = True
                    if phase not in ("blocked", "keep_blocked", "keep_failed"):
                        return write(data)
                elif phase == "keep_blocked" and emergency and not json.loads(bytes(data))["files"]:
                    # The smaller settlement fits after both guard writes fail.
                    return write(data)
                raise OSError(errno.ENOSPC, "journal full")

            stack.enter_context(patch.object(handle, "write", partial))
            append(handle, state, path)

        def command(*args, **kwargs):
            nonlocal full
            full = True
            return 0

        errors = io.StringIO() if phase.startswith("keep_") else FullLog()
        with ExitStack() as stack, patch.dict(os.environ, _selftest_env(), clear=True), \
                patch.object(sys, "argv", argv + CMD_OK), patch.object(subprocess, "call", command), \
                patch.object(try_patch_journal, "_append_state", no_space), \
                patch.object(try_patch_journal, "_remove_entry") as remove, \
                redirect_stdout(io.StringIO()), redirect_stderr(errors):
            try:
                status = main()
            except OSError as exc:
                raise SelftestFailure(f"{phase}: logging interrupted rollback: {exc}") from exc
        blocked = phase in ("blocked", "keep_failed")
        expected = b"new" if phase.startswith("keep") or blocked else b"old"
        _expect(first.read_bytes() == second.read_bytes() == expected, f"{phase}: wrong bytes")
        entries = list((folder / JOURNAL_DIR_NAME).glob("*.jsonl"))
        _expect(len(entries) == 1, f"{phase}: lost journal")
        if phase in ("blocked", "keep_blocked"):
            for _ in range(2):
                result = _run(folder, "--recover")
                kept = b"new" if phase == "keep_blocked" else b"old"
                _expect_bytes(first, kept, result)
                _expect_bytes(second, kept, result)
                _expect(result.returncode == 0, result.stderr)
            if phase == "keep_blocked":
                _expect("RESTORE FAILED" not in errors.getvalue(), errors.getvalue())
        expected_status = {"record": 2, "blocked": 3, "keep_failed": 3}.get(phase, 0)
        _expect(status == expected_status and torn and emergency and remove.called == (not blocked),
                f"{phase}: exit {status}, torn={torn}, emergency={emergency}")
        if phase == "keep_failed":
            _expect("--keep" in errors.getvalue() and entries[0].name in errors.getvalue()
                    and "may undo" in errors.getvalue(), errors.getvalue())
        if blocked or phase == "keep_blocked":
            continue
        first.write_bytes(b"new")
        result = _run(folder, "--recover")
        _expect(result.returncode == 4, result.stderr)
        _expect_bytes(first, b"new", result)


def _case_dead_guard_failures(work: Path) -> None:
    from unittest.mock import patch

    append = try_patch_journal._append_state
    for fault in ("original", "mutation", "legacy", "guard_edit"):
        folder = work / fault
        folder.mkdir()
        (folder / ".git").mkdir()
        victim = _victim(folder)
        other = folder / "other.cpp"
        other.write_bytes(GUARDS)
        _kill_mid_run(folder, *_flip("guardA"), "--file", "other.cpp",
                      "--old", "guardB = true;", "--new", "guardB = false;", after_files=2)
        mutated = victim.read_bytes()
        other.write_bytes(b"independent")
        directory = folder / JOURNAL_DIR_NAME
        journal, = directory.glob("*.jsonl")
        if fault == "original":
            victim.write_bytes(GUARDS)
        if fault == "legacy":
            journal.write_bytes(journal.read_bytes().lstrip(b" "))
        before = journal.read_bytes()

        def fail(handle, state, path):
            if fault != "guard_edit":
                raise JournalError("journal full")
            append(handle, state, path)
            if all(item.get("manual") for item in state["files"]):
                victim.write_bytes(b"saved during guard")

        with patch.object(try_patch_journal, "_append_state", fail):
            finding, = scan_journal(directory, recover=True)
        _expect(other.read_bytes() == b"independent", fault)
        if fault == "legacy":
            _expect(victim.read_bytes() == mutated and journal.read_bytes() == before
                    and any("journal full" in msg for _, msg in finding.unresolved),
                    "legacy journal did not fail closed")
        elif fault == "guard_edit":
            _expect(victim.read_bytes() == b"saved during guard", "lost edit during guard")
        else:
            _expect(victim.read_bytes() == GUARDS and journal.read_bytes().startswith(b"\t"),
                    f"{fault}: missing emergency guard or restore")
            victim.write_bytes(mutated)
            result = _run(folder, "--recover")
            _expect(result.returncode == 4, result.stderr)
            _expect_bytes(victim, mutated, result)


def _case_transient_original_guard_failure(work: Path) -> None:
    for recover_sibling in (True, False):
        folder = work.resolve() / ("restored" if recover_sibling else "pending")
        folder.mkdir()
        (folder / ".git").mkdir()
        _check_original_guard_failure(folder, recover_sibling)


def _check_original_guard_failure(work: Path, recover_sibling: bool) -> None:
    from unittest.mock import patch

    victim = _victim(work)
    other = work / "other.cpp"
    other.write_bytes(GUARDS)
    _kill_mid_run(work, *_flip("guardA"), "--file", "other.cpp",
                  "--old", "guardB = true;", "--new", "guardB = false;", after_files=2)
    mutated = victim.read_bytes()
    victim.write_bytes(GUARDS)
    directory = work / JOURNAL_DIR_NAME
    journal, = directory.glob("*.jsonl")
    # A legacy entry has no emergency byte. Only the first append fails.
    journal.write_bytes(journal.read_bytes().lstrip(b" "))
    if not recover_sibling:
        other.write_bytes(b"independent")
    append = try_patch_journal._append_state

    def transient(handle, state, path):
        if writes.call_count == 1:
            raise JournalError("first guard failed")
        append(handle, state, path)

    with patch.object(try_patch_journal, "_append_state", side_effect=transient) as writes:
        finding, = scan_journal(directory, recover=True)
    if recover_sibling:
        _expect(finding.pending == [victim] and finding.recovered == [other]
                and other.read_bytes() == GUARDS, "sibling did not recover after guard failure")
    else:
        _expect(finding.pending == [victim, other] and other.read_bytes() == b"independent",
                "expected both files to remain pending")
    _check_no_replay(work, victim, mutated)


def _check_no_replay(work: Path, victim: Path, mutated: bytes) -> None:
    victim.write_bytes(mutated)
    journal, = (work / JOURNAL_DIR_NAME).glob("*.jsonl")
    snapshot = journal.read_bytes()
    for _ in range(2):
        result = _run(work, "--recover")
        _expect_bytes(victim, mutated, result)
        _expect(result.returncode == 4, result.stderr)
        _expect(journal.read_bytes() == snapshot, "idle recovery changed the journal")


def _case_failed_restore_verification(work: Path) -> None:
    import io
    from contextlib import redirect_stderr, redirect_stdout
    from unittest.mock import patch

    read = Path.read_bytes
    for phase in ("dead", "live", "apply"):
        folder = work.resolve() / phase
        folder.mkdir()
        (folder / ".git").mkdir()
        victim = _victim(folder, b"old")
        edits = ["--file", str(victim), "--old", "old", "--new", "new"]
        armed = failed = False

        def fail_verification(path):
            nonlocal armed, failed
            data = read(path)
            if path == victim and data == b"new":
                armed = True
            if path == victim and data == b"old" and not failed and armed:
                failed = True
                raise PermissionError("verification denied")
            return data

        if phase == "dead":
            _kill_mid_run(folder, *edits)
            with patch.object(Path, "read_bytes", fail_verification):
                finding, = scan_journal(folder / JOURNAL_DIR_NAME, recover=True)
            _expect(finding.pending == [victim], "verification failure lost")
        else:
            written = RunJournal.written

            def interrupt(journal, key):
                written(journal, key)
                if phase == "apply":
                    raise JournalError("apply interrupted")

            errors = io.StringIO()
            with patch.object(Path, "read_bytes", fail_verification), \
                    patch.object(RunJournal, "written", interrupt), \
                    patch.object(sys, "argv", [__file__, *edits, *CMD_OK]), \
                    patch.object(subprocess, "call", return_value=0), \
                    redirect_stdout(io.StringIO()), redirect_stderr(errors):
                _expect(main() == 3, errors.getvalue())
        _expect(failed and victim.read_bytes() == b"old", f"{phase}: missed verification")
        _check_no_replay(folder, victim, b"new")


def _case_legacy_recovery_requires_inspection(work: Path) -> None:
    folder = work / JOURNAL_DIR_NAME
    folder.mkdir()
    for name in ("manual", "unknown"):
        victim = work / name
        victim.write_bytes(b"new")
        item = {"path": str(victim), "original": "old", "mutated": "new"}
        if name == "manual":
            info = victim.stat()
            item.update(manual=True, identity=[info.st_dev, info.st_ino])
        state = {"targets": [str(victim)], "files": [item]}
        (folder / f"{name}.jsonl").write_bytes((json.dumps(state) + "\n").encode())
    result = _run(work, "--recover")
    _expect(result.returncode == 4, result.stderr)
    for name in ("manual", "unknown"):
        _expect_bytes(work / name, b"new", result)
        _expect((folder / f"{name}.jsonl").exists(), result.stderr)


def _case_void_file_allocation_failure_restores(work: Path) -> None:
    """Fail mkstemp in a fresh interpreter, after the files were mutated."""
    victim = _victim(work)
    script = str(Path(__file__).resolve())
    for flags in ([], ["--expect-fail"]):
        argv = [script, *flags, *_flip("guardA"), *CMD_OK]
        runner = (
            "import os, runpy, sys, tempfile\n"
            f"os.environ.pop({VOID_FILE_ENV!r}, None)\n"
            "def fail_allocation(*args, **kwargs):\n"
            "    raise OSError('injected marker allocation failure')\n"
            "tempfile.mkstemp = fail_allocation\n"
            f"sys.argv = {argv!r}\n"
            f"runpy.run_path({script!r}, run_name='__main__')\n")
        result = subprocess.run([sys.executable, "-c", runner], cwd=work,
                                capture_output=True, text=True, env=_selftest_env())
        shown = f"exit {result.returncode}\n{result.stdout}{result.stderr}"
        _expect_bytes(victim, GUARDS, result)
        _expect(result.returncode == 127, f"wrong verdict -- {shown}")
        _expect("injected marker allocation failure" in result.stderr,
                f"failure not reported -- {shown}")
        _expect("try_patch: running" not in result.stdout,
                f"command ran without a marker -- {shown}")
        _expect_no_journal(work)


def _case_reject_exit_leaves_other_failures_counted(work: Path) -> None:
    """...while an exit outside the set is still the pin firing; and the flag
    is refused without --expect-fail, where it would silently do nothing."""
    victim = _victim(work)
    result = _run(work, "--expect-fail", "--reject-exit", "5",
                  *_flip("guardA"), *CMD_FAIL)
    _expect(result.returncode == 0,
            f"exit {result.returncode}\n{result.stdout}{result.stderr}")
    _expect_bytes(victim, GUARDS, result)
    _expect_refused_unrun_plain(work, victim,
                                ["--reject-exit", "5", *_flip("guardA")],
                                "--reject-exit needs --expect-fail")
    _expect_refused_unrun(work, victim, ["--reject-exit", "0", *_flip("guardA")],
                          "--reject-exit 0")


def _expect_refused_unrun_plain(work: Path, victim: Path, args: "list[str]",
                                names: str) -> None:
    """`args` refused by argparse (exit 2) before anything is written or run --
    without the --expect-fail that _expect_refused_unrun adds."""
    result = _run(work, *args, *CMD_FAIL)
    shown = f"{args}: exit {result.returncode}\n{result.stdout}{result.stderr}"
    _expect(result.returncode == 2, f"not refused -- {shown}")
    _expect("try_patch: running" not in result.stdout,
            f"the command ran -- {shown}")
    _expect(names in result.stderr, f"the refusal does not say {names!r} -- "
                                    f"{shown}")
    _expect_bytes(victim, GUARDS, result)


def _case_command_rewriting_the_file_is_reported(work: Path) -> None:
    victim = _victim(work)
    result = _run(work, *_flip("guardA"), *_flip("guardB"), *CMD_REWRITE)
    _expect("was changed by the command" in result.stderr,
            f"silent discard of the command's own edit\n{result.stderr}")
    _expect(result.stderr.count("was changed by the command") == 1,
            f"one file, one report expected\n{result.stderr}")
    _expect_bytes(victim, GUARDS, result)


def _case_missing_pattern_rolls_the_earlier_edits_back(work: Path) -> None:
    victim = _victim(work)
    result = _run(work, *_flip("guardA"),
                  "--file", "victim.cpp",
                  "--old", "guardZ = true;", "--new", "guardZ = false;",
                  *CMD_OK)
    _expect(result.returncode == 2,
            f"a pattern that matches nothing must be loud: {result.returncode}")
    _expect("try_patch: running" not in result.stdout,
            "the command ran on a half-applied mutation")
    _expect("occurrence(s) mutated" not in result.stdout,
            "an edit was reported before it was written")
    _expect_bytes(victim, GUARDS, result)


def _case_crlf_survives_stacked_edits(work: Path) -> None:
    body = GUARDS.replace(b"\n", b"\r\n")
    victim = _victim(work, body)
    result = _run(work, *_flip("guardA"), *_flip("guardC"), *CMD_OK)
    _expect(result.returncode == 0, f"exit {result.returncode}: {result.stderr}")
    _expect_bytes(victim, body, result)


def _case_unrunnable_command_restores(work: Path) -> None:
    victim = _victim(work)
    result = _run(work, *_flip("guardA"), *_flip("guardB"),
                  "--", "no-such-binary-6f2a1c", "--please")
    _expect(result.returncode == 127,
            f"exit {result.returncode}: {result.stdout}{result.stderr}")
    _expect_bytes(victim, GUARDS, result)


def _case_expect_fail_rejects_an_unrunnable_command(work: Path) -> None:
    """The mutation table's own trap: a command that never ran is not a pin.

    Windows makes it the likely spelling error rather than an exotic one --
    npx/npm/tsc are .cmd shims and cannot be spawned without a shell -- so
    accepting "did not start" as "failed as expected" turns a whole table of
    mutations green without running one test.
    """
    victim = _victim(work)
    result = _run(work, "--expect-fail", *_flip("guardA"),
                  "--", "no-such-binary-6f2a1c", "--please")
    _expect(result.returncode == 127,
            f"an unrunnable command must not pass as a fired pin: exit "
            f"{result.returncode}\n{result.stdout}{result.stderr}")
    _expect_bytes(victim, GUARDS, result)


def _case_a_missing_script_is_not_a_fired_pin(work: Path) -> None:
    """`python gone.py` exits 2, a code gates use for their own red, and
    `node gone.mjs` exits 1: both read as the mutation caught. The file is
    looked for where the command would look, before anything is mutated; a
    script that is there may still fail by exit 2, and that is the pin firing.
    """
    victim = _victim(work)
    elsewhere = work / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "gate.py").write_text("raise SystemExit(2)\n", encoding="utf-8")
    for flags, command in (
            (["--expect-fail"], ["gate.py"]),
            ([], ["gate.py"]),
            (["--expect-fail"], ["-X", "utf8", "-Wignore", "gate.py", "a.py"]),
            (["--expect-fail", "--cwd", "elsewhere"], ["elsewhere/gate.py"])):
        result = _run(work, *flags, *_flip("guardA"), "--", sys.executable, *command)
        shown = f"{command}: exit {result.returncode}\n{result.stdout}{result.stderr}"
        _expect(result.returncode == 127, f"not refused -- {shown}")
        _expect("try_patch: running" not in result.stdout, f"the command ran -- {shown}")
        _expect("does not exist" in result.stderr and "gate.py" in result.stderr,
                f"the reason is not named -- {shown}")
        _expect_bytes(victim, GUARDS, result)
        _expect_no_journal(work)
    result = _run(work, "--expect-fail", "--cwd", "elsewhere", *_flip("guardA"),
                  "--", sys.executable, "gate.py")
    _expect(result.returncode == 0,
            f"a check's own exit 2 was not counted: exit {result.returncode}\n"
            f"{result.stdout}{result.stderr}")
    _expect_bytes(victim, GUARDS, result)


def _case_a_nested_missing_script_voids_the_outer_proof(work: Path) -> None:
    """A runner between the two turns the inner 127 into its own 1."""
    victim = _victim(work)
    other = work / "other.cpp"
    other.write_bytes(GUARDS)
    inner = [sys.executable, str(Path(__file__).resolve()), "--expect-fail",
             "--file", str(other), "--old", "guardB = true;", "--new", "guardB = false;",
             "--", sys.executable, "gone.py"]
    result = _run(work, "--expect-fail", *_flip("guardA"), "--", sys.executable, "-c",
                  f"import subprocess; raise SystemExit(bool(subprocess.call({inner!r})))")
    shown = f"exit {result.returncode}\n{result.stdout}{result.stderr}"
    _expect(result.returncode == EXIT_GATE_REFUSED, f"counted -- {shown}")
    _expect_bytes(victim, GUARDS, result)
    _expect_bytes(other, GUARDS, result)


def _case_only_a_script_named_for_certain_is_looked_for(work: Path) -> None:
    """A wrong refusal costs a true proof, so any doubt answers None."""
    (work / "here.js").write_text("", encoding="utf-8")
    for command, expected in (
            (["python", "gone.py"], "gone.py"),
            (["python3.13", "-Im", "gone"], None),
            (["python", "-c", "gone.py"], None),
            (["python", "-"], None),
            (["python", "--", "gone.py"], "gone.py"),
            (["python", "-B", "--", "-gone.py"], "-gone.py"),
            (["python", "--", "-"], None),
            (["python", "--"], None),
            (["python", "-Xutf8", "-W", "error", "gone.py"], "gone.py"),
            (["python", "--check-hash-based-pycs", "never", "gone.py"], "gone.py"),
            (["py", "-3.13", "gone.py"], "gone.py"),
            (["C:/Python/python.exe", "gone.py"], "gone.py"),
            (["node", "gone.mjs"], "gone.mjs"),
            (["node", "here"], None),
            (["node", "--import", "tsx", "--no-warnings", "gone.mjs"], "gone.mjs"),
            (["node", "--import=tsx", "gone.mjs"], "gone.mjs"),
            (["node", "--no-deprecation", "gone.mjs"], "gone.mjs"),
            (["node", "--", "gone.mjs"], "gone.mjs"),
            (["node", "--", "here.js"], None),
            (["node", "-e", "gone.mjs"], None),
            (["node", "--eval=check()", "gone.mjs"], None),
            (["node", "--print=1", "gone.mjs"], None),
            (["node", "--run=check", "gone.mjs"], None),
            (["node", "--some-new-option", "value", "gone.mjs"], None),
            (["npx", "tsx", "gone.mjs"], "gone.mjs"),
            (["npx.cmd", "tsx", "--tsconfig", "t.json", "gone.mjs"], "gone.mjs"),
            (["tsx", "watch", "gone.mjs"], None),
            (["npx", "vitest", "run", "gone.test.ts"], None),
            (["npm", "test", "--", "gone.test.ts"], None),
            (["bash", "gone.sh"], None)):
        _expect(missing_script(command, work) == expected,
                f"{command}: {missing_script(command, work)!r}, expected {expected!r}")


def _case_pathext_shim_runs_by_its_bare_name(work: Path) -> None:
    """`-- npx vitest run` must work, and must not pick the bash shim.

    Windows only, because only there is the problem: the command is spawned
    without a shell, so a bare `npx` is unresolvable, and `node_modules/.bin`
    additionally offers an extensionless bash shim that CreateProcess cannot
    start. The fixture is that pair -- `tool.cmd` beside `tool` -- and the exit
    code says which one ran.
    """
    if os.name != "nt":
        return
    binaries = work / "bin"
    binaries.mkdir(exist_ok=True)
    (binaries / "trypatchtool.cmd").write_text("@exit /b 3\n", encoding="ascii")
    (binaries / "trypatchtool").write_text("#!/bin/sh\nexit 4\n", encoding="ascii")
    env = dict(_selftest_env(), PATH=f"{binaries}{os.pathsep}{os.environ.get('PATH', '')}")
    victim = _victim(work)
    result = _run(work, *_flip("guardA"), "--", "trypatchtool", env=env)
    _expect(result.returncode == 3,
            f"the .cmd shim did not run by its bare name: exit "
            f"{result.returncode}\n{result.stdout}{result.stderr}")
    _expect_bytes(victim, GUARDS, result)


def _case_a_python_edit_leaves_no_stale_bytecode(work: Path) -> None:
    """A same-length mutation must not survive in `__pycache__`.

    The fixture is the collision itself: a module compiled before the run, a
    mutation that changes no byte count, and a whole run inside one second — the
    two fields CPython validates a `.pyc` against. What is asserted is the
    mechanism rather than the race: no cache entry for the edited file outlives
    the run, so no later interpreter can be handed the mutant (nor, on the way
    in, the pre-mutation text). See `invalidate_bytecode`.
    """
    victim = work / "victim.py"
    victim.write_bytes(b"VALUE = 1\n")
    reader = ("import sys; sys.path.insert(0, '.'); import victim; "
              "sys.exit(0 if victim.VALUE == {} else 9)")
    warm = subprocess.run([sys.executable, "-c", reader.format(1)],
                          cwd=work, capture_output=True, text=True, env=_selftest_env())
    _expect(warm.returncode == 0, f"fixture broken: {warm.stderr}")
    cache = work / "__pycache__"
    _expect(any(cache.glob("victim.*.pyc")), "fixture broken: nothing cached")

    result = _run(work, "--file", "victim.py",
                  "--old", "VALUE = 1", "--new", "VALUE = 2",
                  "--", sys.executable, "-c", reader.format(2))

    _expect(result.returncode == 0,
            f"the command did not see the mutation (exit {result.returncode})"
            f"\n{result.stdout}{result.stderr}")
    _expect(not any(cache.glob("victim.*.pyc")),
            "bytecode for the mutated source outlived the restore; the next "
            "run would import the mutant")
    _expect_bytes(victim, b"VALUE = 1\n", result)
    after = subprocess.run([sys.executable, "-c", reader.format(1)],
                           cwd=work, capture_output=True, text=True, env=_selftest_env())
    _expect(after.returncode == 0,
            f"a later run still saw the mutant (exit {after.returncode})"
            f"\n{after.stdout}{after.stderr}")


def _case_keep_leaves_every_mutation(work: Path) -> None:
    """--keep is the escape hatch; it must keep ALL edits, not the last one."""
    victim = _victim(work)
    result = _run(work, "--keep", *_flip("guardA"), *_flip("guardB"), *CMD_OK)
    _expect(result.returncode == 0, f"exit {result.returncode}: {result.stderr}")
    _expect_bytes(victim, b"guardA = false;\nguardB = false;\nguardC = true;\n",
                  result)
    _expect_no_journal(work)


def _expect_no_journal(work: Path) -> None:
    folder = work / JOURNAL_DIR_NAME
    if folder.exists():
        raise SelftestFailure(f"the journal outlived the run: "
                              f"{sorted(p.name for p in folder.iterdir())}")


def _kill_mid_run(work: Path, *edits: str, after_files: int = 1) -> None:
    """A run that dies after writing `after_files` files: no `finally`."""
    env = dict(_selftest_env(), **{SELFTEST_DIE_ENV: str(after_files)})
    killed = _run(work, *edits, *CMD_OK, env=env)
    _expect(killed.returncode == SELFTEST_DIE_CODE,
            f"fixture broken: exit {killed.returncode}\n{killed.stderr}")
    _expect(any((work / JOURNAL_DIR_NAME).glob("*.jsonl")),
            "a killed run left no journal entry")


def _case_killed_run_is_undone_by_the_next(work: Path) -> None:
    """The incident: a killed sweep's mutation looked like real code."""
    victim = _victim(work)
    _kill_mid_run(work, *_flip("guardA"), *_flip("guardB"))
    _expect(victim.read_bytes() != GUARDS, "fixture broken: nothing mutated")
    # The next run must read the RECOVERED text as its original, or its own
    # restore would put the dead run's mutation back.
    result = _run(work, *_flip("guardC"), *CMD_COUNT_FALSE)
    _expect(result.returncode == 9,
            f"the next run saw the dead run's mutations (exit "
            f"{result.returncode})\n{result.stdout}{result.stderr}")
    _expect(result.stderr.count("RECOVERED") == 1, f"not reported:\n{result.stderr}")
    _expect_bytes(victim, GUARDS, result)
    _expect_no_journal(work)


def _case_killed_run_edited_since_is_refused(work: Path) -> None:
    victim = _victim(work)
    _kill_mid_run(work, *_flip("guardA"))
    edited = victim.read_bytes() + b"edited = true;\n"
    victim.write_bytes(edited)
    result = _run(work, *_flip("guardC"), *CMD_OK)
    _expect(result.returncode == 4,
            f"exit {result.returncode}\n{result.stdout}{result.stderr}")
    _expect("try_patch: running" not in result.stdout,
            "ran on top of an unrecoverable mutation")
    _expect_bytes(victim, edited, result)
    _expect(any((work / JOURNAL_DIR_NAME).glob("*.jsonl")),
            "the evidence was deleted with nothing undone")


def _case_recover_flag_undoes_a_killed_run(work: Path) -> None:
    victim = _victim(work)
    _kill_mid_run(work, *_flip("guardA"))
    result = _run(work, "--recover")
    _expect(result.returncode == 0,
            f"exit {result.returncode}\n{result.stdout}{result.stderr}")
    _expect_bytes(victim, GUARDS, result)
    _expect_no_journal(work)


def _case_recover_refuses_a_misplaced_reject_exit(work: Path) -> None:
    """`--recover --reject-exit 5` is a wrong command line: refused before the
    journal is touched, as it would be without --recover."""
    victim = _victim(work)
    _kill_mid_run(work, *_flip("guardA"))
    mutated = victim.read_bytes()
    result = _run(work, "--recover", "--reject-exit", "5")
    shown = f"exit {result.returncode}\n{result.stdout}{result.stderr}"
    _expect(result.returncode == 2, f"not refused -- {shown}")
    _expect("--reject-exit needs --expect-fail" in result.stderr,
            f"the refusal does not name the flag -- {shown}")
    _expect_bytes(victim, mutated, result)
    _expect(any((work / JOURNAL_DIR_NAME).glob("*.jsonl")),
            "the journal was consumed by a refused command line")


def _case_live_run_blocks_a_second_run_of_the_same_file(work: Path) -> None:
    """Also pins the lock: a live entry must not be taken for a dead one."""
    victim = _victim(work)
    wait_for_go = [
        "--", sys.executable, "-c",
        "import pathlib, time\n"
        "for _ in range(1200):\n"
        "    if pathlib.Path('go').exists(): break\n"
        "    time.sleep(0.05)\n",
    ]
    first = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), *_flip("guardA"),
         *wait_for_go],
        cwd=work, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        env=_selftest_env())
    try:
        for _ in range(600):
            if victim.read_bytes() != GUARDS:
                break
            time.sleep(0.05)
        second = _run(work, *_flip("guardB"), *CMD_OK)
        _expect(second.returncode == 4,
                f"a live run's file was mutated again (exit "
                f"{second.returncode})\n{second.stdout}{second.stderr}")
        _expect("RECOVERED" not in second.stderr,
                f"a LIVE run was recovered from under itself\n{second.stderr}")
    finally:
        (work / "go").write_text("")
        out, err = first.communicate(timeout=60)
    _expect(first.returncode == 0, f"first run: exit {first.returncode}\n{out}{err}")
    _expect(victim.read_bytes() == GUARDS, f"not restored: {victim.read_bytes()!r}")
    _expect_no_journal(work)


def _case_a_claim_blocks_before_any_mutation(work: Path) -> None:
    """Two runs started together: the neighbour has claimed, not yet mutated.

    Scanning before claiming let both such runs through (30 pairs of 30, each
    testing without its own mutation). The neighbour here is this process,
    holding a claimed entry the way a live run does between claim and write.
    """
    victim = _victim(work)
    folder = work / JOURNAL_DIR_NAME
    folder.mkdir()
    entry = folder / "victim.cpp.1.0.jsonl"
    with open(entry, "x+b", buffering=0) as handle:
        _expect(try_patch_journal._try_lock(handle),
                "fixture broken: cannot lock")
        handle.seek(0)
        handle.write(json.dumps({"pid": 1, "command": ["neighbour"],
                                 "targets": [str(victim.resolve())],
                                 "files": []}).encode("utf-8") + b"\n")
        result = _run(work, *_flip("guardA"), *CMD_OK)
        try_patch_journal._unlock(handle)
    _expect(result.returncode == 4,
            f"a claimed file was mutated (exit {result.returncode})\n"
            f"{result.stdout}{result.stderr}")
    _expect_bytes(victim, GUARDS, result)
    _expect(sorted(p.name for p in folder.iterdir()) == [entry.name],
            "the refused run left its own entry behind")


def _case_a_stuck_file_does_not_block_other_files(work: Path) -> None:
    """One unrecoverable leftover must not stop every run in the tree."""
    victim = _victim(work)
    stuck = work / "stuck.cpp"
    stuck.write_bytes(b"flag = on;\n")
    _kill_mid_run(work, "--file", "stuck.cpp", "--old", "on", "--new", "off")
    stuck.write_bytes(stuck.read_bytes() + b"edited = true;\n")
    result = _run(work, *_flip("guardA"), *CMD_OK)
    _expect(result.returncode == 0,
            f"exit {result.returncode}\n{result.stdout}{result.stderr}")
    _expect("not a target of this run" in result.stderr,
            f"the stuck file was not reported\n{result.stderr}")
    _expect_bytes(victim, GUARDS, result)
    _expect(any((work / JOURNAL_DIR_NAME).glob("*.jsonl")),
            "the stuck file's entry was dropped")


def _case_killed_between_two_files(work: Path) -> None:
    """Dead after the first file: it is undone, the second was never touched."""
    victim = _victim(work)
    other = work / "other.cpp"
    other.write_bytes(GUARDS)
    _kill_mid_run(work, *_flip("guardA"),
                  "--file", "other.cpp", "--old", "guardB = true;",
                  "--new", "guardB = false;", after_files=1)
    _expect(victim.read_bytes() != GUARDS, "fixture broken: nothing mutated")
    _expect(other.read_bytes() == GUARDS, "fixture broken: died too late")
    result = _run(work, "--recover")
    _expect(result.returncode == 0,
            f"exit {result.returncode}\n{result.stdout}{result.stderr}")
    _expect_bytes(victim, GUARDS, result)
    _expect_bytes(other, GUARDS, result)
    _expect_no_journal(work)


def _case_an_unterminated_line_does_not_count(work: Path) -> None:
    """Only the newline says a line landed, even when the tail parses."""
    full = {"targets": ["a"], "files": [
        {"path": "a", "original": "x", "mutated": "y"}]}
    settled = try_patch_journal._settled(full)
    blob = (json.dumps(full) + "\n" + json.dumps(settled)).encode("utf-8")
    state = try_patch_journal._last_state(blob)
    _expect(state is not None and state["files"],
            f"an unterminated tail was taken for the state: {state!r}")
    _expect(try_patch_journal._last_state(b"") is None,
            "an empty entry has a state")


def _case_a_finished_entry_is_never_recovered(work: Path) -> None:
    """--keep: a scan landing between unlock and unlink must find nothing.

    In-process, with the unlink held back, so the window stays open.
    """
    victim = _victim(work)
    mutated = GUARDS.replace(b"guardA = true", b"guardA = false").decode()
    journal = RunJournal(["test"], work)
    journal.claim([victim])
    journal.record(victim, GUARDS.decode(), mutated, victim.stat())
    victim.write_bytes(mutated.encode())
    journal.written(victim.resolve())
    real_remove = try_patch_journal._remove_entry
    try_patch_journal._remove_entry = lambda path: None
    try:
        _expect(journal.finish(remove=True, keep=True), "failed to protect kept edit")
    finally:
        try_patch_journal._remove_entry = real_remove
    finding, = scan_journal(journal_dir(victim), recover=True)
    _expect(not finding.pending, "kept edit still pending after settlement")
    _expect(victim.read_bytes() == mutated.encode(),
            "a finished entry was replayed and undid a --keep")


def _interrupt_keep(phase: str) -> None:
    """Install the requested interruption in the disposable child only."""
    from unittest.mock import patch

    def die(*args):
        os._exit(SELFTEST_DIE_CODE)

    if phase == "unlock":
        try_patch_journal._unlock = die
    elif phase == "unlink":
        try_patch_journal._remove_entry = die
    elif phase == "settle":
        append = try_patch_journal._append_state

        def stop_at_settlement(handle, state, path):
            if not state["files"] and not state["targets"]:
                die()
            append(handle, state, path)

        try_patch_journal._append_state = stop_at_settlement
    else:
        guard = try_patch_journal._guard_batch
        failed = []

        def block_first(handle, state, path, *args):
            if failed:
                if phase == "second_guard" and failed == ["append", "byte"]:
                    die()
                return guard(handle, state, path, *args)

            write = handle.write

            def full(data):
                if phase == "emergency_report" and data == b"\t":
                    return write(data)
                failed.append("byte" if data == b"\t" else "append")
                raise OSError(errno.ENOSPC, "guard denied")

            if phase == "failure_report":
                # Keep failing through the smaller fallback settlement.
                handle.write = full
                return guard(handle, state, path, *args)
            with patch.object(handle, "write", full):
                return guard(handle, state, path, *args)

        def stop_at_report(message, *, file=None):
            if phase == "failure_report" and "--keep failed" in message:
                if failed == ["append", "byte", "append"]:
                    die()
            if phase == "emergency_report" and "disabled automatic recovery" in message:
                die()

        try_patch_journal._guard_batch = block_first
        if phase.endswith("_report"):
            try_patch_journal.report = stop_at_report


def _case_keep_interrupted_cleanup(work: Path) -> None:
    for phase in ("unlock", "unlink", "settle", "second_guard",
                  "failure_report", "emergency_report"):
        folder = work / phase
        folder.mkdir()
        _check_interrupted_keep(folder, phase)


def _check_interrupted_keep(work: Path, phase: str) -> None:
    script = Path(__file__).resolve()
    argv = [str(script), "--keep"]
    victims = []
    for name in ("first", "second"):
        tree = work.resolve() / name
        tree.mkdir()
        (tree / ".git").mkdir()
        victim = _victim(tree, b"old")
        victims.append(victim)
        argv.extend(["--file", str(victim), "--old", "old", "--new", "new"])
    runner = (
        "import os, sys\n"
        f"sys.path.insert(0, {str(script.parent)!r})\n"
        "import try_patch\n"
        f"try_patch._interrupt_keep({phase!r})\n"
        f"sys.argv = {argv + CMD_OK!r}\n"
        "sys.exit(try_patch.main())\n")
    killed = subprocess.run([sys.executable, "-c", runner], cwd=work,
                            capture_output=True, text=True, env=_selftest_env())
    _expect(killed.returncode == SELFTEST_DIE_CODE, f"{phase}: {killed.stderr}")
    if phase == "second_guard":
        # Only the first tree has had a chance to protect its edit.
        victims = victims[:1]
    elif phase == "failure_report":
        # The first journal accepted no protection writes.
        victims = victims[1:]
    for victim in victims:
        _expect(any(journal_dir(victim).glob("*.jsonl")), "missing interrupted entry")
        for _ in range(2):
            result = _run(victim.parent, "--recover")
            _expect_bytes(victim, b"new", result)
            # Before normal settlement the protected entries are manual.
            pending = phase in ("settle", "failure_report", "emergency_report")
            _expect(result.returncode == (4 if pending else 0), f"{phase}: {result.stderr}")
            _expect(any(journal_dir(victim).glob("*.jsonl")) == pending,
                    f"{phase}: unexpected journal after recovery of {victim}")


SELFTEST_CASES = (
    _case_stacked_edits_of_one_file,
    _case_stacked_edits_all_reach_the_command,
    _case_same_file_spelled_two_ways,
    _case_an_empty_new_is_refused,
    _case_a_dash_new_value_names_the_equals_spelling,
    _case_a_text_git_bash_may_have_rewritten_is_refused,
    _case_an_empty_old_is_refused,
    _case_a_regex_residue_of_a_lost_value_is_refused,
    _case_remove_pairs_with_its_own_file,
    _case_failing_command_restores_and_reports,
    _case_expect_fail_accepts_a_failing_command,
    _case_expect_fail_rejects_a_passing_command,
    _case_expect_fail_rejects_an_unrunnable_command,
    _case_a_missing_script_is_not_a_fired_pin,
    _case_a_nested_missing_script_voids_the_outer_proof,
    _case_only_a_script_named_for_certain_is_looked_for,
    _case_reject_exit_voids_the_proof,
    _case_tempfail_judges_nothing_by_default,
    _case_void_file_voids_the_proof,
    _case_nested_void_file_voids_the_outer_proof,
    _case_nested_run_gets_a_proof_id_of_its_own,
    _case_sibling_nested_runs_ignore_prior_refusals,
    _case_selftest_with_inherited_void_file,
    _case_nested_exit_six_is_not_a_caught_mutation,
    _case_deleted_void_file_refuses_proof,
    _case_missing_inherited_marker,
    _case_mixed_marker_ownership,
    _case_nested_void_read_denied,
    _case_mutation_write_failures,
    _case_retained_journal_recovery,
    _case_partial_settlement,
    _case_interrupted_settlement,
    _case_last_sibling_guard,
    _case_live_guard_disk_full,
    _case_dead_guard_failures,
    _case_transient_original_guard_failure,
    _case_failed_restore_verification,
    _case_legacy_recovery_requires_inspection,
    _case_void_file_allocation_failure_restores,
    _case_reject_exit_leaves_other_failures_counted,
    _case_pathext_shim_runs_by_its_bare_name,
    _case_command_rewriting_the_file_is_reported,
    _case_missing_pattern_rolls_the_earlier_edits_back,
    _case_crlf_survives_stacked_edits,
    _case_a_python_edit_leaves_no_stale_bytecode,
    _case_unrunnable_command_restores,
    _case_keep_leaves_every_mutation,
    _case_killed_run_is_undone_by_the_next,
    _case_killed_run_edited_since_is_refused,
    _case_recover_flag_undoes_a_killed_run,
    _case_recover_refuses_a_misplaced_reject_exit,
    _case_live_run_blocks_a_second_run_of_the_same_file,
    _case_a_claim_blocks_before_any_mutation,
    _case_a_stuck_file_does_not_block_other_files,
    _case_killed_between_two_files,
    _case_an_unterminated_line_does_not_count,
    _case_a_finished_entry_is_never_recovered,
    _case_keep_interrupted_cleanup,
)


def selftest() -> int:
    failed = 0
    with tempfile.TemporaryDirectory(prefix="try_patch_selftest_") as tmp:
        for case in SELFTEST_CASES:
            name = case.__name__[len("_case_"):]
            work = Path(tmp) / name
            work.mkdir()
            # Makes `work` the tree root, so the journal lands inside it.
            (work / ".git").mkdir()
            try:
                case(work)
            except SelftestFailure as exc:
                failed += 1
                print(f"FAIL {name}\n     {exc}")
            else:
                print(f"ok   {name}")
    total = len(SELFTEST_CASES)
    if failed:
        print(f"try_patch selftest: {failed}/{total} FAILED", file=sys.stderr)
        return 1
    print(f"try_patch selftest: {total} cases passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
