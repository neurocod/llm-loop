#!/usr/bin/env python3
"""One-shot git commit helper for repositories with several agents at work.

Wraps the pitfalls that otherwise take several trial-and-error steps:
 - PowerShell 5.1 mangles embedded quotes in native args, so the message is
   taken from a UTF-8 file (-F) or repeatable -m paragraphs, never re-quoted.
 - `git commit` normally snapshots the WHOLE index, silently including
   unrelated changes someone staged earlier; this script always commits by
   explicit pathspec, so only the listed paths land in the commit and any
   other staged work stays staged.
 - `git add -A` style sweeps are impossible: paths are explicit, and the
   names a host blocks (`CommitHost.blocked_names`) are refused outright.
 - Several agents committing at once (a parallel loop) would otherwise lose
   most of their commits to `.git/index.lock`; the two index-taking commands
   wait the lock out instead of failing.

Usage:
  python -m llm_agents.git.commit -F message.txt path1 path2 ...
  python -m llm_agents.git.commit -m "subject line" -m "body paragraph" path1 ...

The message file/paragraphs are used verbatim (the repo's commit-msg hook may
still trim trailers). After a successful commit, the source file passed with
``-F`` is removed and that cleanup is reported; a failed commit leaves it in
place for a retry, and a message file git tracks is refused outright. Under
the commit broker the message is the approval's copy and the file is left
alone (`commit_identity`). Prints
the resulting commit and the remaining working tree state so the caller sees
what was left uncommitted.

What a project adds -- names it refuses, extra checks before staging and
before committing, its wording of `-C` -- is a `CommitHost` handed to `main`
by the project's own entry point. Run directly, the script uses `EMPTY` and
says so on stderr.
"""

from __future__ import annotations

import argparse
import os
import random
import subprocess
import sys
import time
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Callable, Optional

from . import check_gitlinks
from .commit_identity import approved_invocation
from ..gitlib import Fail, SKIP_SUBMODULES, git
from ..ownership_lock import _try_lock_fd

git = partial(git, check=False, capture_output=False)


@dataclass(frozen=True)
class CommitHost:
    """One project's rules for the commit helper; every default is the empty
    host's answer. Compared by identity: `EMPTY` is tested for with `is`."""
    # Base names refused as commit paths (a loop's stop sentinel, say).
    blocked_names: frozenset = frozenset()
    # Problems that refuse the commit: each called with the pathspecs in the
    # tree being committed (the cwd), before staging and again right before
    # the commit, since a staging that waited out index.lock leaves time for
    # the checked state to change.
    checks: tuple = ()
    # The help text of -C, where a project names its worktree pool.
    cwd_help: str = "run in this worktree (paths are then relative to it)"


EMPTY = CommitHost()
# The host `main` runs with when it is given none.
HOST: CommitHost = EMPTY

# The one table of this script's options (dest -> spellings): `main` builds its
# parser from it, and a judge of the command line (the Codex bridge's
# `command_commit`) reads it, so neither keeps a copy of the other's list.
OPTION_FLAGS = {
    "file": ("-F", "--file"),
    "message": ("-m", "--message"),
    "cwd": ("-C", "--cwd"),
}

# `git add` and `git commit` both take .git/index.lock, and git does not wait for
# it: a second process fails outright. That happens routinely when several agents
# commit their own paths at once (a parallel model-generation loop), so the two
# index-taking commands retry instead of failing. Measured: 6 simultaneous
# commits, 4 of them lost to the lock before this.
#
# The budget must stay UNDER the agent's own tool timeout (120 s for the Codex
# CLI), and it is the whole process's budget rather than each command's — at 120 s
# per command a contended `add` plus `commit` could block for four minutes. Both
# halves of that mattered: a helper that outlives the timeout looks hung, and a
# hunt for the hung process is what twice ended with the agent issuing
# Stop-Process on the long-lived python it found — its own loop driver, killing
# the whole run (2026-08-20 13:02, 2026-08-21 02:44). Returning a diagnosed
# failure inside the window is what keeps this a retry instead of a manhunt.
LOCK_WAIT_S = 90.0
# Contention is a lock file that EXISTS: git's lockfile.c says "File exists"
# and "Another git process seems to be running" for any held .lock. A lock git
# may not CREATE (`Permission denied` / `Access is denied`: a sandboxed Codex
# worker, whose slot index lives under the main repository's .git/worktrees/)
# is no contention — waiting it out for the whole budget and then blaming
# "another agent" sent the caller to re-run the same refused command (review
# 2026-11-03), so it is reported at once.
LOCK_SIGNATURES = ("Another git process", "File exists")
LOCK_DENIED = ("Permission denied", "Access is denied")


def _lock_denied(stderr: str) -> bool:
    """Whether git failed because it may not create a lock file at all."""
    return ".lock" in stderr and any(sig in stderr for sig in LOCK_DENIED)

# One deadline for the invocation, latched at import: this helper is started for
# exactly one commit and exits after it.
_LOCK_DEADLINE = time.monotonic() + LOCK_WAIT_S


def run_indexing(args: list[str], identity: Optional[dict] = None,
                 input: Optional[str] = None) -> subprocess.CompletedProcess:
    """Run an index-taking git command, retrying while the index lock is held.

    Only the lock is retried — a real failure (bad pathspec, rejecting hook,
    nothing to commit) returns on the first try, as it should. Output is captured
    so it can be inspected, then replayed to the caller's streams unchanged.
    `input` goes to git's stdin on every try.
    """
    # Do not rediscover the index after the identity check. Even a later
    # junction swap must never redirect a write into another repository.
    git_args = (["--git-dir", identity["admin"], "--work-tree", identity["root"], *args]
                if identity is not None else args)
    delay = 0.2
    while True:
        proc = git(git_args, capture_output=True, input=input)
        stderr = proc.stderr or ""
        if proc.returncode != 0 and _lock_denied(stderr):
            print(f"error: `git {args[0]}` cannot write the index: creating its "
                  f".lock file was denied, so nothing was committed. That is "
                  f"not contention: this process may not write the repository "
                  f"(not escalated / sandboxed?). Run it outside the sandbox.",
                  file=sys.stderr)
            break
        # A ref lock can fail after hooks ran. Never replay them.
        blocked = (proc.returncode != 0 and "index.lock" in stderr
                   and "cannot lock ref" not in stderr
                   and any(sig in stderr for sig in LOCK_SIGNATURES))
        if not blocked:
            break
        if time.monotonic() >= _LOCK_DEADLINE:
            # Say what this is, because the alternative reading — "the helper is
            # stuck, find it and kill it" — has already cost two runs.
            print(f"error: another process held .git/index.lock for the whole "
                  f"{LOCK_WAIT_S:.0f}s budget, so `git {args[0]}` never ran and "
                  f"nothing was committed. That is contention, not a hang: "
                  f"another agent is committing. Re-run this same command in a "
                  f"minute. Do not kill any process over it.", file=sys.stderr)
            break
        # Jitter, or two waiters wake together and collide again.
        time.sleep(delay + random.uniform(0, delay))
        delay = min(delay * 2, 3.0)
    if proc.stdout:
        sys.stdout.write(proc.stdout)
    if proc.stderr:
        sys.stderr.write(proc.stderr)
    return proc


def is_staged_deletion(path: str) -> bool:
    """True if `path` names something already removed via `git rm`.

    Such a path is in neither the working tree nor the index, so `git add`
    rejects it as an unmatched pathspec -- while `git commit -- <path>` still
    records the deletion happily. Matching is delegated to git, so directory
    pathspecs and Windows backslashes work as they do everywhere else.
    """
    # `--cached` asks no submodule's work tree (`gitlib.SKIP_SUBMODULES`), and
    # `=none` overrides the forced `diff.ignoreSubmodules=all`
    # (`gitlib.FORCED`), which would hide a staged gitlink deletion.
    staged = git(["diff", "--no-ext-diff", "--no-textconv", "--cached", "--name-only",
                  "--ignore-submodules=none", "--diff-filter=D", "--", path],
                 capture_output=True)
    return staged.returncode == 0 and bool(staged.stdout.strip())


def nothing_staged(paths: list[str]) -> bool:
    """True when the index holds no change of `paths` against HEAD (on an
    unborn branch: no entry of them at all) — git's own "nothing to commit".

    Asked before `commit` because git answers that case with a full
    `status` (builtin/commit.c, whatever `-F` says), which asks every
    checked-out submodule through the `<sub>/.git` the worker may have
    re-pointed, and a worker's `.gitmodules` (`ignore = none`) beats the
    forced `diff.ignoreSubmodules=all` there (`gitlib.FORCED`). `--cached`
    reads no work tree; `=none` keeps a staged gitlink counted.
    """
    if git(["rev-parse", "--verify", "--quiet", "HEAD"], capture_output=True).returncode:
        listed = git(["ls-files", "--cached", "-z", "--", *paths], capture_output=True)
        return listed.returncode == 0 and not listed.stdout.strip("\0")
    differs = git(["diff-index", "--cached", "--quiet", "--ignore-submodules=none",
                   "HEAD", "--", *paths], capture_output=True)
    return differs.returncode == 0


def toplevel() -> Optional[Path]:
    """The resolved root of the working tree commit.py runs in."""
    proc = git(["rev-parse", "--show-toplevel"], capture_output=True)
    return Path(proc.stdout.strip()).resolve() if proc.returncode == 0 else None


def message_matches_pathspecs(message_file: Path, paths: list[str]) -> bool:
    """Whether git would include the ``-F`` source in the requested paths."""
    root = toplevel()
    if root is None:
        return False
    relatives = []
    for candidate in (message_file.absolute(), message_file.resolve()):
        try:
            relatives.append(candidate.relative_to(root).as_posix())
        except ValueError:
            pass
    if not relatives:
        return False

    message_candidates = {message_file.absolute(), message_file.resolve()}
    for pathspec in paths:
        # Git magic/globs are answered by ls-files below. Plain paths also get a
        # physical comparison so junction/alias spellings cannot evade it.
        if pathspec.startswith(":") or any(c in pathspec for c in "*?["):
            continue
        candidate = Path(pathspec)
        if not candidate.is_absolute():
            candidate = Path.cwd() / candidate
        path_candidates = {candidate.absolute(), candidate.resolve()}
        for path_candidate in path_candidates:
            for message_candidate in message_candidates:
                if (message_candidate == path_candidate
                        or path_candidate in message_candidate.parents):
                    return True

    matched = git(
        ["ls-files", "-co", "--full-name", "-z", "--", *paths],
        capture_output=True,
    )
    if matched.returncode != 0:
        return False
    wanted = {os.path.normcase(relative) for relative in relatives}
    return any(os.path.normcase(name) in wanted
               for name in matched.stdout.split("\0") if name)


def tracked_message_file(message_file: Path, *, cleanup: bool = False) -> Optional[Path]:
    """The spelling of the ``-F`` source that a git repository tracks, or None.

    This helper DELETES the message file after a successful commit, so a tracked
    one (`-F CLAUDE.md`) would lose the file and every uncommitted edit in it
    (review 2026-11-03). Asked of the repository holding the file, not the one
    committed in: `-C <slot> -F <main tree file>` deletes just the same. Both
    spellings are asked, as in `message_matches_pathspecs`, so a junction alias
    of a tracked file is caught too; a file in no repository, or in `.git`
    itself, is untracked.
    """
    for candidate in dict.fromkeys((message_file.absolute(),
                                    message_file.resolve())):
        listed = git(["ls-files", "-z", "--", f":(literal){candidate.name}"],
                     cwd=candidate.parent, capture_output=True)
        if listed.returncode == 0 and listed.stdout.strip("\0"):
            return candidate
        if cleanup and listed.returncode:
            # An external scratch directory has no index to query. Inside
            # a checkout even a broken .git file must prevent deletion.
            if os.environ.get("GIT_DIR") or listed.returncode != 128:
                raise OSError(listed.stderr.strip() or "git ls-files failed")
            for parent in candidate.parents:
                try:
                    (parent / ".git").lstat()
                except FileNotFoundError:
                    continue
                raise OSError(listed.stderr.strip() or "git ls-files failed")
    return None


def host_problems(host: CommitHost, paths: list[str]) -> list[str]:
    """What the host's checks say against committing `paths` now."""
    problems: list[str] = []
    for check in host.checks:
        try:
            problems += check(paths)
        except OSError as exc:
            problems.append(f"host check failed: {exc}")
            break
    return problems


def refused(problems: list[str], aftermath: str) -> bool:
    """Print a check's problems and what state they left; True if any."""
    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)
    if problems:
        print(f"error: {aftermath}", file=sys.stderr)
    return bool(problems)


def file_identity(handle) -> tuple:
    """Stable-enough identity for detecting a replaced or rewritten message."""
    stat = os.fstat(handle.fileno())
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def remove_committed_message_file(
    message_file: Path, expected_bytes: bytes, expected_identity: tuple
) -> None:
    """Remove only the exact ``-F`` source read before the successful commit.

    Moving the current path to a unique quarantine name is atomic. Verification
    and deletion then happen through that private name, so a replacement created
    at the original path can never be deleted in a compare-to-unlink race.
    """
    quarantine = message_file.with_name(
        f".{message_file.name}.commitpy-{os.getpid()}-{time.time_ns()}.tmp")
    try:
        os.replace(message_file, quarantine)
    except OSError as exc:
        print(f"warning: commit succeeded but could not remove commit message "
              f"file {message_file}: {exc}", file=sys.stderr)
        return

    try:
        with quarantine.open("rb") as handle:
            current_bytes = handle.read()
            current_identity = file_identity(handle)
    except OSError as exc:
        state = (f"it remains at {quarantine}"
                 if quarantine.exists() else
                 "the quarantined path is no longer present")
        print(f"warning: commit succeeded but could not verify the quarantined "
              f"commit message file; {state}: {exc}", file=sys.stderr)
        return

    if (current_identity != expected_identity
            or current_bytes != expected_bytes):
        print(f"warning: commit succeeded but commit message file changed while "
              f"git was running; moved without deletion to {quarantine}",
              file=sys.stderr)
        return

    try:
        quarantine.unlink()
    except OSError as exc:
        print(f"warning: commit succeeded but could not remove commit message "
              f"file; it remains at {quarantine}: {exc}", file=sys.stderr)
        return
    if message_file.exists():
        print(f"warning: removed the original commit message file, but another "
              f"file now occupies its path and was preserved: {message_file}",
              file=sys.stderr)
    else:
        print(f"Removed commit message file: {message_file}")


def approved_identity_problems(expected: Optional[dict]) -> list[str]:
    """Match the approved work tree with the one on disk, before Git writes.

    Which REPOSITORY is written is no question to ask git here: under the
    commit broker every git is bound to the ticket's admin directory
    (`commit_identity.bound_repository`), and a discovery-based answer
    (`--show-toplevel` without that binding, `--show-superproject-working-
    tree`, which rediscovers from the folder above) would read a `.git` the
    worker may have written. What can still change is the work tree's FOLDER:
    a junction put where the approved one was would feed another tree's
    files to `git add`. The approved spelling (resolved by the judge) must
    still resolve to itself, and the cwd must be the approved one.

    Git can still re-resolve the work tree during its run, after our last
    recheck. That residual rename window is accepted: this boundary protects
    against accidents and confused workers, not malicious workers racing Git.
    """
    if expected is None:
        return []
    cwd = Path.cwd().resolve()
    for field, actual in (("root", Path(expected["root"]).resolve()), ("cwd", cwd)):
        wanted = expected[field]
        if os.path.normcase(str(actual)) != os.path.normcase(os.path.normpath(wanted)):
            return [f"commit.py: approved {field} changed; refusing to write Git"]
    if not cwd.is_relative_to(Path(expected["root"])):
        return ["commit.py: approved root changed; refusing to write Git"]
    return []


def build_parser(host: CommitHost) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(allow_abbrev=False,
        description="Commit exactly the given paths with a quoting-safe message.",
    )
    parser.add_argument(
        *OPTION_FLAGS["file"], metavar="MSGFILE",
        help="UTF-8 file holding the full commit message",
    )
    parser.add_argument(
        *OPTION_FLAGS["message"], action="append", default=[], metavar="TEXT",
        help="message paragraph; repeat for more paragraphs (alternative to -F)",
    )
    parser.add_argument(*OPTION_FLAGS["cwd"], metavar="DIR", help=host.cwd_help)
    parser.add_argument(
        "paths", nargs="+", metavar="PATH",
        help="files to commit (explicit list; directories allowed)",
    )
    return parser


def _utf8_streams() -> None:
    """Replay git's output as UTF-8 whatever the console claims.

    Windows hands a cp1252 stdout, and git's summary line quotes the SUBJECT: a
    commit message in any non-Latin-1 script then raised UnicodeEncodeError
    from the replay in `run_indexing` -- AFTER the commit was already made. The
    traceback reads exactly like a failed commit, so the caller's next move is
    to run it again (measured: twice in one session, by a caller who then had
    to check `git log` to find out it had worked). errors="replace" because a
    mangled echo of a commit that exists beats a clean traceback about one
    that does. In `main`, not at import: an importer that only reads the
    option table keeps its own streams.
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def _serialize_commits(stack: ExitStack, expected: Optional[dict], *,
                       before_wait: Optional[Callable[[], bool]] = None) -> bool:
    """Serialize cooperating writers before Git reads HEAD for a pathspec commit.

    index.lock only protects index updates. Two commits can read the same
    parent, run their hooks and then lose one HEAD update. Retrying that
    failure would run hooks twice. Keep a stable inode in the worktree's
    own admin directory, including when the broker pins that directory.
    """
    if expected is not None:
        admin = Path(expected["admin"])
    else:
        result = git(["rev-parse", "--absolute-git-dir"], capture_output=True)
        if result.returncode:
            sys.stderr.write(result.stderr)
            return False
        admin = Path(result.stdout.rstrip("\r\n"))
    # Only other commit helpers participate. On POSIX flock the directory
    # itself: a lock file created under a private umask would exclude other
    # writers in a group-shared repository even after our process exited.
    # Requires local directory flock semantics. On filesystems without
    # them (e.g. some NFS mounts) fail closed rather than mix lock types.
    path = admin / "llm-commit.lock" if os.name == "nt" else admin
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT if os.name == "nt" else os.O_RDONLY)
        stack.callback(os.close, fd)
        while not _try_lock_fd(fd, strict=True):
            if before_wait:
                if not before_wait():
                    return False
                before_wait = None
            if time.monotonic() >= _LOCK_DEADLINE:
                print(f"error: another commit helper held {path} at the end "
                      f"of the {LOCK_WAIT_S:.0f}s invocation lock budget. "
                      "Nothing was staged or committed. "
                      "Retry this command.", file=sys.stderr)
                return False
            time.sleep(random.uniform(0.1, 0.3))
    except OSError as exc:
        print(f"error: cannot lock {path}: {exc}", file=sys.stderr)
        if isinstance(exc, PermissionError):
            print("Access denied, not contention (not escalated / sandboxed?). "
                  "Run it outside the sandbox.", file=sys.stderr)
        return False
    return True


def main(host: Optional[CommitHost] = None) -> int:
    host = HOST if host is None else host
    _utf8_streams()
    parser = build_parser(host)
    options = parser.parse_args()
    try:
        expected = approved_invocation(sys.argv[1:])
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if expected is not None:
        # Execute the wrapper's canonical path, not the raw -C spelling.
        options.cwd = expected["cwd"]
    if options.cwd:
        # The message file is resolved where the caller typed it, BEFORE the
        # move: a relative -F must not be looked up (or, worse, found) in the slot.
        if options.file:
            options.file = str(Path(options.file).resolve())
        os.chdir(options.cwd)

    if refused(approved_identity_problems(expected), "nothing was committed or staged."):
        return 1

    if bool(options.file) == bool(options.message):
        parser.error("provide a message via exactly one of -F or -m")
    message_file = Path(options.file) if options.file else None
    if message_file and expected is not None:
        # Approved: the judge read the file when it granted the command
        # (`command_commit._message_snapshot`), and the path is not opened
        # again — the worker may have re-pointed it at a file of the user's
        # since, which reading or deleting with the broker's rights would
        # expose or destroy. The worker removes its own file.
        message = expected.get("message")
        if not isinstance(message, str):
            print("error: commit.py: the approval holds no message for -F; "
                  "nothing was committed or staged.", file=sys.stderr)
            return 1
        message_file = message_bytes = message_identity = None
    elif message_file:
        with message_file.open("rb") as handle:
            message_bytes = handle.read()
            message_identity = file_identity(handle)
        message = message_bytes.decode("utf-8")
    else:
        message = "\n\n".join(options.message)
        message_bytes = None
        message_identity = None
    if not message.strip():
        parser.error("commit message is empty")

    if message_file and message_matches_pathspecs(message_file, options.paths):
        print(f"error: commit message file is covered by the commit pathspecs: "
              f"{message_file}", file=sys.stderr)
        return 1
    blocked = [p for p in options.paths if Path(p).name in host.blocked_names]
    if blocked:
        print(f"error: refusing to commit sentinel file(s): {', '.join(blocked)}",
              file=sys.stderr)
        return 1

    def admitted() -> bool:
        return not refused(host_problems(host, options.paths),
                           "nothing was committed or staged.")

    with ExitStack() as stack:
        # Give the host a chance to turn new writers away before they
        # queue. The pre-stage check must still see changes during a wait.
        if not _serialize_commits(stack, expected, before_wait=admitted):
            return 1
        tracked = message_file and tracked_message_file(message_file)
        if tracked:
            print(f"error: commit message file {tracked} is tracked by git, and this "
                  f"helper deletes its -F file after the commit; write the message "
                  f"to a scratch file instead. Nothing was committed or staged.",
                  file=sys.stderr)
            return 1
        if refused(approved_identity_problems(expected), "nothing was staged."):
            return 1
        if not admitted():
            return 1
        result = _stage_and_commit(host, options, expected, message)
        if result:
            return result

        if message_file:
            try:
                tracked = tracked_message_file(message_file, cleanup=True)
            except (Fail, OSError, RuntimeError) as exc:
                print(f"warning: commit succeeded but could not check tracking "
                      f"for {message_file}: {exc}. Skipping cleanup.", file=sys.stderr)
            else:
                if tracked:
                    print(f"warning: commit succeeded but {message_file} is now tracked. "
                          "Keeping the message file.", file=sys.stderr)
                else:
                    remove_committed_message_file(
                        message_file, message_bytes, message_identity)
    _show_remaining()
    return 0


def _stage_and_commit(host, options, expected, message) -> int:
    # Stage only the given paths (also stages deletions of tracked files);
    # a typo'd path fails right here instead of after a half-made commit.
    # Paths already removed with `git rm` are skipped: their deletion is
    # staged, so there is nothing left for `add` to match. A typo still fails,
    # since it matches no staged deletion either.
    to_add = [p for p in options.paths
              if Path(p).exists() or not is_staged_deletion(p)]
    if to_add:
        if refused(approved_identity_problems(expected), "nothing was staged."):
            return 1
        add = run_indexing(["add", "--", *to_add], expected)
        if add.returncode != 0:
            return add.returncode

    # After staging, before committing: `git add` turns any directory holding
    # its own .git into a GITLINK without writing .gitmodules, and one such
    # entry makes every `git submodule` subcommand abort repo-wide (see
    # check_gitlinks.py beside this file). Scoped to this commit's own
    # pathspecs so a defect somebody else left in the index does not block an
    # unrelated commit.
    if refused(check_gitlinks.check(options.paths, cwd=os.getcwd()),
               "nothing was committed (the paths above stay staged)."):
        return 1

    # Again, because `add` may have waited out index.lock for a minute and the
    # state a host check reads may have changed meanwhile. `commit -- paths`
    # re-reads the working tree, so this is the last look that counts.
    if refused(host_problems(host, options.paths),
               "nothing was committed (the paths stay staged; a retry "
               "re-stages them from the working tree)."):
        return 1

    if nothing_staged(options.paths):
        print("error: nothing to commit: the paths match HEAD.", file=sys.stderr)
        return 1

    # Pathspec commit: only the listed paths are snapshotted, whatever else
    # happens to sit in the index stays staged for its own future commit.
    # The message goes on stdin, never through a file: %TEMP% is a writable
    # root of a sandboxed worker (`sandbox.sandbox_temp_dirs`), which could
    # rewrite a file there between its close and git's read (round 3 of 2432).
    # Under the broker `--allow-empty`: `commit -- <paths>` re-reads the work
    # tree, and a worker that reverts its file after `nothing_staged` must
    # get an empty commit, not git's "nothing to commit" status.
    if refused(approved_identity_problems(expected), "nothing was committed."):
        return 1
    commit = run_indexing(["commit", "-F", "-",
                           *(["--allow-empty"] if expected is not None else []),
                           "--", *options.paths], expected, input=message)
    return commit.returncode


def _show_remaining() -> None:
    # run_indexing already printed Git's summary of our commit. A fresh
    # `git log -1` could report another agent's commit instead.
    # Read-only, but not harmless: `status` runs the clean filter a
    # `.gitattributes` names. Under the broker it goes to the bound
    # repository (`gitlib.pin`), whose configuration — where a
    # filter's program is named — the worker cannot write. The binding stops
    # at a submodule: status asks each checked-out one through a git of its
    # own that DISCOVERS `<sub>/.git` (the worker's to point at a repository
    # with a filter of its own), hence `SKIP_SUBMODULES`.
    status = git(["status", "--short", SKIP_SUBMODULES], capture_output=True)
    if status.stdout.strip():
        print("\nleft uncommitted (as intended):")
        print(status.stdout.rstrip())


if __name__ == "__main__":
    sys.stderr.write("commit.py: no host rules given: no host checks run and no "
                     "names are blocked\n")
    sys.exit(main())
