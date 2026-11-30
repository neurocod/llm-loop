"""Python launcher, pytest and the judging of listed Python entrypoints.

The entrypoint TABLE is the host's (`WorkerCommands.shapes` binds it into
the python shape with `partial(_python, entries=..., declined=..., table=...)`);
this module reads `python <script>` against whatever table it is handed.
"""

from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Mapping, Optional
from .command_arguments import (
    CommandContext,
    _ArgvJudge,
    _Option,
    _arg_path_refusal,
    _args_refusal,
    _existing_file,
    _parse_options,
    _value_refusal,
)
from .command_paths import (
    resolve_path,
)
from .command_brokers import (
    broker_launch_refusal,
    broker_script,
    broker_spelling_refusal,
)
from .command_commit import COMMIT
from .command_rebase import REBASE

# The bridge's own files a worker may start outside the sandbox, each by
# its literal path (`command_brokers`).
BROKERS = (REBASE, COMMIT)

_PYTHON_SWITCHES = frozenset({"-B", "-u", "-I", "-E", "-s"})
_PYTHON_X = frozenset({"utf8", "utf8=1"})


_INLINE = ("inline code: the judge cannot see what it touches (shared data, "
           "other checkouts, ports); run it inside the sandbox if it only "
           "reads, or ask the orchestrator in your report")


def _python(argv: list[str], cwd: Path, ctx: CommandContext, *,
            entries: Mapping[str, Entrypoint],
            declined: Mapping[str, str] = {},
            table: str = "the host policy's python entrypoints",
            declined_modules: Mapping[str, str] = {}) -> str:
    """`declined_modules`: modules declined by NAME wherever they resolve
    (`pip`, a stdlib server), each with its reason or a judge of its
    arguments (args -> reason or ""); `-m` of anything else is judged as
    the file it runs (`_module_refusal`). A directory with a `__main__.py`
    is judged as that file, as Python runs it."""
    words = argv[1:]
    unlisted = ctx.policy.commands.grant_unlisted
    if argv[0] == "py" and words and re.fullmatch(r"-3(\.\d+)?(-(32|64))?",
                                                  words[0]):
        # The Windows launcher's version pick: `py -3 x.py` is `python x.py`.
        words = words[1:]
    at = 0
    module: Optional[str] = None
    while at < len(words) and words[at].startswith("-"):
        word = words[at]
        if word == "-m":
            module = words[at + 1] if at + 1 < len(words) else ""
            at += 2
            break
        if word == "-X" and at + 1 < len(words) and words[at + 1] in _PYTHON_X:
            at += 2
            continue
        if word.startswith("-X") and word[2:] in _PYTHON_X:
            at += 1
            continue
        if word in _PYTHON_SWITCHES:
            at += 1
            continue
        if not unlisted:
            return f"python option {word} ({_INLINE})"
        used, glued, why = _open_switch(words, at, cwd, ctx)
        if why:
            return why
        at += used
        if glued is not None:
            module = glued
            break
    if module is not None:
        return _module_refusal(module, words[at:], cwd, ctx, entries=entries,
                               declined=declined, table=table,
                               declined_modules=declined_modules)
    if at >= len(words):
        return "python with no script"
    for broker in BROKERS:
        why = broker_spelling_refusal(words[at], broker)
        if why:
            return why
        if broker_script(words[at], broker):
            # The bridge's own file, outside the roots by design.
            return (broker_launch_refusal(ctx.program_word or argv[0], words[:at],
                                          ctx, broker)
                    or broker.judge(words[at + 1:], cwd, ctx))
    raw = words[at]
    if unlisted and not _arg_path_refusal(raw, cwd, ctx):
        folder = resolve_path(raw, cwd)[1]
        if folder.is_dir() and (folder / "__main__.py").is_file():
            # `python tools/cores run …`: Python runs the folder's __main__.py.
            raw = str(folder / "__main__.py")
    script, why = _existing_file(raw, cwd, ctx, "script")
    if why:
        return why
    try:
        relative = "/".join(script.relative_to(ctx.workspace).parts)
    except ValueError:
        if unlisted:
            # Inside the roots (`_existing_file`), outside the tree: the
            # worker's own script in its scratch, which no table names.
            return _UNLISTED.judge(words[at + 1:], cwd, ctx)
        return f"script {words[at]} is not in your working tree"
    entry, why = _python_entrypoint(relative, entries, declined, table,
                                    grant_unlisted=unlisted)
    if entry is None:
        return why
    return entry.judge(words[at + 1:], cwd, ctx)


_MODULE_NAME = re.compile(r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)*")


def _module_file(module: str, cwd: Path) -> Optional[Path]:
    """The file `python -m <module>` runs when the module lies under `cwd`,
    the first entry of the interpreter's sys.path for `-m`: `a/b.py`, or
    the package's `a/b/__main__.py`. Found without importing anything; None
    when it is not there (then it comes from the interpreter's own path)."""
    base = cwd.joinpath(*module.split("."))
    for candidate in (base.with_name(base.name + ".py"), base / "__main__.py"):
        if candidate.is_file():
            return candidate.resolve()
    return None


def _module_refusal(module: str, rest: list[str], cwd: Path, ctx: CommandContext,
                    *, entries: Mapping[str, Entrypoint], declined: Mapping[str, str],
                    table: str, declined_modules: Mapping[str, str]) -> str:
    """`python -m <module> <rest>`: pytest by its own judge; else, under
    `grant_unlisted`, a module the host declines by name, then the file it
    resolves to from the cwd (`_module_file`) judged exactly as `python
    <that file>` (its declined family, its entry's judge), then — for a
    module from the interpreter's own path — its name read as a tree path
    against the declined table (`llm_agents.codex`, installed)."""
    if module == "pytest":
        return _pytest_refusal(rest, cwd, ctx)
    if not ctx.policy.commands.grant_unlisted:
        return f"python -m {module} (only pytest)"
    if not _MODULE_NAME.fullmatch(module):
        return f"python -m {module!r}: not a module name"
    for name, reason in declined_modules.items():
        if module == name or module.startswith(name + "."):
            # A reason, or a judge of the module's arguments (`pydoc -p`).
            why = reason(rest) if callable(reason) else reason
            if why:
                return f"python -m {module}: {why}"
    found = _module_file(module, cwd)
    if found is not None:
        try:
            relative = "/".join(found.relative_to(ctx.workspace).parts)
        except ValueError:
            return _UNLISTED.judge(rest, cwd, ctx)
        entry, why = _python_entrypoint(relative, entries, declined, table,
                                        grant_unlisted=True)
        if entry is None:
            return f"python -m {module} runs {why}"
        return entry.judge(rest, cwd, ctx)
    dotted = module.replace(".", "/")
    reason = (_declined_reason(f"{dotted}.py", declined)
              or _declined_reason(f"{dotted}/__main__.py", declined))
    if reason:
        return f"python -m {module}: {reason}"
    return _args_refusal(rest, cwd, ctx)


# Short switches whose cluster ends in a value (`-Wignore`, `-W ignore`,
# `-X dev`), the one that names a module (`-Bm pytest`, `-mpytest`), and
# the ones that run code no file holds (`-c`, `-` for stdin).
_PYTHON_VALUED = frozenset("WX")
_PYTHON_CODE = frozenset("c")
# Long options taking the next word as their value.
_PYTHON_LONG_VALUED = frozenset({"--check-hash-based-pycs"})
# `-X key=value` settings whose value is a place Python writes.
_PYTHON_X_PATHS = frozenset({"pycache_prefix"})


def _open_switch(words: list[str], at: int, cwd: Path, ctx: CommandContext
                 ) -> tuple[int, Optional[str], str]:
    """Under `WorkerCommands.grant_unlisted`: (words the switch at `at`
    takes, the module a `-m` in its cluster names or None, refusal). `-c`
    and `-` run inline code; an `-X pycache_prefix=` value is a write path."""
    word = words[at]
    following = words[at + 1] if at + 1 < len(words) else None
    if word == "-":
        return 0, None, f"python option - ({_INLINE})"
    if word.startswith("--"):
        return (2 if word in _PYTHON_LONG_VALUED else 1), None, ""
    for index, char in enumerate(word[1:], start=1):
        if char in _PYTHON_CODE:
            return 0, None, f"python option {word} ({_INLINE})"
        glued = word[index + 1:]
        if char == "m":
            if glued:
                return 1, glued, ""
            return 2, following or "", ""
        if char in _PYTHON_VALUED:
            value = glued or following or ""
            if char == "X":
                key, eq, place = value.partition("=")
                if key in _PYTHON_X_PATHS:
                    why = (_arg_path_refusal(place, cwd, ctx) if eq and place
                           else f"python -X {key} with no path")
                    if why:
                        return 0, None, why
            return (1 if glued else 2), None, ""
    return 1, None, ""


# The ini keys pytest's `-o`/`--override-ini` may set, and whether the value
# is a path (judged as one). None of them takes arguments or names a module.
# Any other key is declined, `addopts` above all: pytest splices its value
# into the command line, so `-o addopts=--basetemp=../<sibling slot>`
# deleted a sibling slot past every rule here (third review, 2026-11-03).
_PYTEST_INI = {"cache_dir": True, "console_output_style": False,
               "log_cli": False, "log_cli_level": False, "log_level": False,
               "faulthandler_timeout": False, "xfail_strict": False}
# pytest's short options that take no value: they may lead a glued cluster,
# argparse's way (`-qo addopts=x` is `-q -o addopts=x`). pytest itself
# refuses abbreviations of its long options (`allow_abbrev=False`).
_PYTEST_SHORT_BARE = frozenset("qvxslV")


def _pytest_option(args: list[str], at: int) -> tuple[str, str, int]:
    """(option, value, words used) of `args[at]` when it is `-p`, `-o`,
    `--override-ini` or `--basetemp` in any spelling — `-pX`, `-p X`,
    `-qpX`, `--override-ini=X`, `--override-ini X` — else ("", "", 1)."""
    arg = args[at]
    following = args[at + 1] if at + 1 < len(args) else ""
    if arg.startswith("--"):
        name, sep, value = arg.partition("=")
        if name not in ("--override-ini", "--basetemp"):
            return "", "", 1
        return (name, value, 1) if sep else (name, following, 2)
    if not arg.startswith("-"):
        return "", "", 1
    for index, char in enumerate(arg[1:], start=1):
        if char in "po":
            glued = arg[index + 1:]
            return (f"-{char}", glued, 1) if glued else (f"-{char}", following, 2)
        if char not in _PYTEST_SHORT_BARE:
            break
    return "", "", 1


def _pytest_refusal(args: list[str], cwd: Path, ctx: CommandContext) -> str:
    """pytest DELETES an existing `--basetemp`: allowed only on a directory
    that does not exist yet, one inside the scratch root, or one named for
    pytest (`.pytest-tmp`), never on a root itself. `-p <module>` imports
    any module as a plugin (`-p tools.git.commit`); only `-p no:<name>`,
    which turns one off, is read. `-o` sets only a `_PYTEST_INI` key, and
    `@file` (pytest reads arguments from it) is refused."""
    at = 0
    while at < len(args):
        if args[at].startswith("@"):
            return (f"pytest {args[at]}: reads arguments from a file the judge "
                    f"does not read")
        flag, value, used = _pytest_option(args, at)
        at += used
        if flag == "-p":
            if not value.startswith("no:"):
                return f"pytest -p {value} loads a module the judge cannot read"
            continue
        if flag in ("-o", "--override-ini"):
            key, eq, setting = value.partition("=")
            if not eq or key not in _PYTEST_INI:
                return (f"pytest {flag} {value}: only the ini keys "
                        f"{', '.join(sorted(_PYTEST_INI))} (addopts and the "
                        f"rest carry arguments the judge does not read)")
            if _PYTEST_INI[key]:
                why = _arg_path_refusal(setting, cwd, ctx) if setting else \
                    f"pytest {flag} {key}= with no value"
                if why:
                    return why
            continue
        if flag != "--basetemp":
            continue
        why = _arg_path_refusal(value, cwd, ctx) if value else \
            "--basetemp with no value"
        if why:
            return why
        target = resolve_path(value, cwd)[1]
        if target in ctx.roots or any(target in root.parents
                                      for root in ctx.roots):
            return f"--basetemp {value} is a writable root, which pytest deletes"
        named = "pytest" in target.name.casefold()
        in_scratch = ctx.scratch is not None and ctx.scratch in target.parents
        if target.exists() and not (named or in_scratch):
            return (f"--basetemp {value} exists and pytest deletes it; use a "
                    f"directory named for pytest or under your scratch root")
    return _args_refusal(args, cwd, ctx)


# try_patch.py's own options (`main` of claude-plugin/ask-user-gate/bin/try_patch.py
# in this repository):
# whether each takes a value, and whether that value is a path. Spelled in
# full: argparse also takes `--cw` for `--cwd`, which a reader matching the
# full name would run in the wrong directory. Not here: `--selftest` and
# `--recover`, which no worker step needs.
_TRY_PATCH_OPTIONS = {
    "--file": _Option(takes_value=True, check=partial(_value_refusal, is_path=True)),
    "--cwd": _Option(takes_value=True, check=partial(_value_refusal, is_path=True)),
    "--old": _Option(takes_value=True),
    "--new": _Option(takes_value=True, optional_value=True),
    "--remove": _Option(takes_value=True), "--count": _Option(takes_value=True),
    "--reject-exit": _Option(takes_value=True),
    "--regex": _Option(), "--expect-fail": _Option(), "--keep": _Option()}


def _try_patch_refusal(args: list[str], cwd: Path, ctx: CommandContext,
                       *, judge_argv: _ArgvJudge) -> str:
    """try_patch.py edits its `--file`s and runs a command outside the
    sandbox: each file must pass `path_refusal` (a bare name too), and the
    command must itself be a worker command, judged in try_patch's `--cwd`
    (`--cwd X` and `--cwd=X` alike — review 2026-11-03: the `=` form was
    checked but the command judged at the old cwd). The command is what
    follows `--`, or — argparse's REMAINDER — the first word that is no
    option's value."""
    parsed, tail, why = _parse_options(
        args, _TRY_PATCH_OPTIONS, "try_patch", "its options spelled in full",
        cwd, ctx, remainder=True)
    if why:
        return why
    run_in = resolve_path(parsed["--cwd"], cwd)[1] if "--cwd" in parsed else cwd
    return judge_argv(tail, run_in, ctx) if tail else ""


# --- the python entrypoints ------------------------------------------------


@dataclass(frozen=True)
class Entrypoint:
    """One script `python <path>` may start outside the sandbox: what it
    does (the reason it is granted) and the judge of its arguments."""
    may: str
    judge: _ArgvJudge


# What a script no table names is held to under `WorkerCommands.grant_unlisted`.
_UNLISTED = Entrypoint("not on the host's table: granted by default, the paths "
                       "its arguments name judged", _args_refusal)


def _edits(args: list[str], cwd: Path, ctx: CommandContext) -> str:
    """A script that writes the files it names: every positional is one,
    a bare name included (`outside` alone may be a junction)."""
    return _args_refusal(args, cwd, ctx, bare_paths=True)


def _checks(*read_only: str) -> _ArgvJudge:
    """The judge of a generator that rewrites its checked-in output unless
    asked only to compare: exactly `--check`, plus the `read_only` flags of
    its own argparse, each spelled in full. Any other word declines —
    argparse takes `--w`/`--wri` for `--write`, and `build_registry.py
    --measure` writes too (third review 2026-11-03 granted both)."""
    allowed = frozenset({"--check", *read_only})

    def judge(args: list[str], cwd: Path, ctx: CommandContext) -> str:
        if "--check" not in args:
            return "this generator writes its output; run it with --check"
        other = next((arg for arg in args if arg not in allowed), None)
        if other is not None:
            return (f"{other}: a generator is granted only "
                    f"{' '.join(sorted(allowed))}")
        return ""

    return judge


def _declined_reason(relative: str, declined: Mapping[str, str]) -> str:
    """The reason `declined` gives for a script, by path prefix (a
    directory ending in `/`, or a `*` name pattern), or ""."""
    folded = relative.casefold()
    for pattern, reason in declined.items():
        pattern = pattern.casefold()
        if (fnmatch.fnmatchcase(folded, pattern) if "*" in pattern
                else folded == pattern or (pattern.endswith("/")
                                           and folded.startswith(pattern))):
            return reason
    return ""


def _python_entrypoint(relative: str, entries: Mapping[str, Entrypoint],
                       declined: Mapping[str, str], table: str,
                       *, grant_unlisted: bool = False
                       ) -> tuple[Optional[Entrypoint], str]:
    """The `entries` entry of a script (its path relative to the worker's
    tree, `/`-separated; case-folded, as Windows opens it), or None and why
    not: `declined`'s reason, else that it is not on `table` — or, with
    `grant_unlisted`, `_UNLISTED`. A listed entry wins over its declined
    family."""
    folded = relative.casefold()
    for path, entry in entries.items():
        if path.casefold() == folded:
            return entry, ""
    reason = _declined_reason(relative, declined)
    if reason:
        return None, f"{relative}: {reason}"
    if grant_unlisted:
        return _UNLISTED, ""
    return None, (f"{relative} is not on {table} "
                  f"(run it inside the sandbox, where python works)")
