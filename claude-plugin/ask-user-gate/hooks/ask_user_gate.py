#!/usr/bin/env python3
"""PreToolUse gate: refuse shell commands that would stop for a human prompt.

A few command shapes make Claude Code's permission analyser give up and ask a
human no matter what the allow-rules say -- a command longer than the parser's
limit, a file written by the command body, `sed -i`, and chains, of which this
refuses the ones that also move the working directory (see CD_COMMAND for why
the rest are let through). To those it adds two more. One is a quote inside
unquoted braces in Bash, which the analyser reads as expansion obfuscation --
observed in a refusal, not guessed (PowerShell script blocks are exempt,
measured 2026-11-29). The other is waiting by the clock (`sleep`, usually
inside a `while` loop), which no allow-rule matches and which the tools make
unnecessary anyway. One more shape is refused for a different reason -- not a
prompt but a run that cannot end: `tail -f` on a background task's output file
(see TASK_FOLLOW_FIX).
Prose only reminds; this gate is the mechanism. It runs before every call that
carries a shell command -- Bash, PowerShell and Monitor, which has its own
`command` field and runs it in the same local shell -- and a command that
matches one of those shapes is denied with the reason
and the repo's replacement for it, so the agent rewrites the call instead of
parking the session on a dialog nobody is watching.

The gate is deliberately narrow. It does NOT try to decide whether a command
matches the allow-list -- that is the permission system's job, and guessing at
it would deny far more than it saved. It only refuses commands that are known
to defeat the allow-list entirely.

Escape hatch: put `allowAskUser` anywhere in the command (a trailing
`# allowAskUser` is a comment in both shells) and the gate passes it straight
through. The prompt will then be asked -- that is the point of the marker: it
says "I know, and I want this command anyway".
Delegated reviews run without permission prompts and ignore this marker.

It ships as a Claude Code PLUGIN rather than as a file inside one repository,
because what it encodes -- one product's permission analyser -- is the same on
every machine and in every project, while a path under `.claude/` is neither.
The wiring is the hooks.json next to this file, and it names this script through
${CLAUDE_PLUGIN_ROOT}, so installing the plugin is the whole install: no
absolute path is written down anywhere, and one checkout guards every project
on the machine.

A gate that is not there does NOT reliably stop the session, and it is worth
knowing exactly how far the protection goes, because this docstring used to
claim more. Claude Code blocks the tool call on hook exit 2 and lets it through
on any other non-zero. Measured 2026-08-28, bash and cmd:

    python <this script>, script missing   ->  2    2   command BLOCKED
    python missing from PATH               -> 127    1   command RUNS
    a compiled gate, binary missing        -> 127    1   command RUNS

So the one case that fails closed does so by COINCIDENCE: the 2 is CPython's own
exit code for "can't open file", which happens to be the number the hook
protocol reads as a blocking error. Nothing about the wiring produces it. Lose
the interpreter instead of the script -- an unset PATH, a different shell, a
python that was never installed -- and the gate goes quiet as completely as any
missing binary would.

None of which is a security question, and it is worth being exact about that,
because "the gate stops guarding" invites the wrong reading. This hook only ever
emits `deny`; there is no code path in either half that answers `allow`. It can
subtract a permission and never grant one, so a session running without it is a
session under the ORDINARY permission rules -- allow-list, analyser, and a
dialog for the human -- with nothing relaxed. What its absence costs is the
dialog itself: the shapes below stop being refused with a replacement to use and
go back to asking. Loudly, then, and in the way that is easiest to notice --
attended, the prompts return; unattended, the run parks on one. That is a
liveness failure, not a hole.

The two scripts its refusals send the caller to travel WITH it, in ../bin, for
the same reason: advice naming a path that does not exist on this machine costs
the reader a search that ends in nothing. See tool_path() for which of the two
copies gets named.

This file is the REFERENCE, and there is a second implementation of it:
../cpp/ask_user_gate.cpp, compiled, for machines where the interpreter start
(~70 ms against the binary's ~7 ms, before every shell call) is worth removing.
A rule changed here has to reach it too, and ../cpp/parity_check.py is the gate
that says so -- it runs SELF_TEST_CASES below plus a corpus aimed at the seams
through both halves and diffs verdict, exit code and rendered text. Note what
that implies for the shape of a change: text and offsets are part of the
contract, not decoration.

Standalone use (same verdict, exit 1 when denied):
  python hooks/ask_user_gate.py --check "git add -A && git commit -m x"
  python hooks/ask_user_gate.py --check "Get-Item a; Get-Item b" --shell powershell
  python hooks/ask_user_gate.py --check-file cmd.txt   # multi-line commands
  python hooks/ask_user_gate.py --check=               # the empty command
  python hooks/ask_user_gate.py --self-test
"""

import argparse
import json
import os
import re
import shlex
import string
import sys
import tempfile
from dataclasses import dataclass
from functools import lru_cache

SELF = os.path.abspath(__file__)
HERE = os.path.dirname(SELF)

# The scripts the refusals below send the caller to. They ship in ../bin, so a
# machine that has this gate always has them too; see tool_path().
SHIPPED_TOOLS = ("replace_in_file.py", "try_patch.py")

# What a `tools/<name>.py` in a checkout must contain to be recognised as a
# stand-in for one of those rather than an unrelated script of the same name.
# The stand-ins name the plugin in their docstring and say there that this
# string is read from here -- reword one of them and refusals silently go back
# to naming the long path.
TOOL_MARKER = "ask-user-gate"

# The shell's working directory, from the hook payload, once main() has read
# it. None in standalone use, where the process's own directory is the same
# thing. See caller_dir().
_CALLER_CWD: "str | None" = None

# The marker that turns the gate off for one command, matched case-insensitively.
# ASCII-insensitively: str.lower() folds U+212A KELVIN SIGN to "k", so
# `allowasKuser` disarmed the gate here and not in the C++ port. The marker
# is an ASCII token and the escape hatch should be spellable exactly one way.
MARKER = "allowaskuser"
ASCII_LOWER = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)

# Hard limit of the command analyser inside Claude Code (MAX_COMMAND_LENGTH,
# measured on a refused command). Above it the parse aborts, nothing can be scanned,
# and the decision is forced down to "ask the human" whatever the allow-rules say.
MAX_COMMAND_LENGTH = 10000

BASH_TOOLS = {"Bash"}
POWERSHELL_TOOLS = {"PowerShell"}
# Monitor takes a `command` too, and runs it in the same local shell (its own
# stop message calls the task `local_bash`), so the analyser judges it exactly
# like a Bash call -- but under a tool name of its own, which is how the shape
# this gate exists to stop walked straight past it into a dialog nobody was
# watching (2026-08-18, a subagent polling `while true; do ... sleep 10; done`
# for a background run to end). Allow-rules are written `Bash(...)` and do not
# carry over to it either, so a Monitor command is MORE likely to ask, not less.
MONITOR_TOOLS = {"Monitor"}

# A redirection target that is not absolute and not a device. On Windows the
# analyser refuses a chained command whose write target is relative: under Git
# Bash the final working directory of a chain cannot be determined statically,
# so it cannot check the target for a Cygwin-emulated symlink and drops to
# "ask the human". Only used to explain the chain finding better.
#
# re.ASCII on this pattern and the three below, because `\s`, `\d` and `\b` are
# Unicode-aware by default on a str and a SHELL is not. Without it `cd\xa0app
# && ls` matched CD_COMMAND -- but a non-breaking space is not a word separator
# to bash, so that text is one word `cd\xa0app` and no directory change at
# all, and the same held for `sleep ٣٠` with Arabic-Indic digits. The
# port's matchers are ASCII (see cpp/ask_user_gate.cpp); this is the half that
# was wrong, so this is the half that moved.
RELATIVE_REDIRECT = re.compile(r">>?\s*(?!/|[A-Za-z]:[\\/]|&)([^\s|;&<>()]+)",
                               re.ASCII)

# A command word that moves the working directory, at the start of the command
# or right after a separator. This is what makes a chain unanalysable: the
# directory the rest of the chain runs in stops being a static fact, so the
# analyser cannot resolve any relative path in it and asks a human instead.
#
# A chain WITHOUT one of these is currently let through, on the user's reading
# (2026-08-15) that the dialogs they saw were all cd-compounds rather than
# chains as such. That is a relaxation of the one-command-per-call rule as
# ENFORCEMENT only -- the rule itself stands, since one command per call also stays
# retryable and lets the harness attribute a failure. If the prompts come back
# for a plain `a; b`, widen this to any separator again: the change is the
# `cwd_changing` guard at the end of scan_shell_syntax, nothing else.
CD_COMMAND = re.compile(
    r"(?:^|[;&|(){}\n])\s*(?:cd|pushd|popd|chdir|[Ss]et-[Ll]ocation|sl)(?:\s|$)",
    re.ASCII)

# Waiting BY THE CLOCK -- `sleep` as a command word with a duration after it,
# and its PowerShell twin. Refused for two independent reasons, either of which
# is enough: the allow-rules match neither `sleep` nor the `while` loop it
# usually hides in, so the call parks the session on a dialog; and the wait is
# unnecessary, because the tools have three ways to wait that do not burn
# wall-clock (SLEEP_FIX names them).
#
# The loop keywords are anchors on purpose. The shape actually observed was
# `i=0; while [ $i -lt 55 ]; do sleep 30; i=$((i+1)); done`, where the sleep
# follows `do` rather than a separator -- and that loop is also how a foreground
# `sleep`, which the Bash tool blocks on its own, gets smuggled past the block.
# Requiring a DURATION after the word is what keeps `ls sleep.txt` and
# `npm run x -- --sleep 5` out of the net. In PowerShell `sleep` is an alias of
# Start-Sleep, so the first pattern is applied to both shells.
SLEEP_COMMAND = re.compile(
    r"(?:^|[;&|(){}\n]|\b(?:do|then|else)\s)\s*sleep\b\s*[\d$]", re.ASCII)
START_SLEEP_COMMAND = re.compile(
    r"(?:^|[;&|(){}\n]|\b(?:do|then|else)\s)\s*start-sleep\b",
    re.IGNORECASE | re.ASCII)

# Printed in place of the dialog, so the agent picks a replacement instead of
# asking what to do. Ordered by how often each one is the right answer.
SLEEP_FIX = (
    "wait with a tool, not with the clock. Three replacements, in order:\n"
    "       (1) run the long command in the FOREGROUND with the tool's "
    "`timeout` parameter (up to 600000 ms) -- the call blocks for you, so "
    "there is nothing left to sleep for;\n"
    "       (2) wait for a CONDITION with the Monitor tool (it is deferred: "
    "run ToolSearch(\"select:Monitor\") first, then give it an until-loop);\n"
    "       (3) start the work with the tool's `run_in_background` parameter "
    "and let the completion notification reach you.\n"
    "       A SUBAGENT is not woken by its own background job -- only the main "
    "loop is -- so for a subagent (3) means no wakeup at all: run it in the "
    "foreground instead. A wait longer than the 10-minute foreground cap is "
    "the orchestrator's work, not the subagent's: report and hand it back.\n"
    "       If you truly must idle, one long call costs one prompt and a loop "
    "of short ones costs a prompt per iteration.")

# The same wait, written inside a Monitor command. Monitor documents a poll
# loop as its shape for "one event per OCCURRENCE, indefinitely" -- but this
# refusal is about the other case, waiting for a condition that happens ONCE,
# which its own description sends elsewhere too. Worth stating separately
# because the generic advice above ends in "use Monitor", and that is exactly
# what the author of this command did.
MONITOR_SLEEP_FIX = (
    "a one-shot wait (`break` when the thing is done) is not what Monitor is "
    "for -- its own description sends that case to a foreground call or to "
    "Bash `run_in_background`.\n"
    "       (1) run the work itself in the FOREGROUND with the tool's "
    "`timeout` parameter (up to 600000 ms) instead of starting it detached and "
    "watching for its death;\n"
    "       (2) if you are a SUBAGENT, this is the only option: background "
    "events do not re-invoke you, so a Monitor armed by a subagent notifies "
    "nobody and only burns its timeout. A wait longer than the foreground cap "
    "is the orchestrator's work -- report and hand it back.\n"
    "       Note also that allow-rules are written `Bash(...)` and do not "
    "cover Monitor, so its command asks the human even when the same text "
    "would have been allowed as a Bash call.")

# The one refusal that is not about a prompt. A background task's output file
# (`<session>/tasks/<id>.output`, what `run_in_background` hands back) stops
# growing when the task ends, but `tail -f` on it never ends -- so a Monitor
# armed on it outlives the job, and a headless `claude -p` does not exit while
# a Monitor of its own is alive. The loop that started the run then sits after
# the turn's `done` line until the monitor times out. Measured, not guessed:
# 5 of the 7 `tail -f` Monitors in this machine's transcripts (2026-09-23)
# followed such a file, and one of them parked a `runCycle.py` loop for 13+
# minutes after its job had exited 0.
#
# Deliberately narrow: `tail -f` on a log that never ends (the dev log) is the
# per-occurrence watch Monitor documents, and stays allowed. What is refused is
# the pairing of a FOLLOW flag with a file whose writer is known to be finite.
TASK_FOLLOW_FIX = (
    "a background task's output file stops growing when the task ends, but "
    "`tail -f` on it never ends: the watcher outlives the job, and a headless "
    "`claude -p` run does not exit while its own Monitor or background shell is "
    "alive, so the loop that started it stalls after `done` until the timeout.\n"
    "       (1) you already get the task's completion notification: wait for it, "
    "then Read the output file;\n"
    "       (2) if you need the lines as they come, run the work in the "
    "FOREGROUND with the tool's `timeout` parameter instead of detaching it and "
    "following its file;\n"
    "       (3) a SUBAGENT gets no notification from its own background job, so "
    "for it only (2) applies.")

# Where a `tail` command word may start and what ends its simple command. Kept
# as plain character sets rather than regexes so the C++ port is a transcription.
TAIL_WORD_BREAK = " \t\n;&|(){}"
TAIL_COMMAND_END = "|;&\n"


def is_windows() -> bool:
    return os.name == "nt"


def caller_dir() -> str:
    """The directory a relative path in a refusal will be resolved against.

    The hook payload carries the shell's working directory, and that -- not the
    project root -- is what the agent's next command will start from. They are
    usually the same; when they are not (this repository declares working
    directories outside the project), answering the question about the wrong
    one is how a refusal ends up naming a path the reader cannot open.
    """
    return _CALLER_CWD or os.getcwd()


def is_our_copy(path: str) -> bool:
    """Is that OUR script, or something else that happens to share its name?

    `tools/try_patch.py` is not a reserved name, and a checkout that has one of
    its own would be sent to it by an existence check alone -- with a confident
    sentence describing flags it does not have, which is worse than the long
    path it replaced. The stand-ins in this repository name the plugin in their
    docstring, so a cheap read settles it; anything else falls back to the
    shipped copy, which costs a longer path and nothing else.
    """
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            return TOOL_MARKER in handle.read(4096)
    except OSError:
        return False


def shipped_path(name: str) -> str:
    """Where one of SHIPPED_TOOLS sits on THIS machine, absolute.

    The layout `hooks/<this file>` beside `bin/<tool>` is what makes the pair
    one shipping unit, so the `os.pardir` hop is a fact about the plugin rather
    than about any checkout.

    One spelling on purpose. The check with teeth is check_paths() asking the
    FILESYSTEM whether the answer names a real file -- measured: breaking the
    `os.pardir` hop fails the self-test 64/66 -- and its comparisons then pin
    which BRANCH tool_path() took, not how the path is spelled.
    """
    return os.path.normpath(os.path.join(HERE, os.pardir, "bin", name))


def tool_path(name: str, base: "str | None" = None) -> str:
    """How to spell one of SHIPPED_TOOLS so that THIS machine can run it.

    A refusal that names a path which does not exist here is worse than no
    advice at all: the reader spends the search before concluding the same
    thing. There are two spellings and the right one depends on where the
    command was issued.

    A checkout that keeps its own stand-ins under `tools/` (this gate grew up
    in one, and its CLAUDE.md, its docs and its source comments all say
    `tools/try_patch.py`) gets the short, already-familiar path -- but only
    when that path resolves from where the command will actually run, because
    that is the spelling being handed out. Anywhere else -- a work checkout
    that never heard of this convention -- gets the absolute path to the copy
    that shipped with the plugin, which is the only one certain to be there.
    """
    if base is None:
        base = caller_dir()
    if is_our_copy(os.path.join(base, "tools", name)):
        return f"tools/{name}"
    return shipped_path(name)


@dataclass(frozen=True)
class Finding:
    """One reason to refuse, plus what to do instead."""
    reason: str
    fix: str
    # Chain findings survive only when the command also moves the working
    # directory; everything else is refused on its own.
    chain: bool = False
    # Refused because the command would outlive its job, not because it would
    # ask. render() words the refusal for this case when it is the only one.
    hang: bool = False


def scan_shell_syntax(command: str, shell: str, windows: bool,
                      sleep_fix: str = SLEEP_FIX) -> list[Finding]:
    """Walk the command outside quotes, reporting separators and heredocs.
    A PowerShell `$( ... )` inside a double-quoted string counts as outside:
    it is command text.

    Quote tracking is what makes this usable: `python -c 'a; b'` keeps its
    semicolon inside a string and is not a chain, while `a; b` is. The escape
    character differs per shell -- backslash in sh, backtick in PowerShell,
    where a trailing backslash in a Windows path would otherwise eat the
    closing quote and desynchronise the whole scan.
    """
    escape = "\\" if shell == "bash" else "`"
    findings: list[Finding] = []
    seen: set[str] = set()

    def report(token: str, index: int, reason: str, fix: str,
               chain: bool = False) -> None:
        if token in seen:  # one line per kind of violation, not per occurrence
            return
        seen.add(token)
        findings.append(Finding(f"{reason} (at offset {index})", fix, chain))

    chain_fix = ("this chain also moves the working directory, so where the "
                 "rest of it runs stops being a static fact and no relative "
                 "path in it can be resolved. Name the directory with the "
                 "tool's own flag (--cwd / --prefix / -C) or an absolute path "
                 "instead of `cd X && ...`, and keep one command per call.")
    if windows and RELATIVE_REDIRECT.search(command):
        chain_fix += (" On Windows this one is unappealable: the write target "
                      "is relative, and under Git Bash the working directory a "
                      "chain ends in cannot be determined statically, so the "
                      "analyser cannot check that target and refuses to "
                      "delegate the decision at all.")
    def heredoc_fix():
        return (f"write files with the Write tool, edit them with Edit, and "
                f"do scripted replacements with {tool_path('replace_in_file.py')}. "
                f"If the content must be produced by a program, let the script "
                f"write the file and keep the command a call to that script.")

    brace_fix = ("keep the payload out of the command line: write it to a file "
                 "with the Write tool and let the command be a call to that "
                 "file, or quote the whole argument so the braces sit inside a "
                 "string.")

    i, n = 0, len(command)
    quote = None
    braces = 0  # depth of `{ ... }` outside quotes, for the Bash quote rule
    plain: list[str] = []  # the command with quoted runs blanked out
    powershell = shell == "powershell"
    # PowerShell only: the open groups, innermost last -- "(" a paren, "$("
    # a subexpression opened INSIDE a double-quoted string (its `)` reopens
    # that string), "{" a brace group (a `)` inside one closes nothing). A
    # string's `$( ... )` is executable
    # text with a quote state of its own, so `"$(Start-Sleep 1)"` waits and
    # `"$(Write-Output '"')"` does not close the outer string on its inner `"`.
    # A hash literal `@{ ... }` is scanned as ordinary command text on purpose:
    # its newlines do separate commands and a value after `=` is executable
    # (`@{ a =\n Start-Sleep 1 }` waits), so exempting its `;`/newline/keys
    # opened bypasses for a rare false refusal (reverted 2026-11-29).
    nest: list[str] = []
    while i < n:
        c = command[i]
        if quote is not None:
            if c == escape and quote == '"' and i + 1 < n:
                i += 2
                continue
            if powershell and quote == '"' and command.startswith("$(", i):
                # Known limits: a `)` in a `<# ... #>` comment ends it early
                # (`"$(<# ) #> Start-Sleep 1)"` passes); text glued after the
                # closing `)` can read as a command word (`"$(Get-Date)"x`).
                nest.append("$(")
                quote = None
                plain.append("(")  # the subexpression starts a command
                i += 2
                continue
            if c == quote:
                quote = None
            i += 1
            continue
        # From here on we are at top level, so `plain` gets this character --
        # a quoted run collapses to one space, which keeps words apart without
        # letting a string body look like a command word.
        plain.append(" " if c in "'\"" else c)
        if c == escape and i + 1 < n:
            i += 2  # escaped char, including a line continuation
            continue
        if c in "'\"":
            if braces > 0 and shell == "bash":
                # The analyser reads a quote inside unquoted braces as
                # expansion obfuscation and asks a human. `awk '{print "x"}'`
                # is fine (the braces are inside the quotes, not the other way
                # round); a heredoc body or a bare ${VAR:-"x"} is not.
                # Bash only: in PowerShell `{ ... }` is a script block, where
                # quotes are ordinary -- `Where-Object { $_.Name -match 'x' }`
                # passed the harness without a prompt (measured 2026-11-29).
                report("{", i, "quote character inside unquoted `{ ... }` -- "
                               "read as expansion obfuscation", brace_fix)
            quote = c
            i += 1
            continue
        if c == "{":
            braces += 1
            if powershell:
                nest.append("{")
            i += 1
            continue
        if c == "}":
            braces = max(0, braces - 1)
            if powershell and nest and nest[-1] == "{":
                nest.pop()
            i += 1
            continue
        if powershell and c == "(":
            nest.append("(")
            i += 1
            continue
        if powershell and c == ")":
            if nest and nest[-1] in ("(", "$("):
                if nest.pop() == "$(":
                    quote = '"'  # back inside the string the `$(` was in
            i += 1
            continue
        if c == "#" and (i == 0 or command[i - 1] in " \t\n"):
            nl = command.find("\n", i)
            if nl < 0:
                break
            i = nl  # the newline itself is still a top-level separator
            continue

        two = command[i:i + 2]
        if two in ("&&", "||"):
            report(two, i, f"shell chain operator `{two}` in a chain that "
                           f"changes directory", chain_fix, chain=True)
            i += 2
            continue
        if two == "<<":
            if command[i:i + 3] == "<<<":
                i += 3  # here-string: one line, not a file body
                continue
            report("<<", i, "heredoc (`<<`) -- a file written by the command body",
                   heredoc_fix())
            i += 2
            continue
        if two in ("@'", '@"') and powershell:
            report("@'", i, "PowerShell here-string -- a file written by the "
                            "command body", heredoc_fix())
            i += 2
            continue
        if c == ";":
            report(";", i, "command separator `;` in a chain that changes "
                           "directory", chain_fix, chain=True)
            i += 1
            continue
        if c == "\n":
            report("\n", i, "newline outside quotes -- a second command on its "
                            "own line, in a chain that changes directory",
                   chain_fix, chain=True)
            i += 1
            continue
        if c == "&":
            # `2>&1`, `&>file`, `|&` are redirections, not backgrounding.
            # A PowerShell call operator past offset 0 (`{ & 'Get-Date' }`)
            # is refused too: exempting "an `&` where a command starts" let
            # `x= &` and `` `; & `` detach, and a quoted command name is
            # blanked out of `plain`, hiding `& 'Start-Sleep' 1` (reverted
            # 2026-11-29).
            prev = command[i - 1] if i else ""
            if prev not in "><|" and command[i + 1:i + 2] != ">":
                report("&", i, "backgrounding `&`",
                       "use the tool's run_in_background parameter instead of "
                       "detaching with `&`.")
            i += 1
            continue
        i += 1

    plain_command = "".join(plain)
    # Offsets are deliberately absent here: `plain` drops quoted runs rather
    # than blanking them, so its indices are not the command's.
    if SLEEP_COMMAND.search(plain_command) or START_SLEEP_COMMAND.search(
            plain_command):
        findings.append(Finding("waiting by the clock (`sleep`)", sleep_fix))
    if not CD_COMMAND.search(plain_command):
        # A chain of allow-listed commands appears to be matched fine; it is
        # the directory change that defeats the analyser. See CD_COMMAND.
        findings = [finding for finding in findings if not finding.chain]
    return findings


def scan_sed_in_place(command: str) -> list[Finding]:
    """`sed -i` -- a file rewritten by the command body, and on no allow-list."""
    try:
        tokens = shlex.split(command, posix=True)
    except ValueError:
        tokens = command.split()
    for index, token in enumerate(tokens):
        if token != "sed" and not token.endswith("/sed"):
            continue
        for arg in tokens[index + 1:]:
            if arg in ("|", ";", "&&", "||"):
                break
            if arg == "--in-place" or arg.startswith("--in-place="):
                pass
            elif not (len(arg) > 1 and arg[0] == "-" and arg[1] != "-"
                      and "i" in arg.split(".")[0].lstrip("-")):
                continue
            return [Finding(
                "`sed -i`",
                f"use {tool_path('replace_in_file.py')} (it refuses to write "
                f"when the match count is not the one you named, so a wrong "
                f"pattern cannot pass as a successful edit), or "
                f"{tool_path('try_patch.py')} when the edit is temporary and "
                f"must be undone after a test run.")]
    return []


def is_follow_flag(token: str) -> bool:
    """`-f`, `-F`, a short cluster carrying one (`-qf`), or `--follow[=...]`."""
    if token == "--follow" or token.startswith("--follow="):
        return True
    return (len(token) > 1 and token[0] == "-" and token[1] != "-"
            and all(c in string.ascii_letters + string.digits for c in token[1:])
            and ("f" in token[1:] or "F" in token[1:]))


def is_task_output(token: str) -> bool:
    """Does the path end in `tasks/<name>.output`, either slash?"""
    parts = token.replace("\\", "/").split("/")
    return (len(parts) >= 2 and parts[-2] == "tasks"
            and parts[-1].endswith(".output") and len(parts[-1]) > len(".output"))


def tail_arguments(command: str, start: int) -> list[str]:
    """The words of the simple command after a `tail` at `start`, unquoted.

    Quotes are stripped and backslashes kept literally: the path being looked
    for is a Windows one as often as not, and `"C:\\...\\tasks\\x.output"`
    must reach is_task_output() with its separators.
    """
    tokens: list[str] = []
    token: list[str] = []
    started = False
    quote = None
    i, n = start, len(command)
    while i < n:
        c = command[i]
        if quote is not None:
            if c == quote:
                quote = None
            else:
                token.append(c)
        elif c in "'\"":
            quote = c
            started = True
        elif c in TAIL_COMMAND_END:
            break
        elif c in " \t":
            if started:
                tokens.append("".join(token))
                token, started = [], False
        else:
            token.append(c)
            started = True
        i += 1
    if started:
        tokens.append("".join(token))
    return tokens


def scan_task_follow(command: str) -> list[Finding]:
    """`tail -f` on a background task's output file. See TASK_FOLLOW_FIX."""
    quote = None
    i, n = 0, len(command)
    while i < n:
        c = command[i]
        if quote is not None:
            if c == quote:
                quote = None
        elif c in "'\"":
            quote = c
        elif ((i == 0 or command[i - 1] in TAIL_WORD_BREAK)
              and command.startswith("tail", i)
              and i + 4 < n and command[i + 4] in " \t"):
            words = tail_arguments(command, i + 4)
            if (any(is_follow_flag(word) for word in words)
                    and any(is_task_output(word) for word in words)):
                return [Finding(
                    f"following a background task's output file with "
                    f"`tail -f` (at offset {i})", TASK_FOLLOW_FIX, hang=True)]
        i += 1
    return []


# Match the whole literal invocation. shlex would remove Windows backslashes
# and the shell syntax scanner deliberately discards the contents of quotes.
CONTENT_READ = re.compile(
    r"""[ \t]*(?:get-content|gc|cat|type)[ \t]+(?:-raw[ \t]+)?(?:(?:-literalpath|-path)[ \t]+)?"""
    r"""("[^"$`\x00-\x1f]+"|'[^'\x00-\x1f]+'|[a-z0-9_.:/\\\-\u0080-\U0010ffff]+)"""
    r"(?:[ \t]+(?:-raw|-(?:totalcount|tail|head)[ \t]+[0-9]+))?[ \t]*"
    r"(?:\|[ \t]*select-object[ \t]+-(?:first|last)[ \t]+[0-9]+[ \t]*)?(?:\r?\n)?",
    re.ASCII | re.IGNORECASE)
READ_FIX = "Use the Read tool."
ENCODING_FIX = ("Use the Read tool, or pass -Encoding utf8 for UTF-8 files "
                "or -Encoding Default for files in the system ANSI code page.")
# First high byte at offset <= 684 in all 84 non-ASCII docs/*.md (recursive, 2026-12-01).
CONTENT_SAMPLE = 4096
# Cold local drive/PATH/4 KiB probe took 70 and 78 ms (2026-12-01).
CONTENT_PROBE_TIMEOUT = 0.5


def drive_type(root: str) -> int:
    import ctypes
    return ctypes.windll.kernel32.GetDriveTypeW(root)


def local_probe_path(path: str) -> bool:
    # A relative argument can inherit a network share from the payload's cwd.
    # UNC and device namespaces must never reach a filesystem status call.
    drive, tail = os.path.splitdrive(path)
    if os.name != "nt" or not re.fullmatch(r"[a-zA-Z]:", drive) or not tail.startswith(("/", "\\")):
        return False
    return drive_type(drive + "\\") not in (0, 1, 4)  # UNKNOWN, NO_ROOT_DIR, REMOTE


@lru_cache(maxsize=1)
def legacy_powershell_on_path() -> bool:
    """Claude Code prefers pwsh.exe on PATH, then falls back to powershell.exe.

    Source: https://code.claude.com/docs/en/tools-reference#enable-the-powershell-tool
    CLAUDE_CODE_SHELL selects the Bash tool's shell only.
    """
    legacy_found = False
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        directory = entry[1:-1] if entry.startswith('"') and entry.endswith('"') else entry
        if not directory:
            continue
        # A directory we cannot inspect might contain pwsh.exe.
        if not local_probe_path(directory):
            return False
        if os.path.isfile(os.path.join(directory, "pwsh.exe")):
            return False
        legacy_found = legacy_found or os.path.isfile(os.path.join(directory, "powershell.exe"))
    return legacy_found


def uses_legacy_powershell(executable: str) -> bool:
    if executable:
        return isinstance(executable, str) and os.path.basename(executable).lower() == "powershell.exe"
    return legacy_powershell_on_path()


def content_encoding_advice(path: str, executable: str) -> "str | None":
    try:
        if not local_probe_path(path) or not uses_legacy_powershell(executable):
            return None
        if not os.path.isfile(path):
            return None
        with open(path, "rb") as stream:
            sample = stream.read(CONTENT_SAMPLE)
        if sample.isascii() or sample.startswith((
                b"\x00\x00\xfe\xff", b"\xff\xfe\x00\x00", b"\xef\xbb\xbf", b"\xff\xfe", b"\xfe\xff")):
            return None
        # BOM-less encodings can share identical bytes. Non-whitespace C0
        # controls (including NUL) may be halves of UTF-16 code units.
        if any(byte < 32 and not 9 <= byte <= 13 for byte in sample):
            return READ_FIX
        return ENCODING_FIX
    except (OSError, ValueError):
        return None


def probe_with_deadline(path: str, executable: str) -> "str | None":
    import threading
    result = []

    def probe():
        result.append(content_encoding_advice(path, executable))

    # Even a fixed drive can redirect an open through a network junction.
    # A timed-out daemon cannot hold the one-shot hook process open.
    worker = threading.Thread(target=probe, daemon=True)
    worker.start()
    worker.join(CONTENT_PROBE_TIMEOUT)
    return result[0] if result else None


def needs_encoding(command: str, executable: str) -> "str | None":
    match = CONTENT_READ.fullmatch(command)
    if not match:
        return None
    word = match[1]
    quoted = word[0] in "'\""
    name = word[1:-1] if quoted else word
    # Unicode space can split an unquoted argument. PowerShell also recognizes
    # typographic dashes at the start of a parameter.
    if not quoted and (any(ch.isspace() for ch in name) or name[0] in "–—―"):
        return None
    if (name.startswith(("-", "~", "/", "\\")) or
            any(ch in name for ch in "*?[]`") or re.search(r"[\u2018-\u201e]", name)):
        return None
    cwd = caller_dir()
    if ":" in name:
        if not re.fullmatch(r"[a-zA-Z]:[^:]+", name):
            return None
        if name[2] not in "/\\":
            # The payload gives us only the current drive's working directory.
            if os.path.splitdrive(cwd)[0].lower() != name[:2].lower():
                return None
            name = name[2:]
    return probe_with_deadline(os.path.join(cwd, name), executable)


def scan(command: str, shell: str, windows: "bool | None" = None,
         tool: str = "Bash", *, allow_marker: bool = True, executable: str = "") -> list[Finding]:
    """All reasons this command would stop for a human, or an empty list."""
    if allow_marker and MARKER in command.translate(ASCII_LOWER):
        return []
    if windows is None:
        windows = is_windows()
    sleep_fix = MONITOR_SLEEP_FIX if tool in MONITOR_TOOLS else SLEEP_FIX
    findings: list[Finding] = []
    if len(command) > MAX_COMMAND_LENGTH:
        findings.append(Finding(
            f"the command is {len(command)} characters, over the analyser's "
            f"{MAX_COMMAND_LENGTH}-character limit",
            "above that limit the command cannot be parsed at all and the "
            "decision is forced to 'ask the human' whatever the allow-rules "
            "say. Move the payload into a file written with the Write tool and "
            "keep the command a short call to it."))
    # An over-limit command is scanned ANYWAY, and that is deliberate: the other
    # findings are part of the refusal, and naming only the length would tell an
    # agent to shorten a command that has a second thing wrong with it.
    #
    # The cost is known and was accepted (2026-08-28). scan_sed_in_place calls
    # shlex.split, which is quadratic in a single long token -- measured here:
    # 100 KiB takes 269 ms, 1 MiB takes 19 s, 8 MiB does not finish. The C++ port
    # has no such curve (11 ms / 38 ms / 250 ms) because it does not build the
    # token by repeated concatenation. Left alone because an LLM does not emit a
    # megabyte-long command; if that ever stops being true, the fix is to skip
    # the rest of the scan above this limit -- and it changes the refusal text on
    # BOTH halves, so it is a parity-corpus change, not a one-line edit.
    findings.extend(scan_shell_syntax(command, shell, windows, sleep_fix))
    if not findings and windows and shell == "powershell":
        advice = needs_encoding(command, executable)
        if advice:
            findings.append(Finding("This BOM-less file contains non-ASCII bytes", advice))
    if shell == "bash":
        findings.extend(scan_sed_in_place(command))
        findings.extend(scan_task_follow(command))
    return findings


def render(findings: list[Finding], *, include_escape_hatch: bool = True) -> str:
    """The refusal the agent reads, in place of the dialog the user would.

    A delegated review runs with no permission prompts, so its hook call omits
    the escape-hatch paragraph; interactive callers retain the original text.
    """
    # Resolved, not hardcoded: the same script is a plugin on one machine and a
    # loose hook on another, so a literal path lies on half of them -- and the
    # bare basename, while greppable, does not tell a reader who has never seen
    # this plugin where the thing refusing their command lives.
    # A refusal made only of `hang` findings is not about a prompt, and saying
    # it is sends the reader after the wrong cause.
    hang_only = all(finding.hang for finding in findings)
    encoding_only = len(findings) == 1 and findings[0].fix in (ENCODING_FIX, READ_FIX)
    if encoding_only:
        lines = [f"Blocked by {SELF}: reading this file requires an explicit encoding.", ""]
    elif hang_only:
        lines = [f"Blocked by {SELF}: this command would outlive "
                 f"the job it watches, so it was not run.", ""]
    else:
        lines = [f"Blocked by {SELF}: this command would stop "
                 f"the session on a permission prompt, so it was not run.", ""]
    said: set[str] = set()  # several findings usually share one remedy
    for finding in findings:
        lines.append(f"  - {finding.reason}")
        if finding.fix not in said:
            said.add(finding.fix)
            lines.append(f"    -> {finding.fix}")
    if include_escape_hatch:
        lines.append("")
        if hang_only or encoding_only:
            lines.append("If you want this exact command anyway, add the marker "
                         "`allowAskUser` to it (e.g. append ` # allowAskUser`) and "
                         "it will be passed through unchanged.")
        else:
            lines.append("If you want this exact command anyway and accept that "
                         "the user will be asked, add the marker `allowAskUser` to "
                         "it (e.g. append ` # allowAskUser`) and it will be passed "
                         "through unchanged.")
    return "\n".join(lines)


def shell_for_tool(tool_name: str) -> "str | None":
    if tool_name in BASH_TOOLS or tool_name in MONITOR_TOOLS:
        return "bash"
    if tool_name in POWERSHELL_TOOLS:
        return "powershell"
    return None


SELF_TEST_CASES = [
    # (command, shell, should_be_denied[, tool])
    ("git status", "bash", False),
    ("npm run build --prefix app", "bash", False),
    ("git log --oneline -20 | head -5", "bash", False),
    ("python -c 'print(1); print(2)'", "bash", False),
    ("grep -rn 'a && b' src", "bash", False),
    ("node -e \"console.log(1)\" 2>&1", "bash", False),
    # A plain chain is let through; a chain that moves the cwd is not.
    ("git add -A && git commit -m x", "bash", False),
    ("ls; pwd", "bash", False),
    ("rg --version; rg --files | head -2", "bash", False),
    ("cd app && npx vitest run", "bash", True),
    ("cd app; npx vitest run", "bash", True),
    ("pushd app && npm run build", "bash", True),
    ("echo 'cd app && x'", "bash", False),
    ("git log --format=%cd; git status", "bash", False),
    ("Set-Location app; npx vitest run", "powershell", True),
    ("npm run dev &", "bash", True),
    ("cat > f.txt <<'EOF'\nbody\nEOF", "bash", True),
    ("ls a <<< 'x'", "bash", False),
    ("sed -i 's/a/b/' file.ts", "bash", True),
    ("sed -i.bak 's/a/b/' file.ts", "bash", True),
    ("sed -n '1,5p' file.ts", "bash", False),
    ("echo 'sed -i is banned'", "bash", False),
    ("x" * (MAX_COMMAND_LENGTH + 1), "bash", True),
    # Waiting by the clock, including the loop that smuggles a foreground
    # `sleep` past the Bash tool's own block on it.
    ("sleep 30", "bash", True),
    ("i=0; while [ $i -lt 55 ]; do sleep 30; i=$((i+1)); done", "bash", True),
    ("while true; do sleep $DELAY; done", "bash", True),
    ("npm run dev --prefix app; sleep 2", "bash", True),
    ("Start-Sleep -Seconds 30", "powershell", True),
    ("sleep 5", "powershell", True),
    # ... and the words that only look like it.
    ("ls sleep.txt", "bash", False),
    ("npm run probe --prefix app -- --sleep 5", "bash", False),
    ("grep -n 'sleep 30' scripts/probe.sh", "bash", False),
    ("python -c \"import time; time.sleep(1)\"", "bash", False),
    ("awk '{print \"x\"}' file", "bash", False),
    ("find . -name '*.tmp' -exec rm {} +", "bash", False),
    ("echo ${VAR:-\"x\"}", "bash", True),
    ("echo {a,\"b\"}", "bash", True),
    # ... while a PowerShell `{ ... }` is a script block and quotes in it pass
    # the harness without a prompt (measured 2026-11-29).
    ("Get-Process | Where-Object { $_.Name -match 'node' }", "powershell",
     False),
    ("Get-Process | Select-Object Id, @{n='cmd';e={$_.Path}}", "powershell",
     False),
    ("1..3 | ForEach-Object { \"{0:D2}\" -f $_ }", "powershell", False),
    ("echo {a,'b'}", "bash", True, "Monitor"),
    # A string's `$( ... )` is code with its own quotes ...
    ("1 | ForEach-Object { \"$(Start-Sleep 1)\" }", "powershell", True),
    ("ForEach-Object { \"$(Write-Output '\"')\" }; cd x", "powershell", True),
    ("Write-Output \"$(Get-Date) done; cd x\"", "powershell", False),
    # ... a hash literal is command text: its newlines separate, a value runs
    ("Write-Output @{ e = { cd x; ls } }", "powershell", True),
    ("1 | ForEach-Object { cd x; ls }", "powershell", True),
    ("Write-Output @{ a =\n  Start-Sleep 1\n}", "powershell", True),
    ("Write-Output @{ a =\n  Set-Location C:/\n}; Get-Location", "powershell",
     True),
    # ... and an `&` past offset 0 is refused, call operator or not.
    ("Start-Job { x } &", "powershell", True),
    ("Write-Output x= &", "powershell", True),
    ("Write-Output `; &", "powershell", True),
    ("1 | ForEach-Object { & 'Start-Sleep' 1 }", "powershell", True),
    ("1 | ForEach-Object { & 'Set-Location' C:/; Get-Location }",
     "powershell", True),
    ("git add -A && git commit -m x  # allowAskUser", "bash", False),
    ("Get-ChildItem C:\\data\\run1", "powershell", False),
    ("Get-Item a; Get-Item b", "powershell", False),
    ("git commit -F @'\nmsg\n'@", "powershell", True),
    # Monitor carries a shell command under a tool name of its own. The first
    # case is the one that walked past this gate into a dialog (2026-08-18).
    ("while true; do if ! tasklist //FI \"IMAGENAME eq node.exe\" | grep -qi "
     "node.exe; then echo done; break; fi; sleep 10; done", "bash", True,
     "Monitor"),
    ("tail -f app/logs/latest.log | grep --line-buffered ERROR",
     "bash", False, "Monitor"),
    # ... but following a background TASK's output outlives the task. The first
    # case is the one that parked a runCycle.py loop (2026-09-23).
    ("tail -n +1 -f \"C:/Users/u/AppData/Local/Temp/claude/p/s/tasks/"
     "b4w56u3jv.output\" | grep --line-buffered -E \"^=== |FAIL|Error\"",
     "bash", True, "Monitor"),
    ("tail -f \"C:\\Users\\u\\Temp\\claude\\p\\s\\tasks\\bx0m50hmb.output\" "
     "| grep -E --line-buffered PASS", "bash", True, "Monitor"),
    ("tail -F /tmp/claude/s/tasks/br3nn9dju.output", "bash", True),
    ("tail -n 40 /tmp/claude/s/tasks/br3nn9dju.output", "bash", False),
    ("tail -f app/tasks/notes.md", "bash", False, "Monitor"),
    ("echo 'tail -f /tmp/s/tasks/x.output'", "bash", False),
    ("tail -f /tmp/s/tasks/x.output # allowAskUser", "bash", False, "Monitor"),
]


def check_wiring() -> "tuple[list[str], int]":
    """Every tool this script handles must also be in the hook's matcher.

    The failure this pins is the one that happened: the scanner refused the
    command in every standalone check, and the session still stopped on a
    dialog, because the tool that carried it (Monitor) was not in the matcher
    of the PreToolUse entry -- so the hook never ran. A gate that guards its own
    logic but not its wiring is a gate with a hole exactly this shape.

    EVERY file that could be running it is checked, not the first one found,
    and that is the whole point. There are two ways to be wired -- the
    `hooks.json` shipped next to this script (a plugin), and a `settings.json`
    naming it by path (a loose hook, which is how a checkout runs it before the
    plugin is installed anywhere) -- and checking only one of them recreates
    the hole: on a machine where the LIVE wiring is the settings.json and the
    inert one is the plugin's own hooks.json, a matcher edit to the file that
    actually runs would pass, silently, which is this repository's
    verification-that-cannot-fail failure exactly. Measured, not reasoned: with
    only the next-to-me candidate, dropping Monitor from `.claude/settings.json`
    still printed a clean self-test.

    An entry counts as ours by the STEM, not the file name, because there are
    two implementations: a settings.json may name `ask_user_gate.exe` (the C++
    port) while this script is the one running the check. Matching the full name
    would silently stop looking at the live wiring the moment a checkout switched
    to the binary -- reopening the hole above from the other side.
    """
    problems: list[str] = []
    handled = sorted(BASH_TOOLS | POWERSHELL_TOOLS | MONITOR_TOOLS)
    checks = len(handled) + 1
    for tool in handled:
        if shell_for_tool(tool) is None:
            problems.append(f"shell_for_tool({tool!r}) is None")
    if shell_for_tool("Read") is not None:
        problems.append("shell_for_tool routes a tool that carries no command")

    stem = os.path.splitext(os.path.basename(SELF))[0]
    candidates = list(dict.fromkeys([
        os.path.join(HERE, "hooks.json"),
        os.path.join(HERE, "settings.json"),
        os.path.join(caller_dir(), ".claude", "settings.json"),
        os.path.join(os.path.expanduser("~"), ".claude", "settings.json"),
    ]))
    wired = 0
    for config in candidates:
        if not os.path.isfile(config):
            continue
        checks += 1
        try:
            with open(config, encoding="utf-8") as handle:
                entries = json.load(handle).get("hooks", {}).get("PreToolUse",
                                                                 [])
        except (OSError, ValueError) as error:
            problems.append(f"cannot read {config}: {error}")
            continue
        ours = [entry for entry in entries
                if any(stem in hook.get("command", "")
                       for hook in entry.get("hooks", []))]
        wired += len(ours)
        for entry in ours:
            matcher = entry.get("matcher", "")
            checks += len(handled)
            for tool in handled:
                if not re.search(rf"(?:^|\|){re.escape(tool)}(?:\||$)",
                                 matcher):
                    problems.append(f"{tool} is handled here but missing from "
                                    f"the matcher {matcher!r} in {config}")
    if not wired:
        problems.append(f"nothing runs this gate: no PreToolUse entry names "
                        f"{stem} in any of {', '.join(candidates)}")
    return problems, checks


def check_paths() -> "tuple[list[str], int]":
    """Both spellings tool_path() can produce must land on a real file.

    Without this the resolver is untestable in the only way that matters: its
    output is prose inside a refusal, which nothing compiles and nobody diffs,
    so a rename in ../bin or a wrong `os.pardir` would surface as an agent
    searching for a file that is not there -- exactly the cost the resolver
    exists to remove. Here it surfaces as a failing self-test instead.

    The away-from-a-repo branch is checked against the filesystem (the shipped
    copy must exist); the in-a-repo branch is checked against a directory built
    for the purpose, because whether the machine running the test happens to
    sit in such a repository is not something a test may depend on.

    The last case is the one that earns the rest: `base=None`, the only spelling
    the hook ever uses. Passing `base` explicitly everywhere leaves the default
    -- where the directory actually comes from -- untested, and a typo there
    degrades every refusal to the long path with nothing to say so.
    """
    problems: list[str] = []
    checks = 0
    try:
        project = tempfile.TemporaryDirectory()
    except OSError as error:  # a locked-down machine is where this ships
        return [f"cannot create a temporary directory to check the paths in: "
                f"{error}"], 1
    with project as root:
        os.mkdir(os.path.join(root, "tools"))

        def plant(name: str, ours: bool) -> str:
            """Give the fake checkout a `tools/<name>`, ours or a stranger's.

            The two bodies differ only by the marker, which is the whole
            question is_our_copy() answers -- writing them apart is how a test
            ends up planting a marked file and asserting the unmarked answer.
            """
            path = os.path.join(root, "tools", name)
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(f"# a stand-in, marked {TOOL_MARKER}\n" if ours
                             else "# someone else's script of the same name\n")
            return path

        for name in SHIPPED_TOOLS:
            checks += 4
            shipped = shipped_path(name)
            if not os.path.isfile(shipped):
                problems.append(f"{name} is named in a refusal but is not "
                                f"shipped at {shipped}")
            away = tool_path(name, base=root)
            if away != shipped:
                problems.append(f"{name}: outside a repository the refusal "
                                f"names {away!r}, not the shipped copy")
            local = plant(name, ours=True)
            near = tool_path(name, base=root)
            if near != f"tools/{name}":
                problems.append(f"{name}: a checkout with its own stand-in is "
                                f"told {near!r}, not the short path")
            plant(name, ours=False)
            stranger = tool_path(name, base=root)
            if stranger != shipped:
                problems.append(f"{name}: an unrelated tools/{name} is handed "
                                f"out as {stranger!r} instead of being ignored")
            os.remove(local)

        # The default base, which is the only one the hook uses.
        checks += 2
        global _CALLER_CWD
        restore, _CALLER_CWD = _CALLER_CWD, root
        try:
            name = SHIPPED_TOOLS[0]  # the branch is the same for either name
            if tool_path(name) != shipped_path(name):
                problems.append(f"{name}: with no base given the resolver does "
                                f"not fall back to the shipped copy")
            local = plant(name, ours=True)
            if tool_path(name) != f"tools/{name}":
                problems.append(f"{name}: with no base given the resolver does "
                                f"not read the caller's directory")
            # ... and standalone, where no payload said where the caller is.
            checks += 1
            here = os.getcwd()
            _CALLER_CWD = None
            try:
                os.chdir(root)
                if tool_path(name) != f"tools/{name}":
                    problems.append(f"{name}: with no payload the resolver "
                                    f"does not fall back to the process's own "
                                    f"directory")
            finally:
                os.chdir(here)
            os.remove(local)
        finally:
            _CALLER_CWD = restore
    return problems, checks


def self_test() -> int:
    failures = 0
    checks = len(SELF_TEST_CASES)
    for label, (problems, count) in (("wiring", check_wiring()),
                                     ("paths", check_paths())):
        checks += count
        for problem in problems:
            failures += 1
            print(f"FAIL [{label}] {problem}", file=sys.stderr)
    for case in SELF_TEST_CASES:
        command, shell, expected = case[0], case[1], case[2]
        tool = case[3] if len(case) > 3 else "Bash"
        denied = bool(scan(command, shell, windows=True, tool=tool))
        if denied != expected:
            failures += 1
            label = "denied" if denied else "allowed"
            shown = command if len(command) < 60 else command[:57] + "..."
            print(f"FAIL [{shell}/{tool}] {shown!r}: {label}, expected "
                  f"{'denied' if expected else 'allowed'}", file=sys.stderr)
    print(f"{checks - failures}/{checks} checks pass")
    return 1 if failures else 0


class _Refusal(argparse.Action):
    """What _Parser hands argparse in place of a token it refuses: a flag (so
    never a value) that raises only when parsing reaches it, so a --help before
    it still prints and one after it never runs. `blamed` is the action the
    message is about, None for a token that names no one option."""

    def __init__(self, message, blamed=None):
        super().__init__(option_strings=[], dest=argparse.SUPPRESS, nargs=0)
        self.message = message
        self.blamed = blamed

    def __call__(self, parser, namespace, values, option_string=None):
        raise argparse.ArgumentError(self.blamed, self.message)


def _option_tuple_fields() -> int:
    """How many fields argparse's option tuples have here: 3 or 4.

    The width moved between releases and is private API, so it is read, not
    written down: (action, option, explicit_arg) measured on 3.9.25 and
    3.10.21, (action, option, separator, explicit_arg) on 3.11.16, 3.12.14,
    3.13.7 and 3.14.7 -- which release made the move is not established.

    Read from a probe parser of its own, never from the parser being used: a
    lookup on that one depends on its options and its allow_abbrev, and came
    back empty (an IndexError, not a usage error) without --help. Both known
    layouts are checked field by field, and anything else raises: a stand-in
    padded to a width nobody measured would give argparse a tuple whose fields
    mean something this code never read.
    """
    probe = argparse.ArgumentParser(add_help=False, allow_abbrev=True)
    action = probe.add_argument("--probe")
    found = argparse.ArgumentParser._get_option_tuples(probe, "--pro=v")
    if found == [(action, "--probe", "v")]:
        return 3
    if found == [(action, "--probe", "=", "v")]:
        return 4
    raise RuntimeError(
        f"argparse {sys.version.split()[0]} returns option tuples shaped "
        f"{found!r} for `--pro=v`; _Parser knows only (action, option, "
        f"explicit_arg) and (action, option, separator, explicit_arg) -- teach "
        f"_option_tuple_fields this one")


class _Parser(argparse.ArgumentParser):
    """argparse, with the rules it moved between 3.9 and 3.14 pinned to one
    reading -- the one the port has -- and one hint added.

    Each rule, and what it overrides of argparse's private API:
      NEGATIVE_NUMBER      which dash-led tokens are values (3.14 widened it)
      _get_option_tuples   `-=`-led tokens, deferred ambiguity (3.9-3.11, early 3.12)
      _parse_optional      `-h` glued to a non-flag (3.11+; `-h=` on 3.9)
      _get_values          a glued `=--` value (3.9, 3.10)
    The versions and measurements are at each member; _option_tuple_fields
    covers the tuple layout _get_option_tuples returns in each.

    The hint: argparse's refusal of a bare --check is what `--check ""` looks
    like after PowerShell 5.1, and the usage line it prints does not name the
    spelling that works.
    """

    # Which dash-led tokens after a value-taking flag are VALUES because they
    # are negative numbers -- ours, not argparse's, because argparse changed it:
    # up to 3.13 `^-\d+$|^-\d*\.\d+$`, from 3.14 the prefix `-\.?\d`, so
    # `--check -1abc` (also -1e5, -1.2.3, -.5x, -1_000) was a verdict under one
    # interpreter and a usage error under the other, and the port could agree
    # with at most one of them. Both of those also read `\d` as any Unicode
    # digit (`-٥`), and the older `$` matches before a trailing newline (`-5\n`).
    # This one is the narrow shape -- a dash, ASCII digits, at most one dot,
    # nothing after -- which C++ spells without a Unicode table (the port's
    # classifyArgument), and on a miss the token is a flag: a usage error,
    # never a verdict on a command the caller did not mean. argparse reads the
    # attribute as `_negative_number_matcher.match(token)` in every version
    # this runs on; were that ever to change, parity_check's ARGV_CASES fail.
    NEGATIVE_NUMBER = re.compile(r"-(?:[0-9]+|[0-9]*\.[0-9]+)\Z")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # The rules _get_option_tuples pins are abbreviation rules, measured
        # with abbreviations on. With them off, newer argparse reads `-= x` as
        # a value, which the stand-in would contradict -- refused rather than
        # half-modelled.
        if not self.allow_abbrev:
            raise ValueError("_Parser pins argparse's abbreviation rules and "
                             "does not support allow_abbrev=False")
        self._negative_number_matcher = self.NEGATIVE_NUMBER

    def _get_option_tuples(self, option_string):
        # Two more rules argparse moved, pinned to the newer shape the port
        # (classifyArgument and parseCommandLine) already has:
        #
        # - A token led by `-=` abbreviates EVERY option: a single dash is
        #   matched by the text before `=`, which here is just `-`. 3.9-3.11 (and
        #   early 3.12) took the whole token as the prefix, matched nothing, and
        #   their space rule made `--check "-= x"` a verdict; 3.12.14 (a
        #   backport) and 3.13+ read a flag.
        # - An ambiguous abbreviation is refused when argparse REACHES it, not
        #   while it first classifies argv: 3.9-3.11 refused `--help --c` (exit
        #   2) before --help could run, 3.12.14+ print the help (exit 0).
        # Measured on 3.9.25, 3.10.21, 3.11.16, 3.12.14, 3.13.7 and 3.14.7.
        #
        # Both come back as one stand-in match that raises once consumed. Raised
        # as ArgumentError, not self.error(): parse_known_args turns it into the
        # usage error, and exit_on_error=False into an exception, as it does
        # for argparse's own.
        matches = super()._get_option_tuples(option_string)
        if len(matches) < 2 and not option_string.startswith("-="):
            return matches
        names = ([match[1] for match in matches] if len(matches) > 1
                 else ["every option"])
        message = f"ambiguous option: {option_string} could match {', '.join(names)}"
        # No separator and no explicit argument, whichever layout this is.
        return [(_Refusal(message), option_string)
                + (None,) * (_option_tuple_fields() - 2)]

    def _parse_optional(self, arg_string):
        # One more rule argparse moved: a short flag that takes no value, glued
        # to anything but more such flags -- `-hx`, `-h x` (one token), `-hhx`,
        # `-h=`. Every version reads the token as -h plus a tail, then parts:
        # 3.9 and 3.10 refuse the tail before running anything, 3.11+ run the
        # -h first and so print the help (exit 0), and 3.9.25 raises IndexError
        # on the empty tail of `-h=` -- a traceback, exit 1, which is this
        # CLI's "denied". Pinned to the refusal, which the port has always
        # given (its parseCommandLine: a glued tail that is not all `h`), and
        # which a caller who typed `-hx` more likely meant than the help.
        # `-hh` stays two -h, and a tail led by `-` or `=` was refused by every
        # version already. Measured on 3.9.25, 3.10.21, 3.11.16, 3.12.14,
        # 3.13.7 and 3.14.7; parity_check's glued `-h` ARGV_CASES bite on
        # 3.11+ (and `-h=` on 3.9).
        #
        # Here and not in _get_option_tuples: `-h=` never reaches that, since
        # `-h` before the `=` is an option string of its own. The tuple is the
        # one super() returned with the stand-in swapped in, so its width and
        # whether it comes in a list (3.12.14+) are argparse's, not a guess.
        found = super()._parse_optional(arg_string)
        matches = found if isinstance(found, list) else [found]
        if len(matches) != 1 or matches[0] is None:
            return found
        action, option = matches[0][0], matches[0][1]
        tail = arg_string[len(option):]
        if (action is None or action.nargs != 0 or len(option) != 2
                or option[1] in self.prefix_chars
                or not arg_string.startswith(option) or not tail):
            return found
        # This CLI has no short option that takes a value, so a tail is more
        # flags or it is refused; nothing here reads a glued short VALUE.
        flags = self._option_string_actions
        if all(getattr(flags.get(option[0] + char), "nargs", None) == 0
               for char in tail):
            return found
        refused = ((_Refusal(f"ignored explicit argument {tail!r}", action),
                    arg_string) + (None,) * (len(matches[0]) - 2))
        return [refused] if isinstance(found, list) else refused

    def _get_values(self, action, arg_strings):
        # One more rule argparse moved: 3.9 and 3.10 strip the first `--` from
        # an OPTION's values too, not only from a positional's, and the only
        # way one reaches an option is glued: `--check=--`. The value then came
        # back as [] -- a traceback, exit 1, which is "denied" -- where 3.11+
        # and the port read the command `--` (and refuse `--shell=--` /
        # `--platform=--` as no choice, where [] had passed as one). Pinned to
        # the newer reading: the value, converted and checked as 3.11+ does.
        # Measured on 3.9.25, 3.10.21, 3.11.16 and 3.14.7; parity_check's
        # `=--` ARGV_CASES bite on 3.9/3.10 only.
        if action.option_strings and action.nargs is None and arg_strings == ["--"]:
            value = self._get_value(action, "--")
            self._check_value(action, value)
            return value
        return super()._get_values(action, arg_strings)

    def error(self, message):
        if message.startswith("argument --check: expected one argument"):
            message += " (the empty command is --check=)"
        super().error(message)


def build_parser() -> _Parser:
    """The CLI. Its own function because other files read its option strings:
    cpp/build.py generates the port's kOptions from them, and parity_check's
    ARGV_CASES gets a row per option."""
    parser = _Parser(
        description="Refuse shell commands that would stop for a human "
                    "permission prompt. Reads a PreToolUse hook payload on "
                    "stdin unless --check/--self-test is given.")
    # The empty command is spelled `--check=`, and a bare --check stays an
    # error -- in both halves (the port's side, and why its parser had to learn
    # to tell a flag from a value, is at its classifyArgument). The obvious
    # `--check ""` never arrives from Windows PowerShell 5.1, which drops an
    # empty argument to a native program; argparse then sees --check followed
    # by the next flag, or by nothing. Reading that bare --check as "" (what
    # try_patch once did for a bare --new) was declined: this CLI answers "is
    # THIS command allowed?", and a value lost on the way -- an empty `$cmd`, a
    # forgotten argument -- would come back "allowed", a verification that
    # cannot fail. An empty command is a corner worth checking, not an answer
    # worth defaulting to, so it gets a spelling that no shell can drop.
    parser.add_argument("--check", metavar="COMMAND",
                        help="scan one command and print the verdict; the "
                             "empty command is --check= (PowerShell 5.1 drops "
                             "the \"\" of --check \"\")")
    parser.add_argument("--check-file", metavar="PATH",
                        help="scan the command stored in a file (for the "
                             "multi-line ones an argument cannot carry)")
    parser.add_argument("--shell", choices=("bash", "powershell"),
                        default="bash", help="shell to assume (default: bash)")
    parser.add_argument("--tool", default="Bash",
                        help="tool the command came from; only Monitor differs "
                             "(its remedy is not the same one) (default: Bash)")
    parser.add_argument("--platform", choices=("auto", "windows", "posix"),
                        default="auto",
                        help="host the command would run on; only the Git Bash "
                             "note depends on it (default: auto)")
    parser.add_argument("--self-test", action="store_true",
                        help="run the built-in scanner cases")
    return parser


def main() -> int:
    options = build_parser().parse_args()

    if options.self_test:
        return self_test()

    windows = (is_windows() if options.platform == "auto"
               else options.platform == "windows")

    command = options.check
    if options.check_file is not None:
        # Exit 2, the usage-error code, as the port does: an uncaught OSError
        # would exit 1, and 1 is this CLI's "denied".
        try:
            with open(options.check_file, encoding="utf-8") as handle:
                command = handle.read()
        except OSError as exc:
            print(f"ask_user_gate: cannot read {options.check_file} "
                  f"({exc.strerror or exc})", file=sys.stderr)
            return 2
    if command is not None:
        findings = scan(command, options.shell, windows, options.tool)
        if not findings:
            print("allowed")
            return 0
        print(render(findings))
        return 1

    # Hook mode. Anything unexpected here must fail OPEN: a broken gate that
    # blocked every command would be worse than the prompts it prevents.
    global _CALLER_CWD
    try:
        payload = json.loads(sys.stdin.buffer.read().decode("utf-8"))
        tool_name = payload.get("tool_name", "")
        shell = shell_for_tool(tool_name)
        if shell is None:
            return 0
        cwd = payload.get("cwd")
        if isinstance(cwd, str) and cwd:
            _CALLER_CWD = cwd
        # Monitor's other form is `ws` (a socket, no shell); missing `command`
        # then means there is nothing to scan, not that something went wrong.
        tool_input = payload.get("tool_input", {})
        command = tool_input.get("command", "")
        if not isinstance(command, str):
            return 0
        review = os.environ.get("CLAUDE_AGENT_REVIEW_GATE") == "1"
        executable = tool_input.get("shell") or payload.get("shell", "")
        findings = scan(command, shell, tool=tool_name, allow_marker=not review,
                        executable=executable)
    except Exception:
        return 0

    if not findings:
        return 0
    json.dump({"hookSpecificOutput": {
        "hookEventName": "PreToolUse",
        "permissionDecision": "deny",
        "permissionDecisionReason": render(
            findings, include_escape_hatch=not review),
    }}, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
