"""replace_in_file's one way to delete, through the script's real command line.

Deleting is --remove TEXT, and an empty --new in any form is refused: the
spellings `--new ""`, a bare `--new` (what Windows PowerShell 5.1 makes of
`--new ""`, dropping the empty argument) and `--new=` are also what a
replacement lost on the way looks like, and this script writes for good (the
reasoning sits at add_edit_arguments). These cases hand the script exactly
those argvs, and the PowerShell cases at the end type the command the way an
operator does, so the dropped token is the shell's doing rather than this
file's assumption.
"""

import functools
import importlib.util
import io
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from _pwsh import (TIMEOUT_S, invocation, needs_powershell, ps_quote,
                   run_powershell)
from test_cmdline import BASH, BASH_TIMEOUT_S

SCRIPT = (Path(__file__).resolve().parents[1] / "claude-plugin" / "ask-user-gate"
          / "bin" / "replace_in_file.py")

TEXT = "a = 1; guard();\nb = 2; guard();\n"
DELETED = "a = 1;\nb = 2;\n"


def _victim(tmp_path: Path) -> Path:
    path = tmp_path / "victim.txt"
    path.write_bytes(TEXT.encode("utf-8"))
    return path


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), *args],
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=TIMEOUT_S)


def _flat(text: str) -> str:
    """`text` with argparse's line wrapping undone: it wraps at $COLUMNS."""
    return " ".join(text.split())


def _assert_wrote(result: subprocess.CompletedProcess, victim: Path,
                  expected: str) -> None:
    assert result.returncode == 0, result.stdout + result.stderr
    assert victim.read_bytes().decode("utf-8") == expected


def _assert_refused(result: subprocess.CompletedProcess, victim: Path,
                    names: str = "") -> None:
    assert result.returncode == 2, result.stdout + result.stderr
    assert victim.read_bytes().decode("utf-8") == TEXT
    assert names in _flat(result.stderr), result.stderr


# --- an empty --new, however it arrives, is not a deletion -----------------------

@pytest.mark.parametrize("new", [["--new", "--count", "2"],   # PS 5.1, mid-line
                                 ["--count", "2", "--new"],   # ... at the end
                                 ["--new", "", "--count", "2"],
                                 ["--new=", "--count", "2"]],
                         ids=["bare-before-a-flag", "bare-at-the-end",
                              "empty-token", "equals"])
def test_an_empty_new_is_refused_naming_remove(tmp_path, new):
    victim = _victim(tmp_path)
    _assert_refused(_run(str(victim), "--old", " guard();", *new), victim,
                    "use --remove TEXT")


# --- --file FILE, the spelling of try_patch ---------------------------------------

@pytest.mark.parametrize("words", [["--file", "{}", "--remove", " guard();"],
                                   ["--file={}", "--remove", " guard();"],
                                   ["--remove", " guard();", "--file", "{}"],
                                   ["{}", "--remove", " guard();"],
                                   ["--remove", " guard();", "{}"]],
                         ids=["flag", "equals", "flag-last", "positional", "positional-last"])
def test_the_file_is_named_by_flag_or_position(tmp_path, words):
    victim = _victim(tmp_path)
    _assert_wrote(_run(*(word.format(victim) for word in words), "--count", "2"), victim, DELETED)


@pytest.mark.parametrize("words, names", [
    (["--file", "{}", "{}"], "unrecognized arguments"),
    (["--file", "{}", "--file", "{}"], "--file given 2 times"),
    ([], "FILE"),
], ids=["both", "twice", "none"])
def test_one_file_is_named_once(tmp_path, words, names):
    victim = _victim(tmp_path)
    _assert_refused(_run(*(word.format(victim) for word in words), "--remove", "a = 1;"), victim, names)


# --- a slash Git Bash may have rewritten ---------------------------------------------

@pytest.mark.parametrize("words", [["--old", "/ old", "--new", "// new\n// two"],
                                   ["--old", "old", "--new", "/ new"],
                                   ["--old", "old", "--new", "a=/x"],
                                   ["--old", "old", "--new", "(/x"],
                                   ["--old", "old", "--new", "X:/"],
                                   ["--old", "old", "--new", "/* */"],
                                   ["--old", "old", "--new", "C:\\Program Files\\Git\\;x"],
                                   ["--remove", "/ old"]],
                         ids=["old", "new", "middle", "bracket", "drive", "comment", "list", "remove"])
@pytest.mark.parametrize("env, refused", [({"MSYSTEM": "MINGW64"}, True),
                                          ({"MSYSTEM": "MINGW64", "MSYS_NO_PATHCONV": "1"}, False),
                                          ({}, False)], ids=["bash", "as-typed", "no-bash"])
def test_a_slash_git_bash_may_have_rewritten_is_not_written(tmp_path, monkeypatch, words, env, refused):
    for name in ("MSYSTEM", "MSYS_NO_PATHCONV"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    victim = tmp_path / "victim.txt"
    victim.write_bytes(b"// old\n")
    result = _run(str(victim), *words)
    assert result.returncode == (2 if refused else 0), result.stderr
    assert (victim.read_bytes() == b"// old\n") == refused
    assert not refused or "MSYS_NO_PATHCONV=1" in _flat(result.stderr)


@pytest.mark.parametrize("new", ["b", 'printf("a:\\n");', r"\d+ \w:\s"])
def test_a_text_without_a_slash_is_written_from_git_bash(tmp_path, monkeypatch, new):
    monkeypatch.setenv("MSYSTEM", "MINGW64")
    monkeypatch.delenv("MSYS_NO_PATHCONV", raising=False)
    victim = _victim(tmp_path)
    _assert_wrote(_run(str(victim), "--old", " guard();", "--new", new, "--count", "2"), victim,
                  TEXT.replace(" guard();", new))


@pytest.mark.skipif(sys.platform != "win32" or BASH is None, reason="no Git Bash to type into")
@pytest.mark.parametrize("new", ["a=//x", "(//x", "/x", "{/x", "// x", "/:/x"])
def test_git_bash_itself_writes_the_text_typed_or_nothing(tmp_path, new):
    victim = _victim(tmp_path)
    env = {name: value for name, value in os.environ.items() if name not in ("MSYS_NO_PATHCONV", "MSYS2_ARG_CONV_EXCL")}
    typed = shlex.join([Path(sys.executable).as_posix(), SCRIPT.as_posix(), victim.as_posix(),
                        "--old", " guard();", "--new", new, "--count", "2"])
    script = tmp_path / "typed.sh"

    def bash(line):
        # Git's bash.exe launcher sets MSYSTEM, the usr/bin one does not.
        script.write_text(line + "\n", encoding="utf-8", newline="\n")
        return subprocess.run([BASH, script.as_posix()], env={"MSYSTEM": "MINGW64", **env}, capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=BASH_TIMEOUT_S)

    _assert_refused(bash(typed), victim, "put MSYS_NO_PATHCONV=1 before the command")
    _assert_wrote(bash("MSYS_NO_PATHCONV=1 " + typed), victim, TEXT.replace(" guard();", new))


# --- --remove says the operation by name -----------------------------------------

def test_remove_deletes(tmp_path):
    victim = _victim(tmp_path)
    _assert_wrote(_run(str(victim), "--remove", " guard();", "--count", "any"),
                  victim, DELETED)


def test_remove_is_a_regex_under_regex(tmp_path):
    victim = _victim(tmp_path)
    _assert_wrote(_run(str(victim), "--regex", "--remove", r" guard\(\);$",
                       "--count", "2"), victim, DELETED)


def test_remove_keeps_the_count_check(tmp_path):
    # Two matches against the default --count 1: the refusal that makes this
    # script safer than `sed -i` must not be skipped by the new spelling.
    victim = _victim(tmp_path)
    result = _run(str(victim), "--remove", " guard();")
    assert result.returncode == 1, result.stdout + result.stderr
    assert victim.read_bytes().decode("utf-8") == TEXT


@pytest.mark.parametrize("extra", [["--old", "a = 1;"], ["--new", "x"],
                                   ["--new"]])
def test_remove_mixed_with_old_or_new_is_refused(tmp_path, extra):
    victim = _victim(tmp_path)
    _assert_refused(_run(str(victim), "--remove", " guard();", *extra,
                         "--count", "any"), victim)


@pytest.mark.parametrize("edit", [["--old", " guard();"], ["--new", "x"], []])
def test_an_edit_still_needs_both_halves(tmp_path, edit):
    victim = _victim(tmp_path)
    _assert_refused(_run(str(victim), *edit, "--count", "any"), victim)


@pytest.mark.parametrize("edit", [["--remove", ""], ["--old", "", "--new", "x"],
                                  ["--regex", "--old=", "--new", "x"]],
                         ids=["remove", "old", "regex"])
def test_an_empty_pattern_is_refused(tmp_path, edit):
    victim = _victim(tmp_path)
    _assert_refused(_run(str(victim), *edit, "--count", "any"), victim,
                    "got no text")


# --- ... and the engine refuses it on its own, for its other caller (try_patch) ----

@functools.lru_cache(maxsize=None)
def _engine():
    """The script as a module: the CLI's own refusal shadows the engine's.

    Loaded once, with the std streams swapped for StringIO while it runs: the
    module reconfigures sys.stdout/stderr to UTF-8 at import, and that would
    otherwise land on pytest's own capture streams. StringIO has no
    reconfigure, which the module already shrugs off.
    """
    spec = importlib.util.spec_from_file_location("replace_in_file_ref", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    saved = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = io.StringIO(), io.StringIO()
    try:
        spec.loader.exec_module(module)
    finally:
        sys.stdout, sys.stderr = saved
    return module


@pytest.mark.parametrize("regex", [False, True], ids=["literal", "regex"])
def test_the_engine_refuses_an_empty_pattern(regex):
    engine = _engine()
    # `ab` -> `XaXbX` was the measured result before the refusal moved here.
    with pytest.raises(engine.EditError, match="the text to find is empty"):
        engine.apply_replacement("ab", "", "X", regex, None, False)


# What a lost value leaves inside a typed regex -- `"($x)"`, `"(?i)$x"` -- and
# the degenerate `x*`: each does on the text exactly what "" does (an empty
# match at every position), so each is refused whatever the count.
@pytest.mark.parametrize("pattern, text", [
    ("()", TEXT), ("(?:)", TEXT), ("(?i)", TEXT), ("(?x)", TEXT),
    ("x*", TEXT), ("z?", TEXT),
    ("^", "\n\n"),     # a typed ^ on blank lines hits every position
    ("^", ""),         # the empty file: one position, one match
], ids=["group", "noncapturing", "flag-i", "flag-x", "x-star", "z-optional",
        "caret-on-blank-lines", "caret-on-empty-file"])
@pytest.mark.parametrize("crlf", [False, True], ids=["lf", "crlf"])
def test_the_engine_refuses_a_regex_that_acts_as_the_empty_one(pattern, text,
                                                                crlf):
    engine = _engine()
    if crlf:
        text = text.replace("\n", "\r\n")
    with pytest.raises(engine.EditError,
                       match="matches the empty string at every position"):
        engine.apply_replacement(text, pattern, "X", True, None, crlf)


# Zero-width patterns that PICK positions are insertions, which is their use.
@pytest.mark.parametrize("pattern, expected", [
    ("^", "#a = 1; guard();\n#b = 2; guard();\n#"),
    ("$", "a = 1; guard();#\nb = 2; guard();#\n#"),
    (r"\b", "#a# = #1#; #guard#();\n#b# = #2#; #guard#();\n"),
    ("(?=guard)", "a = 1; #guard();\nb = 2; #guard();\n"),
    ("(?m)^", "#a = 1; guard();\n#b = 2; guard();\n#"),
], ids=["caret", "dollar", "word-boundary", "lookahead", "inline-multiline"])
def test_the_engine_inserts_at_a_zero_width_regex(pattern, expected):
    after, _ = _engine().apply_replacement(TEXT, pattern, "#", True, None,
                                           False)
    assert after == expected


def test_a_star_that_matches_somewhere_is_left_to_the_count():
    # Not every match is empty, so it is not the empty pattern's signature:
    # the count decides, and the default of 1 refuses it.
    engine = _engine()
    with pytest.raises(engine.EditError, match="expected 1 occurrence"):
        engine.apply_replacement("axb", "x*", "Y", True, 1, False)


def test_a_zero_width_regex_is_an_insertion(tmp_path):
    # "Empty" is the empty string, not "can match empty": a lookahead (or ^, $,
    # \b) is typed on purpose, and inserting there is its use.
    victim = _victim(tmp_path)
    _assert_wrote(_run(str(victim), "--regex", "--old", "(?=guard)",
                       "--new", "no", "--count", "2"),
                  victim, TEXT.replace("guard", "noguard"))


def test_a_regex_residue_is_refused_by_the_script(tmp_path):
    # Through the CLI, --count any included: an engine refusal, exit 1 (the
    # usage errors of exit 2 are for what argparse can see).
    victim = _victim(tmp_path)
    result = _run(str(victim), "--regex", "--old", "()", "--new", "Y",
                  "--count", "any")
    assert result.returncode == 1, result.stdout + result.stderr
    assert "matches the empty string at every position" in _flat(result.stderr)
    assert victim.read_bytes().decode("utf-8") == TEXT


# --- a repeated flag is refused, not silently narrowed to its last value ----------

@pytest.mark.parametrize("flag, edit", [
    ("--remove", ["--remove", "a = 1;", "--remove", " guard();"]),
    ("--old", ["--old", "a = 1;", "--old", " guard();", "--new", "x"]),
    ("--new", ["--old", " guard();", "--new", "x", "--new", "y"]),
], ids=["remove", "old", "new"])
def test_a_repeated_flag_is_refused(tmp_path, flag, edit):
    victim = _victim(tmp_path)
    _assert_refused(_run(str(victim), *edit, "--count", "2"), victim,
                    f"{flag} given 2 times")


def test_help_names_the_delete_spelling():
    result = _run("--help")
    assert result.returncode == 0, result.stderr
    assert "--remove TEXT" in result.stdout
    assert "to delete, use --remove" in _flat(result.stdout)


# --- the operator's shell ------------------------------------------------------

def powershell(*words: str) -> subprocess.CompletedProcess:
    """`& python SCRIPT <words>` in Windows PowerShell 5.1; each word PS source."""
    return run_powershell(invocation([sys.executable, str(SCRIPT)], *words))


@needs_powershell
@pytest.mark.parametrize("tail", [["--new", "''", "--count", "2"],
                                  ["--count", "2", "--new", "''"],
                                  # the lost value itself: never assigned
                                  ["--new", "$replacementNeverSet",
                                   "--count", "2"]],
                         ids=["empty-mid-line", "empty-at-the-end",
                              "unset-variable"])
def test_powershell_empty_new_is_refused(tmp_path, tail):
    victim = _victim(tmp_path)
    _assert_refused(powershell(ps_quote(str(victim)), "--old", "' guard();'",
                               *tail), victim, "use --remove TEXT")


@needs_powershell
def test_powershell_remove_deletes(tmp_path):
    victim = _victim(tmp_path)
    _assert_wrote(powershell(ps_quote(str(victim)), "--remove", "' guard();'",
                             "--count", "2"), victim, DELETED)
