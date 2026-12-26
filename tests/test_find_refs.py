"""agent-tools/find_refs.py and rename_gate.py on a throwaway repository."""

import io
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest

import find_refs
from llm_agents.codex.testing import foreign_repository

TOOLS = Path(__file__).resolve().parents[1] / "agent-tools"
# Each run is two git greps over a three-file repository, well under a second;
# the cap only stops a hung git from stalling the suite.
CAP_S = 60


@pytest.fixture
def isolated_git(monkeypatch, tmp_path):
    # Cover setup, in-process searches and CLI children, including tests
    # without the repo fixture. Keep the repository's own grep.patternType.
    for key in list(os.environ):
        if key.upper().startswith("GIT_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    # Git also reads XDG's git/ignore without any global config file.
    monkeypatch.setenv("GIT_CONFIG_PARAMETERS",
                       f"'core.longpaths'='true' 'core.excludesFile'='{os.devnull}'")


@pytest.fixture
def repo(tmp_path, isolated_git):
    root = tmp_path / "repo"
    root.mkdir()
    subprocess.run(["git", "init", "--quiet"], cwd=root, check=True)
    (root / "live.txt").write_text("staleName\n", encoding="utf-8")
    (root / "notes").mkdir()
    (root / "notes" / "past.md").write_text("staleName once\n", encoding="utf-8")
    (root / "copies").mkdir()
    (root / "copies" / "entry.json").write_text('{"original": "staleName"}\n', encoding="utf-8")
    return root


def _gate(*args: str, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(TOOLS / "rename_gate.py"), *args],
                          cwd=cwd, capture_output=True, text=True, encoding="utf-8",
                          check=False, timeout=CAP_S)


def test_fixture_ignores_foreign_git_routes_and_global_ignore(tmp_path, monkeypatch, request, capsys):
    foreign, routes = foreign_repository(tmp_path)

    def snapshot():
        return {p.relative_to(foreign): p.read_bytes() for p in foreign.rglob("*") if p.is_file()}

    before = snapshot()
    assert before[Path(".git/index")]
    for key, value in routes.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("GIT_CONFIG", str(foreign / ".git/config"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    (tmp_path / "git").mkdir()
    (tmp_path / "git/ignore").write_bytes(b"live.txt\n")

    # Request setup only after installing the inherited environment.
    root = request.getfixturevalue("repo")
    subprocess.run(["git", "config", "grep.patternType", "fixed"], cwd=root, check=True)
    subprocess.run(["git", "add", "notes"], cwd=root, check=True)
    assert snapshot() == before
    assert find_refs.run(["staleName"], False, False, [], gate=True, repo=str(root)) == 1
    assert "live.txt:1:staleName" in capsys.readouterr().out
    done = _gate("staleName", cwd=root)
    assert done.returncode == 1 and "live.txt:1:staleName" in done.stdout
    assert snapshot() == before


def test_an_excluded_glob_is_never_a_hit(repo, capsys):
    status = find_refs.run(["staleName"], substring=False, list_all=False, globs=[],
                           gate=True, repo=str(repo), excludes=["**/copies/**"])
    out = capsys.readouterr().out
    assert status == 1, out  # live.txt: the search itself saw the tree
    assert "live.txt:1:staleName" in out
    assert "entry.json" not in out


@pytest.mark.parametrize("substring", [False, True])
def test_common_identifiers_share_one_lookahead(repo, monkeypatch, capsys, substring):
    # Many lines contain a candidate for just one of the patterns. Pin the
    # command shape instead of relying on elapsed time on shared CI runners.
    data = b"valid page\n" * 1000 + b"id2\nid\nage\nother_id\n"
    (repo / "items.json").write_bytes(data)
    subprocess.run(["git", "add", "items.json"], cwd=repo, check=True)
    (repo / "asset.svg").write_bytes(b'<g id="age"/>\n')
    popen = subprocess.Popen
    calls = []

    def record(cmd, **kwargs):
        if "grep" in cmd:
            calls.append(cmd)
        return popen(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", record)
    status = find_refs.run(["id", "id2", "age", "absent"], substring, False, [],
                           gate=True, repo=str(repo))
    out = capsys.readouterr().out
    assert status == 1 and len(calls) == 2
    assert all(cmd.count("-e") == 1 for cmd in calls)
    assert "items.json:1001:id2" in out and "items.json:1002:id" in out
    assert "items.json:1003:age" in out
    assert 'asset.svg:1:<g id="age"/>' in out
    assert ("1005 live hit(s)" if substring else "4 live hit(s)") in out


def test_multiple_patterns_still_honor_the_configured_dialect(repo):
    subprocess.run(["git", "config", "grep.patternType", "fixed"], cwd=repo, check=True)
    (repo / "pattern").write_bytes(b"id.\nid2\nidX\nage\n")
    done = subprocess.run([sys.executable, str(TOOLS / "find_refs.py"), "id.", "age"], cwd=repo,
                          capture_output=True, text=True, encoding="utf-8", check=False, timeout=CAP_S)
    assert done.returncode == 0 and "2 hit(s)" in done.stdout, done.stderr
    assert "pattern:1:id." in done.stdout and "pattern:4:age" in done.stdout


@pytest.mark.parametrize("names", [["mod.staleName"], ["mod.staleName", "absent"]])
def test_the_gate_reads_a_name_literally_and_a_pattern_by_flag(repo, names):
    (repo / "live.txt").write_text('from "mod/staleName"\n', encoding="utf-8")
    done = _gate(*names, cwd=repo)
    assert done.returncode == 0 and "clean:" in done.stdout, done.stdout + done.stderr
    assert "--regex" not in done.stdout  # a dotted name is a name, not a pattern
    done = _gate("--regex", *names, cwd=repo)
    assert done.returncode == 1 and 'live.txt:1:from "mod/staleName"' in done.stdout
    (repo / "live.txt").write_text("mod.staleName()\n", encoding="utf-8")
    assert _gate(*names, cwd=repo).returncode == 1


@pytest.mark.parametrize("pattern, line", [
    ("stale.*Name", "stale old Name"), ("staleName|other", "other"), ("stale.+", "stale one"),
    (r"\bstaleName", "staleName"), (r"staleName\b", "staleName"),
    (r"\bstale\.Name\b", "stale.Name"), (r"stale\(\)", "stale()"), (r"stale\w+", "staleName"), (r"stale\s*Name", "stale Name"),
    (r"stale\[0\]", "stale[0]"), (r"stale\$", "stale$"),
])
def test_a_pattern_is_refused_without_the_flag_and_found_with_it(repo, pattern, line):
    (repo / "live.txt").write_text(f"first\n{line}\n", encoding="utf-8")
    done = _gate("absent", pattern, cwd=repo)
    assert done.returncode == 2 and "--regex" in done.stderr and pattern in done.stderr, done.stdout + done.stderr
    assert not done.stdout
    done = _gate("--regex", "absent", pattern, cwd=repo)
    assert done.returncode == 1 and f"live.txt:2:{line}" in done.stdout, done.stdout + done.stderr


@pytest.mark.parametrize("pattern", ["stale|staleName", r"stale\w+?", r"\bstale(?:Name)?"])
def test_a_pattern_finds_the_whole_word_and_only_whole_words(repo, pattern):
    (repo / "live.txt").write_text("staleName()\n", encoding="utf-8")
    done = _gate("--regex", pattern, cwd=repo)
    assert done.returncode == 1 and "live.txt:1:staleName()" in done.stdout, done.stdout + done.stderr
    (repo / "live.txt").write_text("unstale\n", encoding="utf-8")
    assert "live.txt" not in _gate("--regex", pattern, cwd=repo).stdout


@pytest.mark.parametrize("pattern, line", [
    ("stale|staleName", "staleName\u043e\u043c"),  # a Cyrillic ending: no word character to -w
    (r"staleName\(", "staleName(value)"),
    (r"\.staleName", "mod.staleName"),
])
def test_the_edge_of_a_word_is_the_one_of_the_literal_search(repo, pattern, line):
    (repo / "live.txt").write_text(line + "\n", encoding="utf-8")
    done = _gate("--regex", pattern, cwd=repo)
    assert done.returncode == 1 and "live.txt:1:" in done.stdout, done.stdout + done.stderr


def test_a_pattern_reaches_inside_a_word_with_substring(repo):
    (repo / "live.txt").write_text("unstaleName\n", encoding="utf-8")
    done = _gate("--regex", "--substring", r"stale\w", cwd=repo)
    assert done.returncode == 1 and "live.txt:1:unstaleName" in done.stdout, done.stdout + done.stderr


def test_the_word_edges_of_posix_are_refused(repo):
    done = _gate("--regex", r"\<staleName\>", cwd=repo)
    assert done.returncode == 2 and r"\b" in done.stderr and not done.stdout


def test_a_broken_pattern_is_not_clean(repo):
    done = _gate("--regex", "stale(", cwd=repo)
    assert done.returncode not in (0, 1) and "clean" not in done.stdout, done.stdout + done.stderr


def test_a_refused_path_is_told_of_the_forward_slash(repo):
    done = _gate(r"tools\.cache", cwd=repo)
    assert done.returncode == 2 and "with /" in done.stderr and not done.stdout


def test_the_bar_of_a_basic_pattern_is_refused(repo):
    done = _gate(r"staleName\|other", cwd=repo)
    assert done.returncode == 2 and "a|b" in done.stderr and not done.stdout


@pytest.mark.parametrize("name, hinted", [
    ("operator()", True), ("operator||", True), ("operator*", True), ("stale$", True), ("a[0]", True),
    (r"tools\webapp\old.py", True), (r"Vendor\Package\Old", True), (r"tools\build\bench.py", True),
    ("mod.staleName", False),
])
def test_a_name_with_punctuation_is_searched_as_it_stands(repo, name, hinted):
    done = _gate(name, cwd=repo)
    assert done.returncode == 0 and ("searched literally; --regex" in done.stdout) == hinted, done.stdout + done.stderr
    (repo / "live.txt").write_text(f"x {name} y\n", encoding="utf-8")
    done = _gate(name, cwd=repo)
    assert done.returncode == 1 and f"live.txt:1:x {name} y" in done.stdout


def test_hits_where_the_caller_says_a_name_moved_are_apart_and_do_not_block(repo):
    (repo / "live.txt").unlink()
    (repo / "src").mkdir()
    for name in ("new.py", "newer.py"):
        (repo / "src" / name).write_text("def staleName():\n    return staleName\n", encoding="utf-8")
    (repo / "user.py").write_text("old.staleName()\n", encoding="utf-8")
    where = ("--defined-in", "src/new.py", "--defined-in", str(repo / "src" / "newer.py"))
    quiet = ("--exclude", "copies/*", "--exclude", "notes/*")
    done = _gate(*quiet, *where, "staleName", cwd=repo)
    assert done.returncode == 1, done.stdout + done.stderr
    first, apart = done.stdout.split("\n4 hit(s) where --defined-in says the name is now -- not blocking:\n")
    assert first.splitlines() == ["user.py:1:old.staleName()"]
    assert "src/new.py:2:    return staleName" in apart and "src/newer.py:1:def staleName():" in apart
    assert "\n1 live hit(s) --" in apart
    (repo / "user.py").unlink()
    # The path may be spelled from the current directory too.
    done = _gate(*quiet, "--defined-in", "new.py", "--defined-in", "newer.py", "staleName", cwd=repo / "src")
    assert done.returncode == 0 and "clean: nothing outside the files of --defined-in" in done.stdout, done.stderr
    assert "src/new.py:1:def staleName():" in done.stdout
    # A file the caller did not name blocks, whatever it holds.
    assert _gate(*quiet, *where[:2], "staleName", cwd=repo).returncode == 1


@pytest.mark.parametrize("path, said", [("gone.py", "no such file"), ("notes", "no such file"),
                                        ("empty.py", "holds no"), ("copies/entry.json", "holds no")])
def test_a_place_without_the_name_is_refused(repo, path, said):
    (repo / "empty.py").write_text("other\n", encoding="utf-8")
    done = _gate("--exclude", "copies/*", "--defined-in", path, "staleName", cwd=repo)
    assert done.returncode == 2 and said in done.stderr and path in done.stderr, done.stdout + done.stderr
    assert not done.stdout


def test_long_exclusions_leave_only_the_dangling_name(repo, tmp_path):
    (repo / "copies" / "nearby.json").write_text('invoke("staleName")\n', encoding="utf-8")
    subprocess.run(["git", "add", "copies"], cwd=repo, check=True)
    globs = tmp_path / "skips.txt"
    padding = [f"old generated artifacts/{i:04d}.json" for i in range(1200)]
    globs.write_text("\n".join(["copies/entry.json", "", *padding, "notes/*.md"]),
                     encoding="utf-8-sig")
    args = ["--exclude", "live.txt", "--exclude-from", str(globs), "staleName"]
    done = _gate(*args, cwd=repo)
    assert done.returncode == 1, done.stderr
    assert done.stdout.splitlines()[0] == 'copies/nearby.json:1:invoke("staleName")'
    assert "1 live hit(s)" in done.stdout
    done = _gate("--exclude", "copies/nearby.json", *args, cwd=repo)
    assert done.returncode == 0 and "clean:" in done.stdout, done.stderr + done.stdout


def test_missing_exclusion_file_does_not_judge_a_rename(repo):
    done = _gate("--exclude-from", "missing.txt", "staleName", cwd=repo)
    assert done.returncode == 2 and "missing.txt" in done.stderr
    assert not done.stdout


def test_one_glob_at_and_beyond_the_remaining_windows_budget(monkeypatch):
    glob = "a quoted 😀"
    arg = f":(exclude,glob){glob}"
    # 15 pathspec units + 9 ASCII + 2 for the emoji + 2 quotes + 1 separator.
    cost = 29
    monkeypatch.setattr(find_refs, "_WINDOWS", True)
    assert list(find_refs._batches([glob], cost)) == [[arg]]
    with pytest.raises(ValueError, match="one --exclude glob"):
        list(find_refs._batches(["a", glob], 28))
    monkeypatch.setattr(find_refs, "_WINDOWS", False)
    assert list(find_refs._batches([glob], 28)) == [[arg]]


def test_late_oversized_glob_prevents_even_the_first_grep(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(find_refs, "_WINDOWS", True)
    monkeypatch.setattr(find_refs, "repo_top", lambda path: path)
    popen = Mock(side_effect=AssertionError("unexpected process launch"))
    monkeypatch.setattr(subprocess, "Popen", popen)
    padding = [f"fixtures/{i:04d}" for i in range(1200)]
    status = find_refs.run(["absent"], False, False, [], gate=True, repo=str(tmp_path),
                           excludes=[*padding, "x" * 24000])
    popen.assert_not_called()
    out, err = capsys.readouterr()
    assert status == 2 and not out and "one --exclude glob" in err


def test_posix_keeps_a_command_larger_than_the_windows_budget(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(find_refs, "_WINDOWS", False)
    monkeypatch.setattr(find_refs, "repo_top", lambda path: path)

    def no_matches(*args, **kwargs):
        proc = MagicMock(stdout=io.BytesIO())
        proc.__enter__.return_value = proc
        proc.wait.return_value = 1
        return proc

    popen = Mock(side_effect=no_matches)
    monkeypatch.setattr(subprocess, "Popen", popen)
    name = "x" * 24000
    status = find_refs.run([name, "other"], False, False, [], gate=True, repo=str(tmp_path),
                           excludes=["first", "last"])
    assert status == 0 and "clean:" in capsys.readouterr().out
    assert popen.call_count == 2
    for invocation, flag in zip(popen.call_args_list, ("--untracked", "--recurse-submodules")):
        cmd = invocation.args[0]
        assert flag in cmd and name in cmd and "other" in cmd
        assert cmd.count("-e") == 2
        assert cmd[-2:] == [":(exclude,glob)first", ":(exclude,glob)last"]


@pytest.mark.parametrize("nested", [False, True], ids=["untracked", "tracked-submodule"])
def test_moving_a_call_between_batches_keeps_its_latest_location(
        repo, tmp_path, capsys, monkeypatch, nested):
    relative = "live.txt"
    if nested:
        source = tmp_path / "source"
        subprocess.run(["git", "init", "--quiet", str(source)], cwd=tmp_path, check=True)
        (source / "live.txt").write_text("staleName\n", encoding="utf-8")
        subprocess.run(["git", "add", "live.txt"], cwd=source, check=True)
        subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                        "-c", "commit.gpgsign=false", "commit", "-qm", "Tracked reference"],
                       cwd=source, check=True)
        subprocess.run(["git", "-c", "protocol.file.allow=always", "submodule", "add",
                        "--quiet", str(source), "nested"], cwd=repo, check=True)
        entry = subprocess.check_output(["git", "ls-files", "--stage", "--", "nested"], cwd=repo)
        assert entry.startswith(b"160000 "), entry
        (repo / "live.txt").write_text("fresh\n", encoding="utf-8")
        relative = "nested/live.txt"

    popen = subprocess.Popen
    calls = []

    def move_call(cmd, **kwargs):
        if "grep" in cmd:
            calls.append(cmd)
            if len(calls) == 3:
                (repo / relative).write_bytes(b'header\ninvoke("staleName")\n')
        return popen(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", move_call)
    status = find_refs.run(["staleName"], False, False, [], gate=True, repo=str(repo),
                           excludes=["copies/**", *(f"old files/{i:04d}" for i in range(1200)),
                                     "notes/**"])
    out = capsys.readouterr().out
    assert len(calls) >= 4
    assert all(len(subprocess.list2cmdline(cmd).encode("utf-16-le")) <= 48000 for cmd in calls)
    assert status == 1 and f'{relative}:2:invoke("staleName")' in out
    assert "1 live hit(s)" in out


def test_records_use_git_delimiters_even_for_unusual_paths_and_text():
    body = "staleName\u2028file:1:staleName\rmore".encode("utf-8")
    output = b"dir:1:file\nname\x007\x00" + body + b"\r\nother\x003\x00hello\n"
    assert list(find_refs._records(io.BytesIO(output))) == [
        (b"dir:1:file\nname", b"7:" + body), (b"other", b"3:hello")]


def test_large_hit_lists_index_files_and_keep_distinct_concurrent_edits():
    first = b"data\0%d\0id\n"
    many = b"".join(first % i for i in range(1, 10001))
    second = many.replace(first % 17, b"data\x0017\x00age\n")
    spools = [io.BytesIO(), io.BytesIO()]
    indexes = [find_refs._collect(io.BytesIO(data), spool)
               for data, spool in zip((many, second), spools)]
    assert indexes == [{b"data": (0, 10000)}] * 2
    hits = list(find_refs._union(b"data", indexes, spools))
    assert hits[16:18] == [b"17:id", b"17:age"]
    assert len(hits) == 10001 and hits[-1] == b"10000:id"


def test_first_hit_is_spooled_before_reading_the_rest_of_the_file():
    spool = io.BytesIO()

    class Guarded(io.BytesIO):
        def __iter__(self):
            yield b"data\x001\x00id\n"
            assert spool.getvalue() == b"1:id\n"
            yield b"data\x002\x00age\n"

    assert find_refs._collect(Guarded(), spool) == {b"data": (0, 2)}


def test_interleaved_files_cannot_overwrite_a_previous_range():
    data = b"a\x001\x00id\nb\x001\x00id\na\x002\x00age\n"
    with pytest.raises(ValueError, match="non-contiguous file matches"):
        find_refs._collect(io.BytesIO(data), io.BytesIO())


@pytest.mark.parametrize("status, expected", [(0, 2), (-13, 2), (128, 128)])
def test_malformed_output_survives_a_secondary_git_failure(
        monkeypatch, tmp_path, capsys, status, expected):
    monkeypatch.setattr(find_refs, "repo_top", lambda path: path)

    def interrupted(cmd, **kwargs):
        proc = MagicMock(stdout=io.BytesIO(b"file\x001\x00truncated"))
        proc.__enter__.return_value = proc
        proc.wait.return_value = status
        if status:
            kwargs["stderr"].write(b"write failed\n")
        return proc

    monkeypatch.setattr(subprocess, "Popen", interrupted)
    result = find_refs.run(["id"], False, False, [], gate=True, repo=str(tmp_path))
    out, err = capsys.readouterr()
    assert result == expected and not out
    assert "malformed git grep output: unterminated record" in err
    if status:
        assert f"status {status}" in err and "write failed" in err


@pytest.mark.parametrize("reverse, expected", [(False, 128), (True, 2)])
def test_both_passes_report_stream_and_git_failures(
        monkeypatch, capsys, tmp_path, reverse, expected):
    class Full(io.BytesIO):
        def write(self, data):
            raise OSError("disk full")

    def interrupted(cmd, **kwargs):
        data, status = cmd
        proc = MagicMock(stdout=io.BytesIO(data))
        proc.__enter__.return_value = proc
        proc.wait.return_value = status
        kwargs["stderr"].write(f"failure {status}\n".encode())
        return proc

    monkeypatch.setattr(subprocess, "Popen", interrupted)
    commands = [(b"a\x001\x00id\n", 128), (b"b\x001\x00partial", -13)]
    spools = [Full(), io.BytesIO()]
    if reverse:
        commands.reverse()
        spools.reverse()
    assert find_refs._batch(commands, tmp_path, spools) == (expected, [])
    err = capsys.readouterr().err
    assert "failure 128" in err and "failed to read or spool git grep output: disk full" in err
    assert "failure -13" in err and "unterminated record" in err


@pytest.mark.parametrize("first_status, expected", [(0, 2), (128, 128)])
def test_unreadable_stderr_preserves_verdict_and_discards_partial_indexes(
        monkeypatch, capsys, tmp_path, first_status, expected):
    class Unreadable(io.BytesIO):
        def seek(self, *args):
            raise OSError("seek failed")

        def close(self):
            super().close()
            raise OSError("stderr close failed")

    def interrupted(cmd, **kwargs):
        data, status = cmd
        proc = MagicMock(stdout=io.BytesIO(data))
        proc.__enter__.return_value = proc
        proc.wait.return_value = status
        return proc

    errors = iter([io.BytesIO(), Unreadable()])
    monkeypatch.setattr(find_refs.tempfile, "TemporaryFile", lambda: next(errors))
    monkeypatch.setattr(subprocess, "Popen", interrupted)
    commands = [(b"a\x001\x00id\n", first_status), (b"b\x001\x00partial", -13)]
    assert find_refs._batch(commands, tmp_path, [io.BytesIO(), io.BytesIO()]) == (expected, [])
    err = capsys.readouterr().err
    assert "seek failed" in err and "unterminated record" in err
    assert "stderr close failed" in err


def test_spool_close_error_does_not_replace_git_failure(monkeypatch, capsys, tmp_path):
    class BrokenClose(io.BytesIO):
        def close(self):
            super().close()
            raise OSError("flush on close failed")

    files = iter([BrokenClose(), io.BytesIO()])
    monkeypatch.setattr(find_refs.tempfile, "TemporaryFile", lambda: next(files))
    monkeypatch.setattr(find_refs, "repo_top", lambda path: path)
    monkeypatch.setattr(find_refs, "_batch", lambda *args: (128, []))
    status = find_refs.run(["id"], False, False, [], gate=True, repo=str(tmp_path))
    out, err = capsys.readouterr()
    assert status == 128 and not out and "flush on close failed" in err


@pytest.mark.parametrize("list_all", [False, True])
def test_aside_counts_are_exact_even_when_only_three_hits_are_printed(repo, capsys, list_all):
    (repo / "notes" / "past.md").write_bytes(b"id\n" * 20)
    subprocess.run(["git", "add", "notes"], cwd=repo, check=True)
    status = find_refs.run(["id"], False, list_all, [], gate=True, repo=str(repo),
                           asides=[("notes/", "notes")])
    out = capsys.readouterr().out
    assert status == 0 and "20 hit(s)" in out
    assert out.count("notes/past.md:") == (20 if list_all else 3)
    assert ("17 more" in out) == (not list_all)


def test_failed_late_pass_cannot_report_clean(repo, capsys, monkeypatch):
    popen = subprocess.Popen

    def fail_late(cmd, **kwargs):
        if "--recurse-submodules" in cmd and ":(exclude,glob)last" in cmd:
            raise OSError("cannot launch late pass")
        return popen(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", fail_late)
    status = find_refs.run(["absent"], False, False, [], gate=True, repo=str(repo),
                           excludes=[*(f"fixtures/{i:04d}" for i in range(1200)), "last"])
    out, err = capsys.readouterr()
    assert status == 2 and not out and "cannot launch late pass" in err


def test_a_spool_write_error_cannot_look_clean(repo, capsys, monkeypatch):
    class Full(io.BytesIO):
        def write(self, data):
            raise OSError("disk full")

    temporary = find_refs.tempfile.TemporaryFile
    files = iter([Full(), Full()])
    monkeypatch.setattr(find_refs.tempfile, "TemporaryFile",
                        lambda: next(files, None) or temporary())
    status = find_refs.run(["staleName"], False, False, [], gate=True, repo=str(repo))
    out, err = capsys.readouterr()
    # Closing the read end on a failed write can also interrupt Git.
    # Git for Windows reported 141 in CI when it lost that race.
    assert not out and "disk full" in err
    assert status == 2 or (status > 1 and f"git grep failed (status {status})" in err)


def test_an_aside_hit_is_listed_but_never_blocks(repo, capsys):
    (repo / "live.txt").write_text("fresh\n", encoding="utf-8")
    status = find_refs.run(["staleName"], substring=False, list_all=False, globs=[],
                           gate=True, repo=str(repo), asides=[("notes/", "the notes")],
                           excludes=["**/copies/**"])
    out = capsys.readouterr().out
    assert status == 0, out
    assert "1 hit(s) in notes/ (the notes) -- not blocking:" in out
    assert "clean: nothing outside the notes" in out


def test_the_gate_runs_from_anywhere_with_repo_and_a_later_repo_wins(repo, tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    done = _gate("--repo", str(elsewhere), "--repo", str(repo), "staleName", cwd=tmp_path)
    assert done.returncode == 1, done.stdout + done.stderr
    assert "live.txt:1:staleName" in done.stdout
    assert "3 live hit(s)" in done.stdout


def test_without_a_repository_the_gate_judges_nothing(tmp_path, isolated_git):
    lonely = tmp_path / "lonely"
    lonely.mkdir()
    done = _gate("--repo", str(lonely), "staleName", cwd=lonely)
    assert done.returncode == find_refs.NO_REPO_EXIT, done.stdout + done.stderr
    assert "not inside a git work tree" in done.stderr


def test_a_missing_repo_directory_is_named_as_such(tmp_path, isolated_git):
    missing = tmp_path / "no-such-dir"
    done = _gate("--repo", str(missing), "staleName", cwd=tmp_path)
    assert done.returncode == find_refs.NO_REPO_EXIT, done.stdout + done.stderr
    assert f"--repo is not a directory: {missing}" in done.stderr


def test_a_malformed_aside_is_refused():
    with pytest.raises(SystemExit):
        find_refs.build_parser("x", with_glob=False).parse_args(["--aside", "notes/", "n"])
