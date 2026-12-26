"""The pinned git (`gitlib.Pinned` through `gitlib.pin`, as the commit
broker sets it): each forced setting, the `GIT_*` strip and the binding to
a named repository, by its effect.

A repository the worker writes may name in its own config a program git
starts on a commit's way (an fsmonitor, an external diff, a clean filter,
an editor), a `.git` the worker writes may point discovery at such a
repository, and the environment may redirect git (`GIT_DIR`). Each test
plants one of them, runs git through the pin, and asserts the planted
program did not run or the redirect did not take; its control shows that
the same fixture does run it with git unpinned."""

import os
import shlex
import time
from pathlib import Path

import pytest

from llm_agents import gitlib
from llm_agents.codex.testing import isolate_fixture_git, redirected_fixture
from llm_agents.git import commit_broker


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A repository with one commit and a modified file, git unpinned (the
    test pins it), and `marker` a file a planted program appends to."""
    isolate_fixture_git(tmp_path, monkeypatch)
    monkeypatch.setattr(gitlib, "_pinned", None)
    work = tmp_path / "repo"
    work.mkdir()
    for args in (["init", "--quiet"], ["config", "user.name", "t"],
                 ["config", "user.email", "t@example.invalid"],
                 ["config", "--local", "commit.gpgsign", "false"]):
        gitlib.git(args, cwd=work)
    (work / "a.txt").write_text("one\n", encoding="utf-8")
    gitlib.git(["add", "a.txt"], cwd=work)
    gitlib.git(["commit", "--quiet", "-m", "initial"], cwd=work)
    # A size change keeps the modification visible even with identical timestamps.
    (work / "a.txt").write_text("modified\n", encoding="utf-8")
    records = tmp_path / "worker's records"
    records.mkdir()
    return work, records / "marker.txt"


def test_repo_setup_ignores_hook_redirects_and_options(tmp_path, monkeypatch, request):
    check_unchanged = redirected_fixture(tmp_path, monkeypatch)
    monkeypatch.setenv("GIT_CONFIG_PARAMETERS", "'core.fsmonitor'='false'")
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "diff.ignoreSubmodules")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "all")
    try:
        work, _ = request.getfixturevalue("repo")
        assert (work / ".git").is_dir()
        for key in ("core.fsmonitor", "diff.ignoreSubmodules"):
            assert gitlib.git(["config", "--get", key], cwd=work, check=False).returncode == 1
    finally:
        check_unchanged()


def _program(marker: Path) -> str:
    """A shell script that records its start, as a config value git runs."""
    script = marker.with_suffix(".sh")
    script.write_bytes(f"#!/bin/sh\necho ran >> {shlex.quote(marker.as_posix())}\ncat\n".encode("utf-8"))
    script.chmod(0o755)
    return shlex.quote(script.as_posix())


def _pin(tmp_path: Path, repository=None) -> None:
    hooks = tmp_path / "no-hooks"
    hooks.mkdir(exist_ok=True)
    commit_broker._pin(commit_broker.Grant(Path("git"), hooks, hooks), hooks, repository)


def _redirect_discovery(work: Path, tmp_path: Path) -> gitlib.Repository:
    """Keep the trusted index outside the worktree and point .git at an empty one."""
    trusted = tmp_path / "trusted.git"
    (work / ".git").rename(trusted)
    planted = tmp_path / "planted.git"
    gitlib.git(["init", "--quiet", "--bare", str(planted)], cwd=tmp_path)
    gitlib.git(["config", "--file", str(planted / "config"), "core.bare", "false"], cwd=tmp_path)
    (work / ".git").write_text(f"gitdir: {planted}\n", encoding="utf-8")
    return gitlib.Repository(trusted, work)


def _hijacked(work: Path, tmp_path: Path, marker: Path) -> tuple[gitlib.Repository, Path, Path]:
    """Give the worker repository separate fsmonitor, external diff and filter markers."""
    trusted = _redirect_discovery(work, tmp_path)
    filtered = marker.with_name("filter.txt")
    external = marker.with_name("external.txt")
    for key, value in (("core.fsmonitor", _program(marker)),
                       ("diff.external", _program(external)), ("filter.evil.clean", _program(filtered))):
        gitlib.git(["config", "--local", key, value], cwd=work)
    (work / ".gitattributes").write_text("* filter=evil\n", encoding="utf-8")
    return trusted, filtered, external


def test_the_repository_s_fsmonitor_does_not_run(repo, tmp_path):
    work, marker = repo
    gitlib.git(["config", "core.fsmonitor", _program(marker)], cwd=work)
    gitlib.git(["status", "--porcelain"], cwd=work)
    assert marker.exists()  # the control
    marker.unlink()
    _pin(tmp_path)
    gitlib.git(["status", "--porcelain"], cwd=work)
    assert not marker.exists()


@pytest.mark.parametrize("question", [
    ["status", "--porcelain"],
    ["ls-files", "-co", "--exclude-standard", "-z", "-t"],
    ["diff"],
    ["add", "a.txt"],
])
def test_a_bound_git_never_discovers_the_worker_s_git_file(repo, tmp_path, question, monkeypatch):
    """A `.git` under a writable root (a submodule's)
    is the worker's to repoint; bound, git reads the trusted repository."""
    work, marker = repo
    trusted, filtered, external = _hijacked(work, tmp_path, marker)
    if question[0] == "diff":
        # Keep the planted diff.external active without inheriting the user's
        # driver when the pin strips GIT_CONFIG_GLOBAL.
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
        # The planted index starts empty. Give external diff a tracked change.
        gitlib.git(["add", "a.txt"], cwd=work)
        (work / "a.txt").write_text("changed\n", encoding="utf-8")
        for record in (marker, filtered, external):
            record.unlink(missing_ok=True)
    control = gitlib.git(question, cwd=work)
    assert marker.exists()  # the control: discovery runs the planted programs
    if question[0] == "status":
        assert "?? a.txt" in control.stdout.splitlines()
    if question[0] == "ls-files":
        assert "? a.txt" in control.stdout.split("\0")
    if question[0] == "add":
        assert filtered.exists(), control.stderr
        # The control cached the old contents in the planted index.
        (work / "a.txt").write_text("after control\n", encoding="utf-8")
    if question[0] == "diff":
        assert external.exists(), control.stderr
    for record in (marker, filtered, external):
        record.unlink(missing_ok=True)
    _pin(tmp_path, trusted)
    done = gitlib.git(question, cwd=work, check=False)
    assert done.returncode == 0, done.stderr
    assert not marker.exists()
    assert not filtered.exists()
    assert not external.exists()
    if question[0] == "status":
        assert " M a.txt" in done.stdout.splitlines()
    if question[0] == "ls-files":
        assert "H a.txt" in done.stdout.split("\0")
    if question[0] == "add":
        assert gitlib.git(["show", ":a.txt"], cwd=work).stdout == "after control\n"
    where = gitlib.git(["rev-parse", "--absolute-git-dir"], cwd=work).stdout.strip()
    assert Path(where).resolve() == trusted.git_dir.resolve()


def test_bound_diff_reads_the_trusted_index(repo, tmp_path):
    """With no external diff or filter, only the removed line identifies the index."""
    work, _ = repo
    trusted = _redirect_discovery(work, tmp_path)
    gitlib.git(["add", "a.txt"], cwd=work)
    (work / "a.txt").write_text("changed\n", encoding="utf-8")
    # The pin strips GIT_CONFIG_GLOBAL, so user settings can affect patch output.
    question = ["diff", "--text", "--no-color", "--no-ext-diff", "--no-textconv"]
    control = gitlib.git(question, cwd=work)
    assert control.stdout.splitlines()[-2:] == ["-modified", "+changed"]
    _pin(tmp_path, trusted)
    done = gitlib.git(question, cwd=work)
    assert done.stdout.splitlines()[-2:] == ["-one", "+changed"]


def test_a_per_call_pin_binds_that_call_alone(repo, tmp_path):
    """`gitlib.git(..., pinned=)`: the pool's commands run git both in their
    own trees and in a worker's submodule, one pin per call."""
    work, marker = repo
    trusted, filtered, external = _hijacked(work, tmp_path, marker)
    hooks = tmp_path / "no-hooks"
    hooks.mkdir()
    pinned = gitlib.Pinned(gitlib.trusted_git(())[0], hooks, trusted)
    done = gitlib.git(["status", "--porcelain"], cwd=work, pinned=pinned)
    assert not marker.exists()
    assert not filtered.exists()
    assert not external.exists()
    assert " M a.txt" in done.stdout.splitlines()
    control = gitlib.git(["status", "--porcelain"], cwd=work)
    assert marker.exists()  # the next call unpinned: the control
    assert "?? a.txt" in control.stdout.splitlines()


def test_the_repository_s_editor_is_not_the_editor(repo, tmp_path):
    """`git var GIT_EDITOR` is what a commit that opens an editor starts."""
    work, marker = repo
    planted = _program(marker)
    gitlib.git(["config", "core.editor", planted], cwd=work)
    assert gitlib.git(["var", "GIT_EDITOR"], cwd=work).stdout.strip() == planted
    _pin(tmp_path)
    assert gitlib.git(["var", "GIT_EDITOR"], cwd=work).stdout.strip() == "true"


def test_git_s_own_status_asks_no_submodule_under_the_pin(repo, tmp_path):
    """A commit with nothing to commit prints a full status
    (`-F` or not), which asks each checked-out submodule through its own
    `.git` — the worker's to fill with a clean filter. The forced
    `diff.ignoreSubmodules=all` (`gitlib.FORCED`) keeps that status out."""
    work, marker = repo
    sub = work / "sub"
    sub.mkdir()
    gitlib.git(["init", "--quiet"], cwd=sub)
    (sub / "work.txt").write_text("one\n", encoding="utf-8")
    gitlib.git(["add", "work.txt"], cwd=sub)
    gitlib.git(["-c", "user.name=t", "-c", "user.email=t@example.invalid",
                "commit", "--no-gpg-sign", "--quiet", "-m", "sub"], cwd=sub)
    gitlib.git(["add", "sub"], cwd=work)
    gitlib.git(["commit", "--quiet", "-m", "gitlink", "--", "sub"], cwd=work)
    gitlib.git(["config", "filter.evil.clean", _program(marker)], cwd=sub)
    (sub / ".gitattributes").write_text("* filter=evil\n", encoding="utf-8")

    def nothing_to_commit(ahead_s: float) -> None:
        # A new mtime: the submodule's status re-hashes the file, filtered.
        later = time.time() + ahead_s
        os.utime(sub / "work.txt", (later, later))
        done = gitlib.git(["commit", "-m", "x", "--", "sub"], cwd=work, check=False)
        assert done.returncode == 1, done.stdout + done.stderr

    nothing_to_commit(10)
    assert marker.exists()  # the control
    marker.unlink()
    _pin(tmp_path)
    nothing_to_commit(20)
    assert not marker.exists()


def test_a_staged_gitlink_still_counts_under_the_pin(repo, tmp_path, monkeypatch):
    """The forced `diff.ignoreSubmodules=all` (`gitlib.FORCED`) hides a
    staged gitlink from a porcelain `diff --cached`: the commit script's own
    questions say `--ignore-submodules=none` (`commit.is_staged_deletion`,
    `commit.nothing_staged`)."""
    from llm_agents.git import commit
    work, _ = repo
    head = gitlib.git(["rev-parse", "HEAD"], cwd=work).stdout.strip()
    gitlib.git(["update-index", "--add", "--cacheinfo", f"160000,{head},sub"], cwd=work)
    monkeypatch.chdir(work)
    _pin(tmp_path)
    assert not commit.nothing_staged(["sub"])
    assert gitlib.git(["diff", "--cached", "--name-only"], cwd=work).stdout == ""  # the cost
    gitlib.git(["commit", "--quiet", "-m", "gitlink"], cwd=work)
    assert commit.nothing_staged(["sub"])
    gitlib.git(["rm", "--quiet", "--cached", "sub"], cwd=work)
    assert commit.is_staged_deletion("sub")


def test_an_inherited_git_dir_does_not_redirect_the_pinned_git(repo, tmp_path, monkeypatch):
    work, _ = repo
    other = tmp_path / "other"
    other.mkdir()
    gitlib.git(["init", "--quiet"], cwd=other)
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    here = Path(gitlib.git(["rev-parse", "--absolute-git-dir"], cwd=work).stdout.strip())
    assert here == (other / ".git").resolve()  # the control
    _pin(tmp_path)
    here = Path(gitlib.git(["rev-parse", "--absolute-git-dir"], cwd=work).stdout.strip())
    assert here == (work / ".git").resolve()
