"""The git kit's explicit-path commit helper, run as `python -m llm_agents.git.commit`."""

import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

import pytest

from kit_support import git as _git, kit_env, repo as _repo, run_kit
from llm_agents.git import commit
from llm_agents.git.commit_identity import ENV


@pytest.fixture(autouse=True)
def temporary_repository_environment(monkeypatch, tmp_path):
    """These isolated repositories do not belong to the invoking worker."""
    monkeypatch.delenv(ENV, raising=False)
    # Inherited command-line config outranks the test repository's hooksPath.
    monkeypatch.delenv("GIT_CONFIG_COUNT", raising=False)
    monkeypatch.delenv("GIT_CONFIG_PARAMETERS", raising=False)
    # Real helper invocations must not request the developer's signing key.
    config = tmp_path / "test.gitconfig"
    config.write_text("[commit]\n\tgpgSign = false\n", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))


def _run_commit(repo: Path, message_file: Path, *paths: str) -> subprocess.CompletedProcess:
    return run_kit("commit", "-F", str(message_file), *(paths or ("work.txt",)), cwd=repo)


def _install_hook(repo: Path, name: str, script: str) -> None:
    # Ignore inherited core.hooksPath and any hooks copied by git init.
    hooks = repo / ".git" / "test-hooks"
    hooks.mkdir()
    _git(repo, "config", "core.hooksPath", hooks.as_posix())
    hook = hooks / name
    hook.write_bytes(("#!/bin/sh\n" + script).encode("utf-8"))
    hook.chmod(0o755)


def test_file_message_is_removed_and_reported_after_success(tmp_path):
    repo = _repo(tmp_path)
    (repo / "work.txt").write_text("first\n", encoding="utf-8")
    message_file = repo / "message.txt"
    message_file.write_text("Commit the work\n", encoding="utf-8")

    result = _run_commit(repo, message_file)

    assert result.returncode == 0, result.stderr
    assert not message_file.exists()
    assert f"Removed commit message file: {message_file}" in result.stdout
    assert _git(repo, "log", "-1", "--format=%s").stdout.strip() == "Commit the work"


def test_summary_stays_with_our_commit_when_head_advances(tmp_path):
    repo = _repo(tmp_path)
    (repo / "work.txt").write_text("first\n", encoding="utf-8")
    # Advance HEAD before git commit returns, without racing another process.
    _install_hook(repo, "post-commit",
                  'next=$(git commit-tree HEAD^{tree} -p HEAD -m "Other agent") && git update-ref HEAD "$next"\n')

    result = run_kit("commit", "-m", "Our work", "work.txt", cwd=repo)

    assert result.returncode == 0, result.stderr
    assert _git(repo, "log", "-1", "--format=%s").stdout.strip() == "Other agent"
    assert "Our work" in result.stdout
    assert "Other agent" not in result.stdout


def test_the_bare_script_says_it_runs_without_host_rules(tmp_path):
    repo = _repo(tmp_path)
    (repo / "work.txt").write_text("first\n", encoding="utf-8")
    result = run_kit("commit", "-m", "Work", "work.txt", cwd=repo)
    assert result.returncode == 0, result.stderr
    assert "no host rules given" in result.stderr


def test_file_message_is_preserved_when_commit_fails(tmp_path):
    repo = _repo(tmp_path)
    (repo / "work.txt").write_text("already committed\n", encoding="utf-8")
    _git(repo, "add", "work.txt")
    _git(repo, "commit", "--quiet", "-m", "Initial commit")
    message_file = repo / "message.txt"
    message_file.write_text("Nothing changed\n", encoding="utf-8")

    result = _run_commit(repo, message_file)

    assert result.returncode != 0
    assert message_file.read_text(encoding="utf-8") == "Nothing changed\n"
    assert "Removed commit message file:" not in result.stdout


def test_replaced_message_file_is_preserved_after_success(tmp_path):
    repo = _repo(tmp_path)
    (repo / "work.txt").write_text("first\n", encoding="utf-8")
    message_file = repo / "message.txt"
    message_file.write_text("First agent\n", encoding="utf-8")
    _install_hook(repo, "pre-commit", "rm -f message.txt\nprintf 'Second agent\\n' > message.txt\n")

    result = _run_commit(repo, message_file)

    assert result.returncode == 0, result.stderr
    assert not message_file.exists()
    quarantine = next(repo.glob(".message.txt.commitpy-*.tmp"))
    assert quarantine.read_text(encoding="utf-8") == "Second agent\n"
    assert f"moved without deletion to {quarantine}" in result.stderr
    assert "Removed commit message file:" not in result.stdout
    assert _git(repo, "log", "-1", "--format=%s").stdout.strip() == "First agent"


def test_message_file_cannot_be_an_exact_commit_path(tmp_path):
    repo = _repo(tmp_path)
    message_file = repo / "message.txt"
    message_file.write_text("Do not commit me\n", encoding="utf-8")

    result = _run_commit(repo, message_file, "message.txt")

    assert result.returncode != 0
    assert message_file.exists()
    assert "covered by the commit pathspecs" in result.stderr
    assert _git(repo, "status", "--short").stdout == "?? message.txt\n"


def test_message_file_cannot_be_inside_an_absolute_committed_directory(tmp_path):
    repo = _repo(tmp_path)
    folder = repo / "product"
    folder.mkdir()
    (folder / "work.txt").write_text("first\n", encoding="utf-8")
    message_file = folder / "message.txt"
    message_file.write_text("Do not commit me\n", encoding="utf-8")

    result = _run_commit(repo, message_file, str(folder))

    assert result.returncode != 0
    assert message_file.exists()
    assert "covered by the commit pathspecs" in result.stderr
    assert _git(repo, "status", "--short").stdout == "?? product/\n"


def test_tracked_message_file_cannot_be_committed(tmp_path):
    repo = _repo(tmp_path)
    message_file = repo / "message.txt"
    message_file.write_text("Initial message\n", encoding="utf-8")
    _git(repo, "add", "message.txt")
    _git(repo, "commit", "--quiet", "-m", "Track the message file")
    message_file.write_text("Updated message\n", encoding="utf-8")
    (repo / "work.txt").write_text("first\n", encoding="utf-8")

    result = _run_commit(repo, message_file, "message.txt", "work.txt")

    assert result.returncode != 0
    assert message_file.read_text(encoding="utf-8") == "Updated message\n"
    assert "covered by the commit pathspecs" in result.stderr


def test_a_tracked_message_file_outside_the_pathspecs_is_never_deleted(tmp_path):
    """commit.py deletes its -F source after the commit: a tracked one
    (`-F CLAUDE.md work.txt`) would lose the file and its uncommitted edits.
    Refused before anything is staged, in the repository committed in and in
    another one (`-C <slot> -F <main tree file>`)."""
    repo = _repo(tmp_path)
    notes = repo / "NOTES.md"
    notes.write_text("committed\n", encoding="utf-8")
    _git(repo, "add", "NOTES.md")
    _git(repo, "commit", "--quiet", "-m", "Track the notes")
    notes.write_text("committed\nuncommitted edit\n", encoding="utf-8")
    (repo / "work.txt").write_text("first\n", encoding="utf-8")

    result = _run_commit(repo, notes, "work.txt")

    assert result.returncode != 0
    assert "is tracked by git" in result.stderr
    assert notes.read_text(encoding="utf-8") == "committed\nuncommitted edit\n"
    assert _git(repo, "diff", "--cached", "--name-only").stdout == ""

    other = tmp_path / "other"
    other.mkdir()
    _git(other, "init", "--quiet")
    (other / "work.txt").write_text("first\n", encoding="utf-8")
    elsewhere = run_kit("commit", "-C", str(other), "-F", str(notes), "work.txt",
                        cwd=tmp_path)
    assert elsewhere.returncode != 0
    assert "is tracked by git" in elsewhere.stderr
    assert notes.exists()


def test_a_nested_repository_is_caught_from_a_subdirectory(tmp_path):
    """check_gitlinks reads the pathspecs from the directory they were typed
    in: from `sub/`, `nested` once matched nothing at the root and the stray
    repository went in as a gitlink unchecked."""
    repo = _repo(tmp_path)
    nested = repo / "sub" / "nested"
    nested.mkdir(parents=True)
    _git(nested, "init", "--quiet")
    (nested / "x.txt").write_text("x\n", encoding="utf-8")
    _git(nested, "add", "x.txt")
    _git(nested, "commit", "--quiet", "-m", "nested")
    message_file = tmp_path / "message.txt"
    message_file.write_text("Add a nested repository\n", encoding="utf-8")

    result = _run_commit(repo / "sub", message_file, "nested")

    assert result.returncode != 0
    assert "sub/nested: recorded as a submodule" in result.stderr
    assert _git(repo, "rev-list", "--all").stdout == ""


def test_a_denied_index_lock_is_reported_at_once(monkeypatch, capsys):
    """A sandboxed run may not create index.lock at all: no contention to wait
    out, so it fails on the first try and says why."""
    denied = subprocess.CompletedProcess(
        ["git", "add"], 128, "",
        "fatal: Unable to create 'C:/r/.git/worktrees/wt1/index.lock': "
        "Permission denied\n")
    calls = []
    monkeypatch.setattr(commit, "git", lambda args, **_: calls.append(args) or denied)
    monkeypatch.setattr(commit.time, "sleep", lambda _: pytest.fail("waited"))

    assert commit.run_indexing(["add", "--", "a"]).returncode == 128

    assert len(calls) == 1
    assert "not escalated / sandboxed?" in capsys.readouterr().err


def test_a_failed_ref_lock_does_not_replay_hooks(monkeypatch):
    failure = subprocess.CompletedProcess(
        ["git", "commit"], 128, "",
        "fatal: cannot lock ref 'HEAD': Unable to create 'refs/heads/index.lock': File exists.\n")
    monkeypatch.setattr(commit, "git", lambda *args, **kwargs: failure)
    monkeypatch.setattr(commit.time, "sleep", lambda _: pytest.fail("replayed hooks"))
    assert commit.run_indexing(["commit", "--", "work"]) is failure


def test_a_held_index_lock_is_waited_out(monkeypatch, capsys):
    held = subprocess.CompletedProcess(
        ["git", "add"], 128, "",
        "fatal: Unable to create 'C:/r/.git/index.lock': File exists.\n\n"
        "Another git process seems to be running in this repository\n")
    done = subprocess.CompletedProcess(["git", "add"], 0, "", "")
    answers = [held, held, done]
    monkeypatch.setattr(commit, "git", lambda args, **_: answers.pop(0))
    monkeypatch.setattr(commit.time, "sleep", lambda _: None)
    # The deadline is latched at import, maybe long before this test runs.
    monkeypatch.setattr(commit, "_LOCK_DEADLINE", commit.time.monotonic() + 60)

    assert commit.run_indexing(["add", "--", "a"]).returncode == 0

    assert answers == []
    assert "not escalated" not in capsys.readouterr().err


def test_ignored_message_inside_directory_is_still_rejected(tmp_path):
    repo = _repo(tmp_path)
    (repo / ".gitignore").write_text("product/message.txt\n", encoding="utf-8")
    folder = repo / "product"
    folder.mkdir()
    (folder / "work.dat").write_text("first\n", encoding="utf-8")
    message_file = folder / "message.txt"
    message_file.write_text("Commit the product\n", encoding="utf-8")

    result = _run_commit(repo, message_file, "product")

    assert result.returncode != 0
    assert message_file.read_text(encoding="utf-8") == "Commit the product\n"
    assert "covered by the commit pathspecs" in result.stderr
    assert _git(repo, "status", "--short").stdout == "?? .gitignore\n?? product/\n"


def test_message_alias_cannot_evade_directory_overlap(tmp_path):
    repo = _repo(tmp_path)
    product = repo / "product"
    product.mkdir()
    message_file = product / "message.txt"
    message_file.write_text("Do not commit me\n", encoding="utf-8")
    alias = repo / "product-alias"
    try:
        alias.symlink_to(product, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"directory symlinks unavailable: {exc}")

    result = _run_commit(repo, alias / "message.txt", "product")

    assert result.returncode != 0
    assert message_file.exists()
    assert "covered by the commit pathspecs" in result.stderr


def test_invalid_utf8_replacement_is_preserved_after_success(tmp_path):
    repo = _repo(tmp_path)
    (repo / "work.txt").write_text("first\n", encoding="utf-8")
    message_file = repo / "message.txt"
    message_file.write_text("First agent\n", encoding="utf-8")
    _install_hook(repo, "pre-commit", "printf '\\377' > message.txt\n")

    result = _run_commit(repo, message_file)

    assert result.returncode == 0, result.stderr
    assert not message_file.exists()
    quarantine = next(repo.glob(".message.txt.commitpy-*.tmp"))
    assert quarantine.read_bytes() == b"\xff"
    assert f"moved without deletion to {quarantine}" in result.stderr
    assert "Traceback" not in result.stderr


def test_replacement_created_after_quarantine_is_never_deleted(
    tmp_path, monkeypatch, capsys
):
    message_file = tmp_path / "message.txt"
    expected = b"First agent\n"
    message_file.write_bytes(expected)
    with message_file.open("rb") as handle:
        identity = commit.file_identity(handle)
    real_replace = commit.os.replace

    def replace_then_recreate(source, target):
        real_replace(source, target)
        Path(source).write_bytes(b"Second agent\n")

    monkeypatch.setattr(commit.os, "replace", replace_then_recreate)

    commit.remove_committed_message_file(message_file, expected, identity)

    assert message_file.read_bytes() == b"Second agent\n"
    output = capsys.readouterr()
    assert "another file now occupies its path" in output.err
    assert "Removed commit message file:" not in output.out


# --------------------------------------------------------------- host rules

def _main(monkeypatch, tmp_path, host, *argv):
    """`commit.main(host)` in-process with `argv`; the cwd is restored."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["commit.py", *argv])
    return commit.main(host)


def test_concurrent_helper_waits_before_staging_and_keeps_other_paths(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    identity = {"admin": str(repo / ".git")}
    for path in ("first", "second", "unrelated"):
        (repo / path).write_text(path, encoding="utf-8")
    _git(repo, "add", "first", "unrelated")
    calls = []
    run = commit.run_indexing

    def observe(args, *rest, **kwargs):
        with ExitStack() as probe, monkeypatch.context() as patch:
            patch.setattr(commit, "_LOCK_DEADLINE", 0)
            assert not commit._serialize_commits(probe, identity)
        calls.append(args[0])
        return run(args, *rest, **kwargs)

    def finish_first(_delay):
        assert calls == []
        assert _git(repo, "diff", "--cached", "--name-only").stdout.splitlines() == [
            "first", "unrelated"]
        _git(repo, "commit", "-m", "First", "--", "first")
        calls.append("advance")
        holder.close()

    monkeypatch.setattr(commit, "run_indexing", observe)
    monkeypatch.setattr(commit.time, "sleep", finish_first)
    monkeypatch.setattr(commit, "_LOCK_DEADLINE", commit.time.monotonic() + commit.LOCK_WAIT_S)
    with ExitStack() as holder:
        assert commit._serialize_commits(holder, identity)
        assert _main(monkeypatch, tmp_path, commit.EMPTY, "-C", str(repo), "-m", "Second", "second") == 0
    assert calls == ["advance", "add", "commit"]
    with ExitStack() as probe:
        assert commit._serialize_commits(probe, identity)
    assert _git(repo, "log", "--format=%s").stdout.splitlines() == ["Second", "First"]
    assert _git(repo, "diff", "--cached", "--name-only").stdout.strip() == "unrelated"


def test_checkout_lock_expires_before_staging_and_does_not_block_a_slot(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    _git(repo, "commit", "--allow-empty", "-m", "Base")
    slot = tmp_path / "slot"
    _git(repo, "worktree", "add", "--detach", str(slot))
    monkeypatch.setattr(commit, "_LOCK_DEADLINE", 0)
    with ExitStack() as holder:
        assert commit._serialize_commits(holder, {"admin": str(repo / ".git")})
        for tree, expected in [(repo, 1), (slot, 0)]:
            (tree / "work").write_text("work", encoding="utf-8")
            assert _main(monkeypatch, tmp_path, commit.EMPTY, "-C", str(tree), "-m", "New", "work") == expected
    assert not _git(repo, "diff", "--cached", "--name-only").stdout
    assert _git(repo, "log", "-1", "--format=%s").stdout.strip() == "Base"
    assert _git(slot, "log", "-1", "--format=%s").stdout.strip() == "New"


@pytest.mark.skipif(os.name == "nt", reason="POSIX directory flock")
def test_admin_directory_itself_is_locked(tmp_path):
    import fcntl
    admin = tmp_path / "admin"
    admin.mkdir()
    with ExitStack() as holder:
        assert commit._serialize_commits(holder, {"admin": str(admin)})
        assert not list(admin.iterdir())
        fd = os.open(admin, os.O_RDONLY)
        holder.callback(os.close, fd)
        with pytest.raises(BlockingIOError):
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_host_refusal_precedes_checkout_wait(tmp_path, monkeypatch, capsys):
    repo = _repo(tmp_path)
    (repo / "work").write_text("work", encoding="utf-8")
    host = commit.CommitHost(checks=(lambda paths: ["exclusive operation pending"],))
    monkeypatch.setattr(commit, "_LOCK_DEADLINE", 0)
    with ExitStack() as holder:
        assert commit._serialize_commits(holder, {"admin": str(repo / ".git")})
        assert _main(monkeypatch, tmp_path, host, "-C", str(repo), "-m", "New", "work") == 1
    assert "exclusive operation pending" in capsys.readouterr().err
    assert not _git(repo, "diff", "--cached", "--name-only").stdout


def test_host_read_error_during_admission_is_not_a_lock_error(tmp_path, monkeypatch, capsys):
    repo = _repo(tmp_path)
    (repo / "work").write_text("work", encoding="utf-8")

    def broken_check(paths):
        raise PermissionError("cannot read host journal")

    host = commit.CommitHost(checks=(broken_check,))
    monkeypatch.setattr(commit, "_LOCK_DEADLINE", 0)
    with ExitStack() as holder:
        assert commit._serialize_commits(holder, {"admin": str(repo / ".git")})
        assert _main(monkeypatch, tmp_path, host, "-C", str(repo), "-m", "New", "work") == 1
    err = capsys.readouterr().err
    assert "host check failed: cannot read host journal" in err
    assert "cannot lock" not in err
    assert not _git(repo, "diff", "--cached", "--name-only").stdout


def test_host_eligibility_changes_while_waiting(tmp_path, monkeypatch, capsys):
    repo = _repo(tmp_path)
    work = repo / "work"
    work.write_text("original", encoding="utf-8")
    _git(repo, "add", "work")
    seen = []

    def check(paths):
        seen.append(work.read_text(encoding="utf-8"))
        return ["temporary mutation"] if seen[-1] == "temporary" else []

    def mutate(_delay):
        assert seen == ["original"]
        work.write_text("temporary", encoding="utf-8")
        holder.close()

    host = commit.CommitHost(checks=(check,))
    monkeypatch.setattr(commit.time, "sleep", mutate)
    monkeypatch.setattr(commit, "_LOCK_DEADLINE", commit.time.monotonic() + commit.LOCK_WAIT_S)
    with ExitStack() as holder:
        assert commit._serialize_commits(holder, {"admin": str(repo / ".git")})
        assert _main(monkeypatch, tmp_path, host, "-C", str(repo), "-m", "New", "work") == 1
    assert seen == ["original", "temporary"]
    assert "temporary mutation" in capsys.readouterr().err
    assert _git(repo, "show", ":work").stdout == "original"


def test_checkout_lock_permission_error_is_not_contention(tmp_path, monkeypatch, capsys):
    repo = _repo(tmp_path)
    (repo / "work").write_text("work", encoding="utf-8")

    def denied(stream, *, strict):
        assert strict
        raise PermissionError("denied by host")

    monkeypatch.setattr(commit, "_try_lock_fd", denied)
    monkeypatch.setattr(commit.time, "sleep", lambda _: pytest.fail("waited"))
    assert _main(monkeypatch, tmp_path, commit.EMPTY, "-C", str(repo), "-m", "New", "work") == 1
    error = capsys.readouterr().err
    assert "denied by host" in error
    assert "not escalated / sandboxed?" in error
    assert not _git(repo, "diff", "--cached", "--name-only").stdout


def test_message_becoming_tracked_while_waiting_is_refused(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    message = repo / "message"
    message.write_text("Keep me", encoding="utf-8")
    (repo / "work").write_text("work", encoding="utf-8")

    def track(_delay):
        _git(repo, "add", "message")
        holder.close()

    monkeypatch.setattr(commit.time, "sleep", track)
    monkeypatch.setattr(commit, "_LOCK_DEADLINE", commit.time.monotonic() + commit.LOCK_WAIT_S)
    with ExitStack() as holder:
        assert commit._serialize_commits(holder, {"admin": str(repo / ".git")})
        assert _main(monkeypatch, tmp_path, commit.EMPTY, "-C", str(repo), "-F", str(message), "work") == 1
    assert message.read_text(encoding="utf-8") == "Keep me"
    assert _git(repo, "diff", "--cached", "--name-only").stdout.splitlines() == ["message"]


def test_message_staged_by_post_commit_hook_is_preserved(tmp_path):
    repo = _repo(tmp_path)
    message = repo / "message"
    message.write_text("Keep me", encoding="utf-8")
    (repo / "work.txt").write_text("work", encoding="utf-8")
    _install_hook(repo, "post-commit", "git add message\n")
    result = _run_commit(repo, message)
    assert result.returncode == 0, result.stderr
    assert "now tracked" in result.stderr
    assert message.read_text(encoding="utf-8") == "Keep me"


def test_post_commit_hook_moves_message_directory(tmp_path):
    repo = _repo(tmp_path)
    message = repo / "scratch" / "message"
    message.parent.mkdir()
    message.write_text("Keep me", encoding="utf-8")
    (repo / "work.txt").write_text("work", encoding="utf-8")
    _install_hook(repo, "post-commit", "mv scratch moved\n")
    result = _run_commit(repo, message)
    assert result.returncode == 0, result.stderr
    assert "Skipping cleanup" in result.stderr
    assert (repo / "moved" / "message").read_text(encoding="utf-8") == "Keep me"


def test_indeterminate_tracking_after_commit_skips_cleanup(tmp_path, monkeypatch, capsys):
    repo = _repo(tmp_path)
    message = repo / "message"
    message.write_text("Keep me", encoding="utf-8")
    (repo / "work").write_text("work", encoding="utf-8")
    _install_hook(repo, "post-commit", "git add message\n")
    git = commit.git
    committed = False

    def broken_index(args, **kwargs):
        nonlocal committed
        if committed and args[0] == "ls-files":
            return subprocess.CompletedProcess(args, 128, "", "bad index")
        result = git(args, **kwargs)
        if args[0] == "commit":
            committed = True
        return result

    monkeypatch.setattr(commit, "git", broken_index)
    assert _main(monkeypatch, tmp_path, commit.EMPTY, "-C", str(repo), "-F", str(message), "work") == 0
    assert "bad index" in capsys.readouterr().err
    assert message.read_text(encoding="utf-8") == "Keep me"
    assert _git(repo, "diff", "--cached", "--name-only").stdout.strip() == "message"


def test_a_host_blocks_its_names_and_the_empty_host_none(tmp_path, monkeypatch, capsys):
    repo = _repo(tmp_path)
    (repo / "stop").write_text("", encoding="utf-8")
    host = commit.CommitHost(blocked_names=frozenset({"stop"}))
    assert _main(monkeypatch, tmp_path, host, "-C", str(repo), "-m", "x", "stop") == 1
    assert "refusing to commit sentinel file(s): stop" in capsys.readouterr().err
    assert _git(repo, "rev-list", "--all").stdout == ""
    assert _main(monkeypatch, tmp_path, commit.EMPTY, "-C", str(repo), "-m", "x", "stop") == 0


def test_a_host_check_is_asked_before_staging_and_before_committing(
        tmp_path, monkeypatch, capsys):
    repo = _repo(tmp_path)
    (repo / "work.txt").write_text("first\n", encoding="utf-8")
    asked = []

    def check(paths):
        asked.append((list(paths), Path.cwd().resolve()))
        return ["held by the host"] if len(asked) == 2 else []

    host = commit.CommitHost(checks=(check,))
    assert _main(monkeypatch, tmp_path, host, "-C", str(repo), "-m", "x", "work.txt") == 1
    assert asked == [(["work.txt"], repo.resolve())] * 2
    err = capsys.readouterr().err
    assert "error: held by the host" in err and "the paths stay staged" in err
    assert _git(repo, "rev-list", "--all").stdout == ""


def test_the_cwd_help_is_the_host_s():
    host = commit.CommitHost(cwd_help="commit in a pool slot")
    assert "commit in a pool slot" in commit.build_parser(host).format_help()


def test_the_parser_takes_exactly_the_option_table():
    """`OPTION_FLAGS` is what a command-line judge allows; a parser option
    missing from it would be a flag the judge refuses or never sees."""
    parser = commit.build_parser(commit.EMPTY)
    spelled = {flag for action in parser._actions for flag in action.option_strings}
    assert spelled - {"-h", "--help"} == {
        flag for flags in commit.OPTION_FLAGS.values() for flag in flags}
