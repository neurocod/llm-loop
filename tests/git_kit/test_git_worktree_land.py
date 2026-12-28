"""`land` and the push policy: what reaches the main checkout, its gate, and how
the main checkout's submodule follows a landed gitlink.

The repositories are `pool_support.repos`.
"""

import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from llm_agents.git import worktree

from pool_support import (
    bump_in_main, bump_in_slot, bump_main_with, command, commit_file, ignore_in_slot_clone,
    land, run)


def test_push_main_branch_preserves_job_creation_failure(repos, monkeypatch, capsys):
    from llm_loop import procend
    main, _, _ = repos

    def refused(*args, **kwargs):
        raise OSError("job ownership unavailable")

    monkeypatch.setattr(procend, "start_tree", refused)
    assert not worktree.push_main_branch()
    warning = capsys.readouterr().err
    assert "git push origin main could not start" in warning
    assert str(main) in warning and "job ownership unavailable" in warning
    assert "timed out" not in warning


@pytest.mark.parametrize("operation", ["init", "update", "main", "main_unchanged"])
@pytest.mark.parametrize("damage", ["missing", "modified", "untracked"])
def test_matching_gitlink_preserves_local_changes_and_missing_files(repos, capsys, operation, damage):
    main, slot, base = repos
    target = main if operation.startswith("main") else slot
    tracked = target / "sub" / "a.txt"
    if damage == "missing":
        tracked.unlink()
    elif damage == "modified":
        tracked.write_text("keep user edits", encoding="utf-8")
    precious = target / "sub" / "mine.txt"
    precious.write_text("keep user files", encoding="utf-8")
    admin = worktree.initialization_repository(target, "sub")
    assert run(target / "sub", "rev-parse", "HEAD") == base

    def attempt(strict):
        if operation == "init":
            worktree.init_missing_submodules(worktree.find_slot("wt2"), strict=strict)
        elif operation == "update":
            worktree.update_submodules(worktree.find_slot("wt2"), ["sub"], strict=strict)
        else:
            old = run(main, "rev-parse", "HEAD") if operation == "main_unchanged" else None
            worktree.sync_main_submodules(old, worktree.find_slot("wt2"))

    attempt(False)
    output = capsys.readouterr()
    diagnostic = output.out + output.err
    reason = "has missing tracked files" if damage == "missing" else "has local changes; left as is"
    assert "sub" in diagnostic and reason in diagnostic
    assert "may be incomplete" not in diagnostic
    assert "Remove-Item" not in diagnostic and "rm -rf" not in diagnostic
    assert str(admin) not in diagnostic
    if damage == "missing":
        assert "restore --" in diagnostic and ":(literal)a.txt" in diagnostic
        assert "checkout -- ." not in diagnostic
    elif operation.startswith("main"):
        assert not output.err
    if not operation.startswith("main"):
        with pytest.raises(worktree.Fail, match=reason) as refused:
            attempt(True)
        assert "Remove-Item" not in str(refused.value) and "rm -rf" not in str(refused.value)
        assert str(admin) not in str(refused.value)
        if damage != "missing":
            assert "Commit/stash" in str(refused.value)
    assert precious.read_text(encoding="utf-8") == "keep user files"
    if damage == "missing":
        assert not tracked.exists()
    elif damage == "modified":
        assert tracked.read_text(encoding="utf-8") == "keep user edits"
    else:
        assert tracked.read_text(encoding="utf-8") == "one"
    assert run(target / "sub", "rev-parse", "HEAD") == base


def test_unreadable_checkout_status_preserves_repository_metadata(repos, monkeypatch, capsys):
    main, slot, base = repos
    real = worktree.git

    def unreadable(args, **kwargs):
        if args[:2] == ["status", "--porcelain"] and kwargs.get("cwd") == main / "sub":
            return subprocess.CompletedProcess(args, 128, "", "cannot read index")
        return real(args, **kwargs)

    monkeypatch.setattr(worktree, "git", unreadable)
    worktree.sync_main_submodules(None, worktree.find_slot("wt2"))
    warning = capsys.readouterr().err
    assert "sub: checkout status cannot be read" in warning
    assert "inspect and back up" in warning
    assert "Remove-Item" not in warning and "rm -rf" not in warning
    assert str(worktree.initialization_repository(main, "sub")) not in warning
    assert run(main / "sub", "rev-parse", "HEAD") == base


def test_partial_init_check_accepts_unabsorbed_submodule(repos):
    main, slot, base = repos
    run(slot, "submodule", "deinit", "-f", "--", "sub")
    run(slot, "clone", "-q", str(main / "sub"), "sub")
    assert (slot / "sub" / ".git").is_dir()
    worktree.init_missing_submodules(worktree.find_slot("wt2"))
    assert run(slot / "sub", "rev-parse", "HEAD") == base


@pytest.mark.parametrize("deletion", ["unstaged", "staged", "both"])
def test_restore_advice_only_restores_deleted_paths(repos, deletion):
    import shlex
    main, slot, _ = repos
    repo = main / "sub"
    names = ["gone [x].txt"] + (["second gone.txt"] if deletion == "both" else [])
    for name in [*names, "edited.txt", "gone x.txt"]:
        commit_file(repo, name, "original")
    run(main, "add", "sub")
    run(main, "commit", "-qm", "record files")
    (repo / "edited.txt").write_text("keep my edit", encoding="utf-8")
    (repo / "gone x.txt").write_text("keep wildcard neighbour", encoding="utf-8")
    for index, name in enumerate(names):
        if deletion == "staged" or index == 1:
            run(repo, "rm", "--", ":(literal)" + name)
        else:
            (repo / name).unlink()
    with pytest.raises(worktree.Fail, match="has missing tracked files") as refused:
        worktree.require_clean_checkout(main, "sub")
    advice = str(refused.value).split("to restore only those files yourself: ", 1)[1]
    assert "edited.txt" not in advice and "gone x.txt" not in advice
    assert "-- ." not in advice
    if deletion != "staged":
        assert "unstaged deletions:" in advice
    if deletion != "unstaged":
        assert "staged deletions:" in advice and "--staged --worktree" in advice
    for suggestion in advice.split("; "):
        argv = shlex.split(suggestion.split(": ", 1)[1])
        subprocess.run(argv, cwd=main, check=True, capture_output=True)
    for name in names:
        assert (repo / name).read_text(encoding="utf-8") == "original"
    assert (repo / "edited.txt").read_text(encoding="utf-8") == "keep my edit"
    assert (repo / "gone x.txt").read_text(encoding="utf-8") == "keep wildcard neighbour"
    assert not run(repo, "diff", "--cached", "--name-only")


@pytest.mark.parametrize("detached", [False, True])
def test_main_sync_preserves_ignored_file_collision(repos, capsys, detached):
    main, slot, base = repos
    repo = main / "sub"
    if detached:
        run(repo, "checkout", "-q", "--detach", base)
    admin = Path(run(repo, "rev-parse", "--absolute-git-dir"))
    (admin / "info").mkdir(exist_ok=True)
    (admin / "info" / "exclude").write_text("cfg.local\n", encoding="utf-8")
    (repo / "cfg.local").write_text("keep local", encoding="utf-8")
    commit_file(slot / "sub", "cfg.local", "incoming tracked file")
    run(slot, "add", "sub")
    run(slot, "commit", "-qm", "record incoming file")
    land()
    assert (repo / "cfg.local").read_text(encoding="utf-8") == "keep local"
    assert run(repo, "rev-parse", "HEAD") == base
    warning = capsys.readouterr().err
    assert "sub" in warning and "failed" in warning and "cfg.local" in warning


@pytest.mark.parametrize("dirty", ["modified", "untracked"])
def test_equalize_checks_dirty_matching_submodule_before_reset(repos, monkeypatch, dirty):
    main, slot, _ = repos
    before = run(slot, "rev-parse", "HEAD")
    commit_file(main, "next.txt", "main advanced")
    name = "a.txt" if dirty == "modified" else "build-output.txt"
    (slot / "sub" / name).write_text("keep local", encoding="utf-8")
    calls = []
    monkeypatch.setattr(worktree, "share_dirs", lambda *a, **k: calls.append("share"))
    monkeypatch.setattr(worktree, "HOST", worktree.PoolHost(install=lambda *a: calls.append("install")))
    assert worktree.slot_state(worktree.find_slot("wt2")).clean
    with pytest.raises(worktree.Fail, match="has local changes; left as is"):
        command("equalize", "wt2", "--no-push")
    assert run(slot, "rev-parse", "HEAD") == before
    assert not (slot / "next.txt").exists() and not calls
    assert (slot / "sub" / name).read_text(encoding="utf-8") == "keep local"
    if dirty == "modified":
        run(slot / "sub", "restore", "--", name)
    else:
        (slot / "sub" / name).unlink()
    assert command("equalize", "wt2", "--no-push") == 0
    assert calls == ["share", "install"]


@pytest.mark.parametrize("at", ["main_gitlink", "slot_gitlink"])
def test_reset_checks_dirty_submodule_against_main_gitlink_before_reset(repos, at):
    """The slot is behind a main branch that bumped `sub`; its dirty clone
    stands on the main branch's new gitlink (moved by hand) or on the slot's
    own. Either way `update_submodules` would refuse it after the reset, so
    the refusal has to come before it: no half-done equalize."""
    main, slot, base = repos
    landed = bump_in_main(main)
    before = run(slot, "rev-parse", "HEAD")
    if at == "main_gitlink":
        run(slot / "sub", "fetch", "-q", str(main / "sub"), landed)
        run(slot / "sub", "checkout", "-q", "--detach", landed)
    head = run(slot / "sub", "rev-parse", "HEAD")
    (slot / "sub" / "a.txt").write_text("keep local", encoding="utf-8")
    with pytest.raises(worktree.Fail, match="has local changes; left as is"):
        worktree.reset_to_main_branch(worktree.find_slot("wt2"), install=False)
    assert run(slot, "rev-parse", "HEAD") == before
    assert run(slot / "sub", "rev-parse", "HEAD") == head
    assert (slot / "sub" / "a.txt").read_text(encoding="utf-8") == "keep local"


def refused_before_reset(slot, match):
    """`reset_to_main_branch` refuses with `match`, the slot's branch and its
    clone both left where they stood: no half-done equalize."""
    before, head = run(slot, "rev-parse", "HEAD"), run(slot / "sub", "rev-parse", "HEAD")
    with pytest.raises(worktree.Fail, match=match) as refused:
        worktree.reset_to_main_branch(worktree.find_slot("wt2"), install=False)
    assert "is not reset" in str(refused.value)
    assert run(slot, "rev-parse", "HEAD") == before
    assert run(slot / "sub", "rev-parse", "HEAD") == head
    assert run(slot, "status", "--porcelain") == ""
    return str(refused.value)


@pytest.mark.parametrize("way", ["back", "sideways"])
def test_reset_refuses_a_gitlink_the_main_branch_moves_back_before_reset(repos, way):
    """The slot's clean clone stands on its own recorded gitlink, which the
    main branch does not have (a bump not landed, or one the main branch
    reverted): following the main branch's gitlink would strand its commit."""
    main, slot, base = repos
    if way == "sideways":
        run(slot / "sub", "checkout", "-q", "--orphan", "side")
        commit_file(slot / "sub", "s.txt", "side")
        run(slot, "add", "sub")
        run(slot, "commit", "-q", "-m", "move sub sideways")
    else:
        bump_in_slot(slot)
    commit_file(main, "next.txt", "main advanced")
    refused_before_reset(slot, "carries 1 commit" if way == "back" else "diverged from the gitlink")


def test_reset_refuses_a_gitlink_nobody_can_give_before_reset(repos):
    main, slot, base = repos
    missing = "1234567890" * 4
    run(main, "update-index", "--cacheinfo", f"160000,{missing},sub")
    run(main, "commit", "-q", "-m", "record a commit nobody has")
    refused_before_reset(slot, "is not in its clone, and origin does not give it either")


# (the file the main branch's gitlink adds, the ignored file the slot's clone holds)
@pytest.mark.parametrize("incoming, local", [
    ("cfg.local", "cfg.local"),          # the same path
    ("cfg/inner.txt", "cfg/inner.txt"),  # the same path in a folder neither tracks
    ("cfg/inner.txt", "cfg"),            # a file where the folder comes
    ("cfg", "cfg/inner.txt"),            # a folder holding a file where the file comes
], ids=["file", "file_in_folder", "file_for_folder", "folder_for_file"])
def test_reset_refuses_an_ignored_file_in_the_gitlinks_way_before_reset(repos, incoming, local):
    """The main branch's gitlink adds a tracked file where the slot's clone
    holds an ignored one: `check_out_gitlink` refuses to overwrite it, so the
    refusal has to come before the reset, and the file is kept."""
    main, slot, _ = repos
    bump_main_with(main, incoming)
    ignore_in_slot_clone(slot, "cfg.local", "cfg")
    kept = slot / "sub" / local
    kept.parent.mkdir(parents=True, exist_ok=True)
    kept.write_text("keep local", encoding="utf-8")
    message = refused_before_reset(slot, "holds as ignored local file")
    assert f"tracks {min(incoming, local, key=len)}," in message   # the shorter path is in the way
    assert kept.read_text(encoding="utf-8") == "keep local"


@pytest.mark.parametrize("shape", ["beside", "empty_folder"])
def test_reset_follows_a_gitlink_past_an_ignored_file_out_of_its_way(repos, shape):
    """No collision, so the reset and the move both happen: an ignored file
    beside the one the gitlink adds, in the same folder; an empty folder
    where the gitlink adds a file (git replaces it, nothing is lost)."""
    main, slot, _ = repos
    landed = bump_main_with(main, "cfg/inner.txt" if shape == "beside" else "cfg")
    (slot / "sub" / "cfg").mkdir()
    if shape == "beside":
        ignore_in_slot_clone(slot, "cfg/other.txt")
        (slot / "sub" / "cfg" / "other.txt").write_text("keep local", encoding="utf-8")
    worktree.reset_to_main_branch(worktree.find_slot("wt2"), install=False)
    assert run(slot, "rev-parse", "HEAD") == run(main, "rev-parse", "HEAD")
    assert run(slot / "sub", "rev-parse", "HEAD") == landed
    if shape == "beside":
        assert (slot / "sub" / "cfg" / "other.txt").read_text(encoding="utf-8") == "keep local"
    else:
        assert (slot / "sub" / "cfg").read_text(encoding="utf-8") == "incoming"


@pytest.mark.parametrize("before, after", [
    ("cfg.txt", "Cfg.txt"),    # a tracked file renamed by case only
    ("cfg/x.txt", "CFG"),      # a tracked folder replaced by a file of another case
], ids=["file_case", "folder_case"])
def test_reset_follows_a_gitlink_that_changes_a_tracked_paths_case(repos, before, after):
    """On a case-folding clone (`core.ignorecase`) the path the gitlink adds
    names HEAD's own tracked file or folder, not an ignored one: git's
    checkout accepts it, so `ignored_file_collisions` must not refuse."""
    main, slot, _ = repos
    probe = slot / "sub" / "Case-Probe.txt"
    probe.write_text("", encoding="utf-8")
    folding = (slot / "sub" / "case-probe.txt").exists()
    probe.unlink()
    if not folding:
        pytest.skip("case-sensitive filesystem: `Cfg` and `cfg` are two paths, nothing to fold")
    assert run(slot / "sub", "config", "--bool", "core.ignorecase") == "true"
    bump_main_with(main, before)
    worktree.reset_to_main_branch(worktree.find_slot("wt2"), install=False)
    sub = main / "sub"
    run(sub, "rm", "-q", "-r", before.split("/")[0])
    landed = commit_file(sub, after, "renamed")
    run(main, "add", "sub")
    run(main, "commit", "-q", "-m", f"bump sub: {before} -> {after}")
    worktree.reset_to_main_branch(worktree.find_slot("wt2"), install=False)
    assert run(slot, "rev-parse", "HEAD") == run(main, "rev-parse", "HEAD")
    assert run(slot / "sub", "rev-parse", "HEAD") == landed
    assert sorted(run(slot / "sub", "ls-files").splitlines()) == sorted(["a.txt", after])


def posix_shell():
    """sh off Windows; Git for Windows' bash on it (never System32's WSL
    launcher), or None when that install has none."""
    if os.name != "nt":
        return "/bin/sh"
    bash = Path(run(Path.cwd(), "--exec-path")).parents[2] / "bin" / "bash.exe"
    return str(bash) if bash.is_file() else None


def shell_executable(shell):
    """The executable of `shell` ("PowerShell" or "sh"), or a skip that says
    which one is missing -- a pin that silently checks one shell of two reads
    green for both."""
    import shutil
    if shell == "PowerShell":
        executable = (shutil.which("powershell") or shutil.which("pwsh")) if os.name == "nt" else None
    else:
        executable = posix_shell()
    if executable is None:
        pytest.skip(f"no {shell} here to paste the advice into")
    return executable


# One name per character `shell_quotings` keeps out of the shared double
# quote, plus two it lets in; a backslash cannot be in a Windows file name, so
# those are pinned by `test_shell_quotings_round_trip_through_both_shells`.
_ADVICE_NAMES = ["it's gone.txt", "cost $HOME.txt", "tick `x`.txt", "bang!.txt",
                 "\u201ccurly\u201d name.txt", "\u201elow\u201c name.txt", "\u2018single\u2019 name.txt"]


@pytest.mark.parametrize("shell", ["PowerShell", "sh"])
@pytest.mark.parametrize("name", _ADVICE_NAMES)
def test_restore_advice_reads_the_same_in_both_shells(repos, name, shell):
    """Pasted into PowerShell or Git Bash, the advice restores the file whose
    name a PowerShell-only quoting (`''`) or a shared double quote (`$`,
    backtick, `!`, typographic double quotes) would corrupt in the other shell."""
    executable = shell_executable(shell)
    main, _, _ = repos
    repo = main / "sub"
    commit_file(repo, name, "original")
    run(main, "add", "sub")
    run(main, "commit", "-qm", "record file")
    (repo / name).unlink()
    with pytest.raises(worktree.Fail, match="has missing tracked files") as refused:
        worktree.require_clean_checkout(main, "sub")
    advice = str(refused.value).split("to restore only those files yourself: ", 1)[1]
    suggestions = dict(item.split(": ", 1) for item in advice.split("; "))
    line = suggestions.get(f"unstaged deletions ({'PowerShell' if shell == 'PowerShell' else 'Git Bash'})",
                           suggestions.get("unstaged deletions"))
    argv = ([executable, "-NoProfile", "-Command", line] if shell == "PowerShell"
            else [executable, "-c", line])
    ran = subprocess.run(argv, cwd=main, capture_output=True, text=True)
    assert (repo / name).is_file(), f"{shell}: {line}\n{ran.stdout}{ran.stderr}"
    assert (repo / name).read_text(encoding="utf-8") == "original", shell
    if os.name == "nt":
        # One form when it reads the same in both shells, else one per shell.
        shared = not any(char in name for char in "$`!\u201c\u201d\u201e")
        assert list(suggestions) == (["unstaged deletions"] if shared else
                                     ["unstaged deletions (PowerShell)", "unstaged deletions (Git Bash)"])


_ECHO = "import json, sys; print(json.dumps(sys.argv[1:]))"


@pytest.mark.parametrize("shell", ["PowerShell", "sh"])
@pytest.mark.parametrize("value", [*(name[:-4] for name in _ADVICE_NAMES),
                                   "two \\\\ back", "trailing \\", "C:\\a b\\sub"])
def test_shell_quotings_round_trip_through_both_shells(value, shell):
    """Every form `shell_quotings` offers a shell reaches a program there as
    the value itself: what the restore advice relies on, for the characters
    no Windows file name can hold too. sh reads the line on stdin, the way a
    paste arrives: on its command line MSYS's own argument parsing (it folds
    `\\\\`) would be under test instead. PowerShell takes it as `-Command`,
    since 5.1 decodes stdin in the OEM code page (typographic quotes lost)."""
    import shlex
    executable = shell_executable(shell)
    if shell == "PowerShell" and value.endswith("\\") and Path(executable).stem.lower() == "powershell":
        # 5.1 hands `'x \'` to a native program as `"x \"`, whose C runtime
        # reads `\"` as a quote; pwsh 7.3+ escapes it. Unreachable from the
        # advice: no Windows path or file name ends with a backslash.
        pytest.xfail("Windows PowerShell 5.1 cannot pass a trailing backslash in a spaced argument")
    forms = dict(worktree.shell_quotings([value]))
    label = " (PowerShell)" if shell == "PowerShell" else " (Git Bash)"
    quoted = forms.get(label, forms.get(""))
    assert quoted is not None, forms
    if shell == "PowerShell":
        line = f"& '{sys.executable}' -c '{_ECHO}' {quoted[0]}"
        ran = subprocess.run([executable, "-NoProfile", "-NonInteractive", "-Command", line],
                             capture_output=True, text=True)
    else:
        line = f"{shlex.quote(Path(sys.executable).as_posix())} -c {shlex.quote(_ECHO)} {quoted[0]}"
        ran = subprocess.run([executable, "-s"], input=line + "\n", capture_output=True, text=True,
                             encoding="utf-8")
    assert ran.returncode == 0, f"{shell}: {line}\n{ran.stdout}{ran.stderr}"
    assert json.loads(ran.stdout) == [value], f"{shell}: {line}"


def test_a_fast_forward_gitlink_bump_moves_the_main_submodule(repos, capsys):
    main, slot, base = repos
    new = bump_in_slot(slot)
    land()
    assert run(main / "sub", "rev-parse", "HEAD") == new
    assert run(main, "status", "--porcelain") == ""
    assert "warning" not in capsys.readouterr().err


def test_a_diverged_main_submodule_is_left_alone_with_the_command(repos, capsys):
    main, slot, base = repos
    # Another session's unrecorded work in the main checkout's submodule.
    theirs = commit_file(main / "sub", "b.txt", "theirs")
    new = bump_in_slot(slot)
    land()
    assert run(main / "sub", "rev-parse", "HEAD") == theirs
    err = capsys.readouterr().err
    assert "warning: sub" in err and "HEAD has diverged from the new gitlink" in err
    # `submodule add` leaves the clone on its branch, so the command keeps it there.
    assert f'git -C "{main / "sub"}" merge --ff-only --no-overwrite-ignore {new}' in err


def test_a_head_on_an_intermediate_ancestor_moves_to_the_new_gitlink(repos, capsys):
    main, slot, base = repos
    mid = commit_file(slot / "sub", "m.txt", "mid")
    new = bump_in_slot(slot)
    run(main / "sub", "fetch", "-q", str(slot / "sub"), mid)
    run(main / "sub", "checkout", "-q", "--detach", mid)
    land()
    assert run(main / "sub", "rev-parse", "HEAD") == new
    assert subprocess.run(["git", "symbolic-ref", "-q", "HEAD"], cwd=main / "sub").returncode != 0
    assert "warning" not in capsys.readouterr().err


def test_a_head_ahead_of_the_new_gitlink_stays(repos, capsys):
    main, slot, base = repos
    new = bump_in_slot(slot)
    run(main / "sub", "fetch", "-q", str(slot / "sub"), new)
    run(main / "sub", "checkout", "-q", "--detach", new)
    ahead = commit_file(main / "sub", "c.txt", "ahead")
    land()
    assert run(main / "sub", "rev-parse", "HEAD") == ahead
    assert "ahead of the new gitlink" in capsys.readouterr().err


def test_a_gitlink_moved_sideways_is_not_followed_from_the_old_gitlink(repos, capsys):
    main, slot, base = repos
    # An unrelated history: following it would strand `base` in the reflog.
    run(slot / "sub", "checkout", "-q", "--orphan", "side")
    new = commit_file(slot / "sub", "s.txt", "side")
    run(slot, "add", "sub")
    run(slot, "commit", "-q", "-m", "move sub sideways")
    land()
    assert run(main / "sub", "rev-parse", "HEAD") == base
    err = capsys.readouterr().err
    assert "back or sideways" in err and new[:9] in err


def test_a_head_on_a_branch_moves_with_the_branch(repos, capsys):
    main, slot, base = repos
    run(main / "sub", "checkout", "-q", "-B", "main")
    new = bump_in_slot(slot)
    land()
    assert run(main / "sub", "symbolic-ref", "HEAD") == "refs/heads/main"
    assert run(main / "sub", "rev-parse", "main") == new
    assert "warning" not in capsys.readouterr().err


def test_a_moved_nested_gitlink_is_named(repos, tmp_path, capsys):
    main, slot, base = repos
    inner = tmp_path / "inner"
    inner.mkdir()
    run(inner, "init", "-q")
    commit_file(inner, "i.txt", "one")
    run(slot / "sub", "submodule", "add", "-q", str(inner), "inner")
    run(slot / "sub", "commit", "-q", "-m", "add inner")
    with_inner = run(slot / "sub", "rev-parse", "HEAD")
    run(main / "sub", "fetch", "-q", str(slot / "sub"), with_inner)
    run(main / "sub", "checkout", "-q", "--detach", with_inner)
    run(main / "sub", "submodule", "update", "-q", "--init", "--", "inner")
    commit_file(inner, "i.txt", "two")
    run(slot / "sub" / "inner", "pull", "-q", "origin", "main")
    run(slot / "sub", "add", "inner")
    run(slot / "sub", "commit", "-q", "-m", "bump inner")
    new = run(slot / "sub", "rev-parse", "HEAD")
    run(slot, "add", "sub")
    run(slot, "commit", "-q", "-m", "bump sub")
    land()
    assert run(main / "sub", "rev-parse", "HEAD") == new
    assert "sub/inner (a nested submodule)" in capsys.readouterr().err


def test_a_failing_sync_still_releases_the_slot_and_pushes(repos, monkeypatch, capsys):
    main, slot, base = repos
    bump_in_slot(slot)
    run(main, "worktree", "lock", "--reason", "claimed", str(slot))
    pushed = []
    monkeypatch.setattr(worktree, "HOST", worktree.PoolHost(push_by_default=True))
    monkeypatch.setattr(worktree, "push_main_branch", lambda: pushed.append(True) or True)

    def broken(old_main, pool_slot):
        raise worktree.Fail("sync exploded")

    monkeypatch.setattr(worktree, "sync_main_submodules", broken)
    assert command("land", "wt2") == 0
    assert pushed == [True]
    assert "locked" not in run(main, "worktree", "list", "--porcelain")
    assert "sync exploded" in capsys.readouterr().err


def test_the_empty_host_lands_into_main_and_pushes_only_when_asked(repos, monkeypatch, capsys):
    """A stranger's first `land` must not publish anything: the empty host
    lands into `main` and pushes only on `--push`, to `origin`."""
    main, slot, base = repos
    assert (worktree.EMPTY.main_branch, worktree.EMPTY.remote) == ("main", "origin")
    pushed = []
    monkeypatch.setattr(worktree, "push_main_branch", lambda: pushed.append(True) or True)
    commit_file(slot, "one.txt", "first")
    assert command("land", "wt2") == 0
    assert pushed == []
    assert run(main, "rev-parse", "main") == run(slot, "rev-parse", "HEAD")
    out = capsys.readouterr().out
    assert "main -> " in out
    assert "push skipped (this pool does not push by default; --push pushes main to origin)" in out
    commit_file(slot, "two.txt", "second")
    assert command("land", "wt2", "--push") == 0
    assert pushed == [True]
    with pytest.raises(worktree.Fail, match="both --push and --no-push"):
        command("land", "wt2", "--push", "--no-push")


def test_a_pushing_host_pushes_its_branch_to_its_remote(repos, monkeypatch, capsys):
    main, slot, base = repos
    calls = []
    real = worktree.git

    def recording(args, **kwargs):
        if args[0] == "push":
            calls.append(args)
            return subprocess.CompletedProcess(args, 0, "", "")
        return real(args, **kwargs)

    monkeypatch.setattr(worktree, "git", recording)
    monkeypatch.setattr(worktree, "HOST", worktree.PoolHost(
        main_branch="main", remote="upstream", push_by_default=True))
    commit_file(slot, "one.txt", "first")
    assert command("land", "wt2") == 0
    assert calls == [["push", "upstream", "main"]]
    assert "pushed main to upstream" in capsys.readouterr().out
    commit_file(slot, "two.txt", "second")
    assert command("land", "wt2", "--no-push") == 0
    assert len(calls) == 1
    assert "push skipped (--no-push)" in capsys.readouterr().out


def test_main_refuses_both_push_flags_before_landing(repos):
    main, slot, _ = repos
    before = run(main, "rev-parse", "main")
    pending = commit_file(slot, "pending.txt", "unlanded")
    assert pending != before
    run(main, "worktree", "lock", "--reason", "claimed", str(slot))
    shown = subprocess.run(
        [sys.executable, "-c",
         "import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); "
         "from llm_agents.git import worktree; root = Path(sys.argv[2]); "
         "worktree.main_dir = lambda: root; "
         "sys.argv = ['worktree', 'land', 'wt2', '--push', '--no-push']; "
         "sys.exit(worktree.main())",
         str(Path(worktree.__file__).resolve().parents[2]), str(main)],
        cwd=main, capture_output=True, text=True)
    assert shown.returncode == 1, shown.stderr
    assert "both --push and --no-push" in shown.stderr
    assert run(main, "rev-parse", "main") == before
    assert run(slot, "rev-parse", "HEAD") == pending
    assert "locked claimed" in run(main, "worktree", "list", "--porcelain")


@pytest.mark.parametrize("push_by_default", [False, True])
@pytest.mark.parametrize("flag", [None, "--push", "--no-push"])
@pytest.mark.parametrize("operation", ["equalize", "new"])
def test_slot_preparation_obeys_the_push_policy(repos, monkeypatch, push_by_default, flag, operation):
    main, slot, _ = repos
    monkeypatch.setattr(worktree, "HOST", worktree.PoolHost(push_by_default=push_by_default))
    monkeypatch.setattr(worktree, "is_permitted", lambda path: True)
    pushed = []
    monkeypatch.setattr(worktree, "push_main_branch", lambda: pushed.append(True) or True)
    argv = [operation, "wt2" if operation == "equalize" else "3", "--no-install"]
    if flag:
        argv.append(flag)
    assert command(*argv) == 0
    expected = flag == "--push" or (push_by_default and flag != "--no-push")
    assert pushed == ([True] if expected else [])


@pytest.mark.parametrize("push_by_default", [False, True])
def test_create_hook_obeys_the_host_push_default(repos, monkeypatch, push_by_default):
    main, slot, _ = repos
    monkeypatch.setattr(worktree, "HOST", worktree.PoolHost(push_by_default=push_by_default))
    monkeypatch.setattr(worktree, "is_permitted", lambda path: True)
    monkeypatch.setattr(worktree.sys, "stdin", io.StringIO('{"name": "wt2"}'))
    printed = io.StringIO()
    monkeypatch.setattr(worktree.sys, "__stdout__", printed)
    pushed = []
    monkeypatch.setattr(worktree, "push_main_branch", lambda: pushed.append(True) or True)
    assert command("hook-create") == 0
    assert printed.getvalue().strip() == str(slot)
    assert pushed == ([True] if push_by_default else [])


# ------------------------------------------------------------- landing gate

def gated_host(gate, **extra):
    return worktree.PoolHost(landing_gate=gate, **extra)


def landing_log(main):
    path = main / ".git" / worktree.LANDING_LOG
    return path.read_text(encoding="utf-8") if path.exists() else ""


def test_a_green_gate_judges_the_slot_tree_and_lands(repos, monkeypatch, capsys):
    main, slot, _ = repos
    seen = []
    monkeypatch.setattr(worktree, "HOST", gated_host(lambda tree, base, head: seen.append((tree, base, head))))
    base = run(main, "rev-parse", "main")
    head = commit_file(slot, "one.txt", "first")
    land()
    assert seen == [(slot, base, head)]
    assert run(main, "rev-parse", "main") == head
    assert re.fullmatch(r"landing gate: green in \d+ s", capsys.readouterr().out.splitlines()[-1])
    assert f"wt2 {head[:10]} onto {base[:10]} green" in landing_log(main)


def test_a_green_gate_with_checks_that_judged_nothing_says_so_last_and_lands(repos, monkeypatch, capsys):
    """A background land is read by its last line: checks that exited green
    having judged nothing are named there and in the log, not a bare green."""
    main, slot, _ = repos
    monkeypatch.setattr(worktree, "HOST", gated_host(lambda tree, base, head: (None, ["lint", "build"])))
    base = run(main, "rev-parse", "main")
    head = commit_file(slot, "one.txt", "first")
    land()
    assert run(main, "rev-parse", "main") == head
    last = capsys.readouterr().out.splitlines()[-1]
    assert re.fullmatch(r"landing gate: green, NOT_RUN: lint, build in \d+ s", last)
    assert f"wt2 {head[:10]} onto {base[:10]} green, NOT_RUN: lint, build " in landing_log(main)
    # A failed push keeps its exit code and is said on the same last line.
    monkeypatch.setattr(worktree, "push_main_branch", lambda: False)
    head = commit_file(slot, "two.txt", "second")
    assert command("land", "wt2", "--push") == 2
    assert run(main, "rev-parse", "main") == head
    last = capsys.readouterr().out.splitlines()[-1]
    assert re.fullmatch(r"landing gate: green, NOT_RUN: lint, build in \d+ s; landed, but the push failed "
                        r"\(exit 2\)", last)
    # A pair with a refusal refuses like the bare text.
    monkeypatch.setattr(worktree, "HOST", gated_host(lambda tree, base, head: ("build: RED", ["lint"])))
    commit_file(slot, "three.txt", "third")
    with pytest.raises(worktree.Fail, match="landing gate refused wt2"):
        command("land", "wt2", "--no-push")
    assert run(main, "rev-parse", "main") == head


@pytest.mark.parametrize("not_run, repeated, verdict", [
    ([], ["build"], "green, run twice (busy machine): build"),
    (["lint"], ["build", "unit"], "green, NOT_RUN: lint, run twice (busy machine): build, unit"),
    ([], [], "green"),
])
def test_a_green_gate_names_the_checks_it_ran_twice(repos, monkeypatch, capsys, not_run, repeated, verdict):
    """The third field of a host's answer, optional (`gate_verdict`)."""
    main, slot, _ = repos
    monkeypatch.setattr(worktree, "HOST", gated_host(lambda tree, base, head: (None, not_run, repeated)))
    base = run(main, "rev-parse", "main")
    head = commit_file(slot, "one.txt", "first")
    land()
    last = capsys.readouterr().out.splitlines()[-1]
    assert re.fullmatch(rf"landing gate: {re.escape(verdict)} in \d+ s", last)
    assert re.search(rf"wt2 {head[:10]} onto {base[:10]} {re.escape(verdict)} \d+ s", landing_log(main))


@pytest.mark.parametrize("refusal", [None, "build failed"])
def test_gate_report_adds_timings_only_to_the_journal(repos, monkeypatch, capsys, refusal):
    main, slot, _ = repos
    report = worktree.GateReport((refusal, [], ["build"]), "checks[lint\n build]")
    monkeypatch.setattr(worktree, "HOST", gated_host(lambda *args: report))
    commit_file(slot, "one.txt", "first")
    if refusal:
        with pytest.raises(worktree.Fail, match=refusal):
            command("land", "wt2", "--no-push")
        expected = r"red \d+ s checks\[lint build\]: build failed"
    else:
        land()
        expected = r"green, run twice \(busy machine\): build \d+ s checks\[lint build\]"
    assert re.search(expected + "$", landing_log(main).strip())
    assert "checks[" not in capsys.readouterr().out


def test_a_green_gate_whose_fast_forward_fails_logs_that_nothing_landed(repos, monkeypatch):
    main, slot, _ = repos
    monkeypatch.setattr(worktree, "HOST", gated_host(lambda tree, base, head: commit_file(main, "x.txt", "moved") and None))
    base = run(main, "rev-parse", "main")
    head = commit_file(slot, "one.txt", "first")
    with pytest.raises(worktree.Fail, match="cannot fast-forward"):
        command("land", "wt2", "--no-push")
    log = landing_log(main).splitlines()
    assert f"wt2 {head[:10]} onto {base[:10]} green" in log[-2]
    assert f"wt2 {head[:10]} onto {base[:10]} not landed main cannot fast-forward" in log[-1]


def test_a_red_gate_leaves_main_and_the_claim_alone(repos, monkeypatch):
    main, slot, _ = repos
    monkeypatch.setattr(worktree, "HOST", gated_host(
        lambda tree, base, head: "gameserver: build failed\n  retry: python gate.py"))
    run(main, "worktree", "lock", "--reason", "claimed", str(slot))
    base = run(main, "rev-parse", "main")
    head = commit_file(slot, "one.txt", "first")
    with pytest.raises(worktree.Fail) as refused:
        command("land", "wt2", "--no-push")
    text = str(refused.value)
    assert "landing gate refused wt2" in text and f"main stays at {base[:10]}" in text
    assert "gameserver: build failed" in text and "retry: python gate.py" in text
    assert "--skip-landing-gate" in text
    assert run(main, "rev-parse", "main") == base
    assert run(slot, "rev-parse", "HEAD") == head
    assert "locked claimed" in run(main, "worktree", "list", "--porcelain")
    assert f"wt2 {head[:10]} onto {base[:10]} red" in landing_log(main)


def test_a_slot_main_cannot_fast_forward_to_is_refused_before_the_gate(repos, monkeypatch):
    main, slot, _ = repos
    called = []
    monkeypatch.setattr(worktree, "HOST", gated_host(lambda *a: called.append(a)))
    commit_file(slot, "one.txt", "slot")
    commit_file(main, "two.txt", "main moved")
    with pytest.raises(worktree.Fail, match="the landing gate did not run"):
        command("land", "wt2", "--no-push")
    assert called == []


def test_skipping_the_gate_needs_a_reason_and_logs_it(repos, monkeypatch, capsys):
    main, slot, _ = repos
    called = []
    monkeypatch.setattr(worktree, "HOST", gated_host(lambda *a: called.append(a)))
    base = run(main, "rev-parse", "main")
    head = commit_file(slot, "one.txt", "first")
    with pytest.raises(worktree.Fail, match="needs a reason"):
        command("land", "wt2", "--no-push", "--skip-landing-gate", " ")
    assert run(main, "rev-parse", "main") == base
    assert command("land", "wt2", "--no-push", "--skip-landing-gate", "docs only, measured by hand") == 0
    assert called == []
    assert run(main, "rev-parse", "main") == head
    assert f"wt2 {head[:10]} onto {base[:10]} skipped docs only, measured by hand" in landing_log(main)


def test_a_skip_the_log_cannot_record_does_not_land(repos, monkeypatch):
    main, slot, _ = repos
    monkeypatch.setattr(worktree, "HOST", gated_host(lambda *a: None))
    (main / ".git" / worktree.LANDING_LOG).mkdir()          # a directory: appending fails
    base = run(main, "rev-parse", "main")
    commit_file(slot, "one.txt", "first")
    with pytest.raises(worktree.Fail, match="a skip that leaves no record does not land"):
        command("land", "wt2", "--no-push", "--skip-landing-gate", "docs only")
    assert run(main, "rev-parse", "main") == base


def test_main_checkout_changes_the_land_would_overwrite_refuse_before_the_gate(repos, monkeypatch):
    main, slot, _ = repos
    called = []
    monkeypatch.setattr(worktree, "HOST", gated_host(lambda *a: called.append(a)))
    commit_file(main, "shared.txt", "base")
    run(slot, "rebase", "-q", "main")
    base = run(main, "rev-parse", "main")
    commit_file(slot, "shared.txt", "slot")
    (main / "shared.txt").write_text("edited in main", encoding="utf-8")
    (main / "elsewhere.txt").write_text("untracked", encoding="utf-8")
    with pytest.raises(worktree.Fail, match=r"uncommitted changes to shared\.txt.*did not run"):
        command("land", "wt2", "--no-push")
    assert called == [] and run(main, "rev-parse", "main") == base
    run(main, "checkout", "--", "shared.txt")
    land()
    assert len(called) == 1


def test_tracked_changes_refuse_the_gate_untracked_files_do_not(repos, monkeypatch):
    main, slot, _ = repos
    called = []
    monkeypatch.setattr(worktree, "HOST", gated_host(lambda *a: called.append(a)))
    base = run(main, "rev-parse", "main")
    commit_file(slot, "one.txt", "first")
    (slot / "one.txt").write_text("edited, not committed", encoding="utf-8")
    with pytest.raises(worktree.Fail, match=r"uncommitted changes to tracked files \(one.txt\)"):
        command("land", "wt2", "--no-push")
    assert called == [] and run(main, "rev-parse", "main") == base
    run(slot, "checkout", "--", "one.txt")
    (slot / "scratch.log").write_text("untracked", encoding="utf-8")
    land()
    assert len(called) == 1


def test_a_commit_made_while_the_gate_ran_is_refused(repos, monkeypatch):
    main, slot, _ = repos

    def gate(tree, base, head):
        commit_file(tree, "late.txt", "made during the gate")

    monkeypatch.setattr(worktree, "HOST", gated_host(gate))
    base = run(main, "rev-parse", "main")
    commit_file(slot, "one.txt", "first")
    with pytest.raises(worktree.Fail, match="moved from .* while the gate ran"):
        command("land", "wt2", "--no-push")
    assert run(main, "rev-parse", "main") == base


def python_build_gate(tree, base, head):
    """A stand-in for a build: import every module of the tree, as a compiler
    would resolve every name. A real gate's whole contract with `land`."""
    proc = subprocess.run([sys.executable, "-c", "import app"], cwd=tree, capture_output=True, text=True)
    return None if proc.returncode == 0 else f"build: {proc.stderr.strip().splitlines()[-1]}"


def test_a_rebased_slot_that_no_longer_builds_does_not_land(repos, monkeypatch):
    """The semantic conflict git merges cleanly: master renames a function the
    slot's new caller still names. Each side imports alone; after the rebase
    the slot's tree does not, and `land` refuses with master untouched."""
    main, slot, _ = repos
    monkeypatch.setattr(worktree, "HOST", gated_host(python_build_gate))
    commit_file(main, "lib.py", "def nobody_around():\n    return 0\n")
    run(slot, "rebase", "-q", "main")
    commit_file(slot, "app.py", "from lib import nobody_around\n")
    commit_file(main, "lib.py", "def empty_scene():\n    return 0\n")  # the other landing
    renamed = run(main, "rev-parse", "main")
    run(slot, "rebase", "-q", "main")                               # clean, textually
    with pytest.raises(worktree.Fail, match="cannot import name 'nobody_around'"):
        command("land", "wt2", "--no-push")
    assert run(main, "rev-parse", "main") == renamed
    commit_file(slot, "app.py", "from lib import empty_scene\n")
    land()
    assert run(main, "rev-parse", "main") == run(slot, "rev-parse", "HEAD")


def test_the_help_lists_the_push_flag_that_changes_something(monkeypatch):
    def land_help():
        choices = worktree.build_parser()._subparsers._group_actions[0].choices
        return " ".join(choices["land"].format_help().split())

    monkeypatch.setattr(worktree, "HOST", worktree.EMPTY)
    assert "--push push main to origin afterwards" in land_help()
    assert "--no-push" not in land_help()
    monkeypatch.setattr(worktree, "HOST", worktree.PoolHost(main_branch="trunk", push_by_default=True))
    assert "--no-push do not push trunk afterwards" in land_help()
    assert "--push " not in land_help()


def test_all_submodules_keeps_a_path_with_spaces_whole(repos, tmp_path):
    main, slot, base = repos
    run(main, "submodule", "add", "-q", str(tmp_path / "upstream"), "my sub")
    assert worktree.all_submodules() == ["sub", "my sub"]


def test_all_submodules_without_submodules_is_empty(tmp_path, monkeypatch):
    bare = tmp_path / "bare"
    bare.mkdir()
    run(bare, "init", "-q")
    monkeypatch.setattr(worktree, "main_dir", lambda: bare)
    assert worktree.all_submodules() == []
    (bare / ".gitmodules").write_text("", encoding="utf-8")
    assert worktree.all_submodules() == []


def test_a_dirty_main_submodule_is_left_alone(repos, capsys):
    main, slot, base = repos
    (main / "sub" / "a.txt").write_text("edited", encoding="utf-8")
    bump_in_slot(slot)
    land()
    assert run(main / "sub", "rev-parse", "HEAD") == base
    assert (main / "sub" / "a.txt").read_text(encoding="utf-8") == "edited"
    assert "uncommitted changes" in capsys.readouterr().err


def test_a_land_that_does_not_move_the_gitlink_is_silent(repos, capsys):
    main, slot, base = repos
    theirs = commit_file(main / "sub", "b.txt", "theirs")
    commit_file(slot, "other.txt", "unrelated")
    land()
    assert run(main / "sub", "rev-parse", "HEAD") == theirs
    captured = capsys.readouterr()
    assert "warning" not in captured.err
    assert "sub:" not in captured.out
