"""How a slot's submodules follow a gitlink: `equalize`, `next`, `new`, `land` and
the create hook over initialized, missing, lagging and diverged clones.

The repositories are `pool_support.repos`.
"""

import io
import json
import os
import subprocess
from pathlib import Path

import pytest

from llm_agents.git import worktree

from pool_support import (  # noqa: F401 -- pool_template: the fixture `repos` asks for
    bump_in_main, bump_in_slot, bump_main_with, command, commit_file, first_free_hook,
    held_by_the_hook, ignore_in_slot_clone, land, pool_template, repos, run)


# ------------------------------------------- an unpushed gitlink in a slot

def test_equalize_fetches_an_unpushed_gitlink_from_the_main_clone(repos, capsys):
    """Master records a submodule commit that only the main checkout's clone
    has: `submodule update` in the slot fetches from the upstream and fails
    with "not our ref" (measured 2026-11-07), so `equalize` fetches it from
    the main clone first."""
    main, slot, base = repos
    landed = bump_in_main(main)
    assert command("equalize", "wt2", "--no-push", "--no-install") == 0
    assert run(slot / "sub", "rev-parse", "HEAD") == landed
    assert run(slot, "status", "--porcelain") == ""
    assert f"fetched {landed[:9]} from the main checkout's clone" in capsys.readouterr().out


@pytest.mark.parametrize("operation", ["equalize", "land"])
def test_pool_prepares_new_host_dependencies_after_manual_rebase(repos, tmp_path, monkeypatch,
                                                               capsys, operation):
    main, slot, _ = repos
    run(main, "submodule", "add", "-q", str(tmp_path / "upstream"), "new dependency")
    run(main, "commit", "-qm", "add build dependency")
    run(slot, "rebase", "-q", "main")
    args = ("--no-install",) if operation == "equalize" else ()
    assert command(operation, "wt2", "--no-push", *args) == 0
    assert (slot / "new dependency" / ".git").exists()
    assert run(slot / "new dependency", "rev-parse", "HEAD") == run(main / "sub", "rev-parse", "HEAD")
    assert "initializing submodule new dependency" in capsys.readouterr().out


def test_land_initializes_a_new_host_dependency_in_both_checkouts(repos, tmp_path, monkeypatch):
    main, slot, _ = repos
    run(slot, "submodule", "add", "-q", str(tmp_path / "upstream"), "newsub")
    run(slot, "commit", "-qm", "add dependency")
    monkeypatch.setattr(worktree, "HOST", worktree.PoolHost(default_submodules=("newsub",)))
    land()
    assert (main / "newsub" / ".git").exists()
    assert run(main / "newsub", "rev-parse", "HEAD") == run(slot / "newsub", "rev-parse", "HEAD")


def test_slot_initializes_a_submodule_that_is_shallow_in_the_main_checkout(repos, tmp_path, capsys):
    """git refuses a shallow `--reference` ("reference repository ... is
    shallow"), and a `shallow = true` submodule is shallow in every fresh main
    checkout (measured 2026-11-29 on a new install): the slot clones it from
    origin instead."""
    main, slot, _ = repos
    upstream = tmp_path / "upstream"
    commit_file(upstream, "second.txt", "history to cut")
    run(main, "submodule", "add", "-q", "--depth", "1", upstream.resolve().as_uri(), "thin")
    run(main, "commit", "-qm", "add shallow dependency")
    assert (main / ".git" / "modules" / "thin" / "shallow").exists()
    run(slot, "rebase", "-q", "main")
    assert command("equalize", "wt2", "--no-push", "--no-install") == 0
    assert run(slot / "thin", "rev-parse", "HEAD") == run(main / "thin", "rev-parse", "HEAD")
    assert "initializing submodule thin" in capsys.readouterr().out


@pytest.mark.parametrize("operation", ["equalize", "land"])
def test_pool_never_initializes_update_none_even_with_local_override(repos, tmp_path, monkeypatch,
                                                                   capsys, operation):
    main, slot, _ = repos
    run(main, "submodule", "add", "-q", str(tmp_path / "upstream"), "huge")
    run(main, "config", "-f", ".gitmodules", "submodule.huge.update", "none")
    run(main, "add", ".gitmodules", "huge")
    run(main, "commit", "-qm", "add optional source")
    run(slot, "config", "submodule.huge.update", "checkout")
    run(slot, "rebase", "-q", "main")
    monkeypatch.setattr(worktree, "HOST", worktree.PoolHost(default_submodules=("huge",)))
    args = ("--no-install",) if operation == "equalize" else ()
    assert command(operation, "wt2", "--no-push", *args) == 0
    assert not (slot / "huge" / ".git").exists()
    assert "submodule huge" not in capsys.readouterr().out


@pytest.mark.parametrize("mode", ["none", "merge", "rebase"])
def test_equalize_does_not_override_initialized_submodule_update_policy(repos, capsys, mode):
    main, slot, base = repos
    bump_in_main(main)
    run(main, "config", "-f", ".gitmodules", "submodule.sub.update", mode)
    run(main, "add", ".gitmodules")
    run(main, "commit", "-qm", "set update policy")
    assert command("equalize", "wt2", "--no-push", "--no-install") == 0
    assert run(slot / "sub", "rev-parse", "HEAD") == base
    out = capsys.readouterr().out
    assert (f"skipping submodule sub: update={mode}" in out) == (mode != "none")


def test_equalize_does_not_rewind_a_previously_recorded_submodule_commit(repos, capsys):
    main, slot, base = repos
    new = bump_in_slot(slot)
    run(main, "merge", "--ff-only", "wt2")
    # Main deliberately records the older gitlink; the slot still records new,
    # so its pre-reset status is clean and cannot protect the submodule alone.
    run(main, "add", "sub")
    run(main, "commit", "-qm", "restore old dependency")
    before = run(slot, "rev-parse", "HEAD")
    with pytest.raises(worktree.Fail, match="is not reset: .*sub.*past the gitlink"):
        command("equalize", "wt2", "--no-push", "--no-install")
    # Refused before the reset: the slot still records `new`, nothing half done.
    assert run(slot, "rev-parse", "HEAD") == before
    assert worktree.gitlink("HEAD", "sub", slot=slot) == new
    assert run(slot / "sub", "rev-parse", "HEAD") == new


@pytest.mark.parametrize("where", ["main", "slot"])
@pytest.mark.parametrize("history", ["ahead", "diverged"])
def test_reinitialization_preserves_retained_private_head(repos, where, history, capsys):
    main, slot, base = repos
    target = main if where == "main" else slot
    run(target / "sub", "checkout", "-q", "--detach", base)
    mine = commit_file(target / "sub", "private.txt", "private")
    if history == "diverged":
        source = slot if where == "main" else main
        wanted = commit_file(source / "sub", "upstream.txt", "upstream")
        run(target / "sub", "fetch", "-q", str(source / "sub"), wanted)
        run(main, "update-index", "--cacheinfo", f"160000,{wanted},sub")
        run(main, "commit", "-qm", "record other history")
        run(slot, "rebase", "-q", "main")
    admin = run(target / "sub", "rev-parse", "--absolute-git-dir")
    run(target, "submodule", "deinit", "-f", "--", "sub")
    if where == "main":
        land()
    else:
        assert command("equalize", "wt2", "--no-push", "--no-install") == 0
    assert run(target, "--git-dir", admin, "rev-parse", "HEAD") == mine
    assert not (target / "sub" / ".git").exists()
    err = capsys.readouterr().err
    assert "sub" in err and "retained HEAD" in err and "kept" in err


def test_reinitialization_advances_a_retained_ancestor(repos):
    main, slot, _ = repos
    run(slot, "submodule", "deinit", "-f", "--", "sub")
    wanted = bump_in_main(main)
    assert command("equalize", "wt2", "--no-push", "--no-install") == 0
    assert (slot / "sub" / ".git").exists()
    assert run(slot / "sub", "rev-parse", "HEAD") == wanted


def test_land_init_failure_does_not_block_later_modules_and_noop_retries(repos, tmp_path, capsys):
    main, slot, _ = repos
    # The first declaration is deinitialized and obstructed. A later bumped
    # module must still move, and a no-op land must retry the first one.
    run(slot, "submodule", "add", "-q", str(tmp_path / "upstream"), "later")
    run(slot, "commit", "-qm", "add later")
    land()
    run(main, "submodule", "deinit", "-f", "--", "sub")
    obstacle = main / "sub" / "keep.txt"
    obstacle.write_text("keep", encoding="utf-8")
    wanted = commit_file(slot / "later", "later.txt", "new")
    run(slot, "add", "later")
    run(slot, "commit", "-qm", "bump later")
    land()
    assert run(main / "later", "rev-parse", "HEAD") == wanted
    assert "sub in the main checkout was not synced" in capsys.readouterr().err
    obstacle.unlink()
    land()
    assert (main / "sub" / ".git").exists()


def test_noop_land_retries_an_initialized_stale_module(repos, monkeypatch):
    main, slot, base = repos
    wanted = bump_in_slot(slot)
    original = worktree.sync_main_submodule
    monkeypatch.setattr(worktree, "sync_main_submodule", lambda *args: None)
    land()
    assert run(main / "sub", "rev-parse", "HEAD") == base
    monkeypatch.setattr(worktree, "sync_main_submodule", original)
    land()
    assert run(main / "sub", "rev-parse", "HEAD") == wanted


def test_noop_land_does_not_sync_a_different_checked_out_branch(repos, capsys):
    main, slot, base = repos
    bump_in_main(main)
    run(main, "checkout", "-qb", "other", "HEAD^")
    run(main / "sub", "checkout", "-q", "--detach", base)
    land()
    assert run(main / "sub", "rev-parse", "HEAD") == base
    assert "main submodule retry skipped" in capsys.readouterr().err


def test_land_initializes_an_unpublished_new_gitlink(repos, tmp_path):
    main, slot, _ = repos
    run(slot, "submodule", "add", "-q", str(tmp_path / "upstream"), "private")
    wanted = commit_file(slot / "private", "private.txt", "not pushed")
    run(slot, "add", ".gitmodules", "private")
    run(slot, "commit", "-qm", "add unpublished dependency")
    land()
    assert (main / "private" / ".git").exists()
    assert run(main / "private", "rev-parse", "HEAD") == wanted


@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("held", ["ahead", "diverged", "dirty", "untracked"])
def test_update_submodules_respects_strict_holds(repos, capsys, strict, held):
    main, slot, base = repos
    wanted = bump_in_main(main)
    run(slot, "rebase", "-q", "main")
    if held == "ahead":
        run(slot / "sub", "fetch", "-q", str(main / "sub"), wanted)
        run(slot / "sub", "checkout", "-q", "--detach", wanted)
    if held in ("ahead", "diverged"):
        commit_file(slot / "sub", "private.txt", "private")
    elif held == "dirty":
        (slot / "sub" / "a.txt").write_text("dirty", encoding="utf-8")
    else:
        (slot / "sub" / "untracked.txt").write_text("mine", encoding="utf-8")
    before = run(slot / "sub", "rev-parse", "HEAD")
    if strict:
        with pytest.raises(worktree.Fail, match="sub was not updated"):
            worktree.update_submodules(worktree.find_slot("wt2"), ["sub"])
    else:
        worktree.update_submodules(worktree.find_slot("wt2"), ["sub"], strict=False)
        assert "sub was not updated" in capsys.readouterr().err
    assert run(slot / "sub", "rev-parse", "HEAD") == before


@pytest.mark.parametrize("operation", ["equalize", "hook"])
def test_missing_clone_timeout_does_not_consume_slot(repos, monkeypatch, capsys, operation):
    main, slot, _ = repos
    run(slot, "submodule", "deinit", "-f", "--", "sub")
    original = worktree.top_git
    seen = []
    installed = []
    shared = []
    monkeypatch.setattr(worktree, "HOST", worktree.PoolHost(install=lambda *args: installed.append(True)))
    monkeypatch.setattr(worktree, "share_dirs", lambda *args, **kwargs: shared.append(True))

    def timeout(path, args, **kwargs):
        if args[:2] == ["submodule", "update"]:
            seen.append(kwargs.get("timeout"))
            raise worktree.Fail("simulated clone timeout")
        return original(path, args, **kwargs)

    monkeypatch.setattr(worktree, "top_git", timeout)
    if operation == "equalize":
        assert command("equalize", "wt2", "--no-push") == 0
        assert installed
    else:
        assert first_free_hook(monkeypatch, slot) == str(slot)
    assert shared and seen == [worktree.SUBMODULE_INIT_TIMEOUT_S]
    assert "sub was not initialized" in capsys.readouterr().err


def test_equalize_names_a_file_obstructing_initialization(repos, capsys):
    main, slot, _ = repos
    run(slot, "submodule", "deinit", "-f", "--", "sub")
    (slot / "sub").rmdir()
    (slot / "sub").write_text("keep", encoding="utf-8")
    # The preparatory reset removes the obstructing file, so exercise the
    # initialization step at its boundary with the obstruction in place.
    worktree.init_missing_submodules(worktree.find_slot("wt2"), strict=False)
    assert "sub" in capsys.readouterr().err
    with pytest.raises(worktree.Fail, match="sub.*not an empty directory"):
        worktree.init_missing_submodules(worktree.find_slot("wt2"))
    assert (slot / "sub").read_text(encoding="utf-8") == "keep"


@pytest.mark.parametrize("where", ["main", "slot"])
@pytest.mark.parametrize("stage", ["admin", "gitfile", "content", "user_files"])
def test_leftover_initialization_refuses_by_name_and_deletes_nothing(repos, tmp_path, capsys,
                                                                  where, stage):
    import hashlib
    main, slot, _ = repos
    run(main, "submodule", "add", "-q", str(tmp_path / "upstream"), "newdep")
    run(main, "commit", "-qm", "add dependency")
    run(slot, "rebase", "-q", "main")
    # The slot has never initialized this module, so no retained objects exist.
    target = slot
    if where == "main":
        # Use the main checkout with a new declaration whose repo does not exist.
        run(main, "config", "--file", ".gitmodules", "submodule.newpartial.path", "newpartial")
        run(main, "config", "--file", ".gitmodules", "submodule.newpartial.url", str(tmp_path / "upstream"))
        run(main, "update-index", "--add", "--cacheinfo", "160000," + run(main / "sub", "rev-parse", "HEAD") + ",newpartial")
        run(main, "add", ".gitmodules")
        run(main, "commit", "-qm", "declare partial dependency")
        target = main
    sub = "newpartial" if where == "main" else "newdep"
    admin = worktree.initialization_repository(target, sub)
    admin.mkdir(parents=True)
    (admin / "HEAD").write_text("ref: refs/heads/unborn\n", encoding="utf-8")
    folder = target / sub
    folder.mkdir(exist_ok=True)
    if stage == "gitfile":
        (folder / ".git").write_text(f"gitdir: {admin}\n", encoding="utf-8")
    if stage in ("content", "user_files"):
        (folder / "partial.txt").write_text("incomplete checkout", encoding="utf-8")
    # A stale marker from an older version must never authorize deleting files
    # written by a user after the failed clone attempt.
    marker = admin.parent.parent / "pool-submodule-init" / (hashlib.sha256(sub.encode()).hexdigest() + ".json")
    marker.parent.mkdir(parents=True)
    marker.write_text(json.dumps({"checkout": str(target), "sub": sub, "pid": 0}), encoding="utf-8")
    if stage == "user_files":
        (folder / "mine.txt").write_text("later user work", encoding="utf-8")
    roots = (folder, admin, marker.parent)
    before = {str(p): p.read_bytes() for root in roots for p in root.rglob("*") if p.is_file()}
    for _ in range(2):
        if where == "main":
            worktree.sync_main_submodules(None, worktree.find_slot("wt2"))
        else:
            worktree.init_missing_submodules(worktree.find_slot("wt2"), strict=False)
        diagnostic = capsys.readouterr().err
        assert sub in diagnostic and str(folder) in diagnostic
        assert "nothing deleted" in diagnostic
        assert "Remove-Item" not in diagnostic and "rm -rf" not in diagnostic
        assert str(admin) not in diagnostic
        assert before == {str(p): p.read_bytes() for root in roots for p in root.rglob("*") if p.is_file()}
    if where == "slot" and stage == "gitfile":
        with pytest.raises(worktree.Fail) as refused:
            command("equalize", "wt2", "--no-push", "--no-install")
        diagnostic = str(refused.value)
        assert "nothing deleted" in diagnostic
        assert "Remove-Item" not in diagnostic and "rm -rf" not in diagnostic
        assert before == {str(p): p.read_bytes() for root in roots for p in root.rglob("*") if p.is_file()}


def test_leftover_initialization_keeps_objects_with_broken_head(repos):
    main, slot, base = repos
    run(slot, "submodule", "deinit", "-f", "--", "sub")
    admin = worktree.initialization_repository(slot, "sub")
    (admin / "HEAD").write_text("ref: refs/heads/missing\n", encoding="utf-8")
    with pytest.raises(worktree.Fail, match="sub: retained HEAD cannot be read.*nothing deleted") as refused:
        worktree.initialize_submodule(slot, "sub")
    assert "inspect and back up" in str(refused.value)
    assert "Remove-Item" not in str(refused.value) and "rm -rf" not in str(refused.value)
    assert str(admin) not in str(refused.value)
    run(slot, "--git-dir", str(admin), "cat-file", "-e", f"{base}^{{commit}}")


def test_leftover_initialization_keeps_unmarked_user_content(repos):
    main, slot, _ = repos
    run(slot, "submodule", "deinit", "-f", "--", "sub")
    precious = slot / "sub" / "mine.txt"
    precious.write_text("mine", encoding="utf-8")
    with pytest.raises(worktree.Fail, match="sub:.*nothing deleted"):
        worktree.initialize_submodule(slot, "sub")
    assert precious.read_text(encoding="utf-8") == "mine"


def test_initialization_refuses_a_redirected_checkout(repos, tmp_path):
    main, slot, _ = repos
    run(slot, "submodule", "deinit", "-f", "--", "sub")
    folder = slot / "sub"
    folder.rmdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    precious = outside / "keep.txt"
    precious.write_text("keep", encoding="utf-8")
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(outside), str(folder))
    else:
        folder.symlink_to(outside, target_is_directory=True)
    try:
        with pytest.raises(worktree.Fail, match="initialization path"):
            worktree.initialize_submodule(slot, "sub")
        assert precious.read_text(encoding="utf-8") == "keep"
    finally:
        os.rmdir(folder) if os.name == "nt" else folder.unlink()


@pytest.mark.parametrize("where", ["main", "slot"])
def test_initialization_refuses_a_staged_older_gitlink(repos, where):
    main, slot, base = repos
    wanted = bump_in_main(main)
    run(slot, "rebase", "-q", "main")
    target = main if where == "main" else slot
    if where == "slot":
        run(slot / "sub", "fetch", "-q", str(main / "sub"), wanted)
        run(slot / "sub", "checkout", "-q", "--detach", wanted)
    admin = run(target / "sub", "rev-parse", "--absolute-git-dir")
    run(target, "submodule", "deinit", "-f", "--", "sub")
    run(target, "update-index", "--cacheinfo", f"160000,{base},sub")
    with pytest.raises(worktree.Fail, match="index gitlink differs"):
        worktree.initialize_submodule(target, "sub", worktree.find_slot("wt2") if where == "main" else None)
    assert run(target, "--git-dir", admin, "rev-parse", "HEAD") == wanted
    assert not (target / "sub" / ".git").exists()


def test_noop_land_is_quiet_about_main_private_commits(repos, capsys):
    main, slot, _ = repos
    mine = commit_file(main / "sub", "private.txt", "mine")
    land()
    assert run(main / "sub", "rev-parse", "HEAD") == mine
    assert "ahead" not in capsys.readouterr().err


def test_initialization_falls_back_to_origin_when_slot_cannot_be_bound(repos, tmp_path, monkeypatch, capsys):
    main, slot, base = repos
    run(slot, "submodule", "add", "-q", str(tmp_path / "upstream"), "newdep")
    run(slot, "commit", "-qm", "add dependency")
    run(main, "merge", "--ff-only", "wt2")
    monkeypatch.setattr(worktree, "slot_submodule", lambda *args: (None, "not trusted"))
    worktree.initialize_submodule(main, "newdep", worktree.find_slot("wt2"))
    assert run(main / "newdep", "rev-parse", "HEAD") == base
    assert "trying origin" in capsys.readouterr().err


def test_land_updates_a_rebased_slots_gitlink_and_names_it(repos, capsys):
    main, slot, _ = repos
    new = bump_in_main(main)
    commit_file(slot, "task.txt", "task")
    run(slot, "rebase", "-q", "main")
    land()
    assert run(slot / "sub", "rev-parse", "HEAD") == new
    assert "follows the slot's gitlink" in capsys.readouterr().out


def test_next_moves_a_rebased_slot_s_clean_submodule_forward(repos, capsys):
    """A slot rebased onto such a master keeps its work: `next` fetches the
    commit and moves the clean submodule forward to it."""
    main, slot, base = repos
    landed = bump_in_main(main)
    commit_file(slot, "work.txt", "task")
    run(slot, "rebase", "-q", "main")
    assert command("next", "wt2") == 0
    assert run(slot / "sub", "rev-parse", "HEAD") == landed
    assert run(slot, "status", "--porcelain") == ""
    assert "follows the slot's gitlink" in capsys.readouterr().out


def test_next_keeps_a_slot_s_unrecorded_submodule_work(repos, capsys):
    main, slot, base = repos
    bump_in_main(main)
    run(slot, "rebase", "-q", "main")
    mine = commit_file(slot / "sub", "mine.txt", "unrecorded")
    assert command("next", "wt2") == 0
    assert run(slot / "sub", "rev-parse", "HEAD") == mine
    # `gitlink_drift_hold`'s words, the same `equalize` refuses with.
    assert "has diverged from the gitlink" in capsys.readouterr().err


def test_next_refuses_an_ignored_file_in_the_gitlinks_way_as_equalize_does(repos, capsys):
    """The follow had no collision check of its own: the checkout refused
    with git's words, where `equalize` names the file to move aside."""
    main, slot, base = repos
    landed = bump_main_with(main, "cfg.local")
    commit_file(slot, "work.txt", "task")
    run(slot, "rebase", "-q", "main")
    ignore_in_slot_clone(slot, "cfg.local")
    (slot / "sub" / "cfg.local").write_text("keep local", encoding="utf-8")
    assert command("next", "wt2") == 0
    assert run(slot / "sub", "rev-parse", "HEAD") == base
    err = capsys.readouterr().err
    assert (f"sub was not updated from {base[:9]} to its gitlink {landed[:9]}: "
            f"the gitlink's commit tracks cfg.local, which the clone holds as ignored") in err
    assert (slot / "sub" / "cfg.local").read_text(encoding="utf-8") == "keep local"


def test_a_failed_fetch_from_the_main_clone_is_one_warning_naming_the_fix(repos, monkeypatch, capsys):
    """A fetch that failed printed nothing, and the slot silently stayed on the
    old commit showing `M sub`."""
    main, slot, base = repos
    landed = bump_in_main(main)
    run(slot, "rebase", "-q", "main")
    real = worktree.git

    def no_fetch(args, **kwargs):
        if args[0] == "fetch":
            return subprocess.CompletedProcess(args, 128, "", "fatal: simulated refusal\n")
        return real(args, **kwargs)

    monkeypatch.setattr(worktree, "git", no_fetch)
    assert command("next", "wt2") == 0
    assert run(slot / "sub", "rev-parse", "HEAD") == base
    err = capsys.readouterr().err
    fetch_line = next(line for line in err.splitlines() if "cannot fetch" in line)
    assert fetch_line.startswith(f"warning: sub: cannot fetch {landed[:9]} from the main checkout's clone")
    assert "fatal: simulated refusal" in fetch_line
    assert f'git -C "{slot / "sub"}" fetch "{main / "sub"}" {landed}' in fetch_line
    # And the follow step names the commit it could not reach.
    assert f"{landed[:9]} is not in its clone, and origin does not give it either" in err


def test_a_gitlink_only_origin_has_is_fetched_from_origin(repos, tmp_path, capsys):
    """Skipping a commit the slot's clone lacks also kept `submodule update`
    from fetching one that is on the submodule's origin."""
    main, slot, base = repos
    upstream = tmp_path / "upstream"
    pushed = commit_file(upstream, "a.txt", "pushed")
    run(main, "update-index", "--cacheinfo", f"160000,{pushed},sub")
    run(main, "commit", "-q", "-m", "record a pushed commit the main clone never fetched")
    commit_file(slot, "work.txt", "task")
    run(slot, "rebase", "-q", "main")
    assert command("next", "wt2") == 0
    assert run(slot / "sub", "rev-parse", "HEAD") == pushed
    assert "warning" not in capsys.readouterr().err


def test_a_follow_git_refuses_warns_and_the_hook_still_starts_the_agent(repos, monkeypatch, capsys):
    """`next` records its assignment and the create hook claims the slot
    before the submodule follow: an abort there stranded both and the agent
    never started. Here the slot's clone holds an untracked file (one the
    gitlink's commit adds), which holds the move as it holds `equalize`."""
    main, slot, base = repos
    landed = commit_file(main / "sub", "new.txt", "landed")
    run(main, "add", "sub")
    run(main, "commit", "-q", "-m", "bump sub with a new file")
    commit_file(slot, "work.txt", "task")
    run(slot, "rebase", "-q", "main")
    (slot / "sub" / "new.txt").write_text("mine, untracked\n", encoding="utf-8")

    assert command("next", "wt2") == 0
    err = capsys.readouterr().err
    assert (f"was not updated from {base[:9]} to its gitlink {landed[:9]}: "
            f"it has uncommitted changes or untracked files") in err
    assert (main / ".git" / worktree.NEXT_FILE).read_text() == "wt2"

    pool_slot = worktree.Slot(2, slot, "wt2", "", False)
    monkeypatch.setattr(worktree, "list_slots", lambda: [pool_slot])
    monkeypatch.setattr(worktree, "is_permitted", lambda path: True)
    monkeypatch.setattr(worktree, "push_main_branch", lambda: True)
    monkeypatch.setattr(worktree.sys, "stdin", io.StringIO('{"name": "agent", "session_id": "s"}'))
    printed = io.StringIO()
    monkeypatch.setattr(worktree.sys, "__stdout__", printed)
    assert command("hook-create") == 0
    assert printed.getvalue().strip() == str(slot)
    assert "it has uncommitted changes or untracked files" in capsys.readouterr().err
    assert (slot / "sub" / "new.txt").read_text(encoding="utf-8") == "mine, untracked\n"
    run(main, "worktree", "unlock", str(slot))


def assigned_hook(monkeypatch, slot):
    """The create hook handing out the slot `next` assigned; returns what it
    printed to the harness."""
    monkeypatch.setattr(worktree, "list_slots", lambda: [worktree.Slot(2, slot, "wt2", "", False)])
    monkeypatch.setattr(worktree, "is_permitted", lambda path: True)
    monkeypatch.setattr(worktree, "push_main_branch", lambda: True)
    monkeypatch.setattr(worktree.sys, "stdin", io.StringIO('{"name": "agent", "session_id": "s"}'))
    printed = io.StringIO()
    monkeypatch.setattr(worktree.sys, "__stdout__", printed)
    assert command("hook-create") == 0
    return printed.getvalue().strip()


def test_next_leaves_a_submodule_on_its_gitlink_unjudged_with_its_work(repos, monkeypatch, capsys):
    """`follow_gitlinks` passes `check_matching=False`: a clone already on its
    gitlink is the slot's work in progress, so neither `next` nor the
    assigned hook warns about it or touches it."""
    main, slot, base = repos
    two = commit_file(slot / "sub", "b.txt", "second")
    run(slot, "add", "sub")
    run(slot, "commit", "-q", "-m", "record b.txt")
    (slot / "sub" / "a.txt").write_text("my edit", encoding="utf-8")
    (slot / "sub" / "b.txt").unlink()
    (slot / "sub" / "mine.txt").write_text("my new file", encoding="utf-8")

    def kept():
        assert run(slot / "sub", "rev-parse", "HEAD") == two
        assert (slot / "sub" / "a.txt").read_text(encoding="utf-8") == "my edit"
        assert not (slot / "sub" / "b.txt").exists()
        assert (slot / "sub" / "mine.txt").read_text(encoding="utf-8") == "my new file"

    assert command("next", "wt2") == 0
    err = capsys.readouterr().err
    assert "has local changes" not in err and "has missing tracked files" not in err
    kept()
    assert assigned_hook(monkeypatch, slot) == str(slot)
    err = capsys.readouterr().err
    assert "has local changes" not in err and "has missing tracked files" not in err
    kept()
    run(main, "worktree", "unlock", str(slot))


def test_a_failed_gitlink_checkout_warns_and_the_hook_still_starts_the_agent(repos, monkeypatch, capsys):
    """A clean clone the refusals let through, whose checkout itself fails
    (a file another program holds open, permissions): one warning with git's
    words, the clone kept on its commit, the slot still handed out."""
    main, slot, base = repos
    landed = bump_in_main(main)
    commit_file(slot, "work.txt", "task")
    run(slot, "rebase", "-q", "main")
    real = worktree.bound_git

    def refused_checkout(pinned, args, **kwargs):
        if args[0] == "checkout" and "--detach" in args:
            return subprocess.CompletedProcess(args, 1, "", "error: simulated checkout refusal\n")
        return real(pinned, args, **kwargs)

    monkeypatch.setattr(worktree, "bound_git", refused_checkout)
    failure = (f"sub was not updated from {base[:9]} to its gitlink {landed[:9]}: "
               f"the checkout of the gitlink failed: error: simulated checkout refusal")

    def kept():
        assert run(slot / "sub", "rev-parse", "HEAD") == base
        assert (slot / "sub" / "a.txt").read_text(encoding="utf-8") == "one"
        assert run(slot / "sub", "status", "--porcelain") == ""

    assert command("next", "wt2") == 0
    assert failure in capsys.readouterr().err
    assert (main / ".git" / worktree.NEXT_FILE).read_text() == "wt2"
    kept()
    assert assigned_hook(monkeypatch, slot) == str(slot)
    assert failure in capsys.readouterr().err
    kept()
    run(main, "worktree", "unlock", str(slot))


# ------------------------ a slot whose submodule only lags its gitlink (2699)

def lagging_slot(main, slot):
    """What a land plus `git -C <slot> rebase <main>` left (measured
    2026-11-26): the slot's branch records the landed gitlink, its clone
    stands on the old commit, the slot's status shows ` M sub`."""
    landed = bump_in_main(main)
    run(slot, "rebase", "-q", "main")
    assert run(slot, "status", "--porcelain") == "M sub"
    return landed


def test_a_submodule_lagging_its_gitlink_is_updated_and_the_slot_handed_out(repos, monkeypatch, capsys):
    """The hook refused such a slot: "no free slot (wt2: dirty ...)"."""
    main, slot, base = repos
    landed = lagging_slot(main, slot)
    assert command("status") == 0
    assert f"sub at {base[:9]}, gitlink {landed[:9]}: updated on hand-out" in capsys.readouterr().out
    assert first_free_hook(monkeypatch, slot) == str(slot)
    assert run(slot / "sub", "rev-parse", "HEAD") == landed
    assert run(slot, "status", "--porcelain") == ""
    run(main, "worktree", "unlock", str(slot))


def test_equalize_takes_a_slot_whose_submodule_only_lags(repos):
    main, slot, base = repos
    landed = lagging_slot(main, slot)
    assert command("equalize", "wt2", "--no-push", "--no-install") == 0
    assert run(slot / "sub", "rev-parse", "HEAD") == landed


def test_land_updates_the_slot_s_lagging_submodule_without_a_warning(repos, capsys):
    main, slot, base = repos
    landed = bump_in_main(main)
    commit_file(slot, "work.txt", "task")
    run(slot, "rebase", "-q", "main")
    land()
    assert run(slot / "sub", "rev-parse", "HEAD") == landed
    assert run(slot, "status", "--porcelain") == ""
    assert "uncommitted changes" not in capsys.readouterr().err


@pytest.mark.parametrize("work", [True, False], ids=["landing", "nothing-to-land"])
def test_land_leaves_a_claimed_slot_s_lagging_submodule_alone(repos, monkeypatch, work):
    """A claim is an agent that may still run in the slot: its checkout must
    not move under it; the next hand-out updates it."""
    main, slot, base = repos
    bump_in_main(main)
    if work:
        commit_file(slot, "work.txt", "task")
    run(slot, "rebase", "-q", "main")
    # A real claim: `land` re-reads the slot under its lock (`reloaded`).
    run(main, "worktree", "lock", "--reason", f"{worktree.LOCK_REASON_PREFIX}agent session s",
        str(slot))
    land()
    assert run(slot / "sub", "rev-parse", "HEAD") == base


def test_a_dirty_lagging_submodule_holds_the_slot(repos, monkeypatch):
    main, slot, base = repos
    lagging_slot(main, slot)
    (slot / "sub" / "a.txt").write_text("edited", encoding="utf-8")
    held_by_the_hook(monkeypatch, slot, "wt2: dirty (sub: it has uncommitted changes or untracked files)")
    assert run(slot / "sub", "rev-parse", "HEAD") == base
    assert (slot / "sub" / "a.txt").read_text(encoding="utf-8") == "edited"


def test_unpushed_submodule_commits_on_a_branch_hold_the_slot(repos, monkeypatch):
    """A worker's submodule work on its own branch (2689 used `wt1-2689`),
    not recorded by the gitlink and on no remote."""
    main, slot, base = repos
    run(slot / "sub", "checkout", "-q", "-b", "wt2-2699")
    mine = commit_file(slot / "sub", "mine.txt", "unpushed")
    held_by_the_hook(monkeypatch, slot, f"its HEAD {mine[:9]} (branch wt2-2699) carries 1 commit(s) past "
                                        f"the gitlink {base[:9]}")
    assert run(slot / "sub", "rev-parse", "HEAD") == mine
    with pytest.raises(worktree.Fail, match="past the gitlink"):
        command("equalize", "wt2", "--no-push", "--no-install")


def test_a_submodule_diverged_from_its_gitlink_holds_the_slot(repos, monkeypatch):
    main, slot, base = repos
    landed = lagging_slot(main, slot)
    mine = commit_file(slot / "sub", "mine.txt", "side")
    held_by_the_hook(monkeypatch, slot, f"has diverged from the gitlink {landed[:9]}")
    assert run(slot / "sub", "rev-parse", "HEAD") == mine


def test_commits_past_the_gitlink_hold_the_slot_even_on_a_remote_tracking_branch(repos, monkeypatch):
    """A remote-tracking ref proves the commit reachable here, not published:
    a fetch from a local path or a stale ref makes one too."""
    main, slot, base = repos
    mine = commit_file(slot / "sub", "mine.txt", "pushed")
    run(slot / "sub", "push", "-q", "origin", "HEAD:refs/heads/pushed")
    run(slot / "sub", "fetch", "-q", "origin")
    assert run(slot / "sub", "branch", "-r", "--contains", mine)
    held_by_the_hook(monkeypatch, slot, f"carries 1 commit(s) past the gitlink {base[:9]}")
    assert run(slot / "sub", "rev-parse", "HEAD") == mine


def test_an_ignored_file_the_gitlink_tracks_is_not_overwritten_and_holds_the_slot(repos, monkeypatch):
    """An ordinary checkout replaced it silently."""
    main, slot, base = repos
    admin = Path(run(slot / "sub", "rev-parse", "--absolute-git-dir"))
    (admin / "info").mkdir(exist_ok=True)
    (admin / "info" / "exclude").write_text("cfg.local\n", encoding="utf-8")
    (slot / "sub" / "cfg.local").write_text("mine", encoding="utf-8")
    commit_file(main / "sub", "cfg.local", "theirs")
    run(main, "add", "sub")
    run(main, "commit", "-q", "-m", "bump sub with cfg.local")
    run(slot, "rebase", "-q", "main")
    assert run(slot / "sub", "status", "--porcelain") == ""
    # Named by the move's own test (`gitlink_move_refusal`) before the reset,
    # not by the checkout after it.
    held_by_the_hook(monkeypatch, slot, "tracks cfg.local, which the clone holds as ignored local file")
    assert run(slot / "sub", "rev-parse", "HEAD") == base
    assert (slot / "sub" / "cfg.local").read_text(encoding="utf-8") == "mine"
    assert "locked" not in run(main, "worktree", "list", "--porcelain")
    with pytest.raises(worktree.Fail, match="tracks cfg.local, which the clone holds as ignored"):
        command("equalize", "wt2", "--no-push", "--no-install")
    assert (slot / "sub" / "cfg.local").read_text(encoding="utf-8") == "mine"


def test_a_submodule_status_that_fails_holds_the_slot(repos):
    """An error prints nothing on stdout, which read as a clean clone."""
    main, slot, base = repos
    lagging_slot(main, slot)
    admin = Path(run(slot / "sub", "rev-parse", "--absolute-git-dir"))
    (admin / "index").write_bytes(b"not an index")
    state = worktree.slot_state(worktree.find_slot("wt2"))
    assert not state.clean and not state.stale
    assert any(why.startswith("sub: its status cannot be read") for why in state.held), state.held


def test_the_update_keeps_other_branches_and_the_stash_of_the_submodule(repos, monkeypatch):
    """HEAD is an ancestor of the gitlink, so the slot is handed out; work
    that is not checked out -- a local branch with unpushed commits, a stash
    -- must come through the move."""
    main, slot, base = repos
    sub = slot / "sub"
    run(sub, "checkout", "-q", "-b", "side")
    kept = commit_file(sub, "side.txt", "unpushed")
    run(sub, "checkout", "-q", "--detach", base)
    (sub / "a.txt").write_text("stashed", encoding="utf-8")
    run(sub, "stash", "push", "-q", "-m", "wip")
    stash = run(sub, "rev-parse", "refs/stash")
    landed = lagging_slot(main, slot)
    assert first_free_hook(monkeypatch, slot) == str(slot)
    assert run(sub, "rev-parse", "HEAD") == landed
    assert run(sub, "rev-parse", "refs/heads/side") == kept
    assert run(sub, "rev-parse", "refs/stash") == stash
    run(sub, "cat-file", "-e", f"{kept}^{{commit}}")
    run(sub, "cat-file", "-e", f"{stash}^{{commit}}")
    assert "wip" in run(sub, "stash", "list")
    run(main, "worktree", "unlock", str(slot))
