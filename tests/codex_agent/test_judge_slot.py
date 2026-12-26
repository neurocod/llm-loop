"""The judge's copied worktrees, before any broker touches them."""

import os
from pathlib import Path
from unittest.mock import patch

import core_judge_support
from core_judge_support import git_in, pool_slot
from pool_support import _spellings, copy_checkouts, hidden


def _files(root):
    return {path.relative_to(root): path.read_bytes()
            for path in root.rglob("*") if path.is_file()}


def test_judge_slots_are_independent_git_checkouts(tmp_path, judge_slot_template, monkeypatch):
    def stale_indexes(template, root, names):
        copy_checkouts(template, root, names)
        # Even minimal stat checks compare whole seconds. A plain copy can
        # preserve mtime and leave both indexes apparently fresh.
        for name in names:
            tracked = root / name / ".gitmodules"
            stat = tracked.stat()
            os.utime(tracked, (stat.st_atime, stat.st_mtime + 10))

    monkeypatch.setattr("pool_support.copy_checkouts", stale_indexes)
    template = judge_slot_template
    before = _files(template)
    first, second = tmp_path / "a space Ω", tmp_path / "b"
    with patch.object(core_judge_support, "build_slot", side_effect=AssertionError("rebuilt slot")):
        slot = pool_slot(first)
        other = pool_slot(second)
    main = first / "main"
    assert hidden(first) == hidden(template)
    old_paths = _spellings(template)
    for path, data in _files(first).items():
        assert not any(old in data for old in old_paths), path
        for root in (template, second):
            if (root / path).exists():
                assert not (first / path).samefile(root / path), path

    for repo in (main, slot):
        # status would repair stale stat information.
        git_in(repo, "-c", "core.checkStat=minimal", "-c", "core.trustctime=false",
               "diff-files", "--quiet")
        assert Path(git_in(repo, "rev-parse", "--show-toplevel").stdout.strip()) == repo
    assert not git_in(main, "status", "--porcelain").stdout
    deleted = "D  docs/vault/z.txt\n"
    assert git_in(slot, "status", "--porcelain").stdout == deleted
    assert git_in(slot, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip() == "HEAD"
    admin = Path(git_in(slot, "rev-parse", "--absolute-git-dir").stdout.strip())
    assert admin.parent == main / ".git/worktrees"
    assert Path((admin / "gitdir").read_text(encoding="utf-8").strip()) == slot / ".git"

    git_in(slot, "commit", "-qm", "only here")
    assert git_in(other, "status", "--porcelain").stdout == deleted
    assert git_in(other, "rev-parse", "HEAD").stdout == git_in(main, "rev-parse", "HEAD").stdout
    assert _files(template) == before


def test_submodule_setup_uses_the_slot_format_and_restores_worker_settings(tmp_path, monkeypatch):
    foreign, routes = core_judge_support.foreign_repository(tmp_path)
    before = _files(foreign)

    monkeypatch.setenv("GIT_DEFAULT_HASH", "sha256")
    monkeypatch.setenv("GIT_DEFAULT_REF_FORMAT", "reftable")
    for key, value in routes.items():
        monkeypatch.setenv(key, value)
    inherited = dict(os.environ)
    slot, checkout, source = core_judge_support.slot_with_submodule(tmp_path)
    git_in(slot, "config", "user.name", "fixture")
    git_in(slot, "branch", "trunk")
    git_in(slot, "commit", "-qm", "fixture deletion and submodule")
    planted = core_judge_support.planted_gitdir(tmp_path, checkout, tmp_path / "marker")
    assert _files(foreign) == before
    assert dict(os.environ) == inherited
    assert git_in(slot, "config", "--local", "user.name").stdout.strip() == "fixture"
    assert git_in(slot, "rev-parse", "trunk").stdout == git_in(slot, "rev-parse", "HEAD^").stdout
    assert git_in(tmp_path, "--git-dir", str(planted), "rev-parse", "HEAD").stdout == (
        git_in(source, "rev-parse", "HEAD").stdout)
    for repo in (slot, checkout, source):
        assert git_in(repo, "rev-parse", "--show-object-format").stdout.strip() == "sha1"
    assert (source / ".git/refs/heads/main").is_file()
    gitlink = git_in(slot, "rev-parse", f":{core_judge_support.SUBMODULE}").stdout
    assert gitlink == git_in(source, "rev-parse", "HEAD").stdout


def test_slot_and_submodule_disable_inherited_commit_signing(tmp_path, monkeypatch):
    slot, checkout, _ = core_judge_support.slot_with_submodule(tmp_path)
    config = tmp_path / "worker.gitconfig"
    config.write_text("[commit]\n    gpgSign = true\n", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    monkeypatch.delenv("GIT_CONFIG", raising=False)
    monkeypatch.delenv("GIT_CONFIG_PARAMETERS", raising=False)
    monkeypatch.delenv("GIT_CONFIG_COUNT", raising=False)

    # Fixture commands already force signing off. Read what plain Git sees.
    for repo in (tmp_path / "main", slot, checkout):
        for scope in (["--local"], []):
            value = git_in(repo, "config", *scope, "--bool", "commit.gpgSign", control=True)
            assert value.stdout.strip() == "false", (repo, scope)


def test_judge_slot_added_to_existing_main_uses_its_current_head(tmp_path):
    first = pool_slot(tmp_path, "review tree")
    main = tmp_path / "main"
    git_in(main, "commit", "--allow-empty", "-qm", "later")
    second = pool_slot(tmp_path)
    assert git_in(second, "log", "-1", "--format=%s").stdout.strip() == "later"
    assert git_in(first, "log", "-1", "--format=%s").stdout.strip() == "fixture"


def test_worker_git_settings_cannot_seed_the_template_or_redirect_a_copy(tmp_path, monkeypatch):
    foreign = tmp_path / "foreign"
    hooks = foreign / "hooks"
    hooks.mkdir(parents=True)
    hook = hooks / "post-checkout"
    hook.write_bytes(b"#!/bin/sh\nexit 1\n")
    hook.chmod(0o755)
    (foreign / "unwanted").touch()
    config = tmp_path / "global"
    config.write_text(f'[core]\n\thooksPath = "{hooks.as_posix()}"\n'
                      '[worktree]\n\tuseRelativePaths = true\n', encoding="utf-8")
    template = tmp_path / "template"
    with monkeypatch.context() as worker:
        worker.setenv("GIT_TEMPLATE_DIR", str(foreign))
        worker.setenv("GIT_CONFIG_GLOBAL", str(config))
        worker.setenv("GIT_CONFIG_PARAMETERS", "'init.defaultBranch'='trunk'")
        worker.setenv("GIT_CONFIG_COUNT", "1")
        worker.setenv("GIT_CONFIG_KEY_0", "core.splitIndex")
        worker.setenv("GIT_CONFIG_VALUE_0", "true")
        original = dict(os.environ)
        core_judge_support.build_slot(template)
        assert dict(os.environ) == original
        worker.setattr(core_judge_support, "_slot_template", lambda: template)
        worker.setenv("GIT_DIR", str(tmp_path / "wrong"))
        worker.setenv("GIT_INDEX_FILE", str(tmp_path / "wrong-index"))
        inherited = dict(os.environ)
        slot = pool_slot(tmp_path / "copy")
        assert dict(os.environ) == inherited
    assert not (tmp_path / "wrong-index").exists()
    assert not (template / "main/.git/unwanted").exists()
    assert (template / "main/.git/HEAD").read_text().strip() == "ref: refs/heads/main"
    assert not list(template.rglob("sharedindex.*"))
    for root in (template, slot.parent):
        admin = root / "main/.git/worktrees/main-wt1"
        assert Path((admin / "gitdir").read_text(encoding="utf-8").strip()) == root / "main-wt1/.git"
