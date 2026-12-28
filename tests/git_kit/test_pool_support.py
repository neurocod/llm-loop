"""`pool_support.copy_pool`: a copy is the pool git would have built there, and
shares nothing with its template."""

import ctypes
import hashlib
import os
import re
import subprocess
from pathlib import Path

import pytest

from kit_support import isolate_git_environment
from llm_agents.codex.testing import redirected_fixture
from llm_agents.git import worktree
from pool_support import (
    MAIN, SLOT, UPSTREAM, _spellings, build_pool, bump_in_main, bump_in_slot, commit_file,
    copy_pool, hidden, move_paths, run, set_git_config)

_ID = re.compile(rb"\b[0-9a-f]{40}\b")
_CHECKOUTS = (UPSTREAM, MAIN, f"{MAIN}/sub", SLOT, f"{SLOT}/sub")


def _files(root):
    return [path for path in sorted(root.rglob("*")) if path.is_file()]


def _described(root):
    """What a test may read of a pool: every file git keeps for it but the
    objects, the indexes and the reflogs, `root` in them written `<root>`; and
    each checkout's branch, history, config and submodules as git tells them."""
    kept = {"hidden": hidden(root)}
    for path in _files(root):
        where = path.relative_to(root)
        if {"objects", "logs"} & set(where.parts) or path.name == "index":
            continue
        data = path.read_bytes()
        for spelling in _spellings(root):
            data = data.replace(spelling, b"<root>")
        # A commit id takes in the time and `.gitmodules`: not comparable.
        kept[where.as_posix()] = _ID.sub(b"<id>", data)
    for name in _CHECKOUTS:
        checkout = root / name
        kept[f"git {name}"] = [
            # First: exit 1 names a stale index, which `status` would refresh.
            subprocess.run(["git", "diff-files", "--quiet"], cwd=checkout).returncode,
            run(checkout, "status", "--porcelain", "--branch"),
            run(checkout, "log", "--format=%s"),
            run(checkout, "ls-files"),
            [line.split()[1] for line in run(checkout, "submodule", "status").splitlines()]]
    main = run(root / MAIN, "rev-parse", "main")
    kept["one commit"] = run(root / SLOT, "rev-parse", "wt2") == main
    orig_head = root / MAIN / ".git" / "worktrees" / SLOT / "ORIG_HEAD"
    kept["ORIG_HEAD"] = orig_head.exists() and orig_head.read_text().strip() == main
    return kept


def test_a_copied_pool_is_the_one_git_builds_in_place(tmp_path, monkeypatch, pool_template):
    set_git_config(monkeypatch, tmp_path)
    built, copied = tmp_path / "built", tmp_path / "copied"
    build_pool(built)
    copied.mkdir()
    copy_pool(pool_template, copied)
    expected, found = _described(built), _described(copied)
    assert found.keys() == expected.keys()
    assert {key: found[key] for key in found if found[key] != expected[key]} == {}
    # Committed and registered under its own paths, the template's nowhere.
    assert run(copied / MAIN, "config", "--blob", "HEAD:.gitmodules",
               "submodule.sub.url") == str(copied / UPSTREAM)
    for path in _files(copied):
        if "objects" not in path.parts:
            data = path.read_bytes()
            assert not any(old in data for old in _spellings(pool_template)), path


def test_bound_pool_git_ignores_system_settings(repos, tmp_path):
    main, _, _ = repos
    system = tmp_path / "system.gitconfig"
    system.write_text('[filter "fixture"]\n\tclean = cat\n', encoding="utf-8")
    # Substitute the system file at launch, after the pin strips GIT_*.
    env = worktree.Pinned.environment()
    env["GIT_CONFIG_SYSTEM"] = str(system)
    assert run(main, "config", "--default", "none", "filter.fixture.clean", env=env) == "none"
    assert env.get("GIT_ATTR_NOSYSTEM") == "1"
    # Older Git does not report this path even when system attributes are enabled.
    enabled = run(main, "var", "-l", env=dict(env, GIT_ATTR_NOSYSTEM="0"))
    if "GIT_ATTR_SYSTEM=" in enabled:
        assert "GIT_ATTR_SYSTEM=" not in run(main, "var", "-l", env=env)
    env["GIT_CONFIG_NOSYSTEM"] = "0"
    assert run(main, "config", "filter.fixture.clean", env=env) == "cat"


def test_pool_setup_ignores_user_clean_filters(tmp_path, monkeypatch):
    check_unchanged = redirected_fixture(tmp_path, monkeypatch)
    # The positive control runs after the pool restores this environment.
    isolate_git_environment(monkeypatch)
    home, xdg = tmp_path / "user", tmp_path / "xdg"
    home.mkdir()
    (xdg / "git").mkdir(parents=True)
    (home / ".gitconfig").write_text(
        '[filter "user"]\n\tclean = false\n\trequired = true\n', encoding="utf-8")
    (xdg / "git" / "attributes").write_text("*.txt filter=user\n", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(home / ".gitconfig"))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))

    repo = tmp_path / UPSTREAM
    with monkeypatch.context() as pool:
        set_git_config(pool, tmp_path)
        run(tmp_path, "init", "-q", UPSTREAM)
        commit_file(repo, "a.txt", "one")
        assert run(repo, "show", "HEAD:a.txt") == "one"
        for env in (None, worktree.Pinned.environment()):
            assert run(repo, "check-attr", "filter", "--", "a.txt", env=env) == "a.txt: filter: unspecified"
            assert run(repo, "config", "--default", "none", "filter.user.clean", env=env) == "none"
    assert Path(run(repo, "rev-parse", "--show-toplevel")).samefile(repo)
    assert run(repo, "check-attr", "filter", "--", "a.txt") == "a.txt: filter: user"
    assert run(repo, "config", "filter.user.clean") == "false"
    with pytest.raises(subprocess.CalledProcessError) as failed:
        run(repo, "hash-object", "a.txt")
    assert "user" in failed.value.stderr
    check_unchanged()


def test_the_user_s_git_settings_stay_out_of_a_pool(tmp_path, monkeypatch):
    """A split index, refs in one table and a template folder of the user's own
    each give a repository other files than the copy knows how to move."""
    template_dir = tmp_path / "user-template"
    (template_dir / "hooks").mkdir(parents=True)
    (template_dir / "hooks" / "pre-commit").write_text("exit 1\n", encoding="utf-8")
    settings = tmp_path / "user.gitconfig"
    settings.write_text(f"[core]\n\tsplitIndex = true\n[init]\n\tdefaultRefFormat = reftable\n"
                        f"\ttemplateDir = {template_dir.as_posix()}\n", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_PARAMETERS", "'core.splitIndex=true'")
    monkeypatch.setenv("GIT_DEFAULT_REF_FORMAT", "reftable")
    monkeypatch.setenv("GIT_TEMPLATE_DIR", str(template_dir))
    set_git_config(monkeypatch, tmp_path)
    # Keep the conflicting file visible beneath the pool's command-line settings.
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(settings))
    assert run(tmp_path, "config", "--global", "core.splitIndex") == "true"
    template, copied = tmp_path / "template", tmp_path / "copied"
    build_pool(template)
    copied.mkdir()
    copy_pool(template, copied)
    assert _described(copied) == _described(template)
    names = {part for path in _files(copied) for part in path.relative_to(copied).parts}
    assert not {name for name in names
                if name in ("reftable", "pre-commit") or name.startswith("sharedindex.")}


@pytest.mark.skipif(os.name != "nt", reason="the hidden attribute is Windows'")
def test_a_copy_that_cannot_hide_a_file_is_refused(tmp_path, monkeypatch, pool_template):
    monkeypatch.setattr(ctypes.windll.kernel32, "SetFileAttributesW", lambda *_: 0)
    with pytest.raises(OSError):
        copy_pool(pool_template, tmp_path)


def test_only_git_s_own_path_files_are_moved(tmp_path):
    """Never through a link: its target lies outside the copy."""
    outside = tmp_path / "outside"
    outside.write_bytes(b"at /old")
    pool = tmp_path / "pool"
    (pool / "logs" / "refs").mkdir(parents=True)
    for name in ("config", "gitdir", "logs/refs/main", "a.txt"):
        (pool / name).write_bytes(b"at /old")
    move_paths(pool, [(b"/old", b"/newer")])
    assert {path.relative_to(pool).as_posix(): path.read_bytes() for path in _files(pool)} == {
        "config": b"at /newer", "gitdir": b"at /newer", "logs/refs/main": b"at /newer",
        "a.txt": b"at /old"}
    try:
        (pool / ".gitmodules").symlink_to(outside)
    except OSError:
        pytest.skip("this user may not create symlinks")
    move_paths(pool, [(b"/old", b"/newer")])
    assert outside.read_bytes() == b"at /old"


def test_work_in_a_copy_leaves_the_template_alone(tmp_path, monkeypatch, pool_template):
    def digest():
        return {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in _files(pool_template)}

    set_git_config(monkeypatch, tmp_path)
    before = digest()
    copy_pool(pool_template, tmp_path)
    main, slot = tmp_path / MAIN, tmp_path / SLOT
    commit_file(tmp_path / UPSTREAM, "a.txt", "upstream moved")
    bump_in_slot(slot)
    bump_in_main(main)
    run(slot / "sub", "push", "-q", "origin", "HEAD:refs/heads/pushed")
    run(main, "worktree", "lock", str(slot))
    assert digest() == before
