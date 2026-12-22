"""`pool_support.copy_pool`: a copy is the pool git would have built there, and
shares nothing with its template."""

import hashlib
import re
import subprocess

from pool_support import (  # noqa: F401 -- pool_template is a fixture
    MAIN, SLOT, UPSTREAM, _spellings, build_pool, bump_in_main, bump_in_slot, commit_file,
    copy_pool, pool_template, run, set_git_config)

_ID = re.compile(rb"\b[0-9a-f]{40}\b")
_CHECKOUTS = (UPSTREAM, MAIN, f"{MAIN}/sub", SLOT, f"{SLOT}/sub")


def _files(root):
    return [path for path in sorted(root.rglob("*")) if path.is_file()]


def _described(root):
    """What a test may read of a pool: every file git keeps for it but the
    objects, the indexes and the reflogs, `root` in them written `<root>`; and
    each checkout's branch, history, config and submodules as git tells them."""
    kept = {}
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
    set_git_config(monkeypatch)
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


def test_work_in_a_copy_leaves_the_template_alone(tmp_path, monkeypatch, pool_template):
    def digest():
        return {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in _files(pool_template)}

    set_git_config(monkeypatch)
    before = digest()
    copy_pool(pool_template, tmp_path)
    main, slot = tmp_path / MAIN, tmp_path / SLOT
    commit_file(tmp_path / UPSTREAM, "a.txt", "upstream moved")
    bump_in_slot(slot)
    bump_in_main(main)
    run(slot / "sub", "push", "-q", "origin", "HEAD:refs/heads/pushed")
    run(main, "worktree", "lock", str(slot))
    assert digest() == before
