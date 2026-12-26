"""The judge's copied worktrees, before any broker touches them."""

from pathlib import Path

from core_judge_support import git_in, pool_slot
from pool_support import _spellings, hidden


def _files(root):
    return {path.relative_to(root): path.read_bytes()
            for path in root.rglob("*") if path.is_file()}


def test_judge_slots_are_independent_git_checkouts(tmp_path, judge_slot_template):
    template = judge_slot_template
    before = _files(template)
    first, second = tmp_path / "a space Ω", tmp_path / "b"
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
        git_in(repo, "diff-files", "--quiet")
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


def test_judge_slot_added_to_existing_main_uses_its_current_head(tmp_path):
    first = pool_slot(tmp_path, "review tree")
    main = tmp_path / "main"
    git_in(main, "commit", "--allow-empty", "-qm", "later")
    second = pool_slot(tmp_path)
    assert git_in(second, "log", "-1", "--format=%s").stdout.strip() == "later"
    assert git_in(first, "log", "-1", "--format=%s").stdout.strip() == "fixture"
