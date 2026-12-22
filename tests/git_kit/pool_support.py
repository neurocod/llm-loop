"""The worktree pool the land and live-worker tests act on: throwaway
repositories, and the pool's commands run in this process.

`repos` hands each test an upstream for the submodule, a main checkout that
records it at `sub`, and a pool slot `main-wt2` on branch `wt2` whose own
submodule clone makes the bumped commit (never pushed upstream, the way a
slot's submodule commit sits before its push). A fixture is registered by
importing it, with `pool_template` beside `repos`.
"""

import io
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from llm_agents.git import worktree

_CONFIG = {
    "protocol.file.allow": "always",  # `submodule add/update` from a local path
    "user.name": "Land test",
    "user.email": "test@example.com",
    "commit.gpgsign": "false",
    # The empty host's main branch (`PoolHost.main_branch`).
    "init.defaultBranch": "main",
}
UPSTREAM, MAIN, SLOT = "upstream", "main", "main-wt2"


def run(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout.strip()


def commit_file(repo, name, text):
    (repo / name).write_text(text, encoding="utf-8")
    run(repo, "add", name)
    run(repo, "commit", "-q", "-m", f"{name}: {text}")
    return run(repo, "rev-parse", "HEAD")


def set_git_config(monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_COUNT", str(len(_CONFIG)))
    for i, (key, value) in enumerate(_CONFIG.items()):
        monkeypatch.setenv(f"GIT_CONFIG_KEY_{i}", key)
        monkeypatch.setenv(f"GIT_CONFIG_VALUE_{i}", value)


def build_pool(root):
    """The three repositories, made by git in `root`."""
    upstream, main, slot = root / UPSTREAM, root / MAIN, root / SLOT
    for repo in (upstream, main):
        repo.mkdir(parents=True)
        run(repo, "init", "-q")
    commit_file(upstream, "a.txt", "one")
    commit_file(main, "readme.txt", "main")
    run(main, "submodule", "add", "-q", str(upstream), "sub")
    run(main, "commit", "-q", "-m", "add sub")
    run(main, "worktree", "add", "-q", "-b", "wt2", str(slot))
    run(slot, "submodule", "update", "-q", "--init", "--", "sub")


def _spellings(root):
    """`root` as git writes it: escaped in a config, with slashes, plain."""
    return [text.encode("utf-8") for text in
            (str(root).replace("\\", "\\\\"), root.as_posix(), str(root))]


def copy_pool(template, root):
    """The pool `build_pool` made in `template`, as if it had made it in `root`.

    Every file is the copy's own, and so is every path: git names the upstream,
    the slot and its admin directory by absolute path in configs, `gitdir`
    files and the committed `.gitmodules`. Moved rather than reused in place
    for each test: `worktree` caches answers by path for the life of the
    process. What still tells a copy from a pool built in place is one amended
    commit and one reset in the reflogs.

    Why copy: 204 tests take a pool, and building it, `submodule add` and
    `submodule update` above all, was 548 s of the 1009 s they ran (measured
    2026-12-22 on a busy machine)."""
    moves = list(zip(_spellings(template), _spellings(root)))
    for name in (UPSTREAM, MAIN, SLOT):
        shutil.copytree(template / name, root / name, symlinks=True)
        for folder, folders, files in os.walk(root / name):
            if "objects" in folders:
                folders.remove("objects")
            for file in files:
                if file == "index" or file.endswith(".sample"):
                    continue
                path = os.path.join(folder, file)
                with open(path, "rb") as stream:
                    old = new = stream.read()
                for before, after in moves:
                    new = new.replace(before, after)
                if new != old:
                    # In place: a worktree's `.git` is hidden on Windows, and
                    # "wb" may not create over a hidden file.
                    with open(path, "r+b") as stream:
                        stream.write(new)
                        stream.truncate()
    main, slot = root / MAIN, root / SLOT
    run(main, "commit", "-q", "--amend", "--no-edit", "--", ".gitmodules")
    # Where `worktree add` leaves the branch's commit (not every git does), the
    # reset would leave the template's.
    orig_head = main / ".git" / "worktrees" / SLOT / "ORIG_HEAD"
    left = orig_head.exists()
    run(slot, "reset", "-q", "--hard", "main")
    if left:
        shutil.copyfile(main / ".git" / "refs" / "heads" / "main", orig_head)
    else:
        orig_head.unlink()
    # An index holds its files' creation times, which a copy does not keep.
    for repo in (root / UPSTREAM, main / "sub", slot / "sub"):
        run(repo, "update-index", "-q", "--refresh")


@pytest.fixture(scope="session")
def pool_template(tmp_path_factory):
    """The pool every test's own is copied from; read only."""
    root = tmp_path_factory.mktemp("pool-template")
    with pytest.MonkeyPatch.context() as monkeypatch:
        set_git_config(monkeypatch)
        build_pool(root)
    return root


@pytest.fixture
def repos(tmp_path, monkeypatch, pool_template):
    """(main checkout, slot, the submodule commit both record), with the
    pool's commands pointed at them."""
    set_git_config(monkeypatch)
    copy_pool(pool_template, tmp_path)
    main, slot = tmp_path / MAIN, tmp_path / SLOT
    base = run(tmp_path / UPSTREAM, "rev-parse", "HEAD")
    monkeypatch.setattr(worktree, "HOST", worktree.EMPTY)
    monkeypatch.setattr(worktree, "main_dir", lambda: main)
    # Bound git strips the environment's GIT_CONFIG_*; permit the throwaway
    # local sources without changing command arguments observed by binding tests.
    strip = worktree.Pinned.environment
    monkeypatch.setattr(worktree.Pinned, "environment", staticmethod(lambda base=None: {
        **strip(base), "GIT_CONFIG_PARAMETERS": "'protocol.file.allow'='always'"}))
    pool_slot = worktree.Slot(2, slot, "wt2", "", False)
    monkeypatch.setattr(worktree, "find_slot", lambda spec: pool_slot)
    return main, slot, base


def bump_in_slot(slot):
    """A new submodule commit made in the slot's clone, recorded by the slot's branch."""
    new = commit_file(slot / "sub", "a.txt", "two")
    run(slot, "add", "sub")
    run(slot, "commit", "-q", "-m", "bump sub")
    return new


def bump_in_main(main):
    """A submodule commit made in the MAIN checkout's clone and recorded on
    master, pushed nowhere: what master holds after a land, before the push."""
    new = commit_file(main / "sub", "a.txt", "landed")
    run(main, "add", "sub")
    run(main, "commit", "-q", "-m", "bump sub on master")
    return new


def command(*argv):
    args = worktree.build_parser().parse_args(list(argv))
    return args.func(args)


def land():
    assert command("land", "wt2", "--no-push") == 0


def bump_main_with(main, incoming):
    """The main branch's gitlink moves to a commit that adds `incoming`."""
    (main / "sub" / incoming).parent.mkdir(parents=True, exist_ok=True)
    landed = commit_file(main / "sub", incoming, "incoming")
    run(main, "add", "sub")
    run(main, "commit", "-q", "-m", f"bump sub with {incoming}")
    return landed


def ignore_in_slot_clone(slot, *patterns):
    admin = Path(run(slot / "sub", "rev-parse", "--absolute-git-dir"))
    (admin / "info").mkdir(exist_ok=True)
    (admin / "info" / "exclude").write_text("".join(f"{p}\n" for p in patterns), encoding="utf-8")


def first_free_hook(monkeypatch, slot):
    """The create hook with no assignment and no slot asked for by name;
    returns what it printed to the harness."""
    monkeypatch.setattr(worktree, "list_slots", lambda: [worktree.Slot(2, slot, "wt2", "", False)])
    monkeypatch.setattr(worktree, "is_permitted", lambda path: True)
    monkeypatch.setattr(worktree, "push_main_branch", lambda: True)
    monkeypatch.setattr(worktree.sys, "stdin", io.StringIO('{"name": "agent", "session_id": "s"}'))
    printed = io.StringIO()
    monkeypatch.setattr(worktree.sys, "__stdout__", printed)
    assert command("hook-create") == 0
    return printed.getvalue().strip()


def held_by_the_hook(monkeypatch, slot, reason):
    with pytest.raises(worktree.Fail, match="no free slot") as refused:
        first_free_hook(monkeypatch, slot)
    assert reason in str(refused.value)
