"""The worktree pool the land and live-worker tests act on: throwaway
repositories, and the pool's commands run in this process.

`repos` hands each test an upstream for the submodule, a main checkout that
records it at `sub`, and a pool slot `main-wt2` on branch `wt2` whose own
submodule clone makes the bumped commit (never pushed upstream, the way a
slot's submodule commit sits before its push). A pytest plugin of
`tests/conftest.py`: a session fixture imported by several test modules is set
up once for each, and pytest 9.1 may lose the fixtures of a conftest in this
folder (`_core_host` there).
"""

import ctypes
import io
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

from llm_agents.git import worktree
from kit_support import GIT_NOSYSTEM, isolate_git_home, isolate_pinned_git

# What `copy_pool` and the tests take for granted about git, and what a user's
# own settings or a later git's defaults may have otherwise.
_CONFIG = {
    "protocol.file.allow": "always",  # `submodule add/update` from a local path
    "user.name": "Land test",
    "user.email": "test@example.com",
    "commit.gpgsign": "false",
    # The empty host's main branch (`PoolHost.main_branch`).
    "init.defaultBranch": "main",
    "core.splitIndex": "false",  # an index is one file, `index`
    "init.templateDir": "",  # no hooks and no files that git did not write
}
# One variable for the whole config: it outranks the files and
# GIT_CONFIG_COUNT, and it can say the empty `init.templateDir`, which
# GIT_CONFIG_VALUE_<n> cannot on Windows (git reads an empty variable there
# as an unset one).
_ENVIRONMENT = {
    "GIT_CONFIG_PARAMETERS": " ".join(f"'{key}'='{value}'" for key, value in _CONFIG.items()),
    "GIT_DEFAULT_REF_FORMAT": "files",  # a branch is a file under refs/heads
    "GIT_DEFAULT_HASH": "sha1",
}
UPSTREAM, MAIN, SLOT = "upstream", "main", "main-wt2"


def run(cwd, *args, env=None):
    return subprocess.run(["git", *args], cwd=cwd, env=env, check=True, capture_output=True,
                          text=True).stdout.strip()


def commit_file(repo, name, text):
    (repo / name).write_text(text, encoding="utf-8")
    run(repo, "add", name)
    run(repo, "commit", "-q", "-m", f"{name}: {text}")
    return run(repo, "rev-parse", "HEAD")


def set_git_config(monkeypatch, root):
    """`_ENVIRONMENT` for every git of the test, over the user's settings."""
    isolate_git_home(root, monkeypatch, **_ENVIRONMENT)
    for name, value in _ENVIRONMENT.items():
        monkeypatch.setenv(name, value)


def configure_child_git(monkeypatch):
    """A child inherits the pool's HOME but needs its own pinned Git patch."""
    isolate_pinned_git(monkeypatch, **_ENVIRONMENT)
    env = worktree.Pinned.environment()
    for key, expected in {**GIT_NOSYSTEM, **_ENVIRONMENT}.items():
        if env.get(key) != expected:
            raise AssertionError(f"contender lost {key}")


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


# The files git writes an absolute path into; the reflogs (`logs/`) too.
_PATH_FILES = {".git", ".gitmodules", "config", "gitdir"}


def move_paths(folder, moves):
    """Replace each (before, after) of `moves` in the git files under `folder`
    that name paths. A link is left alone: what it leads to is not the copy's."""
    for where, folders, files in os.walk(folder):
        if "objects" in folders:
            folders.remove("objects")
        reflogs = "logs" in Path(where).relative_to(folder).parts
        for file in files:
            path = os.path.join(where, file)
            if not (reflogs or file in _PATH_FILES) or os.path.islink(path):
                continue
            # In place: a worktree's `.git` is hidden on Windows, and "wb" may
            # not create over a hidden file.
            with open(path, "r+b") as stream:
                old = new = stream.read()
                for before, after in moves:
                    new = new.replace(before, after)
                if new != old:
                    stream.seek(0)
                    stream.write(new)
                    stream.truncate()


def hidden(folder):
    """What Windows hides under `folder`, relative to it: git hides every `.git`."""
    if os.name != "nt":
        return []
    return [path.relative_to(folder) for path in sorted(folder.rglob(".*"))
            if path.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_HIDDEN]


def copy_checkouts(template, root, names):
    """Copy independent trees and relocate git's paths. The caller refreshes
    each index and handles any paths in committed content."""
    moves = list(zip(_spellings(template), _spellings(root)))
    for name in names:
        shutil.copytree(template / name, root / name, symlinks=True)
        move_paths(root / name, moves)
        # `copytree` drops the attribute from folders, and before Python 3.12
        # from files; code that opens a hidden `.git` with "w" fails, and must
        # fail in a copy too.
        for path in hidden(template / name):
            if not ctypes.windll.kernel32.SetFileAttributesW(
                    str(root / name / path), stat.FILE_ATTRIBUTE_HIDDEN):
                raise ctypes.WinError()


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
    copy_checkouts(template, root, (UPSTREAM, MAIN, SLOT))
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
        set_git_config(monkeypatch, root)
        build_pool(root)
    return root


@pytest.fixture
def repos(tmp_path, monkeypatch, pool_template):
    """(main checkout, slot, the submodule commit both record), with the
    pool's commands pointed at them."""
    set_git_config(monkeypatch, tmp_path)
    copy_pool(pool_template, tmp_path)
    main, slot = tmp_path / MAIN, tmp_path / SLOT
    base = run(tmp_path / UPSTREAM, "rev-parse", "HEAD")
    monkeypatch.setattr(worktree, "HOST", worktree.EMPTY)
    monkeypatch.setattr(worktree, "main_dir", lambda: main)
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
