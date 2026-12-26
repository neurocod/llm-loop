"""The core judge tests' data (`core_policy.CORE_POLICY`): a worker tree and
a pool slot with no project's names in them. The mechanisms are
`llm_agents.codex.testing`, shared with any host's own judge tests."""

import json
import os
import shutil
import time
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from unittest.mock import patch

from llm_agents.codex import testing
from llm_agents.codex.testing import commit_judge, git_in, junction, worker_judge  # noqa: F401

# Every file the core host's entries and the npm judges look for, the
# protected `vault/`, and `sub/` with a package.json of its own.
_TREE = {
    "package.json": json.dumps({"scripts": {
        "test": "vitest run", "check:a": "tool src/a.ts", "dev": "vite"}}),
    "sub/package.json": json.dumps({"scripts": {"test": "vitest run"}}),
    "scripts/plain.mjs": "",
    "node_modules/tsx/dist/loader.mjs": "", "node_modules/typescript/bin/tsc": "",
    "node_modules/vitest/vitest.mjs": "", "node_modules/vite/bin/vite.js": "",
    "node_modules/.bin/vitest.cmd": "", "node_modules/.bin/tsc.cmd": "",
    "node_modules/.bin/tsx.cmd": "",
    "bin/try_patch.py": "", "bin/edit.py": "", "bin/read.py": "", "bin/gen.py": "",
    "bin/agents/start.py": "", "bin/team_launch_all.py": "", "bin/other.py": "",
    "tools/git/commit.py": "",
    "src/a.ts": "", "vault/key.txt": "", ".git/config": "",
}

worker_tree = partial(testing.worker_tree, files=_TREE)

# What the pool slot's main repository tracks: `vault/` at the root and
# below a folder, a declared submodule, and a protected file the slot then
# deletes (`git rm`).
SUBMODULE = "lib/vendor"
_SLOT_FILES = {
    "src/a.ts": "", "tools/git/commit.py": "", "vault/k.txt": "",
    "app/vault/y.txt": "", "app/src/b.ts": "", "docs/vault/z.txt": "",
    ".gitmodules": f'[submodule "vendor"]\n\tpath = {SUBMODULE}\n\turl = ./vendor\n'}


_SLOT = "main-wt1"
_slot_template = None  # Bound by _core_host; standalone mutation runs build in place.


@contextmanager
def _slot_git():
    """Keep worker repository redirects, templates and hooks out of setup.
    Restore the environment before the broker tests exercise their own hooks."""
    with patch.dict(os.environ):
        for key in list(os.environ):
            if key.upper().startswith("GIT_"):
                del os.environ[key]
        # An empty template directory suppresses even Git's sample files.
        # Empty environment values don't survive on Windows.
        os.environ.update(
            GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
            GIT_DEFAULT_REF_FORMAT="files", GIT_DEFAULT_HASH="sha1",
            GIT_CONFIG_PARAMETERS=(
                "'init.templateDir'='' 'core.hooksPath'='/dev/null' "
                "'worktree.useRelativePaths'='false' 'core.splitIndex'='false' "
                "'init.defaultBranch'='main' 'commit.gpgSign'='false'"))
        yield


@_slot_git()
def build_slot(tmp_path, name=_SLOT):
    return testing.pool_slot(tmp_path, _SLOT_FILES, ["docs/vault/z.txt"], name)


def pool_slot(tmp_path, name=_SLOT):
    """Copy the first detached slot. Let git register siblings against the
    current main and choose the admin directory for nonstandard names."""
    names = ("main", name)
    if (_slot_template is None or name != _SLOT
            or any((tmp_path / repo).exists() for repo in names)):
        return build_slot(tmp_path, name)

    from pool_support import copy_checkouts
    # .gitmodules has only a relative URL. Refresh both stat caches without
    # resetting the staged deletion in the slot.
    copy_checkouts(_slot_template(), tmp_path, names)
    with _slot_git():
        for repo in names:
            git_in(tmp_path / repo, "update-index", "--refresh")
    return tmp_path / name


def slot_with_submodule(tmp_path):
    """`pool_slot` with its declared submodule added and checked out."""
    slot = pool_slot(tmp_path)
    with _slot_git():
        checkout, source = testing.add_submodule(tmp_path, slot, SUBMODULE, "vendor")
    return slot, checkout, source


def scratch_message(tmp_path: Path, text: str = "Slot work\n") -> Path:
    """`<tmp_path>/scratch/msg.txt` holding `text`: the judge reads a `-F`
    file when it grants the commit (`command_commit._message_snapshot`)."""
    message = tmp_path / "scratch" / "msg.txt"
    message.parent.mkdir(parents=True, exist_ok=True)
    message.write_text(text, encoding="utf-8")
    return message


def planted_gitdir(tmp_path: Path, sub: Path, marker: Path) -> Path:
    """A copy of `sub`'s repository where the worker could write it (its
    scratch) whose config names a program as fsmonitor and as the `evil`
    clean filter; the program appends to `marker` and passes its input
    through."""
    script = tmp_path / "scratch" / "planted.sh"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_bytes(f"#!/bin/sh\necho ran >> '{marker.as_posix()}'\ncat\n".encode("utf-8"))
    script.chmod(0o755)
    real = git_in(sub, "rev-parse", "--absolute-git-dir").stdout.strip()
    planted = tmp_path / "scratch" / "planted.git"
    shutil.copytree(real, planted)
    for key, value in (("core.worktree", sub.as_posix()), ("core.fsmonitor", script.as_posix()),
                       ("filter.evil.clean", script.as_posix())):
        git_in(tmp_path, "config", "--file", str(planted / "config"), key, value)
    return planted


def point(git_file: Path, gitdir: Path) -> None:
    # Git marks the file hidden on Windows; opening it with 'w' is refused.
    with git_file.open("r+", encoding="utf-8") as stream:
        stream.write(f"gitdir: {gitdir}\n")
        stream.truncate()


def nested_filter(tmp_path: Path, sub: Path) -> Path:
    """`sub/.git` pointed at `planted_gitdir`, every file
    of `sub` filtered `evil`, and its tracked `work.txt` touched (same size,
    new mtime), so the next git that asks whether `sub` is dirty runs the
    planted filter. The marker the filter writes."""
    marker = tmp_path / "nested-filter.txt"
    point(sub / ".git", planted_gitdir(tmp_path, sub, marker))
    (sub / ".gitattributes").write_text("* filter=evil\n", encoding="utf-8")
    later = time.time() + 10
    os.utime(sub / "work.txt", (later, later))
    return marker
