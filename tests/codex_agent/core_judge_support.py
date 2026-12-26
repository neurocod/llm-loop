"""The core judge tests' data (`core_policy.CORE_POLICY`): a worker tree and
a pool slot with no project's names in them. The mechanisms are
`llm_agents.codex.testing`, shared with any host's own judge tests."""

import json
import os
import shlex
import shutil
import time
from functools import partial
from pathlib import Path

from llm_agents.codex import testing
from llm_agents.codex.testing import (  # noqa: F401
    commit_judge, foreign_repository, git_in, junction, worker_judge)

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
    for repo in names:
        git_in(tmp_path / repo, "update-index", "--refresh")
    return tmp_path / name


def slot_with_submodule(tmp_path):
    """`pool_slot` with its declared submodule added and checked out."""
    slot = pool_slot(tmp_path)
    checkout, source = testing.add_submodule(tmp_path, slot, SUBMODULE, "vendor")
    return slot, checkout, source


def scratch_message(tmp_path: Path, text: str = "Slot work\n") -> Path:
    """`<tmp_path>/scratch/msg.txt` holding `text`: the judge reads a `-F`
    file when it grants the commit (`command_commit._message_snapshot`)."""
    message = tmp_path / "scratch" / "msg.txt"
    message.parent.mkdir(parents=True, exist_ok=True)
    message.write_text(text, encoding="utf-8")
    return message


def _recorder(marker: Path) -> str:
    script = marker.parent / "scratch" / (marker.stem + ".sh")
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_bytes(f"#!/bin/sh\necho ran >> {shlex.quote(marker.as_posix())}\ncat\n".encode("utf-8"))
    script.chmod(0o755)
    return shlex.quote(script.as_posix())


def planted_gitdir(tmp_path: Path, sub: Path, marker: Path) -> Path:
    """A worker-writable copy of the repository with a recording fsmonitor."""
    real = git_in(sub, "rev-parse", "--absolute-git-dir").stdout.strip()
    planted = tmp_path / "scratch" / "planted.git"
    shutil.copytree(real, planted)
    for key, value in (("core.worktree", sub.as_posix()), ("core.fsmonitor", _recorder(marker))):
        git_in(tmp_path, "config", "--file", str(planted / "config"), key, value)
    return planted


def point(git_file: Path, gitdir: Path) -> None:
    # Git marks the file hidden on Windows; opening it with 'w' is refused.
    with git_file.open("r+", encoding="utf-8") as stream:
        stream.write(f"gitdir: {gitdir}\n")
        stream.truncate()


def nested_filter(tmp_path: Path, sub: Path) -> tuple[Path, Path]:
    """`sub/.git` pointed at `planted_gitdir`, every file
    of `sub` filtered `evil`, and its tracked `work.txt` touched (same size,
    new mtime), so the next git that asks whether `sub` is dirty runs the
    planted filter. Return separate markers so fsmonitor alone cannot
    satisfy the filter control."""
    # Exercise both shell commands and their redirections even on a simple temp path.
    records = tmp_path / "worker's records"
    marker = records / "nested-filter.txt"
    monitor = records / "fsmonitor.txt"
    planted = planted_gitdir(tmp_path, sub, monitor)
    git_in(tmp_path, "config", "--file", str(planted / "config"), "filter.evil.clean", _recorder(marker))
    point(sub / ".git", planted)
    (sub / ".gitattributes").write_text("* filter=evil\n", encoding="utf-8")
    later = time.time() + 10
    os.utime(sub / "work.txt", (later, later))
    return marker, monitor
