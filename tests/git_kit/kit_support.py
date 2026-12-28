"""Throwaway repositories and a CLI runner for the git kit's tests."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from llm_agents.gitlib import Pinned

SRC = Path(__file__).resolve().parents[2] / "src"
GIT_NOSYSTEM = {"GIT_CONFIG_NOSYSTEM": "1", "GIT_ATTR_NOSYSTEM": "1"}


def isolate_git_home(tmp_path: Path, monkeypatch, **pinned_settings: str) -> None:
    """Keep inherited templates, repository paths and filters out of fixtures.

    A hook can redirect even git add in another cwd to its own index.
    Pinned git already strips GIT_* but still reads HOME and XDG attributes.
    Install scenario-specific settings after this setup.
    """
    home = tmp_path / "git-home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home))
    isolate_git_environment(monkeypatch)
    isolate_pinned_git(monkeypatch, **pinned_settings)


def isolate_pinned_git(monkeypatch, **settings: str) -> None:
    """Restore only fixture settings after the real pin strips all GIT_*."""
    strip = Pinned.environment
    monkeypatch.setattr(Pinned, "environment", staticmethod(
        lambda base=None: {**strip(base), **GIT_NOSYSTEM, **settings}))


def isolate_git_environment(monkeypatch) -> None:
    """Reset ordinary Git without changing the scenario's HOME or XDG paths."""
    for name in list(os.environ):
        if name.upper().startswith("GIT_"):
            monkeypatch.delenv(name)
    for name, value in GIT_NOSYSTEM.items():
        monkeypatch.setenv(name, value)


def git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-c", "user.name=Kit Test", "-c", "user.email=kit@example.invalid",
         "-c", "commit.gpgsign=false", *args], cwd=repo, text=True,
        encoding="utf-8", capture_output=True, check=True)


def out(repo: Path, *args: str) -> str:
    return git(repo, *args).stdout.strip()


def repo(tmp_path: Path, name: str = "repo") -> Path:
    path = tmp_path / name
    path.mkdir()
    git(path, "init", "--quiet")
    git(path, "config", "user.name", "Commit Helper Test")
    git(path, "config", "user.email", "commit-helper@example.invalid")
    return path


def kit_env(**extra: str) -> dict:
    """The environment of a kit script run as `python -m`: the package's
    `src/` first, an inherited commit approval dropped (these repositories
    belong to no worker)."""
    env = {**os.environ, **extra}
    env.pop("CODEX_COMMIT_APPROVAL_STORE", None)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(SRC), *filter(None, [os.environ.get("PYTHONPATH")])])
    env.update(extra)
    return env


def run_kit(module: str, *args: str, cwd: Path, env: dict | None = None
            ) -> subprocess.CompletedProcess:
    """`python -m llm_agents.git.<module> <args>` in `cwd`."""
    return subprocess.run(
        [sys.executable, "-m", f"llm_agents.git.{module}", *args], cwd=cwd,
        text=True, encoding="utf-8", capture_output=True,
        env=env if env is not None else kit_env())


def checkout_with_submodule(tmp_path: Path, submodule_path: str) -> tuple[Path, Path, Path]:
    """Create a source, a parent repository and its linked worktree with a submodule."""
    source = repo(tmp_path, "source")
    (source / "work.txt").write_text("initial\n", encoding="utf-8")
    git(source, "add", "work.txt")
    git(source, "commit", "--quiet", "-m", "Initial")
    main = repo(tmp_path, "main")
    git(main, "-c", "protocol.file.allow=always", "submodule", "add",
        str(source), submodule_path)
    git(main, "commit", "--quiet", "-am", "Submodule")
    slot = tmp_path / "main-wt1"
    git(main, "worktree", "add", "--detach", str(slot))
    git(slot, "-c", "protocol.file.allow=always", "submodule", "update", "--init")
    sub = slot / submodule_path
    git(sub, "config", "user.name", "Commit Test")
    git(sub, "config", "user.email", "test@example.invalid")
    assert Path(out(sub, "rev-parse", "--absolute-git-dir")) == (
        main / ".git/worktrees/main-wt1/modules" / submodule_path)
    return slot, sub, source
