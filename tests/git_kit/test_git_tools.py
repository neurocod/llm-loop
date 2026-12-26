"""The kit's small pieces: the slot naming rule, the union resolver, the
gitlink check and the overlap report."""

import json
import os
import subprocess

import pytest

from kit_support import git, isolate_git_home, out, repo as make_repo, run_kit
from llm_agents.codex.testing import isolate_fixture_git, planted_hook_control, redirected_fixture
from llm_agents.git import check_gitlinks, slots, union_conflicts


def test_slot_names_round_trip_and_fold_case():
    assert slots.slot_dir_name("Repo", 3) == "Repo-wt3"
    assert slots.slot_number("Repo", "repo-WT3") == 3
    assert slots.slot_number("Repo", "Repo-wt") is None
    assert slots.slot_number("Repo", "Other-wt3") is None
    assert slots.SLOT_NAME_RE.match(slots.slot_name(12))


def test_pool_slot_is_a_linked_worktree_named_after_its_main(tmp_path, monkeypatch):
    isolate_git_home(tmp_path, monkeypatch)
    main = make_repo(tmp_path, "main")
    git(main, "commit", "-q", "--allow-empty", "-m", "Initial")
    git(main, "worktree", "add", "-q", "--detach", str(tmp_path / "main-wt1"))
    git(main, "worktree", "add", "-q", "--detach", str(tmp_path / "review"))
    assert slots.pool_slot(tmp_path / "main-wt1")
    assert not slots.pool_slot(tmp_path / "review")
    assert not slots.pool_slot(main)


TEXT = "a\n<<<<<<< ours\nx\n=======\ny\n>>>>>>> theirs\nb\n"


@pytest.mark.parametrize(("spec", "body"), [("ours,theirs", "x\ny\n"), ("theirs,ours", "y\nx\n"),
                                            ("ours", "x\n"), ("theirs", "y\n")])
def test_a_union_keeps_the_sides_in_the_order_asked(spec, body):
    assert union_conflicts.resolve(TEXT, {}, spec) == (f"a\n{body}b\n", 1)


def test_a_diff3_hunk_needs_a_human():
    with pytest.raises(SystemExit, match="diff3"):
        union_conflicts.resolve("<<<<<<< o\nx\n||||||| base\nz\n=======\ny\n>>>>>>> t\n", {}, "ours")


def test_the_union_cli_writes_lf_on_every_platform(tmp_path):
    """Read with universal newlines, written untranslated: no CRLF appears on
    Windows, and a CRLF file comes back LF."""
    path = tmp_path / "c.txt"
    path.write_bytes(TEXT.replace("\n", "\r\n").encode())
    done = run_kit("union_conflicts", str(path), cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert path.read_bytes() == b"a\nx\ny\nb\n"


def test_an_undeclared_gitlink_is_named(tmp_path, monkeypatch):
    isolate_git_home(tmp_path, monkeypatch)
    repo = make_repo(tmp_path)
    nested = make_repo(repo, "vendor")
    git(nested, "commit", "-q", "--allow-empty", "-m", "Nested")
    git(repo, "add", "vendor")
    problems = check_gitlinks.check([], cwd=str(repo))
    assert len(problems) == 1 and problems[0].startswith("vendor: recorded as a submodule")


def test_fixture_git_drops_inherited_command_line_filters(tmp_path, monkeypatch):
    # Outside the pool, no fixture-specific parameters replace inherited ones.
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "filter.user.clean")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "false")
    monkeypatch.setenv("GIT_CONFIG_PARAMETERS", "'filter.user.required'='true'")
    isolate_git_home(tmp_path, monkeypatch)
    for key in ("filter.user.clean", "filter.user.required"):
        assert out(tmp_path, "config", "--default", "none", key) == "none"


def test_fixture_git_disables_system_config_and_attributes(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "0")
    monkeypatch.setenv("GIT_ATTR_NOSYSTEM", "0")
    isolate_git_home(tmp_path, monkeypatch)
    assert os.environ.get("GIT_CONFIG_NOSYSTEM") == "1"
    assert os.environ.get("GIT_ATTR_NOSYSTEM") == "1"

    # Point Git at a disposable system file after setup to exercise NOSYSTEM.
    system = tmp_path / "system.gitconfig"
    system.write_text("[fixture]\n\tmachine = inherited\n", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", str(system))
    assert out(tmp_path, "config", "--default", "none", "fixture.machine") == "none"
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "0")
    assert out(tmp_path, "config", "fixture.machine") == "inherited"


def test_fixture_git_ignores_an_inherited_template_hook(tmp_path, monkeypatch):
    template = tmp_path / "template"
    hook = template / "hooks" / "pre-commit"
    hook.parent.mkdir(parents=True)
    hook.write_bytes(b"#!/bin/sh\necho template-refusal >&2\nexit 1\n")
    hook.chmod(0o755)
    isolate_fixture_git(tmp_path, monkeypatch)
    monkeypatch.setenv("GIT_TEMPLATE_DIR", str(template))
    with planted_hook_control(monkeypatch):
        control = make_repo(tmp_path, "control")
        with pytest.raises(subprocess.CalledProcessError) as refused:
            git(control, "commit", "--allow-empty", "-m", "Control")
        assert "template-refusal" in refused.value.stderr

    isolate_git_home(tmp_path, monkeypatch)
    repo = make_repo(tmp_path)
    git(repo, "commit", "--allow-empty", "-m", "Fixture")
    assert not (repo / ".git/hooks/pre-commit").exists()


def test_fixture_git_stages_only_in_its_own_index(tmp_path, monkeypatch):
    check_unchanged = redirected_fixture(tmp_path, monkeypatch)
    try:
        isolate_git_home(tmp_path, monkeypatch)
        repo = make_repo(tmp_path)
        (repo / "work.txt").write_text("fixture", encoding="utf-8")
        git(repo, "add", "work.txt")
        assert out(repo, "show", ":work.txt") == "fixture"
        assert (repo / ".git/index").is_file()
    finally:
        check_unchanged()


def test_the_overlap_report_names_files_both_sides_touched(tmp_path, monkeypatch):
    isolate_git_home(tmp_path, monkeypatch)
    repo = make_repo(tmp_path)
    for name in ("both.txt", "moved.txt"):
        (repo / name).write_text("base\n" * 20, encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "Base")
    ours = out(repo, "symbolic-ref", "--short", "HEAD")
    git(repo, "branch", "theirs")
    (repo / "both.txt").write_text("ours\n", encoding="utf-8")
    (repo / "moved.txt").write_text("base\n" * 20 + "ours\n", encoding="utf-8")
    git(repo, "commit", "-q", "-am", "Ours")
    git(repo, "checkout", "-q", "theirs")
    (repo / "both.txt").write_text("theirs\n", encoding="utf-8")
    git(repo, "mv", "moved.txt", "renamed.txt")
    git(repo, "commit", "-q", "-am", "Theirs")
    done = run_kit("branch_overlap", ours, "theirs", "--json", cwd=repo)
    assert done.returncode == 0, done.stderr
    report = json.loads(done.stdout)
    assert report["both"] == ["both.txt", "moved.txt"]
    assert report["moved_by_theirs"] == [["moved.txt", "renamed.txt"]]
