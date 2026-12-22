"""Agent utilities accept documented option names, never implicit prefixes."""

import importlib
import json
import sys

import pytest

from llm_agents.claude import cli as claude
from llm_agents.codex import cli as codex
from llm_agents.git import commit, worktree


@pytest.mark.parametrize("command", ["result", "logs"])
def test_missing_codex_artifact_names_the_selected_registry(command, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CODEX_AGENTS_DIR", raising=False)
    root = tmp_path / "coordinator"
    with pytest.raises(SystemExit) as error:
        codex.main([command, "missing"], root=root)
    message = str(error.value)
    assert str(root / ".codex-agents") in message
    assert "CODEX_AGENTS_DIR" in message


@pytest.mark.parametrize("command", ["result", "logs", "wait_agent"])
def test_missing_claude_agent_names_explicit_registry(command, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    registry = tmp_path / "coordinator" / ".claude-agents"
    args = claude.build_parser().parse_args(
        ["--state-dir", str(registry), command, "missing", "--json"])
    assert claude._run(args) == 1
    message = json.loads(capsys.readouterr().out)["error"]
    assert str(registry.resolve()) in message
    assert "--state-dir" in message


@pytest.mark.parametrize("command", ["spawn", "send"])
def test_shared_prompt_options(command, tmp_path, capsys):
    prompt = "First line\nSecond line\n"
    path = tmp_path / "review prompt.txt"
    path.write_text(prompt, encoding="utf-8-sig")
    for cli, read in [(claude, claude.read_message), (codex, codex._read_prompt)]:
        parse = cli.build_parser().parse_args
        argv = [command, "review"]
        assert read(parse([*argv, "--prompt-file", str(path)])) == prompt
        assert read(parse([*argv, "--prompt", prompt])) == prompt
        with pytest.raises(SystemExit) as error:
            parse([*argv, "--prompt", prompt, "--prompt-file", str(path)])
        assert error.value.code == 2
        with pytest.raises(SystemExit) as help_exit:
            parse([command, "--help"])
        assert help_exit.value.code == 0
        help_text = capsys.readouterr().out
        assert "--prompt-file PROMPT_FILE" in help_text
        assert "--prompt PROMPT" in help_text
        if cli is claude:
            assert help_text.index("--prompt-file") < help_text.index("--message-file")
            assert help_text.index("--prompt ") < help_text.index("--message ")
            assert read(parse([*argv, "--message-file", str(path)])) == prompt
            assert read(parse([*argv, "--message", prompt])) == prompt
        else:
            assert read(parse([*argv, prompt])) == prompt


@pytest.mark.parametrize("module, argv", [
    ("claude.find_session", ["text", "--proj", "repo"]),
    ("git.branch_overlap", ["ours", "theirs", "--jso"]),
    ("git.union_conflicts", ["file", "--dry-ru"]),
    ("git.check_gitlinks", ["--hel"]),
])
def test_utility_refuses_option_prefix(module, argv, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [module, *argv])
    with pytest.raises(SystemExit) as error:
        importlib.import_module("llm_agents." + module).main()
    assert error.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err


def test_commit_refuses_prefix_and_keeps_documented_spellings(capsys):
    parser = commit.build_parser(commit.HOST)
    with pytest.raises(SystemExit) as error:
        parser.parse_args(["--fil", "message.txt", "src"])
    assert error.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err
    assert parser.parse_args(["-F", "message.txt", "-C", "repo", "src"]).paths == ["src"]


@pytest.mark.parametrize("command, abbreviated, full, value", [
    ("new", "--no-p", "--no-push", []),
    ("new", "--no-i", "--no-install", []),
    ("new", "--sub", "--submodules", ["all"]),
    ("land", "--pus", "--push", []),
    ("equalize", "--di", "--dir", ["wt1"]),
    ("next", "--di", "--dir", ["wt1"]),
    ("release", "--di", "--dir", ["wt1"]),
    ("drop", "--di", "--dir", ["wt1"]),
])
def test_worktree_refuses_prefix_and_accepts_full_option(
        command, abbreviated, full, value, capsys):
    parser = worktree.build_parser()
    option = [abbreviated + "=" + value[0]] if value else [abbreviated]
    with pytest.raises(SystemExit) as error:
        parser.parse_args([command, *option])
    assert error.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err
    assert parser.parse_args([command, full, *value]).command == command
