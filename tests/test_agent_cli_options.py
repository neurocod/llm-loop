"""Agent utilities accept documented option names, never implicit prefixes."""

import importlib
import json
import sys

import pytest

from llm_agents.claude import cli as claude
from llm_agents.codex import cli as codex
from llm_agents.git import commit, worktree


@pytest.mark.parametrize("command", ["result", "logs", "send", "steer"])
def test_missing_codex_artifact_names_the_selected_registry(command, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CODEX_AGENTS_DIR", raising=False)
    root = tmp_path / "coordinator"
    with pytest.raises(SystemExit) as error:
        prompt = ["--prompt", "test"] if command in {"send", "steer"} else []
        codex.main([command, "missing", *prompt], root=root)
    message = str(error.value)
    assert str(root / ".codex-agents") in message
    assert "CODEX_AGENTS_DIR" in message


def test_drop_unknown_codex_agent(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CODEX_AGENTS_DIR", str(tmp_path))
    assert codex.main(["drop", "missing"], root=tmp_path) == 1
    assert str(tmp_path) in capsys.readouterr().out


@pytest.mark.parametrize("command", ["result", "logs"])
def test_reserved_codex_agent_without_artifacts(command, tmp_path, monkeypatch):
    registry = tmp_path / "override"
    monkeypatch.setenv("CODEX_AGENTS_DIR", str(registry))
    codex.Registry().put(codex.AgentRecord(name="busy"))
    with pytest.raises(SystemExit) as error:
        codex.main([command, "busy"], root=tmp_path)
    assert "busy" in str(error.value)
    assert "CODEX_AGENTS_DIR" not in str(error.value)
    with pytest.raises(SystemExit) as missing:
        codex.main([command, "missing"], root=tmp_path)
    assert str(registry) in str(missing.value)


@pytest.mark.parametrize("field", [
    '"turns": "invalid"', '"writable": 5', '"turns": 1e999',
    '"writable": "C:/x"', '"gates": "pytest -q"',
    '"writable": ["C:/x", 5]', '"gates": ["pytest -q", null]',
    '"writable": {}', '"gates": false', '"writable": null', '"gates": ""',
])
def test_full_load_rejects_unconvertible_records(field, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CODEX_AGENTS_DIR", str(tmp_path))
    registry = codex.Registry()
    original = ('{"ok": {}, "broken": {' + field + '}}').encode()
    registry.path.write_bytes(original)
    assert codex.main(["status"], root=tmp_path) == 2
    error = capsys.readouterr().err
    assert str(registry.path) in error
    assert "malformed entry 'broken'" in error
    with pytest.raises(codex.RegistryError, match="broken"):
        registry.put(codex.AgentRecord(name="new"))
    assert registry.path.read_bytes() == original


@pytest.mark.parametrize("field, value", [
    ("writable", "/tmp"), ("gates", "pytest -q"),
    ("writable", ["/tmp", 0]), ("gates", ["pytest -q", None]),
])
@pytest.mark.parametrize("operation", ["put", "reserve"])
def test_incoming_record_cannot_split_strings(field, value, operation, tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_AGENTS_DIR", str(tmp_path))
    registry = codex.Registry()
    registry.put(codex.AgentRecord(name="known", writable=["/tmp"], gates=["pytest -q"]))
    before = registry.path.read_bytes()
    record = codex.AgentRecord(name="known", **{field: value})
    with pytest.raises(codex.RegistryError, match=f"known.*{field}"):
        if operation == "put":
            registry.put(record)
        else:
            registry.reserve(record, replace=True)
    assert registry.path.read_bytes() == before


def test_registry_keeps_whole_paths_and_commands(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_AGENTS_DIR", str(tmp_path))
    registry = codex.Registry()
    data = {"writable": ["C:/a b", "/tmp/x"], "gates": ["pytest -q", "npm run typecheck"]}
    registry.path.write_text(json.dumps({"old": {}, "configured": data}), encoding="utf-8")
    registry.put(codex.AgentRecord(name="new"))
    records = registry.load()
    for key, expected in data.items():
        assert getattr(records["old"], key) == []
        assert getattr(records["configured"], key) == expected


@pytest.mark.parametrize("command, artifact", [("result", "recorded answer"), ("logs", "log")])
def test_missing_artifact_survives_broken_registry(command, artifact, tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_AGENTS_DIR", str(tmp_path))
    path = codex.Registry().path
    path.write_text('{"other": {"turns": "invalid"}}', encoding="utf-8")
    prefix = f"no {artifact} for 'missing'"
    with pytest.raises(SystemExit, match=prefix + ".*CODEX_AGENTS_DIR"):
        codex.main([command, "missing"], root=tmp_path)
    for data in [b"{", b"\xff"]:
        path.write_bytes(data)
        with pytest.raises(SystemExit, match=prefix + ".*Registry lookup failed") as error:
            codex.main([command, "missing"], root=tmp_path)
        assert str(path) in str(error.value)


@pytest.mark.parametrize("command", ["result", "logs", "wait_agent", "status", "interrupt", "send"])
def test_missing_claude_agent_names_explicit_registry(command, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    registry = tmp_path / "coordinator" / ".claude-agents"
    argv = ["--state-dir", str(registry), command, "missing", "--json"]
    args = claude.build_parser().parse_args(argv + (["--prompt", "test"] if command == "send" else []))
    assert claude._run(args) == 1
    message = json.loads(capsys.readouterr().out)["error"]
    assert str(registry.resolve()) in message
    assert "--state-dir" in message


def test_unknown_claude_turn_does_not_suggest_another_registry(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CLAUDE_AGENTS_DIR", str(tmp_path))
    claude.Store(tmp_path).create("known", str(tmp_path), {}, "test")
    args = claude.build_parser().parse_args(["result", "known", "--turn", "9", "--json"])
    assert claude._run(args) == 1
    assert json.loads(capsys.readouterr().out)["error"] == "Unknown turn 9 for agent known"


def test_claude_profile_help_promises_no_write_access(capsys):
    parser = claude.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["spawn", "--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "review (default)" in text and "can edit cwd" not in text
    assert "local permission rules and hooks decide" in text
    assert "would need approval is refused" in text and "built-in read-only access still works" in text
    assert "no interactive prompt" in text and "no reviewer briefing" in text
    assert parser.parse_args(["spawn", "name", "--prompt", "x"]).profile == "review"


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
