"""`WorkerCommands.grant_unlisted` and `command_roots`: a host whose script
tables list exceptions, and directories beside the agent's roots that its
commands' path arguments may name."""

from dataclasses import replace

import pytest

from core_judge_support import worker_tree
from core_policy import COMMANDS, CORE_POLICY
from llm_agents import host_policy


@pytest.fixture
def unlisted(tmp_path):
    shared = tmp_path / "shared-temp"
    shared.mkdir()
    policy = replace(CORE_POLICY, commands=replace(
        COMMANDS, grant_unlisted=True, command_roots=lambda: (shared,)))
    with host_policy.installed(policy):
        yield shared


@pytest.mark.parametrize("command", [
    "python bin/other.py --out src/x.txt",
    "python -m pip list",
    "python -W ignore -X dev bin/other.py",
    "python -Wignore -O bin/other.py",
    "npm run dev",  # not on the table; its body `vite` is still judged below
    "node --no-maglev-escape-analysis scripts/plain.mjs",
])
def test_unlisted_scripts_modules_and_switches_are_granted(
        tmp_path, monkeypatch, unlisted, command):
    work, ask = worker_tree(tmp_path, monkeypatch)
    verdict = ask(command)
    if command == "npm run dev":
        # The table no longer names the script, but its body is a program
        # no shape knows.
        assert not verdict and "`vite` is not a worker command shape" in verdict.reason
        return
    assert verdict, (command, verdict.reason)


@pytest.mark.parametrize("command, reason", [
    ("python bin/agents/start.py", "starts agents"),
    ("python -m bin.agents.start", "python -m bin.agents.start: starts agents"),
    ("python -m bin.agents", "starts agents"),  # its __main__.py
    ("python bin/team_launch_all.py", "launches"),
    ("python -c 'print(1)'", "python option -c"),
    ("python -Bc 'print(1)'", "python option -Bc"),
    ("python - x", "python option -"),
    ("node -e 1", "node option -e"),
    ("node --eval=1 scripts/plain.mjs", "node option --eval=1"),
    ("node --require=x scripts/plain.mjs", "node option --require=x"),
    ("python bin/other.py --out ../elsewhere/x.txt", "outside your writable roots"),
])
def test_declined_families_and_paths_stay_refused(
        tmp_path, monkeypatch, unlisted, command, reason):
    work, ask = worker_tree(tmp_path, monkeypatch)
    verdict = ask(command)
    assert not verdict and reason in verdict.reason, (command, verdict)


def test_a_command_root_takes_path_arguments_for_writing(tmp_path, monkeypatch, unlisted):
    work, ask = worker_tree(tmp_path, monkeypatch)
    granted = ask(f"python bin/edit.py {unlisted / 'deep' / 'out.txt'}")
    assert granted, granted.reason
    beside = ask(f"python bin/edit.py {tmp_path / 'outside' / 'a.txt'}")
    assert not beside and "outside your writable roots" in beside.reason


def test_without_the_switch_the_tables_are_an_allowlist(tmp_path, monkeypatch):
    work, ask = worker_tree(tmp_path, monkeypatch)
    assert "not on the core test entrypoints" in ask("python bin/other.py").reason
    assert "only pytest" in ask("python -m pip list").reason
    assert "is not on the core test npm scripts" in ask("npm run dev").reason
