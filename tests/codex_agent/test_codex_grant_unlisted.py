"""`WorkerCommands.grant_unlisted` and `command_roots`: a host whose script
tables list exceptions, and directories beside the agent's roots that its
commands' path arguments may name."""

from dataclasses import replace
from functools import partial

import pytest

from core_judge_support import worker_tree
from core_policy import COMMANDS, CORE_POLICY, PYTHON_DECLINED, PYTHON_ENTRIES, PYTHON_TABLE
from llm_agents import host_policy
from llm_agents.codex.command_dispatch import Shape
from llm_agents.codex.command_python import _python


@pytest.fixture
def unlisted(tmp_path):
    shared = tmp_path / "shared-temp"
    (shared / "other-agent").mkdir(parents=True)
    python = Shape(("python", "python3", "py"), "`python …`",
                   partial(_python, entries=PYTHON_ENTRIES, declined=PYTHON_DECLINED,
                           table=PYTHON_TABLE,
                           declined_modules={"pip": "installs into the shared interpreter"}))
    shapes = tuple(shape for shape in COMMANDS.shapes if "python" not in shape.names)
    policy = replace(CORE_POLICY, commands=replace(
        COMMANDS, shapes=(*shapes, python), grant_unlisted=True,
        command_roots=lambda: (shared,),
        reserved_paths=lambda: ((shared / "other-agent", "another agent's scratch"),),
        outside_text=lambda path: "a sibling checkout" if path.name == "elsewhere" else "",
        unshaped={"git": "commit through the broker"}))
    with host_policy.installed(policy):
        yield shared


@pytest.mark.parametrize("command", [
    "python bin/other.py --out src/x.txt",
    "python -m pip2 list",
    "python -m bin.other",
    "python -W ignore -X dev bin/other.py",
    "python -Wignore -O bin/other.py",
    "python -X pycache_prefix=src/pyc bin/other.py",
    "python --check-hash-based-pycs always bin/other.py",
    "node --no-maglev-escape-analysis scripts/plain.mjs",
    "node --redirect-warnings src/w.txt scripts/plain.mjs",
    "npx tsx --no-maglev-escape-analysis scripts/plain.mjs",
    "npx tsx node_modules/vitest/vitest.mjs run",
    "npx tsx node_modules/typescript/bin/tsc --noEmit",
])
def test_unlisted_scripts_modules_and_switches_are_granted(
        tmp_path, monkeypatch, unlisted, command):
    work, ask = worker_tree(tmp_path, monkeypatch)
    verdict = ask(command)
    assert verdict, (command, verdict.reason)


@pytest.mark.parametrize("command, reason", [
    ("npm run dev", "`vite` is not a worker command shape"),
    ("git status", "`git` is not a worker command shape: commit through the broker"),
    ("python bin/agents/start.py", "starts agents"),
    ("python -m bin.agents.start", "starts agents"),
    ("python -m bin.agents", "starts agents"),  # its __main__.py
    # glued, and in a cluster (quoted: PowerShell splits a bare one at the dot)
    ("python '-mbin.agents.start'", "starts agents"),
    ("python '-Bmbin.agents.start'", "starts agents"),
    ("python -m pip install x", "python -m pip: installs into the shared interpreter"),
    ("python bin/team_launch_all.py", "launches"),
    ("python -c 'print(1)'", "the judge cannot see what it touches"),
    ("npx tsx node_modules/vite/bin/vite.js", "only vitest's and TypeScript's entries"),
    ("python -Bc 'print(1)'", "python option -Bc"),
    ("python - x", "python option -"),
    ("python -X pycache_prefix=../elsewhere bin/other.py", "outside your writable roots"),
    ("node -e 1", "node option -e"),
    ("node --eval=1 scripts/plain.mjs", "node option --eval=1"),
    ("node --openssl-config=x.cnf scripts/plain.mjs", "node option --openssl-config"),
    ("node --diagnostic-dir=../elsewhere scripts/plain.mjs", "outside your writable roots"),
    ("node --cpu-prof-dir ../elsewhere scripts/plain.mjs", "outside your writable roots"),
    ("python bin/other.py --out ../elsewhere/x.txt", "outside your writable roots"),
])
def test_declined_families_and_paths_stay_refused(
        tmp_path, monkeypatch, unlisted, command, reason):
    work, ask = worker_tree(tmp_path, monkeypatch)
    verdict = ask(command)
    assert not verdict and reason in verdict.reason, (command, verdict)


def test_a_module_resolves_from_the_cwd(tmp_path, monkeypatch, unlisted):
    """`python -m` runs the module under the cwd: from bin/, `-m agents.start`
    is bin/agents/start.py and `-m agents` its package's __main__.py."""
    work, ask = worker_tree(tmp_path, monkeypatch)
    (work / "bin" / "agents" / "__main__.py").write_text("", encoding="utf-8")
    for command in ("python -m agents.start", "python -m agents", "python -magents"):
        verdict = ask(command, cwd=work / "bin")
        assert not verdict and "starts agents" in verdict.reason, (command, verdict)
    assert ask("python -m other", cwd=work / "bin")
    # A folder runs its __main__.py, judged as that file.
    folder = ask("python bin/agents")
    assert not folder and "starts agents" in folder.reason, folder


def test_a_command_root_takes_path_arguments_for_writing(tmp_path, monkeypatch, unlisted):
    work, ask = worker_tree(tmp_path, monkeypatch)
    granted = ask(f"python bin/edit.py {unlisted / 'deep' / 'out.txt'}")
    assert granted, granted.reason
    reserved = ask(f"python bin/edit.py {unlisted / 'other-agent' / 'x.txt'}")
    assert not reserved and "another agent's scratch" in reserved.reason
    beside = ask(f"python bin/edit.py {tmp_path / 'elsewhere'}")
    assert not beside and "outside your writable roots: a sibling checkout" in beside.reason


def test_the_commit_message_file_lies_in_the_agent_s_own_roots(tmp_path):
    """A command root is no place for the broker's `-F`: the message must be
    the worker's own text, in its scratch (`CommandContext.own`)."""
    from llm_agents.codex.command_arguments import CommandContext
    from llm_agents.codex.command_commit import _message_file_refusal
    work, scratch, shared = (tmp_path / name for name in ("ws", "scratch", "shared"))
    for folder in (work, scratch, shared):
        folder.mkdir()
    context = CommandContext(workspace=work, roots=(work, scratch, shared),
                             own_roots=(work, scratch))
    assert _message_file_refusal(str(scratch / "m.txt"), work, context) == ""
    refused = _message_file_refusal(str(shared / "m.txt"), work, context)
    assert "the message file goes in your scratch" in refused


def test_without_the_switch_the_tables_are_an_allowlist(tmp_path, monkeypatch):
    work, ask = worker_tree(tmp_path, monkeypatch)
    assert "not on the core test entrypoints" in ask("python bin/other.py").reason
    assert "only pytest" in ask("python -m pip list").reason
    assert "is not on the core test npm scripts" in ask("npm run dev").reason
