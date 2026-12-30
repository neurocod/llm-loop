# `llm_agents.claude` — Claude Code as a named worker

The other half of [`llm_agents.codex`](../codex/README.md): this is how Codex
has Claude review its commits (the reasoning for two independent opinions is
there).

Recipe (Claude Code 2.1.259+; name the exact commit SHAs in the task file):

```text
python -m llm_agents.claude spawn_agent review-name --prompt-file review_prompt.txt
python -m llm_agents.claude wait_agent review-name --turn 1 --until-done
python -m llm_agents.claude send_message review-name --prompt-file review_followup.txt
python -m llm_agents.claude wait_agent review-name --turn 2 --until-done
python -m llm_agents.claude list_agents --running
python -m llm_agents.claude status --days 7
python -m llm_agents.claude status review-name
python -m llm_agents.claude logs review-name --turn 2 --tail 4
python -m llm_agents.claude status --all --json
python -m llm_agents.claude interrupt_agent review-name
```

`status` and `list_agents` sample the newest idle agents in text. Use
`--days 3` for the full three-day window and `--all` (or `--days 0`)
for the full history. A named lookup ignores age. The JSON array
retains the full history by default and accepts the same filters. Use
`--running` to see only queued, running or still owned agents, including
interruptions awaiting worker cleanup. These agents remain visible at any age.

`logs --tail N` adds up to 100 recent tool summaries in chronological order
(`activity` in JSON). It checks the last MiB of each stream for the selected
turn, including automatic follow-ups. Missing streams and incomplete records
contribute no entries.

A project with rules of its own runs its own entry point instead, which calls
`cli.main(policy=..., root=..., entry=...)`; `entry` is the path the detached
worker and the printed wait command are started by, so they run under the
same host. The `review` profile needs the host's gate hook
(`HostPolicy.review`) and refuses to start without one.

To test a review finding by changing code, spawn a new agent in a separate
clone or free worktree. The profile is chosen at spawn and never changes by
itself, so the prompt carries the role:

```text
python -m llm_agents.claude spawn_agent review-experiment --profile configured --cwd ../experiment-clone --prompt-file experiment.txt --expect "^## Coverage"
```

```text
You are reviewing commit <SHA>. You may edit files only in this checkout, to
test <hypothesis>. Do not commit or push. Report the result at the original
commit separately from the result of the experiment. End with ## Coverage.
```

Check the permission rules that copy loads first: a new clone has no
untracked local settings, and Claude Code ignores the allow rules in a
project's `.claude/settings.json` until that folder is trusted interactively.

The other commands and options: `python -m llm_agents.claude --help`. Tests:
`tests/claude_agent/` of this repository.
