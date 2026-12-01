# agent-counter

An optional on-screen badge that shows how many background agents (Claude,
Codex) are running right now, with the provider's weekly-limit remainder when
the provider reports one. The client half is `src/llm_agents/agent_counter.py`.

- **Windows only.** It speaks a Windows named pipe; `main.cpp` has never been
  built or run on another OS.
- **Optional.** The bridges work without it. When the executable is missing the
  client shows nothing, never fails a turn, and says so once on stderr.
- **Not part of the pip package.** Qt is not a dependency of `llm-loop`.

Build with CMake and Qt 6.5 or newer (Core, Gui, Network, Widgets):

```
cmake -S extras/agent-counter -B build-agent-counter -DCMAKE_PREFIX_PATH=<Qt>/msvc2022_64
cmake --build build-agent-counter --config Release
```

The exe needs the Qt DLLs at run time: either run `windeployqt AgentCounter.exe`
next to it, or put Qt's `bin` directory on `PATH`.

Point the client at the result with `AGENT_COUNTER_EXE=<path>\AgentCounter.exe`,
or name it in a host policy (`HostPolicy.counter_exes`). `AgentCounter.exe
--selftest` runs the registry checks without a window; `--status` prints the
current count; `--check-visible` says whether the running badge can be seen
and why not (exit code in `--help`). Set `AGENT_COUNTER_ENABLED=0` to keep the badge off the screen.

**Core leases.** The same process brokers CPU cores between heavy runs
(rules: `CoreBroker.h`). `python -m llm_agents.cores run --want 8 --min 2 --
<command>` starts the command with the granted count in `LLM_CORES`;
`python -m llm_agents.cores status` prints the leases, the queue and the
measured load; `python -m llm_agents.cores hold --want 3` answers one line
`LLM_CORES=<K>` and holds the lease until its stdin closes, for a parent
that is not Python; `python -m llm_agents.cores budget 2` caps all leases
together at 2 cores until `budget off`. Without the counter the command runs as
it would have, with one line on stderr.

**Seeing the runs.** A lease may name its checkout and run (`LLM_SLOT`,
`LLM_RUN`), and a runner reports `python -m llm_agents.cores progress --run R
--done D --total T`. Rest the cursor on the badge for half a second and a
table opens under it: each run's slot, progress, cores held/burned, queue
waits and age, then the queue in order; `python -m llm_agents.cores status
--table` prints the same text. A row without cores is a run between leases;
a struck-through row at the bottom is a run that has ended.
A lease or progress report may name the run's owning process (`run_pid`,
`LLM_RUN_PID`, set by `labelled_run`): its exit ends the run; without one the
run ends after 120 s of silence.
`--status-json` gives each run a `state` — `live`, `between` (`between_s`) or
`ended` (`ended_s`, `ended_by` `exit` or `silence`).
For an ended run, AGE (`age_s`) stops at the observed owner exit or the last
sign of activity for a silent run. Only `ended_s` counts time since then.

**What happened.** The counter logs every lease asked, queued, granted,
refused and released, every agent joining and leaving, and a summary line
while leases exist, to `%LOCALAPPDATA%\agent-counter\agent-counter.log`
(rotation and the never-blocks rule: `EventLog.h`). `python -m llm_agents.cores
log --tail 50` prints its end, with no counter running.

**Icons.** No provider logo ships here: by default the badge paints neutral
marks of its own (a disc with a letter). To show real icons, configure with
`-DAGENT_COUNTER_ICON_DIR=<dir>` naming a directory with `claude.png` and
`codex.png`; a missing or non-PNG file is a configure warning and the neutral
marks stay.
