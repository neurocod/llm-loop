// ---------------------------------------------------------------------------
// The counter's event log: one line per broker or registry event, so "what
// happened" between two `status` snapshots can be read back afterwards (who
// asked, who waited and how long, what a lease held and burned, the idle
// stretches between). `python -m llm_agents.cores log --tail N` prints it.
//
// Its one rule: the log never blocks or fails the broker. `write` only stamps
// the line and queues it; a thread of its own does the file I/O. A queue
// full past kEventLogMaxQueued (a stalled disk, an antivirus holding the
// file) drops the line, and an I/O error drops the lines it could not write
// — both counted (`dropped`), never raised, never waited on.
// ---------------------------------------------------------------------------
#pragma once

#include <QByteArray>
#include <QList>
#include <QString>

#include <functional>
#include <memory>

// One file's cap; past it the file becomes `<path>.1` (the one backup,
// replacing the previous one) and a new file starts. A line is ~150 bytes;
// an estimate of a heavy day — four runs leasing for every build and test,
// two leases a minute each, four lines a lease, plus a summary every
// kEventLogSummaryMs — is ~50 000 lines, ~7.5 MB. So 8 MiB a file keeps one
// to two such days across the pair, which covers "what happened this
// morning", at 16 MiB of disk at most.
constexpr qint64 kEventLogCapBytes = 8 * 1024 * 1024;

// A rotation refused (the file or its backup held open by a reader without
// delete sharing: an editor, an old `cores log`) is retried no sooner than
// this; meanwhile lines go on into the file past its cap. A reader lets go
// within seconds to minutes; 10 s keeps the overrun to a few lines of a busy
// broker and the retries to six a minute, each one reopen of the file.
constexpr int kEventLogRotationRetryMs = 10'000;

// Lines waiting for the writer thread. A healthy writer drains a burst within
// milliseconds; this only bounds the memory a writer stuck on the disk can
// cost (4096 lines, ~600 KB). The selftest's flood of refused lines on one
// pipe (4000 of them) fits, so a burst is dropped only when the disk stalls.
constexpr int kEventLogMaxQueued = 4096;

// How long the counter's exit waits for the queue to reach the file. Past
// it the lines are lost with the process: an exit hanging on a stuck disk
// is worse than a log missing its last lines.
constexpr int kEventLogExitFlushMs = 2000;

// While anything is leased or queued, a `summary` line this often: the
// machine's figures (leased / free / idle / foreign / queue) between events,
// so a stretch with 1 of 32 cores leased and three runs idle shows as such
// instead of as silence. 30 s: a waiter's patience is minutes, so two
// summaries fall in any stretch worth noticing; at 120 lines an hour it is a
// small share of the cap above.
constexpr int kEventLogSummaryMs = 30'000;

class EventLog {
public:
	// Appends `lines` (each ending in '\n') and answers how many of them it
	// wrote; the rest are counted as dropped. Runs on the writer thread.
	using Sink = std::function<int(const QList<QByteArray>& lines)>;

	// Appends to `path`, rotating at `capBytes`; the directory is made on the
	// first write. A refused rotation is retried `rotationRetryMs` later.
	explicit EventLog(const QString& path, qint64 capBytes = kEventLogCapBytes,
	                  int rotationRetryMs = kEventLogRotationRetryMs);
	// Any sink: the selftest's stalled and failing writers.
	explicit EventLog(Sink sink);
	// Waits up to kEventLogExitFlushMs for the queue, then lets the writer go.
	~EventLog();
	EventLog(const EventLog&) = delete;
	EventLog& operator=(const EventLog&) = delete;

	// Stamp `line` with the local time to the millisecond and queue it.
	// Takes a mutex the writer holds only to swap the queue out, never
	// across I/O; a full queue drops the line.
	void write(const QString& line);
	// Wait until everything queued so far is written or dropped; false past
	// `timeoutMs`. For the selftest and the exit.
	bool flush(int timeoutMs);
	qint64 dropped() const;
	QString path() const { return m_path; }

	// %LOCALAPPDATA%\agent-counter\agent-counter.log — beside the crash dumps
	// (`crashdump::install(L"agent-counter")`, `<tool>\dumps`). Empty when
	// LOCALAPPDATA is unset: then the counter keeps no log. Spelled a second
	// time in `src/llm_agents/cores.py` (`log_path`); the cross-check test
	// `test_the_log_path_is_spelled_the_same_in_both_halves` pins the two.
	static QString defaultPath();

private:
	struct State;
	std::shared_ptr<State> m_state;
	QString m_path;
};

// `key=value`, the value quoted JSON-style when it is empty or holds a space,
// a quote, an '=' or a control character: a label is the client's text, and a
// newline in one must not split the line it is logged on.
QString logField(const char* key, const QString& value);
