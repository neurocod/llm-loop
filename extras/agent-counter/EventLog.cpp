#include "EventLog.h"

#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileInfo>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>

namespace {

// The default sink: append, and rotate to `<path>.1` before a line that would
// take the file past `cap`. Rotation is checked per line, not per batch, so a
// burst cannot carry one file far past its cap.
//
// A failed rotation (the file held open by a reader without delete sharing)
// keeps appending to the same file rather than dropping lines: a file past
// its cap until the reader lets go costs less than a hole in the log.
int appendRotating(const QString& path, qint64 cap, const QList<QByteArray>& lines) {
	QDir().mkpath(QFileInfo(path).absolutePath());
	QFile file(path);
	if (!file.open(QIODevice::WriteOnly | QIODevice::Append))
		return 0;
	qint64 size = file.size();
	int written = 0;
	for (const QByteArray& line : lines) {
		if (size > 0 && size + line.size() > cap) {
			file.close();
			const QString backup = path + QStringLiteral(".1");
			QFile::remove(backup);
			QFile::rename(path, backup);
			if (!file.open(QIODevice::WriteOnly | QIODevice::Append))
				return written;
			size = file.size();
		}
		if (file.write(line) != line.size())
			return written;
		size += line.size();
		++written;
	}
	return written;
}

}  // namespace

struct EventLog::State {
	std::mutex mutex;
	std::condition_variable wake;     // the writer: lines queued, or stop
	std::condition_variable drained;  // flush: queue empty and nothing in flight
	std::deque<QByteArray> queue;
	bool inFlight = false;
	bool stop = false;
	std::atomic<qint64> dropped{0};
	Sink sink;

	void run() {
		std::unique_lock lock(mutex);
		for (;;) {
			wake.wait(lock, [this] { return stop || !queue.empty(); });
			if (queue.empty()) {
				drained.notify_all();
				return;  // stop, and nothing left
			}
			QList<QByteArray> batch(queue.begin(), queue.end());
			queue.clear();
			inFlight = true;
			lock.unlock();
			int written = 0;
			try {
				written = sink(batch);
			} catch (...) {
				written = 0;  // a sink's failure is a dropped batch, never the counter's
			}
			dropped += batch.size() - std::clamp(written, 0, static_cast<int>(batch.size()));
			lock.lock();
			inFlight = false;
			if (queue.empty())
				drained.notify_all();
		}
	}
};

EventLog::EventLog(const QString& path, qint64 capBytes)
    : EventLog(Sink([path, capBytes](const QList<QByteArray>& lines) {
	      return appendRotating(path, capBytes, lines);
      })) {
	m_path = path;
}

EventLog::EventLog(Sink sink) : m_state(std::make_shared<State>()) {
	m_state->sink = std::move(sink);
	// Detached, holding the state by a shared pointer: a writer stuck in the
	// sink must not hold the counter's exit (the destructor waits a bounded
	// time, then leaves it), and it must not outlive what it reads either.
	std::thread([state = m_state] { state->run(); }).detach();
}

EventLog::~EventLog() {
	{
		std::lock_guard lock(m_state->mutex);
		m_state->stop = true;
	}
	m_state->wake.notify_all();
	flush(kEventLogExitFlushMs);
}

void EventLog::write(const QString& line) {
	QByteArray stamped =
	    QDateTime::currentDateTime().toString(QStringLiteral("yyyy-MM-dd HH:mm:ss.zzz ")).toUtf8();
	stamped += line.toUtf8();
	stamped += '\n';
	{
		std::lock_guard lock(m_state->mutex);
		if (m_state->stop || static_cast<int>(m_state->queue.size()) >= kEventLogMaxQueued) {
			++m_state->dropped;
			return;
		}
		m_state->queue.push_back(std::move(stamped));
	}
	m_state->wake.notify_one();
}

bool EventLog::flush(int timeoutMs) {
	std::unique_lock lock(m_state->mutex);
	return m_state->drained.wait_for(lock, std::chrono::milliseconds(timeoutMs), [this] {
		return m_state->queue.empty() && !m_state->inFlight;
	});
}

qint64 EventLog::dropped() const {
	return m_state->dropped.load();
}

QString EventLog::defaultPath() {
	const QString local = qEnvironmentVariable("LOCALAPPDATA");
	if (local.isEmpty())
		return {};
	return QDir::toNativeSeparators(local + QStringLiteral("/agent-counter/agent-counter.log"));
}

QString logField(const char* key, const QString& value) {
	bool plain = !value.isEmpty();
	for (const QChar ch : value)
		if (ch.unicode() <= 0x20 || ch == QLatin1Char('"') || ch == QLatin1Char('=')
		    || ch == QLatin1Char('\\') || ch.unicode() == 0x7f)
			plain = false;
	QString out = QLatin1String(key) + QLatin1Char('=');
	if (plain)
		return out + value;
	out += QLatin1Char('"');
	for (const QChar ch : value) {
		if (ch == QLatin1Char('"') || ch == QLatin1Char('\\'))
			out += QLatin1Char('\\') + QString(ch);
		else if (ch == QLatin1Char('\n'))
			out += QStringLiteral("\\n");
		else if (ch == QLatin1Char('\t'))
			out += QStringLiteral("\\t");
		else if (ch.unicode() < 0x20 || ch.unicode() == 0x7f)
			out += QStringLiteral("\\u%1").arg(static_cast<int>(ch.unicode()), 4, 16, QLatin1Char('0'));
		else
			out += ch;
	}
	return out + QLatin1Char('"');
}
