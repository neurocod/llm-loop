#include "Registry.h"

#include "EventLog.h"

#include <QCoreApplication>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLocalSocket>
#include <QPointer>
#include <QSet>
#include <QStringList>

#include <algorithm>
#include <cmath>
#include <limits>

#ifdef Q_OS_WIN
#include <windows.h>
#endif

namespace {

// A line longer than this is not a hello from anything of ours. Bounded so a
// peer that never sends a newline cannot grow the buffer without limit.
constexpr int kMaxLineBytes = 64 * 1024;

// Replies written but not yet read by the client (Registry::reply). Ours read
// every line as it comes, and a whole conversation is a few hundred bytes, so
// a backlog this size means a client that writes and never reads.
constexpr qint64 kMaxUnsentReplyBytes = 64 * 1024;

// A job name on the wire is a kernel object name: Windows caps those at
// MAX_PATH, and nothing of ours names one longer than ~40 characters.
constexpr int kMaxJobNameChars = 260;

// Labels appear in the badge's `--status` listing, not on screen; a cap
// keeps one buggy caller from making that output unreadable.
constexpr int kMaxLabelChars = 120;
// A slot names a checkout ("wt3", "main"): a short word, capped like a label.
constexpr int kMaxSlotChars = 32;

// While anything is registered the badge repaints once a second, because its
// colour encodes the oldest agent's AGE and would otherwise freeze at the
// colour it had when the last agent started. The same tick reaps connections
// that never said hello, so there is one timer, not two.
constexpr int kTickMs = 1000;

// The meter's sample interval: CoreBroker::kWindowSamples of these make its
// window. GetSystemTimes deltas are exact whatever the timer's jitter.
constexpr int kMeterMs = 1000;

// A lease request that names no `wait_s` waits this long for its `min`
// before it is granted `min` forced (CoreBroker::settle). The Python client
// always names one (`llm_agents.cores`, DEFAULT_WAIT_S, the same figure);
// the cap keeps a typo from parking a request for a year.
constexpr double kDefaultWaitS = 300.0;
constexpr double kMaxWaitS = 24 * 3600.0;

// A lease field that must be a whole number >= 1, or nullopt.
std::optional<int> positiveInt(const QJsonValue& value) {
	if (!value.isDouble())
		return std::nullopt;
	const double number = value.toDouble();
	if (!std::isfinite(number) || number < 1.0 || number != std::floor(number)
	    || number > 1e6)
		return std::nullopt;
	return static_cast<int>(number);
}

// An optional text field of a lease or progress line (`slot`, `run`): absent
// is "" (none named), a string non-empty once trimmed is that string cut to
// `cap`, anything else — a number, an empty or blank string — is nullopt and
// refuses the line, as a bad `want` does.
std::optional<QString> optionalText(const QJsonValue& value, int cap) {
	if (value.isUndefined())
		return QString();
	const QString text = value.toString().trimmed();
	if (!value.isString() || text.isEmpty())
		return std::nullopt;
	return text.left(cap);
}

// `run_started`: Unix epoch seconds. Absent is an invalid QDateTime (the run
// starts when first heard of); not a finite number from 0 to year ~5000 is
// nullopt and refuses the line.
std::optional<QDateTime> optionalEpoch(const QJsonValue& value) {
	if (value.isUndefined())
		return QDateTime();
	const double seconds = value.toDouble(-1.0);
	if (!value.isDouble() || !std::isfinite(seconds) || seconds < 0.0 || seconds > 1e11)
		return std::nullopt;
	return QDateTime::fromMSecsSinceEpoch(static_cast<qint64>(seconds * 1000.0));
}

// `run_pid`: the run's owning process. Absent is 0 (none named); a whole
// number from 1 to the 32-bit DWORD range is that pid; anything else is
// nullopt and refuses the line, as a bad `run_started` does.
std::optional<qint64> optionalPid(const QJsonValue& value) {
	if (value.isUndefined())
		return 0;
	const double pid = value.toDouble(-1.0);
	if (!value.isDouble() || !std::isfinite(pid) || pid < 1.0 || pid > 4294967295.0
	    || pid != std::floor(pid))
		return std::nullopt;
	return static_cast<qint64>(pid);
}

// The labels a request named, echoed or listed: only those named.
void insertLabels(QJsonObject& message, const QString& slot, const QString& run) {
	if (!slot.isEmpty())
		message.insert(QStringLiteral("slot"), slot);
	if (!run.isEmpty())
		message.insert(QStringLiteral("run"), run);
}

// The event log's tail of a lease line: who asked, as far as it said.
QString logLabels(const QString& slot, const QString& run, const QString& label) {
	QString out;
	if (!slot.isEmpty())
		out += QLatin1Char(' ') + logField("slot", slot);
	if (!run.isEmpty())
		out += QLatin1Char(' ') + logField("run", run);
	return out + QLatin1Char(' ') + logField("label", label);
}

// Seconds with one decimal, for the event log.
QString logSeconds(double seconds) {
	return QString::number(seconds, 'f', 1);
}

// "12s", "3m05s", "2h04m": the table's ages and waits.
QString shortAge(double seconds) {
	const qint64 s = std::max<qint64>(0, static_cast<qint64>(seconds));
	if (s < 60)
		return QStringLiteral("%1s").arg(s);
	if (s < 3600)
		return QStringLiteral("%1m%2s").arg(s / 60).arg(s % 60, 2, 10, QChar('0'));
	return QStringLiteral("%1h%2m").arg(s / 3600).arg((s / 60) % 60, 2, 10, QChar('0'));
}

QString normalizedAgentType(const QString& type) {
	if (type == QLatin1String("claude") || type == QLatin1String("codex"))
		return type;
	return QStringLiteral("unknown");
}

// Only `[a-z0-9]` of the user name survives, ASCII-folded. Deliberately crude:
// `src/llm_agents/agent_counter.py` must reproduce this character for character.
// Anything richer (Qt's Unicode-aware toLower against Python's) could differ on a name neither
// author will ever type.
QString foldedUser() {
	const QString raw = qEnvironmentVariable("USERNAME");
	QString out;
	for (const QChar ch : raw) {
		const char16_t c = ch.unicode();
		if (c >= u'A' && c <= u'Z')
			out += QChar(c - u'A' + u'a');
		else if ((c >= u'a' && c <= u'z') || (c >= u'0' && c <= u'9'))
			out += ch;
	}
	return out.isEmpty() ? QStringLiteral("anon") : out.left(32);
}

}  // namespace

QVector<AgentGroup> groupAgents(const QVector<AgentEntry>& entries, const QDateTime& now) {
	QVector<AgentGroup> groups{
	    {QStringLiteral("claude")}, {QStringLiteral("codex")}, {QStringLiteral("unknown")}};
	QVector<QDateTime> figureAt(groups.size());
	for (const AgentEntry& entry : entries) {
		const QString type = normalizedAgentType(entry.agentType);
		for (qsizetype i = 0; i < groups.size(); ++i) {
			AgentGroup& group = groups[i];
			if (group.agentType != type)
				continue;
			++group.count;
			const qint64 age = std::clamp<qint64>(
			    entry.started.secsTo(now), 0, std::numeric_limits<int>::max());
			group.oldestSeconds = std::max(group.oldestSeconds, static_cast<int>(age));
			// Freshest, not lowest: the figure is one account's, so an older
			// report is simply out of date, not a second opinion. A tie keeps
			// the first, which only matters within one millisecond.
			if (entry.weekLeft && (!group.weekLeft || entry.weekLeftAt > figureAt[i])) {
				group.weekLeft = entry.weekLeft;
				figureAt[i] = entry.weekLeftAt;
			}
			break;
		}
	}
	groups.erase(std::remove_if(groups.begin(), groups.end(),
	                            [](const AgentGroup& group) { return group.count == 0; }),
	             groups.end());
	return groups;
}

std::optional<int> weekLeftFrom(const QJsonValue& value) {
	if (!value.isDouble())
		return std::nullopt;
	const double percent = value.toDouble();
	if (!std::isfinite(percent) || percent < 0.0 || percent > 100.0)
		return std::nullopt;
	return static_cast<int>(std::floor(percent));
}

QString agentPipeName() {
	// The version is part of the NAME, and that is the whole upgrade story: a
	// new client simply does not find an old running instance, starts its own,
	// and two protocol versions never half-understand each other.
	//
	// v2: the `lease` op and the first replies on a hello-only channel, and
	// unknown ops refused by name instead of a silent drop.
	return QStringLiteral("llm-agents.v2.") + foldedUser();
}

Registry::Registry(QObject* parent) : QObject(parent) {
	connect(&m_server, &QLocalServer::newConnection, this, &Registry::onNewConnection);
	m_tick.setInterval(kTickMs);
	connect(&m_tick, &QTimer::timeout, this, &Registry::onTick);
	m_meterTick.setInterval(kMeterMs);
	connect(&m_meterTick, &QTimer::timeout, this, &Registry::onMeterTick);
	m_clock.start();
	m_coresHold.setSingleShot(true);
	m_coresHold.setInterval(kCoresHoldMs);
	connect(&m_coresHold, &QTimer::timeout, this, &Registry::changed);
	m_summaryTick.setInterval(kEventLogSummaryMs);
	connect(&m_summaryTick, &QTimer::timeout, this, &Registry::onSummaryTick);
}

void Registry::startLog(const QString& path) {
	if (path.isEmpty() || m_log != nullptr)
		return;
	m_log = std::make_unique<EventLog>(path);
	logEvent(QStringLiteral("counter-start pid=%1 machine=%2 ")
	             .arg(QCoreApplication::applicationPid())
	             .arg(m_broker.machine())
	         + logField("pipe", m_name));
	m_summaryTick.start();
}

void Registry::stopLog(int exitCode) {
	if (m_log == nullptr)
		return;
	m_summaryTick.stop();
	logEvent(QStringLiteral("counter-exit code=%1 log_dropped=%2").arg(exitCode).arg(m_log->dropped()));
	m_log.reset();
}

void Registry::logEvent(const QString& line) const {
	if (m_log != nullptr)
		m_log->write(line);
}

void Registry::onSummaryTick() {
	if (m_log == nullptr || (m_broker.leases().isEmpty() && m_broker.queue().isEmpty()))
		return;
	QString line = QStringLiteral("summary leased=%1/%2 free=%3 idle=%4 foreign=%5 leases=%6 queue=%7 agents=%8")
	                   .arg(m_broker.leased())
	                   .arg(m_broker.total())
	                   .arg(m_broker.freeCores())
	                   .arg(logSeconds(m_broker.idleCores()))
	                   .arg(logSeconds(m_broker.foreignCores()))
	                   .arg(m_broker.leases().size())
	                   .arg(m_broker.queue().size())
	                   .arg(count());
	// What the leases burned over the last meter interval, where measured:
	// "held 16, burned 1.2" is the idle stretch this line exists to show.
	double burned = 0.0;
	int unmeasured = 0;
	for (const CoreLease& lease : m_broker.leases()) {
		const LeaseUse use = m_leaseUse.value(lease.id);
		if (use.lastCores >= 0.0)
			burned += use.lastCores;
		else if (!lease.reserve)
			unmeasured += lease.cores;
	}
	line += QStringLiteral(" burned=%1").arg(logSeconds(burned));
	if (unmeasured > 0)
		line += QStringLiteral(" unmeasured=%1").arg(unmeasured);
	if (const qint64 dropped = m_log->dropped(); dropped > 0)
		line += QStringLiteral(" log_dropped=%1").arg(dropped);
	logEvent(line);
}

void Registry::useFakeMeter(int total) {
	m_fakeMeter = true;
	m_meterTick.stop();
	m_broker = CoreBroker(total);
}

Registry::~Registry() {
	// Close BEFORE releasing, the same order `retireIfIdle` uses and for the
	// same reason. A member `QLocalServer` is destroyed after this body, so
	// releasing first left a window in which a successor could claim the name
	// and listen while this instance was still listening too — and a beacon
	// routed to this one would write its hello into a server about to vanish.
	m_server.close();
	releaseClaim();
	for (const LeaseUse& use : std::as_const(m_leaseUse))
		closeJob(use.job);
	for (const RunRecord& record : std::as_const(m_runs))
		closeProcess(record.owner);
	// The accepted sockets are children of `m_server`, which is destroyed after
	// every later member — `m_clients` among them. A socket's destructor emits
	// `disconnected`, and the connection to `onSocketClosed` lives until the
	// QObject base goes, so a counter exiting with a client still attached (or
	// one only `deleteLater`ed) looked it up in a hash already freed: the access
	// violation in QHash's bucket search. Cut them loose here, while the members
	// still exist.
	for (QLocalSocket* socket : m_server.findChildren<QLocalSocket*>(Qt::FindDirectChildrenOnly)) {
		socket->disconnect(this);
		delete socket;
	}
	m_clients.clear();
}

bool Registry::claimName(const QString& name) {
#ifdef Q_OS_WIN
	const QString path = QStringLiteral("\\\\.\\pipe\\") + name + QStringLiteral(".claim");
	const HANDLE claim = CreateNamedPipeW(
	    reinterpret_cast<const wchar_t*>(path.utf16()),
	    PIPE_ACCESS_DUPLEX | FILE_FLAG_FIRST_PIPE_INSTANCE,
	    PIPE_TYPE_BYTE | PIPE_WAIT, 1, 0, 0, 0, nullptr);
	if (claim != INVALID_HANDLE_VALUE) {
		m_claim = claim;
		return true;
	}
	// Only "taken" means taken. Reading EVERY failure as a rival counter turns
	// an out-of-resources or bad-parameter failure into a silent exit with
	// nobody listening at all, and beacons then start losers forever; so
	// anything else runs unclaimed, on the grounds that a counter which might
	// briefly be one of two beats no counter.
	//
	// Two codes, not the one the documentation names. CreateNamedPipe is
	// documented to fail with ERROR_ACCESS_DENIED when FILE_FLAG_FIRST_PIPE_INSTANCE
	// meets an existing pipe — measured here, with nMaxInstances at 1, it is
	// ERROR_PIPE_BUSY (231): the instance limit is checked first. Trusting the
	// documented code alone made every second instance believe the name was
	// free, which is the exact failure the claim exists to prevent (and which
	// the selftest caught within one run of being introduced).
	const DWORD failure = GetLastError();
	return failure != ERROR_ACCESS_DENIED && failure != ERROR_PIPE_BUSY;
#else
	// Elsewhere the transport name IS exclusive (a bound AF_UNIX path), so
	// `listen` alone decides and there is nothing to claim.
	Q_UNUSED(name);
	return true;
#endif
}

void Registry::releaseClaim() {
#ifdef Q_OS_WIN
	if (m_claim != nullptr) {
		CloseHandle(static_cast<HANDLE>(m_claim));
		m_claim = nullptr;
	}
#endif
}

bool Registry::start(const QString& name) {
	m_name = name;
	if (!claimName(name))
		return false;
	// A DACL limited to this user. Named pipes are machine-wide, and the
	// default would let any local account inflate the count.
	//
	// Note what is NOT here: `QLocalServer::removeServer`. On Windows the pipe
	// dies with its process, so there is never a stale one to clear — and the
	// call would delete a LIVE instance's name.
	m_server.setSocketOptions(QLocalServer::UserAccessOption);
	if (m_server.listen(name)) {
		if (!m_fakeMeter) {
			m_meter.sample();  // the baseline the first interval is measured from
			m_meterTick.start();
		}
		return true;
	}
	releaseClaim();
	return false;
}

int Registry::count() const {
	int live = 0;
	for (const Client& client : m_clients)
		if (client.registered)
			++live;
	return live;
}

QVector<AgentEntry> Registry::entries() const {
	QVector<AgentEntry> out;
	for (const Client& client : m_clients)
		if (client.registered)
			out.append(client.entry);
	std::sort(out.begin(), out.end(), [](const AgentEntry& a, const AgentEntry& b) {
		return a.started < b.started;
	});
	return out;
}

QVector<AgentGroup> Registry::groups() const {
	return groupAgents(entries(), QDateTime::currentDateTime());
}

CoreSummary Registry::cores() const {
	CoreSummary summary;
	summary.leased = m_broker.leased();
	summary.total = m_broker.total();
	summary.queued = static_cast<int>(m_broker.queue().size());
	summary.shown = !m_broker.leases().isEmpty() || summary.queued > 0 || m_coresHold.isActive();
	return summary;
}

bool Registry::idle() const {
	// A set budget is state only this process holds: retiring would drop it
	// silently, and the next run would take the whole machine the operator
	// asked to keep free.
	// So is a run whose owner still runs: a counter retiring between two of
	// its leases would restart the run's totals in its successor. The idle
	// timer in main.cpp retries, so the owner's exit lets it go.
	return count() == 0 && m_broker.leases().isEmpty() && m_broker.queue().isEmpty()
	       && m_broker.budget() == 0 && !ownedRunAlive();
}

bool Registry::ownedRunAlive() const {
	for (const RunRecord& record : m_runs)
		if (record.owner != nullptr && !processExited(record.owner))
			return true;
	return false;
}

bool Registry::retireIfIdle() {
	// A connection the OS has already completed may not have been dispatched
	// yet — the beacon believes it is connected and has written its hello,
	// while `m_clients` is still empty. Closing on that reading loses it
	// until the beacon's next write.
	// One pump delivers everything already completed. What remains is the
	// microseconds-wide window of a connect completing DURING the close, which
	// nothing short of an acknowledged registration can close — and that would
	// put a blocking read in the beacon's path, which is a worse trade for a
	// badge (see src/llm_agents/agent_counter.py on why nothing there may block).
	QCoreApplication::processEvents(QEventLoop::AllEvents);
	if (!idle() || m_clock.elapsed() < m_keepAliveUntilMs)
		return false;
	m_server.close();
	if (m_clients.isEmpty()) {
		// The claim goes with the name, and before this call returns: the
		// successor cannot start until it is gone, and the beacon waiting to be
		// counted is the one paying for every millisecond in between.
		releaseClaim();
		logEvent(QStringLiteral("counter-retire idle"));
		return true;
	}
	// Somebody connected in the gap and has not spoken yet. Keep serving —
	// unless the name was taken meanwhile, in which case that other instance is
	// the counter now and this one has nothing left to be.
	if (m_server.listen(m_name))
		return false;
	releaseClaim();
	logEvent(QStringLiteral("counter-retire name-taken"));
	return true;
}

void Registry::onNewConnection() {
	while (QLocalSocket* socket = m_server.nextPendingConnection()) {
		Client client;
		client.connected = QDateTime::currentDateTime();
		m_clients.insert(socket, client);
		connect(socket, &QLocalSocket::readyRead, this, [this, socket] { readFrom(socket); });
		connect(socket, &QLocalSocket::disconnected, this, [this, socket] { onSocketClosed(socket); });
		// An agent killed outright (`taskkill /F`, which codex_agent itself
		// uses) breaks the pipe rather than closing it politely, and Qt reports
		// that as an error, not always as `disconnected`. Both doors lead here,
		// because a registration that outlives its process is the one state
		// this counter must never show.
		connect(socket, &QLocalSocket::errorOccurred, this,
		        [this, socket] { onSocketClosed(socket); });
		updateTicker();
	}
}

void Registry::onSocketClosed(QLocalSocket* socket) {
	const auto it = m_clients.find(socket);
	if (it == m_clients.end())
		return;  // both signals fired; the first one already took it
	const bool counted = it->registered;
	const quint64 leaseId = it->leaseId;
	const AgentEntry entry = it->entry;
	m_clients.erase(it);
	socket->deleteLater();
	updateTicker();
	if (counted)
		logEvent(QStringLiteral("agent-left ") + logField("label", entry.label)
		         + QStringLiteral(" type=%1 age=%2 agents=%3")
		               .arg(entry.agentType)
		               .arg(entry.started.secsTo(QDateTime::currentDateTime()))
		               .arg(count()));
	// The return of a lease is this and nothing else: the kernel closing a
	// dead client's handle lands here exactly as a polite exit does.
	if (leaseId != 0)
		releaseLease(leaseId);
	if (counted || leaseId != 0)
		emit changed();
}

void Registry::releaseLease(quint64 leaseId) {
	m_leaseSockets.remove(leaseId);
	const auto use = m_leaseUse.find(leaseId);
	if (use != m_leaseUse.end()) {
		// CpuMeter samples the actual interval, including a delayed timer tick.
		const double stretchS = (m_clock.elapsed() - use->accountedMs) / 1000.0;
		const QDateTime now = QDateTime::currentDateTime();
		for (const CoreLease& lease : m_broker.leases()) {
			if (lease.id != leaseId)
				continue;
			m_departedSeconds += accountLease(leaseId, lease.cores, stretchS);
			// cpu_s only where measured: a lease without a job is assumed to
			// burn all it holds, and that figure would be made up.
			QString line = QStringLiteral("release id=%1 cores=%2 age=%3")
			                   .arg(leaseId)
			                   .arg(lease.cores)
			                   .arg(logSeconds(lease.granted.msecsTo(now) / 1000.0));
			if (lease.reserve)
				line += QStringLiteral(" reserve");
			else if (use->job != nullptr)
				line += QStringLiteral(" cpu_s=%1").arg(logSeconds(use->cpuSeconds));
			else
				line += QStringLiteral(" cpu_s=?");
			logEvent(line + logLabels(lease.slot, lease.run, lease.label));
		}
		for (const CoreRequest& request : m_broker.queue())
			if (request.id == leaseId)
				logEvent(QStringLiteral("leave id=%1 waited=%2").arg(leaseId).arg(
				             logSeconds(request.asked.msecsTo(now) / 1000.0))
				         + logLabels(request.slot, request.run, request.label));
		// After the last reading: this handle may be the job's last, and a
		// kill-on-close job ends whatever the dead client left running.
		closeJob(use->job);
		if (const auto run = m_runs.find(use->runKey); run != m_runs.end()) {
			run->lastSeen = now;
			// A waiter that leaves before its grant waited too: its wait
			// counts in the run's total as a granted one's does (creditGrant).
			for (const CoreRequest& request : m_broker.queue())
				if (request.id == leaseId)
					run->waitedMs += request.asked.msecsTo(now);
		}
		m_leaseUse.erase(use);
	}
	m_broker.release(leaseId);
	settleLeases();
	if (m_broker.leases().isEmpty() && m_broker.queue().isEmpty())
		m_coresHold.start();
	else
		m_coresHold.stop();
}

double Registry::accountLease(quint64 id, int cores, double stretchS) {
	LeaseUse& use = m_leaseUse[id];
	use.accountedMs = m_clock.elapsed();
	if (use.reserve)
		return 0.0;  // a reservation burns nothing of its own (CoreLease::reserve)
	const double cap = cores * stretchS;
	const double total = jobCpuSeconds(use.job);
	if (total < 0.0)
		return cap;  // no job: assumed to burn all it holds
	const double used = std::max(0.0, total - use.jobSeconds);
	use.jobSeconds = total;
	use.lastCores = stretchS > 0.0 ? used / stretchS : 0.0;
	if (use.granted)
		use.cpuSeconds += used;
	const bool low = idleHeld(cores, use.lastCores);
	if (low && !use.low)
		use.lowSinceMs = use.accountedMs;
	use.low = low;
	return std::min(used, cap);
}

bool idleHeld(int cores, double usedCores) {
	return cores >= kIdleHeldMinCores && usedCores < kIdleHeldShare * cores;
}

void Registry::dropClient(QLocalSocket* socket) {
	socket->abort();
	onSocketClosed(socket);
}

void Registry::readFrom(QLocalSocket* socket) {
	if (!m_clients.contains(socket))
		return;
	if (m_clients[socket].closing) {
		socket->readAll();
		return;
	}
	m_clients[socket].buffer += socket->readAll();
	// The entry is looked up afresh every round rather than held across the
	// loop: `handleLine` can close the connection and erase it, and the stale
	// iterator would then be read back.
	for (;;) {
		const auto it = m_clients.find(socket);
		if (it == m_clients.end() || it->closing)
			return;
		const int cut = it->buffer.indexOf('\n');
		if (cut < 0) {
			// The bound is on the unfinished LINE, checked after the whole
			// ones are taken: a burst of many short lines in one read is not
			// a line too long.
			if (it->buffer.size() > kMaxLineBytes)
				dropClient(socket);
			return;
		}
		const QByteArray line = it->buffer.left(cut);
		it->buffer.remove(0, cut + 1);
		handleLine(socket, line);
	}
}

void Registry::handleLine(QLocalSocket* socket, const QByteArray& line) {
	const QJsonDocument doc = QJsonDocument::fromJson(line.trimmed());
	if (!doc.isObject()) {
		// A leasing connection keeps its cores over one bad line (`refuse`);
		// anything else that sends garbage is not ours and goes at once.
		if (m_clients[socket].leaseId != 0)
			refuse(socket, QStringLiteral("bad-json"), {});
		else
			dropClient(socket);
		return;
	}
	const QJsonObject obj = doc.object();
	const QString op = obj.value(QStringLiteral("op")).toString();
	if (op == QLatin1String("hello")) {
		m_keepAliveUntilMs = m_clock.elapsed() + kHelloGraceMs;
		Client& client = m_clients[socket];
		QString label = obj.value(QStringLiteral("label")).toString().left(kMaxLabelChars);
		if (label.isEmpty())
			label = QStringLiteral("agent");
		client.entry.label = label;
		// Additive v1 field: old clients and unrecognized values still count,
		// but cannot acquire a provider identity from their human-readable label.
		client.entry.agentType = normalizedAgentType(
		    obj.value(QStringLiteral("agent_type")).toString());
		// Additive v1 field too, and the reason the weekly figure rides on a
		// repeated hello instead of an op of its own: a v1 counter dropped a
		// client on an unknown op (v2 refuses it by name and closes), so a
		// beacon sending a new op would lose its registration either way; an
		// unknown FIELD is ignored. Each hello is the sender's whole state, so
		// one without the field clears the figure.
		const auto weekLeft = weekLeftFrom(obj.value(QStringLiteral("week_left")));
		// Replaying a quiet agent's figure must not supersede a newer report
		// from another agent of the same provider.
		if (weekLeft != client.entry.weekLeft) {
			client.entry.weekLeft = weekLeft;
			client.entry.weekLeftAt = weekLeft ? QDateTime::currentDateTime() : QDateTime();
		}
		if (!client.registered) {
			client.registered = true;
			client.entry.started = QDateTime::currentDateTime();
			logEvent(QStringLiteral("agent-joined ") + logField("label", client.entry.label)
			         + QStringLiteral(" type=%1 agents=%2").arg(client.entry.agentType).arg(count()));
		}
		emit changed();
	} else if (op == QLatin1String("status")) {
		// Answering does NOT register: a probe asking "how many" must not
		// become one of the things it counts.
		sendStatus(socket);
		socket->disconnectFromServer();
	} else if (op == QLatin1String("visibility")) {
		// `--check-visible`: the badge's own check (WindowCheck.h), asked of
		// the process that owns the window; like `status`, it registers nothing.
		reply(socket, m_visibilitySource ? m_visibilitySource()
		                                 : QJsonObject{{QStringLiteral("state"), QStringLiteral("no-window")},
		                                               {QStringLiteral("reason"),
		                                                QStringLiteral("this counter has no badge")}});
		socket->disconnectFromServer();
	} else if (op == QLatin1String("shrink") || op == QLatin1String("grow")) {
		handleResize(socket, op, obj);
	} else if (op == QLatin1String("lease")) {
		handleLease(socket, obj);
	} else if (op == QLatin1String("budget")) {
		handleBudget(socket, obj);
	} else if (op == QLatin1String("progress")) {
		handleProgress(socket, obj);
	} else if (op == QLatin1String("quit")) {
		logEvent(QStringLiteral("counter-quit asked agents=%1 leases=%2 queue=%3")
		             .arg(count())
		             .arg(m_broker.leases().size())
		             .arg(m_broker.queue().size()));
		emit quitRequested();
	} else {
		// Refused BY NAME: a newer client asking for an op this build lacks
		// learns that it was this op, and can fall back instead of reading a
		// cut pipe as a crash. A v2 beacon never reads, so its pipe merely
		// holds a line nobody collects; nothing of the old behaviour is lost
		// but the silence.
		refuse(socket, QStringLiteral("unknown-op"), {{QStringLiteral("got"), op}});
	}
}

void Registry::handleResize(QLocalSocket* socket, const QString& op, const QJsonObject& obj) {
	// Shrink remains one-way for existing clients. Growth requires
	// an explicit request and an acknowledgement on the owning pipe.
	const quint64 id = m_clients[socket].leaseId;
	const int target = positiveInt(obj.value(QStringLiteral("cores"))).value_or(0);
	const bool grow = op == QLatin1String("grow");
	const auto resize = grow ? m_broker.tryGrow(id, target) : m_broker.shrink(id, target);
	const int delta = resize.delta();
	if (delta != 0) {
		// Only an accepted change splits the reading. Charge the elapsed
		// part under the old ceiling before settling the waiting queue.
		LeaseUse& use = m_leaseUse[id];
		const double elapsed = (m_clock.elapsed() - use.accountedMs) / 1000.0;
		m_departedSeconds += accountLease(id, resize.before, elapsed);
		use.settledS += elapsed;
		logEvent((grow ? QStringLiteral("grow id=%1 cores=%2 added=%3")
		               : QStringLiteral("shrink id=%1 cores=%2 returned=%3"))
		             .arg(id).arg(resize.after).arg(std::abs(delta)));
		settleLeases();
		emit changed();
	}
	if (grow)
		reply(socket, {{QStringLiteral("op"), op}, {QStringLiteral("added"), delta}});
}

// The lease, on the wire:
//   -> {"op":"lease","want":8,"min":2,"label":"npm test","wait_s":300}
//   <- {"op":"queued","ahead":1,"ahead_ms":90000,"free":1,"total":16}   only when it must wait
//   <- {"op":"grant","cores":8,"total":16,"free":11,"foreign":2.5,
//       "forced":false,"waited_s":0.0,"measured":true,"reserve":false,"shrink":true,"grow":true}
// On that connection, only when advertised in the grant:
//   -> {"op":"shrink","cores":2}   lower the ceiling, no reply
//   -> {"op":"grow","cores":8}     ask for up to eight in total
//   <- {"op":"grow","added":3}     increment only, zero if refused
// `want` is required, `min` defaults to 1, `wait_s` to kDefaultWaitS; both
// counts are clamped to the machine (a min above it could never be served).
// `job` (optional) names the client's job object holding the leased child:
// the broker reads that job's CPU time to tell the lease's own load from
// foreign load (`meterStep`); `measured` in the grant says whether it opened.
// The lease lasts as long as the connection: there is no "release" op, so
// no client can forget one.
//
// Optional flags (v2 additions; an older v2 build IGNORES unknown fields,
// so each is echoed back and a client that asked for one and finds no echo
// knows the counter predates it — `llm_agents.cores.negotiate`):
//   "reserve":true   a reservation (CoreLease::reserve); echoed in `queued`
//                    and `grant`. Takes no `job`: it measures nothing.
//   "try":true       decided at once (CoreBroker::tryGrant), never queued or
//                    forced; `wait_s` is ignored. Echoed in its one answer, a
//                    grant — or, refused, a grant of NO cores that names why:
//   <- {"op":"grant","cores":0,"try":true,"why":"queue","ahead":1,
//       "free":2,"total":16,"foreign":1.5,"reserve":true}
//       why: "queue" (requests wait), "unmeasured" (no sample yet), "busy"
//       (min does not fit). The connection then holds nothing.
//   "now":true       account for an immediately starting run, even if forced;
//                    the grant echoes "now". Clients also send "try" so a
//                    counter predating "now" can answer without queueing.
//
// Four optional labels, for the status reader only (no rule reads them):
//   "slot":"wt3"   the checkout; "run":"mutations core" the run the lease
//   serves; "run_started":1764590000.5 that run's start, Unix seconds;
//   "run_pid":4242 the run's owning process, whose exit ends the run
//   (kRunSilentEndMs; checked against the line's `run_started`,
//   openProcess). Not echoed: a counter that predates it ignores it — it
//   has no run states at all — which costs no lease.
// `slot` and `run` are echoed in `queued` and every `grant` (a try's too),
// like the flags, so a client can tell a counter that predates them — the
// client keeps its lease then: a label missing costs the reader, not the run.
void Registry::handleLease(QLocalSocket* socket, const QJsonObject& obj) {
	if (m_clients[socket].leaseId != 0) {
		// Answered, and the connection kept (`refuse`): it holds the first.
		refuse(socket, QStringLiteral("lease-held"), {});
		return;
	}
	const std::optional<int> want = positiveInt(obj.value(QStringLiteral("want")));
	const QJsonValue minValue = obj.value(QStringLiteral("min"));
	const std::optional<int> min =
	    minValue.isUndefined() ? std::optional<int>(1) : positiveInt(minValue);
	const QJsonValue waitValue = obj.value(QStringLiteral("wait_s"));
	const double waitS = waitValue.isUndefined() ? kDefaultWaitS : waitValue.toDouble(-1.0);
	const QJsonValue jobValue = obj.value(QStringLiteral("job"));
	const QJsonValue reserveValue = obj.value(QStringLiteral("reserve"));
	const QJsonValue tryValue = obj.value(QStringLiteral("try"));
	const QJsonValue nowValue = obj.value(QStringLiteral("now"));
	const bool reserve = reserveValue.toBool(false);
	const bool tryOnly = tryValue.toBool(false);
	const bool immediate = nowValue.toBool(false);
	const std::optional<QString> slot = optionalText(obj.value(QStringLiteral("slot")), kMaxSlotChars);
	const std::optional<QString> run = optionalText(obj.value(QStringLiteral("run")), kMaxLabelChars);
	const std::optional<QDateTime> runStarted = optionalEpoch(obj.value(QStringLiteral("run_started")));
	const std::optional<qint64> runPid = optionalPid(obj.value(QStringLiteral("run_pid")));
	if (!want || !min || *min > *want || (!waitValue.isUndefined() && !waitValue.isDouble())
	    || !slot || !run || !runStarted || !runPid
	    || !std::isfinite(waitS) || waitS < 0.0
	    || (!jobValue.isUndefined()
	        && (!jobValue.isString() || jobValue.toString().isEmpty()
	            || jobValue.toString().size() > kMaxJobNameChars))
	    || (!reserveValue.isUndefined() && !reserveValue.isBool())
	    || (!tryValue.isUndefined() && !tryValue.isBool())
	    || (!nowValue.isUndefined() && !nowValue.isBool())
	    || (reserve && !jobValue.isUndefined()) || (immediate && (reserve || !jobValue.isUndefined()))) {
		refuse(socket, QStringLiteral("bad-lease"),
		       {{QStringLiteral("detail"),
		         QStringLiteral("want and min are whole numbers >= 1 with min <= want; "
		                        "wait_s is a number >= 0; job is a non-empty object name; "
		                        "reserve, try and now are booleans; a reserve names no job; "
		                        "now names neither a reserve nor a job; slot and "
		                        "run are non-empty strings; run_started is Unix seconds; "
		                        "run_pid a whole number >= 1")}});
		return;
	}
	Client& client = m_clients[socket];
	CoreRequest request;
	request.id = m_nextLeaseId++;
	request.label = obj.value(QStringLiteral("label")).toString().left(kMaxLabelChars);
	if (request.label.isEmpty())
		request.label = QStringLiteral("lease");
	// To the machine only: the budget's clamp is applied when the request is
	// decided (CoreBroker::settle), so a budget changed while it waits counts.
	request.want = std::min(*want, m_broker.machine());
	request.min = std::min(*min, m_broker.machine());
	request.asked = QDateTime::currentDateTime();
	request.waitMs = static_cast<qint64>(std::min(waitS, kMaxWaitS) * 1000.0);
	request.reserve = reserve;
	request.slot = *slot;
	request.run = *run;
	request.immediate = immediate;
	logEvent(QStringLiteral("ask id=%1 want=%2 min=%3 wait=%4%5%6 job=%7")
	             .arg(request.id)
	             .arg(request.want)
	             .arg(request.min)
	             .arg(tryOnly || immediate ? QStringLiteral("0") : logSeconds(request.waitMs / 1000.0))
	             .arg(immediate ? QStringLiteral(" now") : tryOnly ? QStringLiteral(" try") : QString())
	             .arg(reserve ? QStringLiteral(" reserve") : QString())
	             .arg(jobValue.isUndefined() ? QStringLiteral("no") : QStringLiteral("yes"))
	         + logLabels(request.slot, request.run, request.label));
	if (tryOnly || immediate) {
		handleTryLease(socket, request, jobValue.toString(), *runStarted, *runPid);
		return;
	}
	client.leaseId = request.id;
	m_leaseSockets.insert(request.id, socket);
	LeaseUse use;
	use.job = openJob(jobValue.toString());
	use.reserve = reserve;
	use.runKey = touchRun(request.slot, request.run, *runStarted, *runPid);
	m_leaseUse.insert(request.id, use);
	m_broker.request(request);
	const int free = m_broker.freeCores();
	settleLeases();
	// Patience runs concurrently from enqueue, even behind the FIFO head.
	// Clamp elapsed time at zero if the wall clock moved backwards.
	qint64 aheadMs = 0;
	for (qsizetype i = 0; i < m_broker.queue().size(); ++i) {
		const auto& earlier = m_broker.queue()[i];
		if (earlier.id != request.id) {
			const auto elapsed = std::max<qint64>(0, earlier.asked.msecsTo(request.asked));
			aheadMs = std::max(aheadMs, earlier.waitMs - elapsed);
			continue;
		}
		QJsonObject queued{{QStringLiteral("op"), QStringLiteral("queued")},
		                   {QStringLiteral("ahead"), static_cast<int>(i)},
		                   {QStringLiteral("ahead_ms"), aheadMs},
		                   {QStringLiteral("free"), free},
		                   {QStringLiteral("total"), m_broker.total()}};
		if (reserve)
			queued.insert(QStringLiteral("reserve"), true);
		insertLabels(queued, request.slot, request.run);
		reply(socket, queued);
		logEvent(QStringLiteral("queued id=%1 ahead=%2 free=%3 total=%4 leased=%5")
		             .arg(request.id)
		             .arg(i)
		             .arg(free)
		             .arg(m_broker.total())
		             .arg(m_broker.leased()));
		break;
	}
	emit changed();
}

void Registry::handleTryLease(QLocalSocket* socket, const CoreRequest& request,
                              const QString& jobName, const QDateTime& runStarted, qint64 runPid) {
	// Whatever the queue's head can have now it gets first: a try must see
	// the queue as the clock left it, not a head that would be granted next.
	settleLeases();
	const std::optional<CoreGrant> grant =
	    m_broker.tryGrant(request, QDateTime::currentDateTime());
	if (!grant) {
		const int ahead = static_cast<int>(m_broker.queue().size());
		const QString why = ahead > 0                ? QStringLiteral("queue")
		                    : !m_broker.measured() ? QStringLiteral("unmeasured")
		                                           : QStringLiteral("busy");
		// The connection holds nothing: leaseId stays 0, so it may ask again
		// and is reaped like any silent connection if it does not. A refused
		// try is no part of its run: nothing waited and nothing was held.
		QJsonObject refused{{QStringLiteral("op"), QStringLiteral("grant")},
		                    {QStringLiteral("cores"), 0},
		                    {QStringLiteral("try"), true},
		                    {QStringLiteral("reserve"), request.reserve},
		                    {QStringLiteral("why"), why},
		                    {QStringLiteral("ahead"), ahead},
		                    {QStringLiteral("free"), m_broker.freeCores()},
		                    {QStringLiteral("total"), m_broker.total()},
		                    {QStringLiteral("foreign"), std::round(m_broker.foreignCores() * 10) / 10}};
		insertLabels(refused, request.slot, request.run);
		reply(socket, refused);
		logEvent(QStringLiteral("refused id=%1 try why=%2 ahead=%3 free=%4 total=%5")
		             .arg(request.id)
		             .arg(why)
		             .arg(ahead)
		             .arg(m_broker.freeCores())
		             .arg(m_broker.total()));
		return;
	}
	m_clients[socket].leaseId = request.id;
	m_leaseSockets.insert(request.id, socket);
	LeaseUse use;
	use.job = openJob(jobName);
	use.reserve = request.reserve;
	use.granted = true;
	use.accountedMs = m_clock.elapsed();
	use.jobSeconds = std::max(0.0, jobCpuSeconds(use.job));
	use.runKey = touchRun(request.slot, request.run, runStarted, runPid);
	m_leaseUse.insert(request.id, use);
	creditGrant(*grant);
	logGrant(*grant, use, request.immediate ? QStringLiteral(" now") : QStringLiteral(" try"));
	QJsonObject answer = grantReply(*grant, use);
	answer.insert(QStringLiteral("try"), true);
	if (request.immediate)
		answer.insert(QStringLiteral("now"), true);
	reply(socket, answer);
	emit changed();
}

QJsonObject Registry::grantReply(const CoreGrant& grant, const LeaseUse& use) const {
	QJsonObject answer{{QStringLiteral("op"), QStringLiteral("grant")},
	                   {QStringLiteral("cores"), grant.cores},
	                   {QStringLiteral("shrink"), true},
	                   {QStringLiteral("grow"), true},
	                   {QStringLiteral("total"), m_broker.total()},
	                   {QStringLiteral("free"), grant.freeBefore},
	                   {QStringLiteral("foreign"), std::round(m_broker.foreignCores() * 10) / 10},
	                   {QStringLiteral("forced"), grant.forced},
	                   {QStringLiteral("waited_s"), grant.waitedMs / 1000.0},
	                   {QStringLiteral("measured"), use.job != nullptr},
	                   {QStringLiteral("reserve"), grant.reserve}};
	for (const CoreLease& lease : m_broker.leases())
		if (lease.id == grant.id)
			insertLabels(answer, lease.slot, lease.run);
	return answer;
}

void Registry::logGrant(const CoreGrant& grant, const LeaseUse& use, const QString& mode) const {
	if (m_log == nullptr)
		return;
	for (const CoreLease& lease : m_broker.leases()) {
		if (lease.id != grant.id)
			continue;
		logEvent(QStringLiteral("grant id=%1 cores=%2%3%4%5 waited=%6 free=%7 foreign=%8 leased=%9")
		             .arg(grant.id)
		             .arg(grant.cores)
		             .arg(grant.forced ? QStringLiteral(" forced") : QString())
		             .arg(mode)
		             .arg(grant.reserve ? QStringLiteral(" reserve")
		                  : use.job != nullptr ? QString()
		                                       : QStringLiteral(" unmeasured"))
		             .arg(logSeconds(grant.waitedMs / 1000.0))
		             .arg(grant.freeBefore)
		             .arg(logSeconds(m_broker.foreignCores()))
		             .arg(m_broker.leased())
		         + logLabels(lease.slot, lease.run, lease.label));
	}
}

QString Registry::touchRun(const QString& slot, const QString& run, const QDateTime& started,
                           qint64 ownerPid) {
	if (run.isEmpty())
		return {};
	// A run is its slot, its label AND its start: the same batch restarted
	// is a new run and must not inherit the old one's age, progress and
	// waits. A line without `run_started` joins the newest record of that
	// slot and label (a client that names the start once is still one run);
	// with none, it starts one keyed without a start.
	// The ASCII unit separator: no slot or run label of a real client holds
	// one, and a forged one only merges two rows of a display.
	const QString base = slot + QChar(0x1f) + run + QChar(0x1f);
	QString key;
	if (started.isValid()) {
		key = base + QString::number(started.toMSecsSinceEpoch());
	} else {
		QDateTime newest;
		for (auto it = m_runs.cbegin(); it != m_runs.cend(); ++it)
			if (it.key().startsWith(base) && (key.isEmpty() || it->started > newest)) {
				key = it.key();
				newest = it->started;
			}
		if (key.isEmpty())
			key = base;
	}
	const QDateTime now = QDateTime::currentDateTime();
	RunRecord& record = m_runs[key];
	if (record.run.isEmpty()) {
		record.slot = slot;
		record.run = run;
		record.started = started.isValid() && started <= now ? started : now;
	}
	// The first pid that opens is the owner for good: every lease of a run
	// names the same one (the process that began it, `labelled_run`), and a
	// later line cannot hand the run to another process. One that does not
	// open — gone already, not ours, born after the line's own `run_started`
	// (a reused pid), or named without a start to check — leaves the run to
	// silence.
	if (!record.ownerKnown && ownerPid > 0) {
		record.owner = openProcess(ownerPid, started);
		record.ownerKnown = record.owner != nullptr;
	}
	record.lastSeen = now;
	return key;
}

void Registry::creditGrant(const CoreGrant& grant) {
	const auto use = m_leaseUse.constFind(grant.id);
	if (use == m_leaseUse.cend() || use->runKey.isEmpty())
		return;
	const auto run = m_runs.find(use->runKey);
	if (run == m_runs.end())
		return;
	++run->grants;
	run->waitedMs += grant.waitedMs;
}

void Registry::pruneRuns() {
	QSet<QString> live;
	for (const LeaseUse& use : std::as_const(m_leaseUse))
		if (!use.runKey.isEmpty())
			live.insert(use.runKey);
	const QDateTime now = QDateTime::currentDateTime();
	for (auto it = m_runs.begin(); it != m_runs.end();) {
		if (it->owner != nullptr && processExited(it->owner)) {
			it->exited = now;
			closeProcess(it->owner);
			it->owner = nullptr;
		}
		// An owner still running proves the run alive, however long silent:
		// dropping it would restart its totals at its next lease.
		const QDateTime lastSign = it->exited.isValid() ? std::max(it->lastSeen, it->exited) : it->lastSeen;
		if (it->owner == nullptr && !live.contains(it.key()) && lastSign.msecsTo(now) >= kRunKeepMs) {
			it = m_runs.erase(it);
		} else {
			++it;
		}
	}
}

// Progress, on the wire (a connection of its own, closed after the answer —
// or kept, when it holds a lease):
//   -> {"op":"progress","run":"mutations core","slot":"wt3","done":37,"total":148,
//       "run_started":1764590000.5,"run_pid":4242}
//   <- {"op":"progress","run":"mutations core","slot":"wt3","done":37,"total":148}
// `run` is required, `slot`, `run_started` and `run_pid` optional (as on a lease); 0 <= done <= total,
// total >= 1. It names the run by its labels, not by a lease, because the
// runner that counts is seldom the one holding cores: a mutation batch's
// builds and tests lease, the batch itself does not. A run not yet heard of
// is created, so progress shows before the first lease.
void Registry::handleProgress(QLocalSocket* socket, const QJsonObject& obj) {
	const std::optional<QString> slot = optionalText(obj.value(QStringLiteral("slot")), kMaxSlotChars);
	const std::optional<QString> run = optionalText(obj.value(QStringLiteral("run")), kMaxLabelChars);
	const std::optional<QDateTime> started = optionalEpoch(obj.value(QStringLiteral("run_started")));
	const std::optional<qint64> ownerPid = optionalPid(obj.value(QStringLiteral("run_pid")));
	const QJsonValue doneValue = obj.value(QStringLiteral("done"));
	const std::optional<int> total = positiveInt(obj.value(QStringLiteral("total")));
	// `done` may be 0, which positiveInt refuses: 0 + 1 through the same check.
	const std::optional<int> donePlusOne =
	    doneValue.isDouble() ? positiveInt(QJsonValue(doneValue.toDouble() + 1.0)) : std::nullopt;
	if (!slot || !run || run->isEmpty() || !started || !ownerPid || !total || !donePlusOne
	    || *donePlusOne - 1 > *total) {
		refuse(socket, QStringLiteral("bad-progress"),
		       {{QStringLiteral("detail"),
		         QStringLiteral("run is a non-empty string; done and total are whole numbers with "
		                        "0 <= done <= total, total >= 1; slot a non-empty string; "
		                        "run_started Unix seconds; run_pid a whole number >= 1")}});
		return;
	}
	RunRecord& record = m_runs[touchRun(*slot, *run, *started, *ownerPid)];
	record.done = *donePlusOne - 1;
	record.total = *total;
	QString line = QStringLiteral("progress %1/%2").arg(record.done).arg(record.total);
	if (!slot->isEmpty())
		line += QLatin1Char(' ') + logField("slot", *slot);
	logEvent(line + QLatin1Char(' ') + logField("run", *run));
	QJsonObject answer{{QStringLiteral("op"), QStringLiteral("progress")},
	                   {QStringLiteral("done"), record.done},
	                   {QStringLiteral("total"), record.total}};
	insertLabels(answer, *slot, *run);
	reply(socket, answer);
	if (m_clients[socket].leaseId == 0)
		socket->disconnectFromServer();
	emit changed();
}

// The budget, on the wire:
//   -> {"op":"budget","cores":2}       a ceiling on all leases together
//   -> {"op":"budget","cores":null}    none (the whole machine again)
//   -> {"op":"budget"}                 only asks
//   <- {"op":"budget","budget":2,"total":2,"machine":16,"leased":5}
// `budget` is null when none is set; a figure above the machine is kept as
// asked and `total` says what it means. The connection is closed after the
// answer, as `status` is: a budget is the counter's state, not a connection's,
// and it lasts until it is lifted or the counter exits (a set budget keeps the
// counter from retiring idle, `idle`, so it does not vanish between runs).
void Registry::handleBudget(QLocalSocket* socket, const QJsonObject& obj) {
	if (m_clients[socket].leaseId != 0) {
		// A leasing connection is kept open by `refuse`; the budget's
		// close-after-answer would return its cores.
		refuse(socket, QStringLiteral("lease-held"), {});
		return;
	}
	const QJsonValue value = obj.value(QStringLiteral("cores"));
	if (!value.isUndefined()) {
		const std::optional<int> cores = positiveInt(value);
		if (!value.isNull() && !cores) {
			refuse(socket, QStringLiteral("bad-budget"),
			       {{QStringLiteral("detail"),
			         QStringLiteral("cores is a whole number >= 1, or null for no budget")}});
			return;
		}
		m_broker.setBudget(cores.value_or(0));
		logEvent(QStringLiteral("budget cores=%1 total=%2 leased=%3")
		             .arg(cores ? QString::number(*cores) : QStringLiteral("none"))
		             .arg(m_broker.total())
		             .arg(m_broker.leased()));
		// A lifted or raised budget may let the queue's head in now.
		settleLeases();
	}
	reply(socket, {{QStringLiteral("op"), QStringLiteral("budget")},
	               {QStringLiteral("budget"), budgetValue()},
	               {QStringLiteral("total"), m_broker.total()},
	               {QStringLiteral("machine"), m_broker.machine()},
	               {QStringLiteral("leased"), m_broker.leased()}});
	socket->disconnectFromServer();
	// The idle timer in main.cpp is re-armed or stopped only on `changed`.
	emit changed();
}

QJsonValue Registry::budgetValue() const {
	return m_broker.budget() > 0 ? QJsonValue(m_broker.budget()) : QJsonValue(QJsonValue::Null);
}

void Registry::reply(QLocalSocket* socket, const QJsonObject& message) {
	const auto it = m_clients.find(socket);
	if (it == m_clients.end() || it->closing)
		return;
	socket->write(QJsonDocument(message).toJson(QJsonDocument::Compact) + '\n');
	socket->flush();
	if (socket->bytesToWrite() <= kMaxUnsentReplyBytes)
		return;
	it->closing = true;  // read and answered no more from here on
	const QPointer<QLocalSocket> guard(socket);
	QMetaObject::invokeMethod(this, [this, guard] {
		if (guard && m_clients.contains(guard.data()))
			dropClient(guard.data());
	}, Qt::QueuedConnection);
}

void Registry::refuse(QLocalSocket* socket, const QString& error, const QJsonObject& detail) {
	const auto it = m_clients.find(socket);
	if (it == m_clients.end())
		return;
	QJsonObject message = detail;
	message.insert(QStringLiteral("op"), QStringLiteral("error"));
	message.insert(QStringLiteral("error"), error);
	const bool leasing = it->leaseId != 0;
	// `got` is the client's text (an op this build lacks): logged quoted.
	logEvent(QStringLiteral("error ") + logField("error", error)
	         + (leasing ? QStringLiteral(" lease=%1").arg(it->leaseId) : QString())
	         + (detail.contains(QStringLiteral("got"))
	                ? QLatin1Char(' ') + logField("got", detail.value(QStringLiteral("got")).toString().left(kMaxLabelChars))
	                : QString()));
	reply(socket, message);  // `it` stays valid: a drop from `reply` is queued
	if (leasing)
		return;
	// Out of every count NOW, closed once the reply is written: the
	// `disconnected` signal then erases the entry (onSocketClosed).
	const bool counted = it->registered;
	it->registered = false;
	it->closing = true;
	if (counted)
		logEvent(QStringLiteral("agent-left ") + logField("label", it->entry.label)
		         + QStringLiteral(" type=%1 refused agents=%2").arg(it->entry.agentType).arg(count()));
	socket->disconnectFromServer();
	if (counted)
		emit changed();
}

void Registry::settleLeases() {
	const QVector<CoreGrant> grants = m_broker.settle(QDateTime::currentDateTime());
	const qint64 nowMs = m_clock.elapsed();
	for (const CoreGrant& grant : grants) {
		LeaseUse& use = m_leaseUse[grant.id];
		use.granted = true;
		use.accountedMs = nowMs;
		use.jobSeconds = std::max(0.0, jobCpuSeconds(use.job));
		creditGrant(grant);
		logGrant(grant, use);
		QLocalSocket* socket = m_leaseSockets.value(grant.id);
		if (socket == nullptr)
			continue;
		reply(socket, grantReply(grant, use));
	}
	if (!grants.isEmpty())
		emit changed();
}

QJsonObject Registry::coreStatus(const QDateTime& now) const {
	// What each named run holds and waits for NOW, gathered from its leases
	// and queued requests.
	struct RunNow {
		int cores = 0;
		double used = 0.0;
		bool unmeasured = false;  // a lease of it has no figure
		bool idleHeld = false;
		int waiting = 0;
		qint64 waitingMs = 0;     // its longest current wait
		qint64 waitingSumMs = 0;  // all its current waits, for the total
	};
	QHash<QString, RunNow> runNow;
	auto keyOf = [this](quint64 id) { return m_leaseUse.value(id).runKey; };
	QJsonArray leases;
	for (const CoreLease& lease : m_broker.leases()) {
		const LeaseUse use = m_leaseUse.value(lease.id);
		QJsonObject entry{{QStringLiteral("label"), lease.label},
		                  {QStringLiteral("cores"), lease.cores},
		                  {QStringLiteral("forced"), lease.forced},
		                  {QStringLiteral("measured"), use.job != nullptr},
		                  {QStringLiteral("reserve"), lease.reserve},
		                  {QStringLiteral("waited_s"), lease.waitedMs / 1000.0},
		                  {QStringLiteral("age_s"),
		                   static_cast<double>(lease.granted.secsTo(now))}};
		insertLabels(entry, lease.slot, lease.run);
		// Present only once measured: a lease without a job has no figure,
		// and 0 would read as "idle".
		const bool held = use.low && m_clock.elapsed() - use.lowSinceMs >= kIdleHeldMs;
		if (use.lastCores >= 0.0) {
			entry.insert(QStringLiteral("used"), std::round(use.lastCores * 10) / 10);
			entry.insert(QStringLiteral("cpu_s"), std::round(use.cpuSeconds * 10) / 10);
			entry.insert(QStringLiteral("idle_held"), held);
		}
		leases.append(entry);
		if (const QString key = keyOf(lease.id); !key.isEmpty()) {
			RunNow& run = runNow[key];
			run.cores += lease.cores;
			// A reserve burns nothing by definition; it is not "unmeasured".
			if (use.lastCores >= 0.0)
				run.used += use.lastCores;
			else if (!lease.reserve)
				run.unmeasured = true;
			run.idleHeld = run.idleHeld || held;
		}
	}
	QJsonArray queued;
	for (const CoreRequest& request : m_broker.queue()) {
		QJsonObject entry{{QStringLiteral("label"), request.label},
		                  {QStringLiteral("want"), request.want},
		                  {QStringLiteral("min"), request.min},
		                  {QStringLiteral("age_s"), static_cast<double>(request.asked.secsTo(now))}};
		insertLabels(entry, request.slot, request.run);
		queued.append(entry);
		if (const QString key = keyOf(request.id); !key.isEmpty()) {
			RunNow& run = runNow[key];
			++run.waiting;
			run.waitingMs = std::max(run.waitingMs, request.asked.msecsTo(now));
			run.waitingSumMs += request.asked.msecsTo(now);
		}
	}
	// A run's state (kRunSilentEndMs): what it holds or waits for decides
	// "live" whatever else is known; then the owner's exit, then silence.
	// A sign of the run AFTER its owner was seen gone — a detached child's
	// lease end or progress — outlives the exit, so such a run is judged by
	// silence as an owner-less one is.
	enum class RunState { Live, Between, Ended };
	auto endedByExit = [](const RunRecord& record) {
		return record.exited.isValid() && record.lastSeen <= record.exited;
	};
	auto stateOf = [&](const QString& key, const RunRecord& record) {
		const RunNow live = runNow.value(key);
		if (live.cores > 0 || live.waiting > 0)
			return RunState::Live;
		if (endedByExit(record))
			return RunState::Ended;
		if ((!record.ownerKnown || record.exited.isValid())
		    && record.lastSeen.msecsTo(now) >= kRunSilentEndMs)
			return RunState::Ended;
		return RunState::Between;
	};
	// Ended runs last (user's decision 2026-12-01), each part by start.
	QStringList ordered = m_runs.keys();
	std::sort(ordered.begin(), ordered.end(), [&](const QString& a, const QString& b) {
		const RunRecord& ra = *m_runs.constFind(a);
		const RunRecord& rb = *m_runs.constFind(b);
		const bool endedA = stateOf(a, ra) == RunState::Ended;
		const bool endedB = stateOf(b, rb) == RunState::Ended;
		if (endedA != endedB)
			return endedB;
		return ra.started < rb.started;
	});
	QJsonArray runs;
	for (const QString& key : ordered) {
		const RunRecord record = m_runs.value(key);
		const RunNow live = runNow.value(key);
		const RunState state = stateOf(key, record);
		const double silentS = record.lastSeen.msecsTo(now) / 1000.0;
		const QDateTime endedAt = endedByExit(record) ? record.exited : record.lastSeen;
		const double ageS = state == RunState::Ended ? record.started.msecsTo(endedAt) / 1000.0
		                                             : record.started.secsTo(now);
		QJsonObject entry{{QStringLiteral("age_s"), ageS},
		                  {QStringLiteral("leases"), record.grants},
		                  // Every request's wait, summed: the ended ones (granted
		                  // or left, creditGrant / releaseLease) and those going on.
		                  {QStringLiteral("waited_s"), (record.waitedMs + live.waitingSumMs) / 1000.0},
		                  {QStringLiteral("waiting"), live.waiting},
		                  {QStringLiteral("waiting_s"), live.waitingMs / 1000.0},
		                  {QStringLiteral("cores"), live.cores},
		                  {QStringLiteral("idle_held"), live.idleHeld}};
		insertLabels(entry, record.slot, record.run);
		// between_s counts from the last lease end or progress report. AGE stops
		// at the observed owner exit or, for silence, at that last sign.
		// Only ended_s counts time since that endpoint.
		switch (state) {
		case RunState::Live:
			entry.insert(QStringLiteral("state"), QStringLiteral("live"));
			break;
		case RunState::Between:
			entry.insert(QStringLiteral("state"), QStringLiteral("between"));
			entry.insert(QStringLiteral("between_s"), silentS);
			break;
		case RunState::Ended:
			entry.insert(QStringLiteral("state"), QStringLiteral("ended"));
			entry.insert(QStringLiteral("ended_by"),
			             endedByExit(record) ? QStringLiteral("exit") : QStringLiteral("silence"));
			entry.insert(QStringLiteral("ended_s"), endedAt.msecsTo(now) / 1000.0);
			break;
		}
		if (live.cores > 0 && !live.unmeasured)
			entry.insert(QStringLiteral("used"), std::round(live.used * 10) / 10);
		if (record.done >= 0) {
			entry.insert(QStringLiteral("done"), record.done);
			entry.insert(QStringLiteral("total"), record.total);
		}
		runs.append(entry);
	}
	QJsonObject status{
	    {QStringLiteral("total"), m_broker.total()},
	    {QStringLiteral("machine"), m_broker.machine()},
	    {QStringLiteral("budget"), budgetValue()},
	    {QStringLiteral("leased"), m_broker.leased()},
	    {QStringLiteral("free"), m_broker.freeCores()},
	    {QStringLiteral("measured"), m_broker.measured()},
	    {QStringLiteral("idle"), std::round(m_broker.idleCores() * 10) / 10},
	    {QStringLiteral("foreign"), std::round(m_broker.foreignCores() * 10) / 10},
	    {QStringLiteral("leases"), leases},
	    {QStringLiteral("queued"), queued},
	    {QStringLiteral("runs"), runs},
	};
	status.insert(QStringLiteral("table"), coreTable(status));
	return status;
}

QString Registry::coreTableText() const {
	return coreStatus().value(QStringLiteral("table")).toString();
}

CoreTable Registry::coreTableNow() const {
	return coreTableLines(coreStatus());
}

QString coreTable(const QJsonObject& cores) {
	return coreTableLines(cores).text();
}

CoreTable coreTableLines(const QJsonObject& cores) {
	auto number = [&](const QJsonObject& o, const char* key) { return o.value(QLatin1String(key)).toDouble(); };
	// Every label is the client's text: a newline in one would break the
	// table into rows that are not rows, so control characters are shown
	// escaped ("\n", "\t", else "?") rather than obeyed.
	auto text = [&](const QJsonObject& o, const char* key) {
		QString out;
		for (const QChar ch : o.value(QLatin1String(key)).toString()) {
			if (ch == QLatin1Char('\n'))
				out += QStringLiteral("\\n");
			else if (ch == QLatin1Char('\t'))
				out += QStringLiteral("\\t");
			else
				out += ch.unicode() < 0x20 || ch.unicode() == 0x7f ? QChar('?') : ch;
		}
		return out;
	};
	// Cut to `width` in the MIDDLE: two runs of one runner differ at the end
	// ("unit_tests Release --filter=A*" vs "--filter=B*"), so
	// a plain cut showed them as one.
	auto fit = [](const QString& value, int width) {
		if (value.size() <= width)
			return value;
		const int head = (width - 1) / 2;
		return value.left(head) + QChar(0x2026) + value.right(width - 1 - head);
	};
	QStringList lines;
	const QJsonValue budget = cores.value(QStringLiteral("budget"));
	lines << QStringLiteral("CPU %1/%2 leased%3 · free %4 · foreign %5 · idle %6 of %7")
	             .arg(cores.value(QStringLiteral("leased")).toInt())
	             .arg(cores.value(QStringLiteral("total")).toInt())
	             .arg(budget.isDouble() ? QStringLiteral(" (budget %1)").arg(budget.toInt()) : QString())
	             .arg(cores.value(QStringLiteral("free")).toInt())
	             .arg(number(cores, "foreign"), 0, 'f', 1)
	             .arg(number(cores, "idle"), 0, 'f', 1)
	             .arg(cores.value(QStringLiteral("machine")).toInt());
	// Columns: slot, run, progress, cores given/burned, waiting now, waited
	// in all, age, then a note. Burned is the measured cores of the last
	// meter second ("?" = a lease of it runs without a job, so nothing to
	// measure; "r" = a reservation, burning nothing of its own).
	auto row = [&fit](const QString& slot, const QString& run, const QString& progress,
	                  const QString& cores, const QString& waitNow, const QString& waited,
	                  const QString& age, const QString& note) {
		// Padded and joined, not `.arg` chained: a label holding "%2" would
		// be filled in by the next `.arg`.
		return QStringList{fit(slot, 5).leftJustified(5), fit(run, 40).leftJustified(40),
		                   progress.leftJustified(9), cores.leftJustified(9),
		                   waitNow.leftJustified(7), waited.leftJustified(7), age.leftJustified(7), note}
		    .join(QLatin1Char(' '))
		    .trimmed();
	};
	const QJsonArray runs = cores.value(QStringLiteral("runs")).toArray();
	const QJsonArray leases = cores.value(QStringLiteral("leases")).toArray();
	const QJsonArray queued = cores.value(QStringLiteral("queued")).toArray();
	QStringList rows;
	// Ended runs go below everything else, the unlabelled leases included.
	QStringList endedRows;
	for (const QJsonValue& value : runs) {
		const QJsonObject run = value.toObject();
		const QString state = run.value(QStringLiteral("state")).toString();
		const int held = run.value(QStringLiteral("cores")).toInt();
		const QJsonValue used = run.value(QStringLiteral("used"));
		const QString given = held == 0 ? QStringLiteral("-")
		                      : used.isDouble()
		                          ? QStringLiteral("%1/%2").arg(held).arg(used.toDouble(), 0, 'f', 1)
		                          : QStringLiteral("%1/?").arg(held);
		const QString progress = run.contains(QStringLiteral("done"))
		                             ? QStringLiteral("%1/%2").arg(run.value(QStringLiteral("done")).toInt())
		                                   .arg(run.value(QStringLiteral("total")).toInt())
		                             : QStringLiteral("-");
		const int waiting = run.value(QStringLiteral("waiting")).toInt();
		QStringList notes;
		// The state first: it is what tells a row without cores apart.
		if (state == QLatin1String("between"))
			notes << QStringLiteral("waiting %1 between leases").arg(shortAge(number(run, "between_s")));
		else if (state == QLatin1String("ended"))
			notes << (run.value(QStringLiteral("ended_by")).toString() == QLatin1String("silence")
			              ? QStringLiteral("ended (silent %1)").arg(shortAge(number(run, "ended_s")))
			              : QStringLiteral("ended %1 ago").arg(shortAge(number(run, "ended_s"))));
		if (run.value(QStringLiteral("idle_held")).toBool())
			notes << QStringLiteral("holds idle cores");
		notes << QStringLiteral("%1 lease(s)").arg(run.value(QStringLiteral("leases")).toInt());
		(state == QLatin1String("ended") ? endedRows : rows)
		    << row(text(run, "slot"), text(run, "run"), progress, given,
		           waiting > 0 ? shortAge(number(run, "waiting_s")) : QStringLiteral("-"),
		           shortAge(number(run, "waited_s")), shortAge(number(run, "age_s")),
		           notes.join(QStringLiteral(", ")));
	}
	// A lease that named no run is a run of its own, by its label.
	for (const QJsonValue& value : leases) {
		const QJsonObject lease = value.toObject();
		if (lease.contains(QStringLiteral("run")))
			continue;
		const int held = lease.value(QStringLiteral("cores")).toInt();
		const QJsonValue used = lease.value(QStringLiteral("used"));
		const bool reserve = lease.value(QStringLiteral("reserve")).toBool();
		const QString given = reserve ? QStringLiteral("%1/r").arg(held)
		                      : used.isDouble()
		                          ? QStringLiteral("%1/%2").arg(held).arg(used.toDouble(), 0, 'f', 1)
		                          : QStringLiteral("%1/?").arg(held);
		QStringList notes;
		if (lease.value(QStringLiteral("idle_held")).toBool())
			notes << QStringLiteral("holds idle cores");
		if (lease.value(QStringLiteral("forced")).toBool())
			notes << QStringLiteral("forced");
		if (!reserve && !used.isDouble())
			notes << QStringLiteral("unmeasured");
		rows << row(text(lease, "slot"), text(lease, "label"), QStringLiteral("-"), given,
		            QStringLiteral("-"), shortAge(number(lease, "waited_s")),
		            shortAge(number(lease, "age_s")), notes.join(QStringLiteral(", ")));
	}
	CoreTable table;
	auto header = [&row](const QString& first) {
		return row(first, QStringLiteral("RUN"), QStringLiteral("PROGRESS"), QStringLiteral("HELD/BURN"),
		           QStringLiteral("WAITING"), QStringLiteral("WAITED"), QStringLiteral("AGE"), QString());
	};
	if (!rows.isEmpty()) {
		lines << QString() << header(QStringLiteral("SLOT"));
		lines << rows;
	}
	if (!queued.isEmpty()) {
		lines << QString() << QStringLiteral("QUEUE (served in this order)");
		int place = 0;
		for (const QJsonValue& value : queued) {
			const QJsonObject request = value.toObject();
			const QString who = request.contains(QStringLiteral("run"))
			                        ? text(request, "run") + QStringLiteral(" (") + text(request, "label")
			                              + QLatin1Char(')')
			                        : text(request, "label");
			lines << QStringLiteral("%1. ").arg(++place)
			             + fit(text(request, "slot"), 5).leftJustified(5)
			             + QLatin1Char(' ') + fit(who, 70)
			             + QStringLiteral("  want %1 min %2  waiting %3")
			                   .arg(request.value(QStringLiteral("want")).toInt())
			                   .arg(request.value(QStringLiteral("min")).toInt())
			                   .arg(shortAge(number(request, "age_s")));
		}
	}
	if (rows.isEmpty() && queued.isEmpty())
		lines << QString() << QStringLiteral("nothing leased, nobody waiting");
	// Below the queue, so a popup too short for everything folds ended runs
	// into "+N more" first (RunsPopup::setTable); "ENDED" heads the SLOT column.
	if (!endedRows.isEmpty()) {
		lines << QString() << header(QStringLiteral("ENDED"));
		for (const QString& ended : std::as_const(endedRows)) {
			table.struck.insert(static_cast<int>(lines.size()));
			lines << ended;
		}
	}
	table.lines = lines;
	return table;
}

void Registry::sendStatus(QLocalSocket* socket) {
	const QDateTime now = QDateTime::currentDateTime();
	QJsonArray agents;
	for (const AgentEntry& entry : entries()) {
		QJsonObject agent{
		    {QStringLiteral("label"), entry.label},
		    {QStringLiteral("agent_type"), entry.agentType},
		    {QStringLiteral("age_s"), static_cast<double>(entry.started.secsTo(now))},
		};
		// Present only when known, as on the wire.
		if (entry.weekLeft)
			agent.insert(QStringLiteral("week_left"), *entry.weekLeft);
		agents.append(agent);
	}
	reply(socket, {
	    {QStringLiteral("count"), count()},
	    {QStringLiteral("agents"), agents},
	    // Additive: v1 readers of `count`/`agents` see what they always saw.
	    {QStringLiteral("cores"), coreStatus()},
	});
}

void Registry::onTick() {
	const QDateTime now = QDateTime::currentDateTime();
	const QList<QLocalSocket*> sockets = m_clients.keys();
	for (QLocalSocket* socket : sockets) {
		const auto it = m_clients.find(socket);
		if (it == m_clients.end() || it->registered || it->leaseId != 0)
			continue;
		if (it->connected.msecsTo(now) >= m_helloTimeoutMs)
			dropClient(socket);
	}
	if (count() > 0)
		emit changed();
}

void Registry::onMeterTick() {
	pruneRuns();
	const double idle = m_meter.sample();
	if (idle >= 0.0) {
		meterStep(idle, m_meter.intervalSeconds());
		return;
	}
	// Every second, not only on arrivals and departures: free cores also
	// appear when foreign load ends, and a waiter's patience runs out on the
	// clock (CoreBroker::settle).
	settleLeases();
}

void Registry::meterStep(double idleFraction, double intervalS) {
	if (!(intervalS > 0.0)) {
		m_broker.addIdleSample(idleFraction);
		settleLeases();
		return;
	}
	// A live lease is credited over the whole interval, even one granted
	// half-way through it: a lease without a job is then assumed busy for a
	// half second it was not, which over-states its own use (and so
	// under-states foreign load) by at most its size for one sample of five
	// — the price of not keeping a second clock beside the meter's.
	double ownSeconds = m_departedSeconds;
	m_departedSeconds = 0.0;
	for (const CoreLease& lease : m_broker.leases()) {
		LeaseUse& use = m_leaseUse[lease.id];
		ownSeconds += accountLease(lease.id, lease.cores, std::max(0.0, intervalS - use.settledS));
		use.settledS = 0.0;
	}
	const double own = ownSeconds / intervalS;
	m_broker.addSample(idleFraction, own);
	settleLeases();
}

void Registry::updateTicker() {
	if (m_clients.isEmpty())
		m_tick.stop();
	else if (!m_tick.isActive())
		m_tick.start();
}
