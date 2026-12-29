// ---------------------------------------------------------------------------
// The gate for everything in this program that can be wrong.
//
// Runs against its OWN pipe name (the live counter's name with a suffix), so a
// gate run while agents are working neither steals their connections nor
// reports their count as its own.
// ---------------------------------------------------------------------------
#include "SelfTest.h"

#include <QCoreApplication>
#include <QElapsedTimer>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLocalSocket>
#include <QProcess>
#include <QRegularExpression>
#include <QTemporaryDir>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <memory>
#include <thread>

#include "EventLog.h"
#include "Registry.h"

#ifdef Q_OS_WIN
#include <windows.h>
#endif

namespace {

int g_failures = 0;

// Whole native gate measured 2.272 s on 2026-09-08. This also raises the old
// 3 s wait by 10 s, leaving slow machines room to deliver local pipe events.
constexpr int kWaitMs = 13000;

void check(bool ok, const char* what) {
	printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
	if (!ok)
		++g_failures;
}

// Pump the event loop until `done` or the deadline. Every assertion in this
// file is about something the loop delivers (a connection, a line, a broken
// pipe), so a bare check would race the very machinery it tests.
bool waitFor(const std::function<bool()>& done, int ms = kWaitMs) {
	QElapsedTimer clock;
	clock.start();
	while (!done() && clock.elapsed() < ms)
		QCoreApplication::processEvents(QEventLoop::WaitForMoreEvents, 20);
	return done();
}

// Run the loop for a fixed spell, for the assertions that something did NOT
// happen. `waitFor` is the wrong tool there and silently so: a predicate that is
// already true returns before a single event is dispatched, so the check passes
// against a server that never even ran. That is how "connecting alone does not
// count" used to be tested.
void pumpFor(int ms) {
	QElapsedTimer clock;
	clock.start();
	while (clock.elapsed() < ms)
		QCoreApplication::processEvents(QEventLoop::WaitForMoreEvents, 10);
}

// The commonest assertion in this file, and never without the wait: every
// change to the count crosses the wire, so a bare read races the delivery it is
// checking. Written out eight times, it was also eight chances to forget that.
void checkCount(const Registry& registry, int expected, const char* what) {
	check(waitFor([&] { return registry.count() == expected; }), what);
}

// One line of answer, accumulated rather than read once: `readAll` hands over
// whatever has arrived so far, and a single call can land mid-line.
QJsonObject readReply(QLocalSocket* socket, const char* what) {
	QByteArray reply;
	check(waitFor([&] {
		reply += socket->readAll();
		return reply.contains('\n');
	}), what);
	return QJsonDocument::fromJson(reply).object();
}

std::unique_ptr<QLocalSocket> connectClient(const QString& name) {
	auto socket = std::make_unique<QLocalSocket>();
	socket->connectToServer(name);
	socket->waitForConnected(kWaitMs);
	return socket;
}

void say(QLocalSocket* socket, const QByteArray& line) {
	socket->write(line + '\n');
	socket->flush();
}

// One line of a conversation that may carry several (a lease's "queued" and
// later its "grant"): what follows the first newline stays in `pending` for
// the next call, which `readReply` would have thrown away.
QJsonObject readLine(QLocalSocket* socket, QByteArray& pending, const char* what) {
	check(waitFor([&] {
		pending += socket->readAll();
		return pending.contains('\n');
	}), what);
	const int cut = pending.indexOf('\n');
	if (cut < 0)
		return {};
	const QByteArray line = pending.left(cut);
	pending.remove(0, cut + 1);
	return QJsonDocument::fromJson(line).object();
}

CoreRequest coreRequest(quint64 id, int want, int min, const QDateTime& asked,
                        qint64 waitMs = 60'000) {
	CoreRequest request;
	request.id = id;
	request.label = QStringLiteral("r%1").arg(id);
	request.want = want;
	request.min = min;
	request.asked = asked;
	request.waitMs = waitMs;
	return request;
}

// The broker's rules on made-up machines: no clock, no meter, no wire.
void brokerRules() {
	const QDateTime t0 = QDateTime::fromSecsSinceEpoch(1'700'000'000);
	{
		CoreBroker broker(16);
		broker.request(coreRequest(1, 8, 2, t0));
		check(broker.settle(t0).isEmpty() && broker.queue().size() == 1,
		      "an unmeasured broker grants nothing: there is no load to subtract yet");
		broker.addIdleSample(1.0);
		QVector<CoreGrant> grants = broker.settle(t0);
		check(grants.size() == 1 && grants[0].id == 1 && grants[0].cores == 8 && !grants[0].forced,
		      "an idle machine grants the whole want");
		broker.request(coreRequest(2, 16, 2, t0));
		grants = broker.settle(t0);
		check(grants.size() == 1 && grants[0].cores == 8 && broker.freeCores() == 0,
		      "total - leased bounds an idle meter: a just-granted child is not burning yet");
		broker.request(coreRequest(3, 4, 2, t0));
		check(broker.settle(t0).isEmpty() && broker.queue().size() == 1,
		      "below its min a request waits");
		broker.release(1);
		grants = broker.settle(t0);
		check(grants.size() == 1 && grants[0].id == 3 && grants[0].cores == 4,
		      "a returned lease serves the queue");
		check(broker.leases().size() == 2 && broker.leases()[0].id == 2
		          && broker.leases()[0].cores == 8,
		      "a running lease is neither shrunk nor grown by others coming and going");
		broker.release(3);
		broker.release(2);
		check(broker.leased() == 0 && broker.leases().isEmpty(), "release takes the lease away");
	}
	{
		CoreBroker broker(16);
		broker.addIdleSample(0.5);
		check(broker.freeCores() == 8 && broker.foreignCores() == 8.0,
		      "unregistered load is subtracted from the free cores");
		broker.request(coreRequest(1, 12, 2, t0));
		const QVector<CoreGrant> grants = broker.settle(t0);
		check(grants.size() == 1 && grants[0].cores == 8 && grants[0].freeBefore == 8,
		      "and a grant gets only what the meter saw idle");
	}
	{
		CoreBroker broker(10);
		for (int i = 0; i < CoreBroker::kWindowSamples; ++i)
			broker.addIdleSample(0.0);
		check(broker.freeCores() == 0, "a busy window frees nothing");
		for (int i = 0; i < CoreBroker::kWindowSamples - 1; ++i)
			broker.addIdleSample(1.0);
		check(broker.freeCores() == 8, "the window is a mean of its samples");
		broker.addIdleSample(1.0);
		check(broker.freeCores() == 10, "and a sample past the window pushes the oldest out");
		broker.addIdleSample(1.7);
		broker.addIdleSample(-0.5);
		check(broker.idleCores() <= 10.0 && broker.freeCores() == 8,
		      "a meter outside [0, 1] is clamped, never minting cores");
	}
	{
		CoreBroker broker(16);
		broker.addIdleSample(1.0);
		broker.request(coreRequest(1, 13, 13, t0));
		broker.settle(t0);
		broker.request(coreRequest(2, 8, 6, t0));
		broker.request(coreRequest(3, 1, 1, t0));
		check(broker.settle(t0).isEmpty() && broker.queue().size() == 2,
		      "a small request does not overtake a waiting large one");
	}
	{
		CoreBroker broker(4);
		broker.addIdleSample(1.0);
		broker.request(coreRequest(1, 4, 4, t0));
		broker.settle(t0);
		broker.request(coreRequest(2, 3, 2, t0, 1000));
		check(broker.settle(t0.addMSecs(999)).isEmpty(), "a waiter inside its patience waits");
		const QVector<CoreGrant> grants = broker.settle(t0.addMSecs(1000));
		check(grants.size() == 1 && grants[0].cores == 2 && grants[0].forced
		          && grants[0].waitedMs == 1000 && broker.leased() == 6,
		      "past its patience it runs with its min, forced, over the machine");
	}
	{
		// The handoff: a 16-core run burning all of it ends, and the waiter
		// behind it must get the machine at once. The window still reads
		// the machine busy for 5 s; what it stores is the FOREIGN load of
		// those seconds (busy minus the lease's own use), which was nil.
		CoreBroker broker(16);
		broker.addIdleSample(1.0);
		broker.request(coreRequest(1, 16, 1, t0));
		broker.settle(t0);
		for (int i = 0; i < CoreBroker::kWindowSamples; ++i)
			broker.addSample(0.0, 16.0);
		broker.request(coreRequest(2, 16, 1, t0));
		check(broker.settle(t0).isEmpty(), "behind a busy whole-machine lease a request waits");
		broker.release(1);
		const QVector<CoreGrant> grants = broker.settle(t0);
		check(grants.size() == 1 && grants[0].id == 2 && grants[0].cores == 16,
		      "a released lease's cores are free at once, not after the meter's window");
	}
	{
		// The under-used lease: 8 held, 1 burning, 4 cores of foreign load.
		// The meter sees 11 idle, but 7 of them are the lease's to burn.
		CoreBroker broker(16);
		broker.addIdleSample(1.0);
		broker.request(coreRequest(1, 8, 8, t0));
		broker.settle(t0);
		for (int i = 0; i < CoreBroker::kWindowSamples; ++i)
			broker.addSample(11.0 / 16.0, 1.0);
		check(broker.freeCores() == 4 && std::abs(broker.foreignCores() - 4.0) < 1e-9,
		      "a lease is reserved whole: free = total - leased - foreign, not the idle cores");
		broker.request(coreRequest(2, 8, 1, t0));
		const QVector<CoreGrant> grants = broker.settle(t0);
		check(grants.size() == 1 && grants[0].cores == 4 && !grants[0].forced,
		      "so an idle-looking lease is not granted out from under it");
	}
	{
		CoreBroker broker(8);
		broker.addIdleSample(1.0);
		broker.request(coreRequest(1, 8, 8, t0));
		broker.settle(t0);
		broker.request(coreRequest(2, 4, 4, t0));
		broker.request(coreRequest(3, 1, 1, t0));
		using Resize = CoreBroker::Resize;
		check(broker.shrink(2, 1) == Resize{} && broker.shrink(1, 0) == Resize{8, 8}
		          && broker.shrink(1, 5) == Resize{8, 5}
		          && broker.settle(t0).isEmpty(), "a partial return respects the FIFO head");
		check(broker.tryGrow(1, 8) == Resize{5, 5} && broker.leased() == 5 && broker.queue().size() == 2,
		      "an owner cannot jump the queue or join it while holding a lock");
		check(broker.shrink(1, 5) == Resize{5, 5} && broker.shrink(1, 8) == Resize{5, 5}
		          && broker.shrink(1, 4) == Resize{5, 4},
		      "only a smaller positive ceiling returns cores");
		const auto grants = broker.settle(t0);
		check(grants.size() == 1 && grants.first().id == 2 && !grants.first().forced && broker.leased() == 8,
		      "the head takes the returned cores");
		broker.release(1);
		broker.release(1);
		check(broker.shrink(1, 1) == Resize{} && broker.leased() == 4, "disconnect returns only the remainder");
	}
	{
		CoreBroker broker(16);
		broker.addSample(0.75, 0);
		broker.request(coreRequest(1, 2, 2, t0));
		broker.settle(t0);
		broker.setBudget(7);
		using Resize = CoreBroker::Resize;
		check(broker.tryGrow(2, 16) == Resize{} && broker.tryGrow(1, 16) == Resize{2, 7}
		          && broker.tryGrow(1, 16) == Resize{7, 7} && broker.leased() == 7,
		      "only the owner grows, up to the live budget");
		broker.setBudget(0);
		check(broker.tryGrow(1, 7) == Resize{7, 7} && broker.tryGrow(1, 1) == Resize{7, 7},
		      "growth cannot lower the ceiling");
		check(broker.tryGrow(1, 9) == Resize{7, 9} && broker.tryGrow(1, 16) == Resize{9, 12}
		          && broker.leased() == 12,
		      "growth respects both the requested ceiling and foreign load");
	}
	{
		// Only the head is decided: a follower that asked for no patience at
		// all, and would fit, still waits behind a head that waits.
		CoreBroker broker(16);
		broker.addIdleSample(1.0);
		broker.request(coreRequest(1, 13, 13, t0));
		broker.settle(t0);
		broker.request(coreRequest(2, 8, 6, t0, 1000));
		broker.request(coreRequest(3, 1, 1, t0, 0));
		check(broker.settle(t0).isEmpty() && broker.queue().size() == 2,
		      "an expired follower is not forced past a waiting head (FIFO holds under expiry)");
		check(broker.settle(t0.addMSecs(999)).isEmpty(),
		      "and free cores stay idle while the head waits: no backfill");
		const QVector<CoreGrant> grants = broker.settle(t0.addMSecs(1000));
		check(grants.size() == 2 && grants[0].id == 2 && grants[0].forced && grants[0].cores == 6
		          && grants[1].id == 3 && grants[1].forced && grants[1].cores == 1,
		      "the head's own deadline forces it, then the next head is decided");
	}
	{
		CoreBroker broker(16);
		broker.addIdleSample(1.0);
		broker.request(coreRequest(1, 12, 12, t0));
		broker.settle(t0);
		broker.request(coreRequest(2, 8, 6, t0, 5000));
		broker.request(coreRequest(3, 2, 2, t0, 1000));
		check(broker.settle(t0.addMSecs(1000)).isEmpty(),
		      "a follower's earlier deadline does not reorder the queue");
		broker.release(1);
		const QVector<CoreGrant> grants = broker.settle(t0.addMSecs(1000));
		check(grants.size() == 2 && grants[0].id == 2 && grants[0].cores == 8 && !grants[0].forced
		          && grants[1].id == 3 && grants[1].cores == 2 && !grants[1].forced,
		      "the head served first when cores return, then the one behind it if it fits");
	}
	{
		CoreBroker broker(4);
		broker.request(coreRequest(1, 2, 1, t0, 0));
		const QVector<CoreGrant> grants = broker.settle(t0);
		check(grants.size() == 1 && grants[0].forced && grants[0].cores == 1,
		      "even an unmeasured broker lets patience run out");
		CoreBroker measured(4);
		measured.addIdleSample(1.0);
		measured.request(coreRequest(1, 2, 1, t0, 0));
		const QVector<CoreGrant> fits = measured.settle(t0);
		check(fits.size() == 1 && !fits[0].forced && fits[0].cores == 2,
		      "a request that fits is served, never forced for asking no wait");
	}
	{
		// The budget (`/testSlow`): a ceiling on leases, not a smaller machine.
		CoreBroker broker(16);
		broker.addIdleSample(0.5);
		broker.setBudget(2);
		check(broker.total() == 2 && broker.machine() == 16 && broker.freeCores() == 2,
		      "a budget caps the free cores, while foreign load is still measured on the machine");
		broker.request(coreRequest(1, 8, 1, t0));
		QVector<CoreGrant> grants = broker.settle(t0);
		check(grants.size() == 1 && grants[0].cores == 2 && broker.freeCores() == 0,
		      "a budget cuts a grant to what it leaves");
		broker.setBudget(1);
		broker.request(coreRequest(2, 4, 1, t0));
		check(broker.settle(t0).isEmpty() && broker.leased() == 2 && broker.leases()[0].cores == 2,
		      "a budget below the running leases takes nothing back and grants nothing new");
		broker.setBudget(0);
		grants = broker.settle(t0);
		check(broker.total() == 16 && grants.size() == 1 && grants[0].cores == 4 && !grants[0].forced,
		      "lifting the budget serves the waiter from the whole machine again");
		broker.setBudget(40);
		check(broker.total() == 16, "a budget above the machine is the machine");
	}
	{
		// A request queued before the budget: its min is judged against the
		// budget when it is decided, so it fits instead of running forced.
		CoreBroker broker(16);
		broker.addIdleSample(1.0);
		broker.request(coreRequest(1, 12, 12, t0));
		broker.settle(t0);
		broker.request(coreRequest(2, 8, 6, t0, 5000));
		broker.setBudget(4);
		check(broker.settle(t0).isEmpty(), "under a budget the leased 12 keep the waiter out");
		broker.release(1);
		const QVector<CoreGrant> grants = broker.settle(t0);
		check(grants.size() == 1 && grants[0].cores == 4 && !grants[0].forced,
		      "a min above a budget set while it waited is clamped to the budget, not forced");
	}
	{
		// Try: at once or never.
		CoreBroker broker(8);
		check(!broker.tryGrant(coreRequest(1, 2, 1, t0), t0) && broker.leases().isEmpty(),
		      "an unmeasured broker refuses a try rather than granting on ignorance");
		broker.addIdleSample(1.0);
		const std::optional<CoreGrant> fits = broker.tryGrant(coreRequest(2, 6, 2, t0), t0);
		check(fits && fits->cores == 6 && !fits->forced && broker.leased() == 6 && broker.queue().isEmpty(),
		      "a try that fits is granted its want, unforced, and never queued");
		check(!broker.tryGrant(coreRequest(3, 4, 3, t0, 0), t0) && broker.leased() == 6
		          && broker.queue().isEmpty(),
		      "a try whose min does not fit is refused, not forced, even with no patience");
		broker.request(coreRequest(4, 4, 4, t0));
		broker.settle(t0);
		check(!broker.tryGrant(coreRequest(5, 1, 1, t0), t0) && broker.leased() == 6,
		      "a try does not take a free core from behind a waiting head");
	}
	{
		CoreBroker broker(8);
		broker.setBudget(6);
		CoreRequest immediate = coreRequest(1, 10, 7, t0);
		immediate.immediate = true;
		const auto cold = broker.tryGrant(immediate, t0);
		check(cold && cold->cores == 6 && cold->forced && cold->freeBefore == 0
		          && broker.burningLeased() == 6,
		      "before the first meter sample an immediate hold forces its budget-clamped minimum");
		broker.release(1);
		broker.addIdleSample(0.5);
		immediate.min = 2;
		const auto fits = broker.tryGrant(immediate, t0);
		check(fits && fits->cores == 4 && !fits->forced,
		      "an immediate hold takes available cores up to its want");
		broker.release(1);
	}
	{
		// Reserve: capacity taken, no use assumed.
		CoreBroker broker(16);
		broker.addIdleSample(1.0);
		CoreRequest window = coreRequest(1, 10, 1, t0);
		window.reserve = true;
		broker.request(window);
		const QVector<CoreGrant> grants = broker.settle(t0);
		check(grants.size() == 1 && grants[0].reserve && broker.leases()[0].reserve,
		      "a reserve is granted as a reserve");
		for (int i = 0; i < CoreBroker::kWindowSamples; ++i)
			broker.addIdleSample(0.75);
		check(broker.burningLeased() == 0 && std::abs(broker.foreignCores() - 4.0) < 1e-9
		          && broker.freeCores() == 2,
		      "a job-less meter counts a reserve as burning nothing, yet its cores are not free");
	}
	{
		CpuMeter meter;
		check(meter.sample() < 0.0, "the meter's first sample has no interval: no figure");
		pumpFor(200);
		const double idle = meter.sample();
		check(idle >= 0.0 && idle <= 1.0, "the real meter reads an idle fraction in [0, 1]");
		check(logicalCoreCount() >= 1, "the machine has at least one core");
	}
}

}  // namespace

// Leases over the pipe, on a registry with a made-up 8-core machine. Outside
// the anonymous namespace because Registry befriends it by name.
void selfTestLeases(const QString& base) {
	const QString name = base + QStringLiteral(".cores");
	Registry registry;
	registry.useFakeMeter(8);
	registry.setHelloTimeoutMs(300);
	check(registry.start(name), "the lease test takes its own isolated name");
	registry.m_broker.addIdleSample(1.0);

	QByteArray firstLines, secondLines;
	auto first = connectClient(name);
	say(first.get(), R"({"op":"lease","want":6,"min":2,"label":"suite"})");
	QJsonObject answer = readLine(first.get(), firstLines, "a lease is answered");
	check(answer.value(QStringLiteral("op")).toString() == QLatin1String("grant")
	          && answer.value(QStringLiteral("cores")).toInt() == 6
	          && answer.value(QStringLiteral("total")).toInt() == 8
	          && !answer.value(QStringLiteral("forced")).toBool(),
	      "the grant names its cores and the machine");
	check(registry.count() == 0, "a lease is not an agent");

	auto& use = registry.m_leaseUse[registry.m_broker.leases().first().id];
	use.accountedMs -= 1000;
	const auto before = use.accountedMs;
	say(first.get(), R"({"op":"shrink","cores":6})");
	say(first.get(), R"({"op":"grow","cores":6})");
	answer = readLine(first.get(), firstLines, "unchanged growth is answered");
	check(answer.value(QStringLiteral("op")) == QLatin1String("grow")
	          && answer.value(QStringLiteral("added")).toInt(-1) == 0
	          && use.accountedMs == before && use.settledS == 0.0,
	      "unchanged requests leave the reading intact and only growth replies");
	say(first.get(), R"({"op":"grow","cores":12})");
	answer = readLine(first.get(), firstLines, "partial growth is answered");
	check(answer.value(QStringLiteral("added")).toInt(-1) == 2 && registry.cores().leased == 8,
	      "partial growth acknowledges only the available increment");
	check(use.settledS >= 1.0 && qAbs(registry.m_departedSeconds - 6.0 * use.settledS) < 1e-6,
	      "partial growth charges the elapsed interval at the previous six-core ceiling");
	say(first.get(), R"({"op":"shrink","cores":6})");
	check(waitFor([&] { return registry.cores().leased == 6; }), "the owner returns the increment");

	auto second = connectClient(name);
	say(second.get(), R"({"op":"lease","want":4,"min":3,"label":"waiter","wait_s":60})");
	answer = readLine(second.get(), secondLines, "a waiting lease is answered at once");
	check(answer.value(QStringLiteral("op")).toString() == QLatin1String("queued")
	          && answer.value(QStringLiteral("ahead")).toInt() == 0
	          && answer.value(QStringLiteral("free")).toInt() == 2,
	      "below its min it is told it waits, and why");
	check(answer.value(QStringLiteral("ahead_ms")).toInteger(-1) == 0,
	      "the head has no earlier deadline to wait for");
	say(first.get(), R"({"op":"grow","cores":8})");
	answer = readLine(first.get(), firstLines, "the owner receives a decision while the head is blocked");
	check(answer.value(QStringLiteral("added")).toInt(-1) == 0 && registry.cores().leased == 6
	          && registry.m_broker.queue().size() == 1,
	      "a refused owner retains the grant and stays outside the queue");

	for (int middleSeconds : {30, 90}) {
		QByteArray middleLines, tailLines;
		auto middle = connectClient(name);
		say(middle.get(), R"({"op":"lease","want":3,"min":3,"wait_s":)"
		                      + QByteArray::number(middleSeconds) + '}');
		readLine(middle.get(), middleLines, "the middle waiter is answered");
		auto tail = connectClient(name);
		say(tail.get(), R"({"op":"lease","want":1,"wait_s":0})");
		answer = readLine(tail.get(), tailLines, "the short waiter is answered");
		const auto& queue = registry.m_broker.queue();
		// The 60 s head wins against 30 s, the middle waiter wins with 90 s.
		const int longest = middleSeconds > 60 ? 1 : 0;
		check(queue.size() == 3 && answer.value(QStringLiteral("ahead")).toInt() == 2
		          && answer.value(QStringLiteral("ahead_ms")).toInteger(-1)
		                 == qMax(60, middleSeconds) * 1000
		                        - qMax<qint64>(0, queue[longest].asked.msecsTo(queue.last().asked)),
		      longest == 0 ? "the head has the longest remaining wait"
		                   : "the middle waiter has the longest remaining wait");
		tail->abort();
		middle->abort();
		check(waitFor([&] { return queue.size() == 1; }), "both followers left");
	}

	first->abort();
	answer = readLine(second.get(), secondLines, "the waiter hears again");
	check(answer.value(QStringLiteral("op")).toString() == QLatin1String("grant")
	          && answer.value(QStringLiteral("cores")).toInt() == 4,
	      "a client killed mid-lease returns its cores, and the waiter is served");

	// Past the 300 ms hello deadline AND two of the reaper's 1 s ticks
	// (Registry.cpp, kTickMs): the deadline alone is checked only on a tick.
	pumpFor(2200);
	check(second->state() == QLocalSocket::ConnectedState && registry.cores().leased == 4,
	      "a lease outlives the hello reaper's patience");

	auto agent = connectClient(name);
	say(agent.get(), R"({"op":"hello","label":"agent","agent_type":"claude"})");
	checkCount(registry, 1, "an agent registers beside a lease");
	check(registry.cores().leased == 4, "and its hello holds no cores");

	auto probe = connectClient(name);
	say(probe.get(), R"({"op":"status"})");
	const QJsonObject status = readReply(probe.get(), "status answers with leases");
	const QJsonObject cores = status.value(QStringLiteral("cores")).toObject();
	const QJsonArray leases = cores.value(QStringLiteral("leases")).toArray();
	check(status.value(QStringLiteral("count")).toInt() == 1
	          && cores.value(QStringLiteral("total")).toInt() == 8
	          && cores.value(QStringLiteral("leased")).toInt() == 4 && leases.size() == 1
	          && leases.first().toObject().value(QStringLiteral("label")).toString()
	                 == QLatin1String("waiter"),
	      "status lists the leases beside the agents");

	say(second.get(), R"({"op":"lease","want":2})");
	answer = readLine(second.get(), secondLines, "a second lease on one connection is answered");
	check(answer.value(QStringLiteral("error")).toString() == QLatin1String("lease-held")
	          && registry.cores().leased == 4 && second->state() == QLocalSocket::ConnectedState,
	      "one lease per connection, and asking twice keeps the first");
	say(second.get(), R"({"op":"frobnicate"})");
	answer = readLine(second.get(), secondLines, "an unknown op on a lease is answered");
	pumpFor(200);
	check(answer.value(QStringLiteral("error")).toString() == QLatin1String("unknown-op")
	          && registry.cores().leased == 4 && second->state() == QLocalSocket::ConnectedState,
	      "an unknown op on a leasing connection is refused, and the running lease kept");
	say(second.get(), "not json");
	answer = readLine(second.get(), secondLines, "a garbage line on a lease is answered");
	pumpFor(200);
	check(answer.value(QStringLiteral("error")).toString() == QLatin1String("bad-json")
	          && registry.cores().leased == 4 && second->state() == QLocalSocket::ConnectedState,
	      "a garbage line on a leasing connection costs that line, not the lease");

	{
		QByteArray lines;
		auto split = connectClient(name);
		split->write(R"({"op":"lease","wa)");
		split->flush();
		pumpFor(150);
		say(split.get(), R"(nt":2,"label":"split"})");
		answer = readLine(split.get(), lines, "a lease in two writes is answered");
		check(answer.value(QStringLiteral("op")).toString() == QLatin1String("grant")
		          && answer.value(QStringLiteral("cores")).toInt() == 2,
		      "a lease line arriving in fragments is read whole");
		split->abort();
		check(waitFor([&] { return registry.cores().leased == 4; }), "and the fragment's lease returns");
	}
	{
		QByteArray aLines, bLines;
		auto a = connectClient(name);
		auto b = connectClient(name);
		say(a.get(), R"({"op":"lease","want":2,"min":2,"label":"a"})");
		say(b.get(), R"({"op":"lease","want":2,"min":2,"label":"b"})");
		const QJsonObject first = readLine(a.get(), aLines, "one of two simultaneous leases is answered");
		const QJsonObject other = readLine(b.get(), bLines, "the other is answered");
		check(first.value(QStringLiteral("op")).toString() == QLatin1String("grant")
		          && other.value(QStringLiteral("op")).toString() == QLatin1String("grant")
		          && registry.cores().leased == 8 && registry.m_broker.leases().size() == 3,
		      "two leases granted side by side fill the machine, each held on its own pipe");
		a->abort();
		check(waitFor([&] { return registry.cores().leased == 6; }),
		      "one holder dying returns its cores alone");
		b->abort();
		check(waitFor([&] { return registry.cores().leased == 4; }), "and then the other's");
	}
	{
		// The machine full (4 + 4); a waiter leaves before its turn.
		QByteArray blockLines, waitLines;
		auto blocker = connectClient(name);
		say(blocker.get(), R"({"op":"lease","want":4,"min":4,"label":"blocker"})");
		check(readLine(blocker.get(), blockLines, "the blocker is answered")
		              .value(QStringLiteral("cores")).toInt() == 4,
		      "the blocker fills the machine");
		auto waiter = connectClient(name);
		say(waiter.get(), R"({"op":"lease","want":2,"min":2,"label":"gone","wait_s":60})");
		check(readLine(waiter.get(), waitLines, "the waiter is answered")
		              .value(QStringLiteral("op")).toString() == QLatin1String("queued"),
		      "a waiter behind a full machine is queued");
		waiter->abort();
		check(waitFor([&] { return registry.m_broker.queue().isEmpty(); })
		          && registry.cores().leased == 8,
		      "a queued client that leaves takes its place in the queue with it");

		// Dying exactly as its grant is written: the blocker's return grants
		// `late`, whose pipe is already broken.
		auto late = connectClient(name);
		say(late.get(), R"({"op":"lease","want":2,"min":2,"label":"late","wait_s":60})");
		check(waitFor([&] { return registry.m_broker.queue().size() == 1; }), "the late one is queued");
		late->abort();
		blocker->abort();
		check(waitFor([&] {
			return registry.cores().leased == 4 && registry.m_broker.queue().isEmpty();
		}), "a client dying during its grant's delivery returns that grant");
	}
	{
		auto flood = connectClient(name);
		// A client that does not read: Qt would otherwise drain the pipe into
		// an unbounded buffer of its own, and the server never sees a backlog.
		flood->setReadBufferSize(1024);
		QByteArray lines;
		say(flood.get(), R"({"op":"lease","want":1,"label":"flood"})");
		readLine(flood.get(), lines, "the flooder's lease is answered");
		// Each line earns a "lease-held" reply it never reads.
		QByteArray burst;
		for (int i = 0; i < 4000; ++i)
			burst += R"({"op":"lease","want":1})" "\n";
		flood->write(burst);
		flood->flush();
		// Judged on the server's side: a client not reading does not notice
		// its pipe broke either.
		check(waitFor([&] { return registry.cores().leased == 4; }),
		      "a leaseholder piling up unread replies is dropped, and its lease returns");
	}
	{
		auto big = connectClient(name);
		QByteArray lines;
		say(big.get(), R"({"op":"lease","want":1,"label":"big"})");
		readLine(big.get(), lines, "the oversized one's lease is answered");
		big->write(QByteArray(70 * 1024, 'x'));
		big->flush();
		check(waitFor([&] {
			return big->state() != QLocalSocket::ConnectedState && registry.cores().leased == 4;
		}), "a line past the limit breaks the framing: even a leaseholder is dropped");
	}

	{
		QByteArray lines;
		auto newer = connectClient(name);
		say(newer.get(), R"({"op":"frobnicate"})");
		answer = readLine(newer.get(), lines, "an unknown op is answered");
		check(answer.value(QStringLiteral("op")).toString() == QLatin1String("error")
		          && answer.value(QStringLiteral("error")).toString() == QLatin1String("unknown-op")
		          && answer.value(QStringLiteral("got")).toString() == QLatin1String("frobnicate"),
		      "an unknown op is refused BY NAME, not cut off");
		check(waitFor([&] { return newer->state() != QLocalSocket::ConnectedState; }),
		      "and the refused connection is closed");
	}
	for (const QByteArray& bad : {QByteArray(R"({"op":"lease","want":2,"min":3})"),
	                              QByteArray(R"({"op":"lease","want":0})"),
	                              QByteArray(R"({"op":"lease","want":2.5})"),
	                              QByteArray(R"({"op":"lease"})"),
	                              QByteArray(R"({"op":"lease","want":2,"wait_s":"soon"})"),
	                              QByteArray(R"({"op":"lease","want":2,"job":5})"),
	                              QByteArray(R"({"op":"lease","want":2,"job":""})"),
	                              QByteArray(R"({"op":"lease","want":2,"reserve":"yes"})"),
	                              QByteArray(R"({"op":"lease","want":2,"try":1})"),
	                              QByteArray(R"({"op":"lease","want":2,"now":1})"),
	                              QByteArray(R"({"op":"lease","want":2,"now":true,"reserve":true})"),
	                              QByteArray(R"({"op":"lease","want":2,"reserve":true,"job":"Local\\j"})")}) {
		QByteArray lines;
		auto client = connectClient(name);
		say(client.get(), bad);
		answer = readLine(client.get(), lines, "a malformed lease is answered");
		check(answer.value(QStringLiteral("error")).toString() == QLatin1String("bad-lease")
		          && registry.cores().leased == 4 && registry.m_broker.queue().isEmpty(),
		      "a malformed lease is refused and takes nothing");
	}

	{
		QByteArray lines;
		auto hasty = connectClient(name);
		say(hasty.get(), R"({"op":"lease","want":50,"min":50,"label":"hasty","wait_s":0})");
		answer = readLine(hasty.get(), lines, "an impatient lease is answered");
		check(answer.value(QStringLiteral("op")).toString() == QLatin1String("grant")
		          && answer.value(QStringLiteral("forced")).toBool()
		          && answer.value(QStringLiteral("cores")).toInt() == 8,
		      "a min above the machine is clamped to it, and no patience means forced at once");
		check(registry.cores().leased == 12 && registry.cores().leased > registry.cores().total,
		      "the badge sees the over-commitment");
		hasty->abort();
		check(waitFor([&] { return registry.cores().leased == 4; }), "and its return");
	}
	{
		// The budget over the pipe: 4 leased on an 8-core machine, budget 2.
		QByteArray setLines, waitLines, statusLines, offLines;
		auto setter = connectClient(name);
		say(setter.get(), R"({"op":"budget","cores":2})");
		answer = readLine(setter.get(), setLines, "a budget is answered");
		check(answer.value(QStringLiteral("op")).toString() == QLatin1String("budget")
		          && answer.value(QStringLiteral("budget")).toInt() == 2
		          && answer.value(QStringLiteral("total")).toInt() == 2
		          && answer.value(QStringLiteral("machine")).toInt() == 8
		          && answer.value(QStringLiteral("leased")).toInt() == 4,
		      "the budget's answer names the ceiling, the machine and what is leased");
		check(waitFor([&] { return setter->state() != QLocalSocket::ConnectedState; })
		          && registry.cores().leased == 4 && registry.cores().total == 2,
		      "the budget connection closes, the running lease is kept, the badge shows the ceiling");
		auto waiter = connectClient(name);
		say(waiter.get(), R"({"op":"lease","want":2,"label":"under-budget","wait_s":60})");
		check(readLine(waiter.get(), waitLines, "a lease under a full budget is answered")
		              .value(QStringLiteral("op")).toString() == QLatin1String("queued"),
		      "with the budget held a new lease waits, though the machine has room");
		auto probe = connectClient(name);
		say(probe.get(), R"({"op":"budget"})");
		answer = readLine(probe.get(), statusLines, "a budget query is answered");
		check(answer.value(QStringLiteral("budget")).toInt() == 2 && registry.m_broker.budget() == 2,
		      "a budget op without cores only asks");
		auto off = connectClient(name);
		say(off.get(), R"({"op":"budget","cores":null})");
		answer = readLine(off.get(), offLines, "lifting the budget is answered");
		check(answer.value(QStringLiteral("budget")).isNull()
		          && answer.value(QStringLiteral("total")).toInt() == 8,
		      "null lifts the budget");
		answer = readLine(waiter.get(), waitLines, "the waiter hears once the budget is lifted");
		check(answer.value(QStringLiteral("op")).toString() == QLatin1String("grant")
		          && answer.value(QStringLiteral("cores")).toInt() == 2,
		      "a lifted budget serves the queue at once");
		waiter->abort();
		check(waitFor([&] { return registry.cores().leased == 4; }), "the budget waiter returns");
		for (const QByteArray& bad : {QByteArray(R"({"op":"budget","cores":0})"),
		                              QByteArray(R"({"op":"budget","cores":"two"})"),
		                              QByteArray(R"({"op":"budget","cores":1.5})")}) {
			QByteArray lines;
			auto client = connectClient(name);
			say(client.get(), bad);
			answer = readLine(client.get(), lines, "a malformed budget is answered");
			check(answer.value(QStringLiteral("error")).toString() == QLatin1String("bad-budget")
			          && registry.m_broker.budget() == 0,
			      "a malformed budget is refused and sets nothing");
		}
	}

#ifdef Q_OS_WIN
	{
		// A lease naming its job: the broker reads that job's CPU time as the
		// lease's own use. An empty job burns nothing, so on a machine fully
		// busy the 4 cores the job-less lease beside it does not account for
		// are foreign — where assuming the job's lease busy would hide them.
		const QString jobName = QStringLiteral("Local\\agent-counter-selftest-%1")
		                            .arg(QCoreApplication::applicationPid());
		const HANDLE job =
		    CreateJobObjectW(nullptr, reinterpret_cast<const wchar_t*>(jobName.utf16()));
		check(job != nullptr, "the selftest makes a job object");
		QByteArray lines, missingLines;
		auto jobbed = connectClient(name);
		say(jobbed.get(), QJsonDocument(QJsonObject{{QStringLiteral("op"), QStringLiteral("lease")},
		                                            {QStringLiteral("want"), 4},
		                                            {QStringLiteral("job"), jobName}})
		                      .toJson(QJsonDocument::Compact));
		answer = readLine(jobbed.get(), lines, "a lease with a job is answered");
		check(answer.value(QStringLiteral("cores")).toInt() == 4
		          && answer.value(QStringLiteral("measured")).toBool(),
		      "a lease naming its job is granted measured");
		// The leases released above left their last stretch for the next
		// step (the meter is fake here and never stepped); not this case's.
		registry.m_departedSeconds = 0.0;
		registry.meterStep(0.0, 1.0);
		check(std::abs(registry.m_broker.foreignCores() - 2.0) < 1e-9
		          && registry.m_broker.freeCores() == 0,
		      "the job's measured use, not the lease's size, is subtracted from the busy machine");
		jobbed->abort();
		check(waitFor([&] { return registry.cores().leased == 4; }), "the measured lease returns");
		CloseHandle(job);

		auto missing = connectClient(name);
		say(missing.get(), R"({"op":"lease","want":1,"job":"Local\\agent-counter-no-such-job"})");
		answer = readLine(missing.get(), missingLines, "a lease with a missing job is answered");
		check(answer.value(QStringLiteral("op")).toString() == QLatin1String("grant")
		          && !answer.value(QStringLiteral("measured")).toBool(true),
		      "a job that does not open leaves the lease granted but unmeasured, and says so");
		missing->abort();
		check(waitFor([&] { return registry.cores().leased == 4; }), "and it returns too");
		// The window back to an idle machine for what follows.
		for (int i = 0; i < CoreBroker::kWindowSamples; ++i)
			registry.m_broker.addIdleSample(1.0);
	}
#endif

	{
		// A try-reserve: the measurement window's lease. 4 of 8 leased (the
		// job-less `waiter`), the window idle.
		QByteArray winLines, busyLines, headLines, queueLines;
		auto window = connectClient(name);
		say(window.get(), R"({"op":"lease","want":2,"try":true,"reserve":true,"label":"window"})");
		answer = readLine(window.get(), winLines, "a try-reserve is answered");
		check(answer.value(QStringLiteral("op")).toString() == QLatin1String("grant")
		          && answer.value(QStringLiteral("cores")).toInt() == 2
		          && answer.value(QStringLiteral("try")).toBool()
		          && answer.value(QStringLiteral("reserve")).toBool()
		          && !answer.value(QStringLiteral("forced")).toBool(true)
		          && registry.cores().leased == 6,
		      "a try that fits is granted at once, and the grant echoes try and reserve");
		registry.m_departedSeconds = 0.0;
		for (int i = 0; i < CoreBroker::kWindowSamples; ++i)
			registry.meterStep(0.0, 1.0);
		check(std::abs(registry.m_broker.foreignCores() - 4.0) < 1e-9
		          && registry.m_broker.freeCores() == 0,
		      "a reserve's cores are not its own use: what burns inside it reads as foreign");
		for (int i = 0; i < CoreBroker::kWindowSamples; ++i)
			registry.m_broker.addIdleSample(1.0);

		auto probe = connectClient(name);
		say(probe.get(), R"({"op":"status"})");
		const QJsonArray leases = readReply(probe.get(), "status lists the reserve")
		                              .value(QStringLiteral("cores")).toObject()
		                              .value(QStringLiteral("leases")).toArray();
		bool listed = false;
		for (const QJsonValue& lease : leases) {
			const QJsonObject entry = lease.toObject();
			if (entry.value(QStringLiteral("label")).toString() == QLatin1String("window"))
				listed = entry.value(QStringLiteral("reserve")).toBool()
				         && !entry.contains(QStringLiteral("used"));
		}
		check(listed, "status marks the reserve, with no measured use");

		auto busy = connectClient(name);
		say(busy.get(), R"({"op":"lease","want":4,"min":3,"try":true,"wait_s":60})");
		answer = readLine(busy.get(), busyLines, "a try that does not fit is answered");
		pumpFor(100);
		check(answer.value(QStringLiteral("cores")).toInt(-1) == 0
		          && answer.value(QStringLiteral("why")).toString() == QLatin1String("busy")
		          && registry.m_broker.queue().isEmpty() && registry.cores().leased == 6,
		      "a try whose min does not fit gets no cores at once: neither queued nor forced");

		auto head = connectClient(name);
		say(head.get(), R"({"op":"lease","want":8,"min":8,"reserve":true,"wait_s":60})");
		answer = readLine(head.get(), headLines, "a reserve that must wait is answered");
		check(answer.value(QStringLiteral("op")).toString() == QLatin1String("queued")
		          && answer.value(QStringLiteral("reserve")).toBool(),
		      "a queued reserve is told so, with the echo");
		auto behind = connectClient(name);
		say(behind.get(), R"({"op":"lease","want":1,"try":true})");
		answer = readLine(behind.get(), queueLines, "a try behind a waiting head is answered");
		check(answer.value(QStringLiteral("cores")).toInt(-1) == 0
		          && answer.value(QStringLiteral("why")).toString() == QLatin1String("queue")
		          && answer.value(QStringLiteral("ahead")).toInt() == 1
		          && registry.m_broker.queue().size() == 1 && registry.cores().leased == 6,
		      "a try never overtakes a waiting head, though a core is free");
		auto immediate = connectClient(name);
		QByteArray immediateLines;
		say(immediate.get(), R"({"op":"lease","want":6,"min":6,"try":true,"now":true,"label":"network"})");
		answer = readLine(immediate.get(), immediateLines, "an immediate request behind a waiter is answered");
		check(answer.value(QStringLiteral("op")).toString() == QLatin1String("grant")
		          && answer.value(QStringLiteral("cores")).toInt() == 6
		          && answer.value(QStringLiteral("try")).toBool()
		          && answer.value(QStringLiteral("now")).toBool()
		          && answer.value(QStringLiteral("forced")).toBool()
		          && registry.m_broker.queue().size() == 1 && registry.m_broker.leased() == 12
		          && registry.m_broker.burningLeased() == 10 && registry.m_broker.leases().last().forced
		          && registry.m_broker.leases().last().label == QLatin1String("network"),
		      "an immediate hold past a waiting head is named, forced and counted as own work");
		immediate->abort();
		check(waitFor([&] { return registry.m_broker.leased() == 6; }),
		      "disconnecting the immediate holder returns its cores");
		// A refused try holds nothing: like any connection that holds and
		// says nothing, it is reaped (the 300 ms hello timeout here).
		check(waitFor([&] { return busy->state() != QLocalSocket::ConnectedState; }),
		      "a refused try's connection holds nothing and is reaped");
		head->abort();
		behind->abort();
		window->abort();
		check(waitFor([&] { return registry.cores().leased == 4; }), "the try leases return");
	}

	second->disconnectFromServer();
	agent->abort();
	check(waitFor([&] { return registry.idle(); }),
	      "with the last lease and agent gone the registry is idle");
	check(registry.cores().shown, "the cores block stays a moment after the last lease ends");
	QElapsedTimer hold;
	hold.start();
	check(waitFor([&] { return !registry.cores().shown; }) && hold.elapsed() >= kCoresHoldMs / 2,
	      "and then hides: no CPU block on an idle machine (kCoresHoldMs)");

	registry.m_broker.setBudget(2);
	check(!registry.idle(), "a set budget keeps the counter from retiring: it would be lost");
	registry.m_broker.setBudget(0);
	check(registry.idle(), "and a lifted one lets it go");
}

// Run labels and progress (status-only: no rule of the broker reads them), on
// a made-up 4-core machine. Outside the anonymous namespace: befriended.
void selfTestRunLabels(const QString& base) {
	const QString name = base + QStringLiteral(".runs");
	Registry registry;
	registry.useFakeMeter(4);
	check(registry.start(name), "the run-label test takes its own isolated name");
	registry.m_broker.addIdleSample(1.0);

	QByteArray holderLines, waiterLines, tryLines;
	auto holder = connectClient(name);
	say(holder.get(), R"({"op":"lease","want":4,"min":4,"label":"build X","slot":"wt3",)"
	                  R"("run":"mutations core","run_started":1700000000})");
	QJsonObject answer = readLine(holder.get(), holderLines, "a labelled lease is answered");
	check(answer.value(QStringLiteral("op")).toString() == QLatin1String("grant")
	          && answer.value(QStringLiteral("slot")).toString() == QLatin1String("wt3")
	          && answer.value(QStringLiteral("run")).toString() == QLatin1String("mutations core"),
	      "a grant echoes the slot and run it was asked with");

	auto waiter = connectClient(name);
	say(waiter.get(), R"({"op":"lease","want":2,"min":2,"label":"test X","slot":"wt3",)"
	                  R"("run":"mutations core","wait_s":60})");
	answer = readLine(waiter.get(), waiterLines, "a labelled waiter is answered");
	check(answer.value(QStringLiteral("op")).toString() == QLatin1String("queued")
	          && answer.value(QStringLiteral("run")).toString() == QLatin1String("mutations core"),
	      "a queued answer echoes the labels too");

	auto unlabelled = connectClient(name);
	say(unlabelled.get(), R"({"op":"lease","want":1,"try":true,"label":"plain"})");
	answer = readLine(unlabelled.get(), tryLines, "an unlabelled try is answered");
	check(answer.value(QStringLiteral("cores")).toInt() == 0 && !answer.contains(QStringLiteral("slot"))
	          && !answer.contains(QStringLiteral("run")),
	      "a request that named no labels gets none echoed");
	unlabelled->abort();

	for (const char* bad : {R"({"op":"lease","want":1,"slot":7})", R"({"op":"lease","want":1,"run":"  "})",
	                        R"({"op":"lease","want":1,"run":"r","run_started":"noon"})",
	                        R"({"op":"lease","want":1,"run":"r","run_pid":0})",
	                        R"({"op":"lease","want":1,"run":"r","run_pid":4294967296})"}) {
		QByteArray lines;
		auto refused = connectClient(name);
		say(refused.get(), bad);
		check(readLine(refused.get(), lines, "a bad label is answered")
		              .value(QStringLiteral("error")).toString() == QLatin1String("bad-lease"),
		      "a label of the wrong type, blank, or a run_pid outside 1..2^32-1 refuses the lease");
	}

	{
		QByteArray lines;
		auto reporter = connectClient(name);
		say(reporter.get(), R"({"op":"progress","slot":"wt3","run":"mutations core","done":37,"total":148})");
		answer = readLine(reporter.get(), lines, "progress is answered");
		check(answer.value(QStringLiteral("op")).toString() == QLatin1String("progress")
		          && answer.value(QStringLiteral("done")).toInt() == 37
		          && answer.value(QStringLiteral("run")).toString() == QLatin1String("mutations core"),
		      "progress is acknowledged with what was stored");
		check(waitFor([&] { return reporter->state() != QLocalSocket::ConnectedState; }),
		      "and a progress-only connection is closed after its answer");
	}
	for (const char* bad : {R"({"op":"progress","done":1,"total":2})",
	                        R"({"op":"progress","run":"r","done":3,"total":2})",
	                        R"({"op":"progress","run":"r","done":-1,"total":2})",
	                        R"({"op":"progress","run":"r","done":1.5,"total":2})",
	                        R"({"op":"progress","run":"r","done":0,"total":0})",
	                        R"({"op":"progress","run":"r","done":0,"total":1,"run_pid":"7"})"}) {
		QByteArray lines;
		auto refused = connectClient(name);
		say(refused.get(), bad);
		check(readLine(refused.get(), lines, "a bad progress is answered")
		              .value(QStringLiteral("error")).toString() == QLatin1String("bad-progress"),
		      "progress without a run, with done outside 0..total, or a run_pid not a number, is refused");
	}
	{
		QByteArray lines;
		auto early = connectClient(name);
		say(early.get(), R"({"op":"progress","run":"selftest","done":0,"total":9})");
		check(readLine(early.get(), lines, "progress of a new run is answered")
		              .value(QStringLiteral("total")).toInt() == 9,
		      "progress of a run with no lease yet is taken");
	}
	say(holder.get(), R"({"op":"progress","slot":"wt3","run":"mutations core","done":38,"total":148})");
	answer = readLine(holder.get(), holderLines, "progress on a leasing connection is answered");
	pumpFor(200);
	check(answer.value(QStringLiteral("done")).toInt() == 38
	          && holder->state() == QLocalSocket::ConnectedState && registry.cores().leased == 4,
	      "progress on a leasing connection keeps the connection and its lease");

	QJsonObject cores = registry.coreStatus();
	QJsonArray runs = cores.value(QStringLiteral("runs")).toArray();
	QJsonObject named;
	for (const QJsonValue& value : runs)
		if (value.toObject().value(QStringLiteral("run")).toString() == QLatin1String("mutations core"))
			named = value.toObject();
	check(runs.size() == 2 && named.value(QStringLiteral("slot")).toString() == QLatin1String("wt3")
	          && named.value(QStringLiteral("done")).toInt() == 38
	          && named.value(QStringLiteral("total")).toInt() == 148
	          && named.value(QStringLiteral("cores")).toInt() == 4
	          && named.value(QStringLiteral("leases")).toInt() == 1
	          && named.value(QStringLiteral("waiting")).toInt() == 1
	          // run_started 1'700'000'000 is November 2023: years, not seconds.
	          && named.value(QStringLiteral("age_s")).toDouble() > 3e7,
	      "status lists each run: slot, progress, cores held, grants, who of it waits, "
	      "and its age from the run_started it gave");
	check(!named.contains(QStringLiteral("used")),
	      "a run with a lease that has no job has no burned figure, not a 0");
	const QJsonObject lease = cores.value(QStringLiteral("leases")).toArray().first().toObject();
	check(lease.value(QStringLiteral("run")).toString() == QLatin1String("mutations core")
	          && lease.value(QStringLiteral("waited_s")).isDouble()
	          && !lease.contains(QStringLiteral("cpu_s")),
	      "each lease lists its labels and its queue wait; cpu_s only when measured");
	check(cores.value(QStringLiteral("queued")).toArray().first().toObject()
	              .value(QStringLiteral("slot")).toString() == QLatin1String("wt3"),
	      "a queued request lists its labels");
	const QString table = cores.value(QStringLiteral("table")).toString();
	check(table.contains(QLatin1String("mutations core")) && table.contains(QLatin1String("38/148"))
	          && table.contains(QLatin1String("4/?")) && table.contains(QLatin1String("QUEUE"))
	          && table.contains(QLatin1String("test X")) && table == registry.coreTableText()
	          && table.startsWith(QLatin1String("CPU 4/4 leased")),
	      "the table shows the run's progress, its cores held/unmeasured, and the queue");

	holder->abort();
	answer = readLine(waiter.get(), waiterLines, "the labelled waiter is served");
	check(answer.value(QStringLiteral("op")).toString() == QLatin1String("grant")
	          && answer.value(QStringLiteral("run")).toString() == QLatin1String("mutations core"),
	      "a late grant echoes the labels");
	cores = registry.coreStatus();
	for (const QJsonValue& value : cores.value(QStringLiteral("runs")).toArray())
		if (value.toObject().value(QStringLiteral("run")).toString() == QLatin1String("mutations core"))
			named = value.toObject();
	check(named.value(QStringLiteral("leases")).toInt() == 2 && named.value(QStringLiteral("waiting")).toInt() == 0
	          && named.value(QStringLiteral("waited_s")).toDouble() > 0.0,
	      "a run sums its grants and the queue waits they had");
	waiter->abort();
	check(waitFor([&] { return registry.cores().leased == 0; }), "the labelled leases return");
	registry.pruneRuns();
	check(registry.coreStatus().value(QStringLiteral("runs")).toArray().size() == 2,
	      "a run that just ended is still listed (kRunKeepMs)");
	for (auto& record : registry.m_runs)
		record.lastSeen = record.lastSeen.addMSecs(-kRunKeepMs);
	registry.pruneRuns();
	check(registry.m_runs.isEmpty(), "and dropped once silent for kRunKeepMs");

	{
		// A run is slot + label + start: a restart is a new run.
		QByteArray lines;
		for (const char* line : {R"({"op":"progress","slot":"wt1","run":"m","done":5,"total":9,"run_started":1700000000})",
		                         R"({"op":"progress","slot":"wt1","run":"m","done":1,"total":9,"run_started":1700000100})",
		                         R"({"op":"progress","slot":"wt1","run":"m","done":2,"total":9})"}) {
			auto reporter = connectClient(name);
			say(reporter.get(), line);
			readLine(reporter.get(), lines, "a progress report is answered");
			lines.clear();
		}
		int restarted = 0, rest = 0;
		for (const auto& record : std::as_const(registry.m_runs)) {
			if (record.started == QDateTime::fromSecsSinceEpoch(1700000100) && record.done == 2)
				++restarted;
			if (record.started == QDateTime::fromSecsSinceEpoch(1700000000) && record.done == 5)
				++rest;
		}
		check(registry.m_runs.size() == 2 && restarted == 1 && rest == 1,
		      "the same label with a new run_started is a new run, and a report without a start "
		      "goes to the newest");
		registry.m_runs.clear();
	}
	{
		// A waiter that leaves counts its wait in the run's total.
		QByteArray blockLines, leftLines;
		auto blocker = connectClient(name);
		say(blocker.get(), R"({"op":"lease","want":4,"min":4,"label":"b"})");
		readLine(blocker.get(), blockLines, "the blocker is answered");
		auto leaver = connectClient(name);
		say(leaver.get(), R"({"op":"lease","want":2,"min":2,"label":"l","run":"gone","wait_s":60})");
		readLine(leaver.get(), leftLines, "the leaver is queued");
		pumpFor(300);
		leaver->abort();
		check(waitFor([&] { return registry.m_broker.queue().isEmpty(); }), "the leaver leaves the queue");
		double waited = -1.0;
		for (const QJsonValue& value : registry.coreStatus().value(QStringLiteral("runs")).toArray())
			if (value.toObject().value(QStringLiteral("run")).toString() == QLatin1String("gone"))
				waited = value.toObject().value(QStringLiteral("waited_s")).toDouble();
		check(waited >= 0.25, "a request that left before its grant still adds its wait to the run's total");
		blocker->abort();
		check(waitFor([&] { return registry.cores().leased == 0; }), "the blocker returns");
		registry.m_runs.clear();
	}
	{
		// A run with nothing leased or queued (kRunSilentEndMs): between
		// leases while it may still run, ended once its owner exits or —
		// owner-less — once silent that long; ended rows last, struck through.
		auto runOf = [&registry](const char* run, const QDateTime& now = QDateTime::currentDateTime()) {
			for (const QJsonValue& value : registry.coreStatus(now).value(QStringLiteral("runs")).toArray())
				if (value.toObject().value(QStringLiteral("run")).toString() == QLatin1String(run))
					return value.toObject();
			return QJsonObject();
		};
		auto stateOf = [&runOf](const char* run) {
			return runOf(run).value(QStringLiteral("state")).toString();
		};
		const QDateTime started = QDateTime::fromSecsSinceEpoch(1700000000);
		auto checkEndedAge = [&](const char* run, QDateTime exited, int ageMs, int sinceEndMs) {
			const QString key = QString::fromLatin1(run);
			auto& record = registry.m_runs[key];
			record.run = key;
			record.started = started;
			record.lastSeen = started.addMSecs(1250);
			record.exited = exited;
			record.ownerKnown = exited.isValid();
			const QDateTime now = started.addMSecs(ageMs + sinceEndMs);
			const auto first = runOf(run, now);
			const auto later = runOf(run, now.addSecs(10));
			const double age = first.value(QStringLiteral("age_s")).toDouble(-1);
			const double ended = first.value(QStringLiteral("ended_s")).toDouble(-1);
			check(qAbs(age - ageMs / 1000.0) < 1e-6
			          && qAbs(age + ended - started.msecsTo(now) / 1000.0) < 1e-6
			          && later.value(QStringLiteral("age_s")).toDouble(-1) == age
			          && qAbs(later.value(QStringLiteral("ended_s")).toDouble(-1) - ended - 10) < 1e-6,
			      run);
			registry.m_runs.remove(key);
		};
		checkEndedAge("AGE stops at owner exit", started.addMSecs(1750), 1750, 500);
		checkEndedAge("AGE stops at the silent run's last sign", {}, 1250, kRunSilentEndMs + 500);
		auto report = [&name](const char* line) {
			QByteArray lines;
			auto reporter = connectClient(name);
			say(reporter.get(), line);
			readLine(reporter.get(), lines, "a progress report is answered");
		};
		report(R"({"op":"progress","slot":"wt1","run":"old quiet","done":1,"total":9,"run_started":1700000000})");
		report(R"({"op":"progress","slot":"wt2","run":"young quiet","done":2,"total":9,"run_started":1700000100})");
		const QJsonObject between = runOf("old quiet");
		check(between.value(QStringLiteral("state")).toString() == QLatin1String("between")
		          && between.value(QStringLiteral("between_s")).isDouble()
		          && between.value(QStringLiteral("cores")).toInt(-1) == 0
		          && !between.contains(QStringLiteral("ended_s")),
		      "a run with nothing leased, just heard of, is between leases, with no cores");
		check(registry.coreTableText().contains(QLatin1String("between leases"))
		          && registry.coreTableNow().struck.isEmpty(),
		      "the table says a between run waits between leases, and strikes nothing");
		for (auto& record : registry.m_runs)
			if (record.run == QLatin1String("old quiet"))
				record.lastSeen = record.lastSeen.addMSecs(-kRunSilentEndMs);
		const QJsonObject silent = runOf("old quiet");
		check(silent.value(QStringLiteral("state")).toString() == QLatin1String("ended")
		          && silent.value(QStringLiteral("ended_by")).toString() == QLatin1String("silence")
		          && silent.value(QStringLiteral("ended_s")).toDouble() >= kRunSilentEndMs / 1000.0
		          && stateOf("young quiet") == QLatin1String("between"),
		      "a run with no owner, silent for kRunSilentEndMs, is ended by silence");
		QByteArray plainLines;
		auto plain = connectClient(name);
		say(plain.get(), R"({"op":"lease","want":1,"label":"plain lease"})");
		readLine(plain.get(), plainLines, "an unlabelled lease is answered");
		// One captured status for every reading below: two would be timed
		// apart and could straddle a second.
		const QJsonObject status = registry.coreStatus();
		const QJsonArray runs = status.value(QStringLiteral("runs")).toArray();
		check(runs.size() == 2
		          && runs.last().toObject().value(QStringLiteral("run")).toString() == QLatin1String("old quiet"),
		      "an ended run is listed last in status, though it started first");
		const CoreTable rows = coreTableLines(status);
		auto lineIn = [](const CoreTable& table, const char* part) {
			for (qsizetype i = 0; i < table.lines.size(); ++i)
				if (table.lines[i].contains(QLatin1String(part)))
					return static_cast<int>(i);
			return -1;
		};
		const int endedAt = lineIn(rows, "old quiet");
		check(lineIn(rows, "young quiet") > 0 && lineIn(rows, "plain lease") >= 0
		          && endedAt > lineIn(rows, "young quiet") && endedAt > lineIn(rows, "plain lease")
		          && rows.struck == QSet<int>{endedAt}
		          && rows.lines[endedAt].contains(QLatin1String("ended (silent 2m0"))
		          && rows.text() == status.value(QStringLiteral("table")).toString(),
		      "in the table the ended run is the last row, below the unlabelled lease, and the "
		      "only struck one; its note says how it was judged ended");
		plain->abort();
		check(waitFor([&] { return registry.cores().leased == 0; }), "the unlabelled lease returns");
		{
			const CoreTable queuedToo = coreTableLines(QJsonObject{
			    {QStringLiteral("runs"),
			     QJsonArray{QJsonObject{{QStringLiteral("run"), QStringLiteral("gone run")},
			                            {QStringLiteral("state"), QStringLiteral("ended")},
			                            {QStringLiteral("ended_by"), QStringLiteral("exit")}}}},
			    {QStringLiteral("queued"),
			     QJsonArray{QJsonObject{{QStringLiteral("label"), QStringLiteral("waiter")},
			                            {QStringLiteral("want"), 2}}}}});
			check(lineIn(queuedToo, "gone run") > lineIn(queuedToo, "QUEUE") && lineIn(queuedToo, "QUEUE") > 0
			          && queuedToo.struck == QSet<int>{lineIn(queuedToo, "gone run")},
			      "ended runs come below the queue: a short popup folds them first");
		}
#ifdef Q_OS_WIN
		// The owner's start is checked against the run's (openProcess): the
		// line names its own run_started, as `labelled_run` does.
		auto ownedLine = [](const char* run, qint64 pid, qint64 startedS) {
			return QStringLiteral(R"({"op":"progress","run":"%1","done":0,"total":3,"run_pid":%2,"run_started":%3})")
			    .arg(QLatin1String(run))
			    .arg(pid)
			    .arg(startedS)
			    .toUtf8();
		};
		// Time passing for one run: every instant it holds moves back alike.
		auto age = [&registry](const char* run, qint64 ms) {
			for (auto& record : registry.m_runs)
				if (record.run == QLatin1String(run)) {
					record.lastSeen = record.lastSeen.addMSecs(-ms);
					if (record.exited.isValid())
						record.exited = record.exited.addMSecs(-ms);
				}
		};
		// An owner that runs keeps its run between leases however long it is
		// silent, is never pruned, and keeps the counter from retiring; its
		// exit ends the run at the next prune.
		QProcess owner;
		owner.start(QStringLiteral("cmd.exe"), {QStringLiteral("/q"), QStringLiteral("/k")});
		check(owner.waitForStarted(kWaitMs), "the selftest starts an owner process");
		report(ownedLine("owned", owner.processId(), QDateTime::currentSecsSinceEpoch() + 1).constData());
		age("owned", kRunKeepMs);
		registry.pruneRuns();
		check(stateOf("owned") == QLatin1String("between"),
		      "a run whose owner process runs is between leases, however long silent");
		check(!registry.idle(), "and its counter does not retire under it");
		owner.kill();
		check(owner.waitForFinished(kWaitMs), "the owner process ends");
		registry.pruneRuns();
		const QJsonObject exited = runOf("owned");
		check(exited.value(QStringLiteral("state")).toString() == QLatin1String("ended")
		          && exited.value(QStringLiteral("ended_by")).toString() == QLatin1String("exit")
		          && exited.value(QStringLiteral("ended_s")).toDouble(-1.0) >= 0.0
		          && exited.value(QStringLiteral("ended_s")).toDouble() < 5.0,
		      "its owner's exit ends the run, timed from when the exit was seen");
		check(registry.coreTableText().contains(QRegularExpression(QStringLiteral("ended \\ds ago"))),
		      "the table says how long ago an exited run ended");
		check(registry.idle(), "with the owner gone the counter may retire");
		// A detached child reports after the owner's exit: its sign outlives
		// the exit, so the run is judged by silence again.
		pumpFor(20);
		report(R"({"op":"progress","run":"owned","done":1,"total":3})");
		check(stateOf("owned") == QLatin1String("between"),
		      "activity after the owner's exit puts the run back between leases");
		age("owned", kRunSilentEndMs);
		check(runOf("owned").value(QStringLiteral("ended_by")).toString() == QLatin1String("silence"),
		      "and silence ends it again, as an owner-less run");
		// A pid whose process was born after the run began is not its owner
		// (a reused pid): the run is left to silence.
		QProcess stranger;
		stranger.start(QStringLiteral("cmd.exe"), {QStringLiteral("/q"), QStringLiteral("/k")});
		check(stranger.waitForStarted(kWaitMs), "the selftest starts a stranger process");
		report(ownedLine("reused", stranger.processId(), 1700000000).constData());
		age("reused", kRunSilentEndMs);
		check(runOf("reused").value(QStringLiteral("ended_by")).toString() == QLatin1String("silence"),
		      "a run_pid born after run_started is refused as the owner: silence decides");
		stranger.kill();
		stranger.waitForFinished(kWaitMs);
#endif
		for (const auto& record : std::as_const(registry.m_runs))
			closeProcess(record.owner);
		registry.m_runs.clear();
	}
	{
		const QString table = coreTable(QJsonObject{
		    {QStringLiteral("leases"),
		     QJsonArray{QJsonObject{{QStringLiteral("label"), QStringLiteral("evil\nCPU 99/99 leased")},
		                            {QStringLiteral("cores"), 1}},
		                QJsonObject{{QStringLiteral("label"),
		                             QStringLiteral("unit_tests Release --filter=SomeLongSuiteName.Alpha*")},
		                            {QStringLiteral("cores"), 1}}}}});
		check(table.count(QLatin1Char('\n')) == 4 && table.contains(QLatin1String("evil\\nCPU")),
		      "a newline inside a label is shown escaped, not obeyed");
		check(table.contains(QLatin1String("Alpha*")),
		      "a long run label keeps its tail, where two runs of one runner differ");
	}
#ifdef Q_OS_WIN
	{
		// The time half of `idle_held`, and `cpu_s`, on a real (empty) job.
		Registry big;
		big.useFakeMeter(16);
		check(big.start(name + QStringLiteral(".idle")), "the idle-held test takes its own name");
		big.m_broker.addIdleSample(1.0);
		const QString jobName = QStringLiteral("Local\\agent-counter-selftest-idle-%1")
		                            .arg(QCoreApplication::applicationPid());
		const HANDLE job = CreateJobObjectW(nullptr, reinterpret_cast<const wchar_t*>(jobName.utf16()));
		QByteArray lines;
		auto holder8 = connectClient(name + QStringLiteral(".idle"));
		say(holder8.get(), QJsonDocument(QJsonObject{{QStringLiteral("op"), QStringLiteral("lease")},
		                                             {QStringLiteral("want"), 8},
		                                             {QStringLiteral("job"), jobName}})
		                       .toJson(QJsonDocument::Compact));
		const auto grant = readLine(holder8.get(), lines, "an 8-core job lease is answered");
		check(grant.value(QStringLiteral("measured")).toBool(), "the 8-core lease is measured");
		check(grant.value(QStringLiteral("shrink")).toBool(), "the grant advertises lease reduction");
		check(grant.value(QStringLiteral("grow")).toBool(), "the grant advertises growth");
		auto idleOf = [&big] {
			return big.coreStatus().value(QStringLiteral("leases")).toArray().first().toObject();
		};
		big.meterStep(0.5, 1.0);
		const quint64 id = big.m_broker.leases().first().id;
		check(big.m_leaseUse[id].low && !idleOf().value(QStringLiteral("idle_held")).toBool(true),
		      "an empty job holding 8 cores starts the idle clock, but is not flagged at once");
		big.m_leaseUse[id].lowSinceMs -= kIdleHeldMs;
		check(idleOf().value(QStringLiteral("idle_held")).toBool(), "after kIdleHeldMs idle it is flagged");
		// Pretend the job burned 8 CPU seconds since the last reading.
		big.m_leaseUse[id].jobSeconds -= 8.0;
		big.meterStep(0.5, 1.0);
		const QJsonObject busy = idleOf();
		check(!big.m_leaseUse[id].low && !busy.value(QStringLiteral("idle_held")).toBool(true)
		          && busy.value(QStringLiteral("cpu_s")).toDouble() >= 8.0,
		      "burning again clears the flag at once, and cpu_s adds up what it burned");
		for (int i = 0; i < CoreBroker::kWindowSamples; ++i)
			big.m_broker.addIdleSample(1.0);
		// A late tick spans two seconds. The first 1.5 s can credit 12
		// CPU seconds at eight cores, the remainder at most another 0.5.
		auto& use = big.m_leaseUse[id];
		use.accountedMs = big.m_clock.elapsed() - 1500;
		use.jobSeconds -= 12.0;
		say(holder8.get(), R"({"op":"shrink","cores":1})");
		check(waitFor([&] { return big.cores().leased == 1; }), "the measured lease shrinks");
		use.jobSeconds -= 1.0;
		big.meterStep(0.5, 2.0);
		const double foreign = big.m_broker.foreignCores() * CoreBroker::kWindowSamples;
		check(foreign >= 1.75 && foreign <= 2.0, "a shrink credits each stretch under its own ceiling");
		use.accountedMs = big.m_clock.elapsed() - 1500;
		use.jobSeconds -= 6.0;
		say(holder8.get(), R"({"op":"grow","cores":8})");
		const auto growth = readLine(holder8.get(), lines, "growth is answered");
		check(growth.value(QStringLiteral("op")) == QLatin1String("grow")
		          && growth.value(QStringLiteral("added")).toInt() == 7 && big.cores().leased == 8,
		      "the same pipe can recover returned cores");
		check(use.settledS >= 1.5 && qAbs(big.m_departedSeconds - std::min(6.0, use.settledS)) < 1e-6,
		      "growth credits the previous phase under the reduced ceiling");
		say(holder8.get(), R"({"op":"shrink","cores":1})");
		check(waitFor([&] { return big.cores().leased == 1; }), "disconnect tests the one-core ceiling");
		big.meterStep(0.5, 2.0);
		use.accountedMs = big.m_clock.elapsed() - 1500;
		const auto since = use.accountedMs;
		use.jobSeconds -= 6.0;
		holder8->abort();
		check(waitFor([&] { return big.cores().leased == 0; }), "the 8-core lease returns");
		const double elapsed = (big.m_clock.elapsed() - since) / 1000.0;
		check(big.m_departedSeconds >= 1.5 && big.m_departedSeconds <= elapsed,
		      "disconnect credits the entire late stretch within the one-core ceiling");
		CloseHandle(job);
	}
#endif

	check(idleHeld(8, 1.9) && !idleHeld(8, 2.0) && !idleHeld(7, 0.0) && idleHeld(16, 0.0),
	      "holding idle cores: >= 8 held and under a quarter of them burned");
	check(coreTable(QJsonObject{{QStringLiteral("leased"), 0}, {QStringLiteral("total"), 16}})
	          .contains(QLatin1String("nothing leased")),
	      "an idle broker's table says so instead of an empty header");
	check(!coreTable(QJsonObject{{QStringLiteral("leases"),
	                              QJsonArray{QJsonObject{{QStringLiteral("label"), QStringLiteral("odd %2 label")},
	                                                     {QStringLiteral("cores"), 2}}}}})
	           .contains(QLatin1String("odd 2")),
	      "a label holding %2 is shown as written");
}

// The event log: the writer alone (rotation, a failing and a stalled sink),
// then one line per event of a registry driven over the pipe. Outside the
// anonymous namespace: befriended.
void selfTestEventLog(const QString& base) {
	QTemporaryDir dir;
	check(dir.isValid(), "the log test has a temporary directory");
	auto readText = [](const QString& path) {
		QFile file(path);
		return file.open(QIODevice::ReadOnly) ? QString::fromUtf8(file.readAll()) : QString();
	};
	{
		// 60 lines of ~45 bytes against a 1000-byte cap.
		const QString path = dir.filePath(QStringLiteral("rotate/agent-counter.log"));
		{
			EventLog log(path, 1000);
			for (int i = 0; i < 60; ++i)
				log.write(QStringLiteral("line %1").arg(i, 3, 10, QChar('0')));
			check(log.flush(kWaitMs) && log.dropped() == 0, "the log writes every line it is given");
		}
		const QString current = readText(path);
		const QString backup = readText(path + QStringLiteral(".1"));
		const QStringList lines = (backup + current).split(QLatin1Char('\n'), Qt::SkipEmptyParts);
		check(QFileInfo(path).size() <= 1000 && QFileInfo(path + QStringLiteral(".1")).size() <= 1000
		          && !backup.isEmpty() && current.endsWith(QLatin1String("line 059\n")),
		      "past its cap the log rotates to one .1 backup, neither file past the cap");
		bool contiguous = !lines.isEmpty();
		for (qsizetype i = 0; i < lines.size(); ++i)
			contiguous = contiguous
			             && lines[i].endsWith(QStringLiteral("line %1").arg(60 - lines.size() + i, 3, 10, QChar('0')));
		check(contiguous && !QFileInfo::exists(path + QStringLiteral(".2")),
		      "the backup and the file hold the newest lines in order, and only one backup is kept");
		check(QRegularExpression(QStringLiteral(R"(^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3} line)"))
		          .match(lines.value(0)).hasMatch(),
		      "each line starts with its local time to the millisecond");
	}
#ifdef Q_OS_WIN
	{
		// A reader holding the file without delete sharing (an editor, an old
		// `cores log`) across a rotation: the backup must survive and no line
		// may drop; once it lets go and the retry is due, the log rotates.
		const QString path = dir.filePath(QStringLiteral("held/agent-counter.log"));
		const QString backupPath = path + QStringLiteral(".1");
		QDir().mkpath(QFileInfo(path).absolutePath());
		{
			QFile seed(backupPath);
			check(seed.open(QIODevice::WriteOnly) && seed.write("the old backup\n") == 15,
			      "the held-reader test seeds a backup");
		}
		constexpr int kRetryMs = 300;
		EventLog log(path, 1000, kRetryMs);
		log.write(QStringLiteral("line 000"));
		check(log.flush(kWaitMs), "the held-reader test's first line lands");
		const HANDLE reader = CreateFileW(reinterpret_cast<LPCWSTR>(QDir::toNativeSeparators(path).utf16()),
		                                  GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
		                                  OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
		check(reader != INVALID_HANDLE_VALUE, "the held-reader test holds the log without delete sharing");
		for (int i = 1; i < 60; ++i)
			log.write(QStringLiteral("line %1").arg(i, 3, 10, QChar('0')));
		check(log.flush(kWaitMs) && log.dropped() == 0 && readText(backupPath) == QLatin1String("the old backup\n")
		          && readText(path).endsWith(QLatin1String("line 059\n")) && QFileInfo(path).size() > 1000,
		      "a rotation refused by a reader keeps the backup and every line, the file past its cap meanwhile");
		CloseHandle(reader);
		std::this_thread::sleep_for(std::chrono::milliseconds(kRetryMs + 100));
		log.write(QStringLiteral("line 060"));
		check(log.flush(kWaitMs) && log.dropped() == 0, "the released log writes on");
		const QString backup = readText(backupPath);
		check(backup.contains(QLatin1String(" line 000\n"))
		          && backup.endsWith(QLatin1String(" line 059\n")) && readText(path).endsWith(QLatin1String(" line 060\n"))
		          && QFileInfo(path).size() <= 1000,
		      "once the reader lets go and the retry is due, the overgrown file rotates whole");
	}
	{
		// A write the disk refuses (here a byte-range lock another handle
		// holds over the file's end; live, a full disk): the line is dropped
		// and counted, never counted written because a buffer took it.
		const QString path = dir.filePath(QStringLiteral("refused/agent-counter.log"));
		QDir().mkpath(QFileInfo(path).absolutePath());
		{
			QFile seed(path);
			check(seed.open(QIODevice::WriteOnly) && seed.write("seed\n") == 5, "the refused-write test seeds its file");
		}
		const HANDLE locker = CreateFileW(reinterpret_cast<LPCWSTR>(QDir::toNativeSeparators(path).utf16()),
		                                  GENERIC_READ | GENERIC_WRITE,
		                                  FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
		                                  OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
		OVERLAPPED at{};
		check(locker != INVALID_HANDLE_VALUE
		          && LockFileEx(locker, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, MAXDWORD, 0, &at),
		      "the refused-write test locks the file's end against the log");
		EventLog log(path);
		for (int i = 0; i < 3; ++i)
			log.write(QStringLiteral("refused"));
		const bool flushed = log.flush(kWaitMs);
		UnlockFileEx(locker, 0, MAXDWORD, 0, &at);  // before the read: the lock bars reads too
		CloseHandle(locker);
		check(flushed && log.dropped() == 3 && readText(path) == QLatin1String("seed\n"),
		      "a write the disk refuses counts as dropped, not as written");
	}
#endif
	{
		// A directory where the file should be: every open fails.
		EventLog log(dir.path());
		QElapsedTimer clock;
		clock.start();
		for (int i = 0; i < 5; ++i)
			log.write(QStringLiteral("lost"));
		check(log.flush(kWaitMs) && log.dropped() == 5 && clock.elapsed() < kWaitMs,
		      "a log that cannot write drops its lines and counts them, never raises");
	}
	{
		// A sink stuck on the disk: the broker's thread must not wait for it.
		std::atomic<bool> release{false};
		std::atomic<bool> entered{false};
		std::atomic<int> written{0};
		EventLog log([&](const QList<QByteArray>& lines) {
			entered = true;
			while (!release.load())
				std::this_thread::sleep_for(std::chrono::milliseconds(5));
			written += static_cast<int>(lines.size());
			return static_cast<int>(lines.size());
		});
		// One priming line first, and the flood only once the writer is stuck
		// on it: otherwise the writer could take part of the flood as its
		// first batch, and how much drops would depend on the scheduler.
		log.write(QStringLiteral("priming"));
		check(waitFor([&] { return entered.load(); }), "the stalled writer has taken its priming line");
		QElapsedTimer clock;
		clock.start();
		const int flood = kEventLogMaxQueued + 100;
		for (int i = 0; i < flood; ++i)
			log.write(QStringLiteral("stalled %1").arg(i));
		const qint64 spent = clock.elapsed();
		// 4196 writes measured a few ms; 2 s is past any scheduling hiccup and
		// far below the minutes a stalled disk would cost.
		check(spent < 2000 && log.dropped() == 100 && !log.flush(50),
		      "a stalled writer neither stalls write() nor grows the queue past its bound: exactly the excess drops");
		release = true;
		check(log.flush(kWaitMs) && written == 1 + kEventLogMaxQueued && log.dropped() == 100,
		      "once the writer moves again every queued line is written");
	}
	check(logField("label", QStringLiteral("npm test")) == QLatin1String(R"(label="npm test")")
	          && logField("run", QStringLiteral("a\nb\"c")) == QLatin1String(R"(run="a\nb\"c")")
	          && logField("slot", QStringLiteral("wt3")) == QLatin1String("slot=wt3")
	          && logField("label", QString()) == QLatin1String(R"(label="")"),
	      "a log field is quoted when it holds a space, and a newline in it cannot split the line");

	// Every event, over the pipe, on a made-up 4-core machine.
	const QString path = dir.filePath(QStringLiteral("events/agent-counter.log"));
	const QString name = base + QStringLiteral(".log");
	Registry registry;
	registry.useFakeMeter(4);
	// The summary on its own timer, as live, at a cadence a test can wait for.
	constexpr int kSummaryMs = 200;
	registry.setSummaryIntervalMs(kSummaryMs);
	// The live counter's wiring (main.cpp): the name first, then the log.
	check(registry.start(name), "the event-log test takes its own isolated name");
	registry.startLog(path);
	check(registry.m_log != nullptr, "the event-log test's registry opened its log");
	EventLog& log = *registry.m_log;
	registry.m_broker.addIdleSample(1.0);
	QByteArray agentLines, holderLines, waiterLines, leaverLines, tryLines;
	auto agent = connectClient(name);
	say(agent.get(), R"({"op":"hello","label":"review","agent_type":"codex"})");
	checkCount(registry, 1, "the logged agent registers");
	auto holder = connectClient(name);
	say(holder.get(), R"({"op":"lease","want":3,"min":3,"label":"build X","slot":"wt9","run":"log run"})");
	readLine(holder.get(), holderLines, "the logged lease is granted");
	auto waiter = connectClient(name);
	say(waiter.get(), R"({"op":"lease","want":2,"min":2,"label":"test X","slot":"wt9","run":"log run","wait_s":60})");
	readLine(waiter.get(), waiterLines, "the logged waiter is queued");
	auto trier = connectClient(name);
	say(trier.get(), R"({"op":"lease","want":1,"try":true,"label":"maybe"})");
	readLine(trier.get(), tryLines, "the logged try is refused");
	{
		QByteArray lines;
		auto bad = connectClient(name);
		say(bad.get(), R"({"op":"lease","want":0})");
		readLine(bad.get(), lines, "the logged bad lease is refused");
		auto reporter = connectClient(name);
		say(reporter.get(), R"({"op":"progress","slot":"wt9","run":"log run","done":3,"total":7})");
		lines.clear();
		readLine(reporter.get(), lines, "the logged progress is answered");
		auto setter = connectClient(name);
		say(setter.get(), R"({"op":"budget","cores":3})");
		lines.clear();
		readLine(setter.get(), lines, "the logged budget is answered");
		auto lifter = connectClient(name);
		say(lifter.get(), R"({"op":"budget","cores":null})");
		lines.clear();
		readLine(lifter.get(), lines, "the logged budget lift is answered");
	}
	auto summaries = [&] {
		log.flush(kWaitMs);
		return static_cast<int>(readText(path).count(QStringLiteral(" summary ")));
	};
	// Leases and a queue exist: the timer writes summaries (two, so the
	// cadence repeats rather than firing once).
	check(waitFor([&] { return summaries() >= 2; }), "a summary is written on the timer while leases exist");
	holder->abort();
	readLine(waiter.get(), waiterLines, "the logged waiter is served once the holder goes");
	auto leaver = connectClient(name);
	say(leaver.get(), R"({"op":"lease","want":4,"min":4,"label":"gone","wait_s":60})");
	readLine(leaver.get(), leaverLines, "the logged leaver is queued");
	leaver->abort();
	check(waitFor([&] { return registry.m_broker.queue().isEmpty(); }), "the logged leaver leaves");
	waiter->abort();
	agent->abort();
	check(waitFor([&] { return registry.idle(); }), "the logged registry empties");
	{
		const int before = summaries();
		waitFor([] { return false; }, 3 * kSummaryMs);
		check(summaries() == before, "no summary while nothing is leased or queued");
	}
	{
		bool quitAsked = false;
		QObject::connect(&registry, &Registry::quitRequested, &registry, [&] { quitAsked = true; });
		auto quitter = connectClient(name);
		say(quitter.get(), R"({"op":"quit"})");
		check(waitFor([&] { return quitAsked; }), "the logged quit is asked");
		quitter->abort();
		trier->abort();
	}
	check(waitFor([&] { return registry.m_clients.isEmpty(); }), "the logged registry's connections drain");
	registry.m_keepAliveUntilMs = 0;
	check(registry.retireIfIdle(), "the logged registry retires");
	check(log.flush(kWaitMs) && log.dropped() == 0, "the event log drains without a drop");
	registry.stopLog(0);  // as main.cpp after the event loop; `log` is gone from here on
	check(registry.m_log == nullptr, "the stopped log is closed");
	const QString text = readText(path);
	const QStringList events = text.split(QLatin1Char('\n'), Qt::SkipEmptyParts);
	auto has = [&](const QString& pattern) {
		const QRegularExpression re(QStringLiteral(R"(^\S+ \S+ )") + pattern);
		for (const QString& line : events)
			if (re.match(line).hasMatch())
				return true;
		return false;
	};
	auto countOf = [&](const QString& head) {
		int n = 0;
		for (const QString& line : events)
			if (line.section(QLatin1Char(' '), 2, 2) == head)
				++n;
		return n;
	};
	check(has(QStringLiteral(R"(counter-start pid=\d+ machine=4 pipe=)")), "logged: the counter's start");
	check(has(QStringLiteral(R"(agent-joined label=review type=codex agents=1)")), "logged: an agent registering");
	check(has(QStringLiteral(R"(ask id=\d+ want=3 min=3 wait=300\.0 job=no slot=wt9 run="log run" label="build X")")),
	      "logged: a lease asked, with its want, min, patience and labels");
	check(has(QStringLiteral(R"(grant id=\d+ cores=3 unmeasured waited=0\.0 free=4 foreign=0\.0 leased=3 slot=wt9)")),
	      "logged: a grant, with its cores, wait and the machine it was decided on");
	check(has(QStringLiteral(R"(queued id=\d+ ahead=0 free=1 total=4 leased=3)")), "logged: a request queued, with its place");
	check(has(QStringLiteral(R"(refused id=\d+ try why=queue ahead=1 )")), "logged: a try refused, and why");
	check(has(QStringLiteral(R"(error error=bad-lease)")), "logged: a malformed request refused");
	check(has(QStringLiteral(R"(progress 3/7 slot=wt9 run="log run")")), "logged: progress");
	check(has(QStringLiteral(R"(budget cores=3 )")) && has(QStringLiteral(R"(budget cores=none )")),
	      "logged: a budget set and lifted");
	check(has(QStringLiteral(R"(summary leased=3/4 free=1 idle=4\.0 foreign=0\.0 leases=1 queue=1 agents=1 burned=0\.0 unmeasured=3)"))
	          && countOf(QStringLiteral("summary")) >= 2,
	      "logged: summaries while leases exist, naming leased, free, idle, foreign and the queue");
	check(has(QStringLiteral(R"(release id=\d+ cores=3 age=\d+\.\d cpu_s=\? slot=wt9 run="log run" label="build X")")),
	      "logged: a release, with what it held and for how long");
	check(has(QStringLiteral(R"(grant id=\d+ cores=2 unmeasured waited=\d+\.\d )")), "logged: the waiter's late grant");
	check(has(QStringLiteral(R"(leave id=\d+ waited=\d+\.\d label=gone)")), "logged: a waiter leaving the queue");
	check(has(QStringLiteral(R"(agent-left label=review type=codex age=\d+ agents=0)")), "logged: an agent leaving");
	check(has(QStringLiteral(R"(counter-quit asked )")), "logged: a quit asked");
	check(has(QStringLiteral(R"(counter-retire idle)")), "logged: the counter retiring");
	check(events.value(events.size() - 1).section(QLatin1Char(' '), 2) == QLatin1String("counter-exit code=0 log_dropped=0"),
	      "logged last: the counter's exit, with its code");
	// The gate's own sample of the format, for a reader of its output.
	for (const QString& line : events)
		printf("      | %s\n", line.toUtf8().constData());
}

int runSelfTest() {
	const QString name = agentPipeName() + QStringLiteral(".selftest");

	Registry registry;
	check(registry.start(name), "the first instance takes the name");

	{
		Registry rival;
		check(!rival.start(name), "a second instance loses the name (this IS the "
		                          "already-running check)");
	}

	{
		auto client = connectClient(name);
		check(client->state() == QLocalSocket::ConnectedState, "a client connects");
		pumpFor(200);
		check(registry.count() == 0,
		      "connecting alone does not count: only a hello does");
		say(client.get(), R"({"op":"hello","label":"review"})");
		checkCount(registry, 1, "hello counts an agent");
		check(!registry.entries().isEmpty()
		          && registry.entries().first().label == QLatin1String("review"),
		      "the label survives the wire");
		check(!registry.entries().isEmpty()
		          && registry.entries().first().agentType == QLatin1String("unknown"),
		      "a legacy hello without an agent type remains unknown");

		// The case the whole design rests on: no goodbye message, no pid, the
		// process simply dies. `abort` breaks the pipe exactly as a killed
		// process does.
		client->abort();
		checkCount(registry, 0,
		           "an agent that dies without saying goodbye stops being counted");
	}

	{
		auto first = connectClient(name);
		auto second = connectClient(name);
		say(first.get(), R"({"op":"hello","label":"a","agent_type":"claude"})");
		say(second.get(), R"({"op":"hello","label":"b","agent_type":"codex"})");
		checkCount(registry, 2, "two agents count as two");
		const QVector<AgentGroup> both = registry.groups();
		check(both.size() == 2 && both[0].agentType == QLatin1String("claude")
		          && both[0].count == 1 && both[1].agentType == QLatin1String("codex")
		          && both[1].count == 1,
		      "explicit provider types form separate ordered groups");

		auto probe = connectClient(name);
		say(probe.get(), R"({"op":"status"})");
		const QJsonObject answer = readReply(probe.get(), "status answers");
		check(answer.value(QStringLiteral("count")).toInt() == 2, "status reports the count");
		check(answer.value(QStringLiteral("agents")).toArray().size() == 2,
		      "status lists the agents");
		QHash<QString, QString> reportedTypes;
		for (const QJsonValue& agent : answer.value(QStringLiteral("agents")).toArray()) {
			const QJsonObject item = agent.toObject();
			reportedTypes.insert(item.value(QStringLiteral("label")).toString(),
			                     item.value(QStringLiteral("agent_type")).toString());
		}
		check(reportedTypes.value(QStringLiteral("a")) == QLatin1String("claude")
		          && reportedTypes.value(QStringLiteral("b")) == QLatin1String("codex"),
		      "status echoes each explicit provider type");
		check(registry.count() == 2, "asking how many does not make the asker one of them");

		second->disconnectFromServer();
		checkCount(registry, 1, "a clean exit decrements too");
		check(registry.groups().size() == 1
		          && registry.groups().first().agentType == QLatin1String("claude"),
		      "disconnect removes only the departing provider group");
		const QDateTime originalStart = registry.entries().value(0).started;
		check(waitFor([&] { return QDateTime::currentDateTime() > originalStart; }),
		      "the clock advances before testing that re-hello preserves age");
		say(first.get(), R"({"op":"hello","label":"a-new","agent_type":"codex"})");
		check(waitFor([&] {
			return registry.entries().value(0).label == QLatin1String("a-new");
		}), "a repeated hello updates the existing registration");
		check(registry.count() == 1 && registry.groups().size() == 1
		          && registry.groups().first().agentType == QLatin1String("codex")
		          && registry.entries().value(0).started == originalStart,
		      "changing provider on re-hello neither double-counts nor resets the age");
		first->abort();
		checkCount(registry, 0, "and so does the last one");
	}

	{
		// Each payload is otherwise a valid hello. A misleading label must not
		// turn a missing, future, or malformed type into a known provider.
		const QVector<QByteArray> hellos{
		    R"({"op":"hello","label":"claude:legacy"})",
		    R"({"op":"hello","label":"codex:unknown","agent_type":"unknown"})",
		    R"({"op":"hello","label":"claude:future","agent_type":"other"})",
		    R"({"op":"hello","label":"codex:malformed","agent_type":42})",
		    R"({"op":"hello","label":"claude:null","agent_type":null})",
		    R"({"op":"hello","label":"codex:empty","agent_type":""})"};
		for (const QByteArray& hello : hellos) {
			auto client = connectClient(name);
			say(client.get(), hello);
			checkCount(registry, 1, "a hello with an unspecified provider still counts");
			check(registry.entries().value(0).agentType == QLatin1String("unknown")
			          && registry.groups().size() == 1
			          && registry.groups().first().agentType == QLatin1String("unknown"),
			      "unrecognized provider values stay unknown regardless of the label");
			auto probe = connectClient(name);
			say(probe.get(), R"({"op":"status"})");
			const QJsonObject answer = readReply(probe.get(), "unknown provider status answers");
			const QJsonArray agents = answer.value(QStringLiteral("agents")).toArray();
			check(!agents.isEmpty() && agents.first().toObject()
			              .value(QStringLiteral("agent_type")).toString() == QLatin1String("unknown"),
			      "status echoes the normalized unknown provider");
			client->abort();
			checkCount(registry, 0, "the unknown provider disconnects normally");
		}
	}

	{
		// The weekly-limit figure rides on the hello (Registry::handleLine on why).
		auto client = connectClient(name);
		say(client.get(), R"({"op":"hello","label":"week","agent_type":"claude"})");
		checkCount(registry, 1, "a hello without week_left counts as before");
		check(!registry.groups().value(0).weekLeft,
		      "without week_left the group has no figure: the badge's old look");
		say(client.get(), R"({"op":"hello","label":"week","agent_type":"claude","week_left":17})");
		check(waitFor([&] { return registry.groups().value(0).weekLeft == 17; }),
		      "a re-hello's week_left reaches the provider group");
		check(registry.count() == 1, "and the figure update is not a second agent");
		auto probe = connectClient(name);
		say(probe.get(), R"({"op":"status"})");
		const QJsonObject answer = readReply(probe.get(), "status answers with a figure");
		const QJsonObject agent =
		    answer.value(QStringLiteral("agents")).toArray().first().toObject();
		check(agent.value(QStringLiteral("week_left")).toInt(-1) == 17,
		      "status echoes week_left");
		say(client.get(), R"({"op":"hello","label":"week","agent_type":"claude"})");
		check(waitFor([&] { return !registry.groups().value(0).weekLeft; }),
		      "a hello without the field clears the figure: each hello is the whole state");
		say(client.get(), R"({"op":"hello","label":"week","agent_type":"claude","week_left":24.9})");
		check(waitFor([&] { return registry.groups().value(0).weekLeft == 24; }),
		      "a fractional remainder is floored, never rounded up");
		client->abort();
		checkCount(registry, 0, "the figure's agent leaves normally");

		check(!weekLeftFrom(QJsonValue(-1)) && !weekLeftFrom(QJsonValue(100.5))
		          && !weekLeftFrom(QJsonValue(QStringLiteral("17")))
		          && !weekLeftFrom(QJsonValue(QJsonValue::Null))
		          && !weekLeftFrom(QJsonValue(QJsonValue::Undefined)),
		      "out-of-range, string, null and absent week_left are no figure");
		check(weekLeftFrom(QJsonValue(0)) == 0 && weekLeftFrom(QJsonValue(100)) == 100,
		      "the range ends 0 and 100 are figures");

		const QDateTime now = QDateTime::fromSecsSinceEpoch(1'700'000'000);
		AgentEntry older{QStringLiteral("older"), now.addSecs(-300), QStringLiteral("codex")};
		older.weekLeft = 12;
		older.weekLeftAt = now.addSecs(-10);
		AgentEntry newer{QStringLiteral("newer"), now.addSecs(-5), QStringLiteral("codex")};
		newer.weekLeft = 40;
		newer.weekLeftAt = now.addSecs(-1);
		AgentEntry silent{QStringLiteral("silent"), now.addSecs(-1), QStringLiteral("codex")};
		AgentEntry other{QStringLiteral("other"), now, QStringLiteral("claude")};
		other.weekLeft = 90;
		other.weekLeftAt = now;
		const QVector<AgentGroup> byFreshness = groupAgents({older, silent, newer, other}, now);
		check(byFreshness.size() == 2 && byFreshness[0].weekLeft == 90
		          && byFreshness[1].count == 3 && byFreshness[1].weekLeft == 40,
		      "one figure per provider: the freshest report, not the lowest, and a "
		      "silent agent does not erase it");
	}

	{
		const QDateTime now = QDateTime::fromSecsSinceEpoch(1'700'000'000);
		const QVector<AgentEntry> entries{
		    {QStringLiteral("future"), now.addSecs(60), QStringLiteral("unknown")},
		    {QStringLiteral("new-codex"), now.addSecs(-5), QStringLiteral("codex")},
		    {QStringLiteral("old-claude"), now.addSecs(-120), QStringLiteral("claude")},
		    {QStringLiteral("old-codex"), now.addSecs(-30), QStringLiteral("codex")}};
		const QVector<AgentGroup> groups = groupAgents(entries, now);
		check(groups.size() == 3 && groups[0].agentType == QLatin1String("claude")
		          && groups[0].count == 1 && groups[0].oldestSeconds == 120
		          && groups[1].agentType == QLatin1String("codex")
		          && groups[1].count == 2 && groups[1].oldestSeconds == 30
		          && groups[2].agentType == QLatin1String("unknown")
		          && groups[2].count == 1 && groups[2].oldestSeconds == 0,
		      "group ages are independent, ordered, and clamp future timestamps to zero");
		check(groupAgents({}, now).isEmpty(), "empty groups are omitted entirely");
	}

	{
		// Two lines in ONE write, because that is where the read loop can trip:
		// handling the first can erase the very entry the loop is holding (the
		// status reply closes the connection), and a single-line-per-write test
		// never reaches that path.
		auto client = connectClient(name);
		client->write("{\"op\":\"hello\",\"label\":\"pair\"}\n{\"op\":\"status\"}\n");
		client->flush();
		const QJsonObject answer =
		    readReply(client.get(), "two lines arriving in one read are both handled");
		check(answer.value(QStringLiteral("count")).toInt() == 1,
		      "and in order: the hello counted before the status answered");
		client->abort();
		checkCount(registry, 0, "and the pair leaves cleanly");
	}

	{
		// Several at once: the reaper walks the same container it erases from.
		// Its accelerated deadline belongs only to this registry: using it for
		// the whole gate can reap the silent client in the retirement test.
		Registry reaper;
		reaper.setHelloTimeoutMs(300);
		const QString reaperName = name + QStringLiteral(".reaper");
		check(reaper.start(reaperName), "the reaper test takes its own isolated name");
		auto first = connectClient(reaperName);
		auto second = connectClient(reaperName);
		auto third = connectClient(reaperName);
		check(waitFor([&] {
			return first->state() != QLocalSocket::ConnectedState
			    && second->state() != QLocalSocket::ConnectedState
			    && third->state() != QLocalSocket::ConnectedState;
		}), "connections that never say hello are all reaped");
	}

	{
		// The refusal path of `retireIfIdle`, which decides the counter's whole
		// lifetime and was never exercised: it must keep serving, not half-exit.
		//
		// QLocalSocket::waitForConnected on Windows only checks client state;
		// it does not dispatch the server's newConnection notification. Wait
		// for an accepted, unregistered socket before testing this branch.
		check(waitFor([&] { return registry.m_clients.isEmpty(); }),
		      "earlier connections have drained before the silent-client case");
		auto pending = connectClient(name);
		check(waitFor([&] { return !registry.m_clients.isEmpty(); }),
		      "the server accepts the silent client before the retirement check");
		check(!registry.retireIfIdle(), "a connected but silent client refuses retirement");
		auto after = connectClient(name);
		check(after->state() == QLocalSocket::ConnectedState,
		      "and the name is still served after the refusal");
		say(after.get(), R"({"op":"hello","label":"post-refusal"})");
		checkCount(registry, 1, "a client arriving after the refusal is counted normally");
		after->abort();
		pending->abort();
		checkCount(registry, 0, "and both go away");
	}

	{
		auto rude = connectClient(name);
		say(rude.get(), "this is not json");
		check(waitFor([&] { return rude->state() != QLocalSocket::ConnectedState; }),
		      "a garbage line closes the connection");
		check(registry.count() == 0, "and counts nothing");
	}

	brokerRules();
	selfTestLeases(name);
	selfTestRunLabels(name);
	selfTestEventLog(name);

	registry.m_keepAliveUntilMs = 0;
	check(registry.retireIfIdle(), "an idle registry agrees to retire");
	{
		Registry successor;
		check(successor.start(name),
		      "retiring frees the name before the process goes, so the next "
		      "beacon starts a counter it can actually reach");
		auto beacon = connectClient(name);
		const QByteArray hello = R"({"op":"hello","label":"post-refusal"})";
		say(beacon.get(), hello);
		checkCount(successor, 1, "the returning agent is visible on the restarted counter");
		successor.m_keepAliveUntilMs = 0;
		say(beacon.get(), hello);
		check(waitFor([&] { return successor.m_keepAliveUntilMs > successor.m_clock.elapsed(); }),
		      "a periodic hello renews the retirement grace");
		beacon->abort();
		checkCount(successor, 0, "the agent disconnects between hellos");
		check(!successor.retireIfIdle(), "a recent hello prevents retirement across a disconnect");
		successor.m_keepAliveUntilMs = successor.m_clock.elapsed();
		check(successor.retireIfIdle(), "without another hello the empty counter retires");
	}

	{
		// A counter that exits with clients attached — `--quit`, or the name
		// taken during the retirement gap — destroys its sockets with
		// `m_server`, after `m_clients` is gone. Their close signals then
		// reached `onSocketClosed` and searched a freed hash (the live
		// counter's access violation at QHash's bucket search). The spy shares
		// the registry as context, so it fires exactly when that callback
		// would; without the fix it counts (or the process faults right here).
		auto doomed = std::make_unique<Registry>();
		const QString doomedName = name + QStringLiteral(".exit");
		check(doomed->start(doomedName), "the exit test takes its own isolated name");
		auto agent = connectClient(doomedName);
		auto silent = connectClient(doomedName);
		say(agent.get(), R"({"op":"hello","label":"still here"})");
		checkCount(*doomed, 1, "an agent is counted on the counter about to exit");
		check(waitFor([&] { return doomed->m_clients.size() == 2; }),
		      "and a silent connection is accepted beside it");
		bool destroying = false;
		int lateCloses = 0;
		const QList<QLocalSocket*> sockets = doomed->m_clients.keys();
		for (QLocalSocket* socket : sockets) {
			const auto spy = [&] {
				if (destroying)
					++lateCloses;
			};
			QObject::connect(socket, &QLocalSocket::disconnected, doomed.get(), spy);
			QObject::connect(socket, &QLocalSocket::errorOccurred, doomed.get(), spy);
		}
		destroying = true;
		doomed.reset();
		check(lateCloses == 0,
		      "a counter exiting with clients attached delivers no close to itself");
		check(waitFor([&] { return agent->state() != QLocalSocket::ConnectedState; }),
		      "and its clients see the pipe close");
	}

	if (g_failures == 0)
		printf("\nselftest: all cases passed\n");
	else
		printf("\nselftest: %d case(s) FAILED\n", g_failures);
	return g_failures == 0 ? 0 : 1;
}
