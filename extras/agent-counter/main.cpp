// ---------------------------------------------------------------------------
// AgentCounter — how many background agents are running, as a badge on screen,
// and the broker that leases CPU cores to heavy runs (CoreBroker.h).
//
// Started by `src/llm_agents/agent_counter.py` when no instance is listening; every
// agent then holds one open pipe connection for the whole of its turn, so the
// count is the number of live connections and needs neither pids nor polling.
// Whole design, including what was rejected: the beacon's module docstring.
// A core lease is the same kind of connection (`src/llm_agents/cores.py`).
// Modes: kUsageHead below (`--help`).
// ---------------------------------------------------------------------------
#include <QApplication>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLocalSocket>
#include <QStringList>
#include <QTimer>
#include <cstdio>

#include "Badge.h"
#include "BadgeTest.h"
#include "CrashDump.h"
#include "EventLog.h"
#include "Registry.h"
#include "SelfTest.h"
#include "WindowCheck.h"
#include "WindowProbe.h"

#ifdef Q_OS_WIN
#include <windows.h>
#endif

namespace {

// Leave a restarted counter listening for two beacon periods even before the
// first agent reconnects. This also avoids churn between consecutive turns.
constexpr int kIdleQuitMs = kHelloGraceMs;

// The usage text around the crash kinds, which come from their one table
// (crashdump::selftest::kKinds).
constexpr const char* kUsageHead =
    "AgentCounter [mode]\n"
    "  (none)          become the counter, or exit quietly if one already runs\n"
    "  --status        print the count and the live agents\n"
    "  --status-json   print the structured status, including each agent's type\n"
    "  --quit          ask the running counter to exit (the badge cannot be clicked)\n"
    "  --check-visible can the running counter's badge be seen? exit 0 yes or idle,\n"
    "                  3 partly covered, 4 session locked, 1 not seen,\n"
    "                  2 no counter or no answer\n"
    "  --pipe-name     print the name this build listens on\n"
    "  --log-path      print where the counter logs its events (EventLog.h)\n"
    "  --selftest      the gate; no window\n"
    "  --badge-selftest [image.png]  offscreen UI checks and optional preview sheet\n"
    "  --window-selftest  on-screen z-order probe with its own test windows\n"
    "  --crash-selftest [kind]  fault on purpose: a dump, no dialog; the kinds:\n";
constexpr const char* kUsageTail =
    "  --help          this text\n"
    "Running agents only reconnect to a counter, never start one: after --quit or\n"
    "a crash the badge stays absent until a new turn, a core lease request or a\n"
    "manual start.\n";

void borrowParentConsole() {
#ifdef Q_OS_WIN
	// A Qt GUI executable has no console of its own, so `--status` run from a
	// terminal would print into nothing. Borrow the parent's — but ONLY when
	// this process has no usable stdout already: with `--status > file` the
	// handle is valid and reopening it on CONOUT$ would defeat the redirect.
	const HANDLE out = GetStdHandle(STD_OUTPUT_HANDLE);
	if (out != nullptr && out != INVALID_HANDLE_VALUE)
		return;
	// ERROR_ACCESS_DENIED from AttachConsole means "this process is ALREADY
	// attached to a console" — which with a null stdout is precisely the case
	// that still needs CONOUT$ reopened. Returning on it printed nowhere.
	if (!AttachConsole(ATTACH_PARENT_PROCESS) && GetLastError() != ERROR_ACCESS_DENIED)
		return;
	FILE* reopened = nullptr;
	freopen_s(&reopened, "CONOUT$", "w", stdout);
	freopen_s(&reopened, "CONOUT$", "w", stderr);
#endif
}

QString humanAge(int seconds) {
	if (seconds < 60)
		return QStringLiteral("%1s").arg(seconds);
	return QStringLiteral("%1m%2s").arg(seconds / 60).arg(seconds % 60, 2, 10, QChar('0'));
}

// `--status` / `--quit`: connect, say one thing, leave. Never starts a counter —
// asking whether anything runs must not make something run.
int runClient(bool wantStatus, bool jsonStatus = false) {
	borrowParentConsole();
	QLocalSocket socket;
	socket.connectToServer(agentPipeName());
	if (!socket.waitForConnected(500)) {
		if (wantStatus)
			printf("%s\n", jsonStatus ? "{\"count\":0,\"agents\":[]}" : "0");
		return 0;
	}
	socket.write(wantStatus ? "{\"op\":\"status\"}\n" : "{\"op\":\"quit\"}\n");
	socket.flush();
	if (!wantStatus) {
		socket.waitForBytesWritten(500);
		return 0;
	}
	QByteArray reply;
	while (!reply.contains('\n') && socket.waitForReadyRead(1000))
		reply += socket.readAll();
	const QJsonObject answer = QJsonDocument::fromJson(reply).object();
	if (jsonStatus) {
		// A missing/truncated response is not evidence of zero running agents.
		if (!reply.contains('\n') || !answer.value(QStringLiteral("count")).isDouble()
		    || !answer.value(QStringLiteral("agents")).isArray()) {
			fprintf(stderr, "AgentCounter: incomplete or invalid status reply\n");
			return 1;
		}
		printf("%s\n", QJsonDocument(answer).toJson(QJsonDocument::Compact).constData());
		return 0;
	}
	// First line is the bare count so a script can read it with `head -1`; the
	// rest is for a human wondering which agent is the slow one.
	printf("%d\n", answer.value(QStringLiteral("count")).toInt());
	for (const QJsonValue& value : answer.value(QStringLiteral("agents")).toArray()) {
		const QJsonObject agent = value.toObject();
		printf("%s  %s\n",
		       agent.value(QStringLiteral("label")).toString().toUtf8().constData(),
		       humanAge(agent.value(QStringLiteral("age_s")).toInt()).toUtf8().constData());
	}
	// The core broker after the agents, so `head -1` and the agent lines
	// read as they always did.
	const QJsonObject cores = answer.value(QStringLiteral("cores")).toObject();
	if (!cores.isEmpty()) {
		printf("cores %d/%d leased%s, %d free, %.1f foreign\n",
		       cores.value(QStringLiteral("leased")).toInt(),
		       cores.value(QStringLiteral("total")).toInt(),
		       cores.value(QStringLiteral("budget")).isDouble() ? " (budget)" : "",
		       cores.value(QStringLiteral("free")).toInt(),
		       cores.value(QStringLiteral("foreign")).toDouble());
		for (const QJsonValue& value : cores.value(QStringLiteral("leases")).toArray()) {
			const QJsonObject lease = value.toObject();
			printf("lease %s  %d%s  %s\n",
			       lease.value(QStringLiteral("label")).toString().toUtf8().constData(),
			       lease.value(QStringLiteral("cores")).toInt(),
			       lease.value(QStringLiteral("forced")).toBool() ? " forced" : "",
			       humanAge(lease.value(QStringLiteral("age_s")).toInt()).toUtf8().constData());
		}
		for (const QJsonValue& value : cores.value(QStringLiteral("queued")).toArray()) {
			const QJsonObject request = value.toObject();
			printf("queued %s  %d..%d  %s\n",
			       request.value(QStringLiteral("label")).toString().toUtf8().constData(),
			       request.value(QStringLiteral("min")).toInt(),
			       request.value(QStringLiteral("want")).toInt(),
			       humanAge(request.value(QStringLiteral("age_s")).toInt()).toUtf8().constData());
		}
	}
	return 0;
}

// `--check-visible`: the running counter checks its own badge (op
// `visibility`, BadgeVisibility) — it owns the window and knows whether any
// block should show. Prints "<state>: <reason>" and exits with
// BadgeVisibility::exitCode, or 2 when there is no counter or no usable
// answer (an older counter refuses the op by name). Reads only: the window
// order and the focus stay as they are.
int runCheckVisible() {
	borrowParentConsole();
	QLocalSocket socket;
	socket.connectToServer(agentPipeName());
	if (!socket.waitForConnected(500)) {
		printf("no-counter: no AgentCounter is running\n");
		return 2;
	}
	socket.write("{\"op\":\"visibility\"}\n");
	socket.flush();
	QByteArray reply;
	while (!reply.contains('\n') && socket.waitForReadyRead(2000))
		reply += socket.readAll();
	const QJsonObject answer = QJsonDocument::fromJson(reply).object();
	if (!answer.value(QStringLiteral("state")).isString()) {
		printf("no-answer: the counter did not answer the visibility check (%s)\n",
		       answer.value(QStringLiteral("error")).toString(QStringLiteral("no reply")).toUtf8().constData());
		return 2;
	}
	const BadgeVisibility seen = BadgeVisibility::fromJson(answer);
	printf("%s: %s\n", seen.state.toUtf8().constData(), seen.reason.toUtf8().constData());
	printf("needed=%d topmost=%d covered=%d%% fullscreen_cover=%d quiet=%s\n", seen.needed ? 1 : 0,
	       seen.topmost ? 1 : 0, seen.coveredPercent, seen.fullscreenCover ? 1 : 0,
	       seen.quiet.isEmpty() ? "no" : seen.quiet.toUtf8().constData());
	for (const QString& unclear : seen.unclearCovers)
		printf("unclear cover: %s\n", unclear.toUtf8().constData());
	return seen.exitCode();
}

}  // namespace

int main(int argc, char* argv[]) {
	crashdump::install(L"agent-counter");
	crashdump::selfTestIfAsked(argc, argv);
	QStringList args;
	for (int i = 1; i < argc; ++i)
		args += QString::fromLocal8Bit(argv[i]);

	// Before anything that could start a counter: asking how to use it must
	// not run it.
	if (args.contains(QStringLiteral("--help")) || args.contains(QStringLiteral("-h"))) {
		borrowParentConsole();
		fputs(kUsageHead, stdout);
		crashdump::selftest::printKinds(stdout, "      ");
		fputs(kUsageTail, stdout);
		return 0;
	}

	const int badgeTest = args.indexOf(QStringLiteral("--badge-selftest"));
	if (badgeTest >= 0) {
		QApplication app(argc, argv);
		borrowParentConsole();
		const QString output = args.value(badgeTest + 1);
		return runBadgeSelfTest(output.startsWith(QLatin1String("--")) ? QString() : output);
	}
	if (args.contains(QStringLiteral("--selftest"))) {
		QCoreApplication app(argc, argv);
		return runSelfTest();
	}
	if (args.contains(QStringLiteral("--pipe-name"))) {
		// Exists for one reader: the cross-check test of the Python client, which
		// otherwise could only grep this source for a literal and would still
		// not be checking the user-name folding the two sides must agree on.
		QCoreApplication app(argc, argv);
		borrowParentConsole();
		printf("%s\n", agentPipeName().toUtf8().constData());
		return 0;
	}
	if (args.contains(QStringLiteral("--log-path"))) {
		// The other reader of the path besides `cores log` itself: a human
		// looking for the file. Empty line = no LOCALAPPDATA, no log.
		QCoreApplication app(argc, argv);
		borrowParentConsole();
		printf("%s\n", EventLog::defaultPath().toUtf8().constData());
		return 0;
	}
	if (args.contains(QStringLiteral("--check-visible"))) {
		QCoreApplication app(argc, argv);
		return runCheckVisible();
	}
	if (args.contains(QStringLiteral("--window-selftest"))) {
		QApplication app(argc, argv);
		borrowParentConsole();
		return runWindowProbe();
	}
	if (args.contains(QStringLiteral("--status")) || args.contains(QStringLiteral("--status-json"))
	    || args.contains(QStringLiteral("--quit"))) {
		QCoreApplication app(argc, argv);
		const bool jsonStatus = args.contains(QStringLiteral("--status-json"));
		return runClient(jsonStatus || args.contains(QStringLiteral("--status")), jsonStatus);
	}

	QApplication app(argc, argv);
	// The badge hides itself whenever the count is zero, and a hidden last
	// window would otherwise be read as "the application is done".
	app.setQuitOnLastWindowClosed(false);

	Registry registry;
	if (!registry.start(agentPipeName()))
		return 0;  // another instance owns the name: it is the counter, we are not
	registry.startLog(EventLog::defaultPath());

	Badge badge;
	badge.setPopupSource([&registry] { return registry.coreTableText(); });
	badge.setEventLog([&registry](const QString& line) { registry.logEvent(line); });
	registry.setVisibilitySource([&badge] { return badge.visibility().toJson(); });
	QTimer idle;
	idle.setSingleShot(true);
	idle.setInterval(kIdleQuitMs);

	QObject::connect(&registry, &Registry::changed, &app, [&] {
		badge.setState(registry.groups(), registry.cores());
		if (registry.idle())
			idle.start();
		else
			idle.stop();
	});
	QObject::connect(&idle, &QTimer::timeout, &app, [&] {
		if (registry.retireIfIdle())
			app.quit();
		else
			idle.start();
	});
	QObject::connect(&registry, &Registry::quitRequested, &app, &QApplication::quit);

	// Nothing has connected yet, and the beacon that started this process is
	// already trying to: without this the counter would sit forever after a
	// start that nobody followed up on.
	idle.start();
	const int code = app.exec();
	registry.stopLog(code);
	return code;
}
