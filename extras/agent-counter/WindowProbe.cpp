// ---------------------------------------------------------------------------
// The window probe: a real, shown Badge against test windows this process
// creates itself — an ordinary window, topmost ones, a translucent one. It
// never moves, raises or activates a window it did not create, and it checks
// that the foreground window (the user's) is the same at the end as at the
// start: every test window is shown without activation and is a
// WS_EX_NOACTIVATE tool window, so it can take no focus and gets no taskbar
// button. The badge is moved off its usual place (top centre) to the
// primary monitor's middle, where a running counter's own badge is not.
// ---------------------------------------------------------------------------
#include "WindowProbe.h"

#include <QApplication>
#include <QScreen>
#include <cstdio>

#include "Badge.h"
#include "WindowCheck.h"

#ifdef Q_OS_WIN

#include <windows.h>

namespace {

constexpr wchar_t kProbeClass[] = L"AgentCounterProbeWindow";

LRESULT CALLBACK probeProc(HWND window, UINT message, WPARAM wParam, LPARAM lParam) {
	return DefWindowProcW(window, message, wParam, lParam);
}

HWND badgeHandle(const Badge& badge) {
	return reinterpret_cast<HWND>(badge.internalWinId());
}

RECT badgeRect(const Badge& badge) {
	RECT rect{};
	GetWindowRect(badgeHandle(badge), &rect);
	return rect;
}

// A solid test window over `rect`, shown WITHOUT activation and put on top
// of its band (the topmost band for `exStyle` with WS_EX_TOPMOST).
HWND testWindow(const RECT& rect, DWORD exStyle, const wchar_t* title) {
	const HWND window = CreateWindowExW(exStyle | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE, kProbeClass, title,
	                                    WS_POPUP, rect.left, rect.top, rect.right - rect.left,
	                                    rect.bottom - rect.top, nullptr, nullptr, GetModuleHandleW(nullptr),
	                                    nullptr);
	if (!window)
		return nullptr;
	ShowWindow(window, SW_SHOWNOACTIVATE);
	SetWindowPos(window, (exStyle & WS_EX_TOPMOST) ? HWND_TOPMOST : HWND_TOP, 0, 0, 0, 0,
	             SWP_NOACTIVATE | SWP_NOMOVE | SWP_NOSIZE);
	return window;
}

RECT inflated(RECT rect, int by) {
	InflateRect(&rect, by, by);
	return rect;
}

// `upper` is above `lower` in the z-order.
bool above(HWND upper, HWND lower) {
	for (HWND window = GetWindow(lower, GW_HWNDPREV); window; window = GetWindow(window, GW_HWNDPREV))
		if (window == upper)
			return true;
	return false;
}

}  // namespace

int runWindowProbe() {
	int failures = 0;
	auto check = [&](bool ok, const char* description, const BadgeVisibility* seen = nullptr) {
		printf("%s  %s", ok ? "PASS" : "FAIL", description);
		if (seen)
			printf("  [state=%s topmost=%d covered=%d%% by=%s]", seen->state.toUtf8().constData(),
			       seen->topmost ? 1 : 0, seen->coveredPercent, seen->coveredBy.toUtf8().constData());
		printf("\n");
		fflush(stdout);
		if (!ok)
			++failures;
	};

	WNDCLASSW windowClass{};
	windowClass.lpfnWndProc = probeProc;
	windowClass.hInstance = GetModuleHandleW(nullptr);
	windowClass.lpszClassName = kProbeClass;
	windowClass.hbrBackground = CreateSolidBrush(RGB(30, 90, 160));
	RegisterClassW(&windowClass);

	const HWND foreground = GetForegroundWindow();
	QStringList logged;
	Badge badge;
	badge.setEventLog([&logged](const QString& line) { logged << line; });
	const QRect area = QGuiApplication::primaryScreen()->availableGeometry();
	// setState re-aims the badge at the top centre; the probe's place is the
	// middle of the screen, away from a running counter's badge.
	auto show = [&](const CoreSummary& cores) {
		badge.setState({}, cores);
		badge.move(area.center() - QPoint(badge.width() / 2, badge.height() / 2));
		QApplication::processEvents();
	};
	const CoreSummary oneCpuBlock{true, 3, 16, 0};
	show(oneCpuBlock);
	const HWND own = badgeHandle(badge);
	BadgeVisibility seen = badge.visibility();
	check(seen.state == QLatin1String("visible") && seen.topmost && seen.exitCode() == 0,
	      "one CPU block alone shows a visible, topmost badge", &seen);
	const RECT rect = badgeRect(badge);
	const QPoint middle((rect.left + rect.right) / 2, (rect.top + rect.bottom) / 2);
	check(shownAt(&badge, middle), "the hover test sees the badge under its own middle");

	// --- an ordinary window on top of the ordinary band stays under the badge
	const HWND ordinary = testWindow(inflated(rect, 16), 0, L"probe ordinary");
	seen = badge.visibility();
	check(ordinary && seen.state == QLatin1String("visible") && above(own, ordinary),
	      "an ordinary window raised over the badge's place stays under a topmost badge", &seen);

	// --- cause 1: the badge leaves the topmost band. SetWindowPos documents
	// that a topmost window placed after a non-topmost one loses WS_EX_TOPMOST;
	// HWND_NOTOPMOST from anyone does the same. Then the ordinary window covers it.
	SetWindowPos(own, ordinary, 0, 0, 0, 0, SWP_NOACTIVATE | SWP_NOMOVE | SWP_NOSIZE);
	seen = badge.visibility();
	check(seen.state == QLatin1String("covered") && !seen.topmost && seen.exitCode() == 1
	          && seen.coveredBy.contains(QLatin1String("AgentCounterProbeWindow")),
	      "a badge that lost its topmost flag under an ordinary window is diagnosed covered, naming it",
	      &seen);
	check(!shownAt(&badge, middle), "the hover test does not see a covered badge under the cursor");
	logged.clear();
	badge.watchVisibility();
	seen = badge.visibility();
	check(seen.state == QLatin1String("visible") && seen.topmost && above(own, ordinary),
	      "the watchdog puts it back on top of the topmost band", &seen);
	check(logged.size() == 1 && logged.first().startsWith(QLatin1String("badge-covered topmost=0 raised=1 after=visible")),
	      logged.isEmpty() ? "the raise is logged (nothing logged)" : logged.first().toUtf8().constData());
	check(shownAt(&badge, middle), "and the hover test sees it again");
	check(GetForegroundWindow() == foreground, "the foreground window did not change");

	// --- cause 2: a NEWER topmost window over it (an "always on top"
	// terminal, a bring-to-front helper that set HWND_TOPMOST and never
	// cleared it). The badge keeps its flag and is covered all the same.
	const HWND topmost = testWindow(inflated(rect, 16), WS_EX_TOPMOST, L"probe topmost");
	seen = badge.visibility();
	check(topmost && seen.state == QLatin1String("covered") && seen.topmost
	          && seen.coveredBy.contains(QLatin1String("topmost=1")),
	      "a newer topmost window covers a badge that is still flagged topmost", &seen);
	logged.clear();
	badge.watchVisibility();
	seen = badge.visibility();
	check(seen.state == QLatin1String("visible") && above(own, topmost) && logged.size() == 1,
	      "the watchdog raises it above that window too, with one log line", &seen);
	check(GetForegroundWindow() == foreground, "the foreground window still did not change");
	DestroyWindow(topmost);

	// --- what must NOT raise: a translucent cover, a partial one
	HWND glass = testWindow(inflated(rect, 16), WS_EX_TOPMOST | WS_EX_LAYERED, L"probe translucent");
	SetLayeredWindowAttributes(glass, 0, 128, LWA_ALPHA);
	seen = badge.visibility();
	check(seen.state == QLatin1String("visible") && above(glass, own),
	      "a translucent window over the badge is not a cover", &seen);
	logged.clear();
	badge.watchVisibility();
	check(above(glass, own) && logged.isEmpty(), "and the watchdog leaves the order as it is");
	DestroyWindow(glass);

	RECT left = rect;
	left.right = (rect.left + rect.right) / 2;
	left.top -= 16;
	left.bottom += 16;
	left.left -= 16;
	const HWND half = testWindow(left, WS_EX_TOPMOST, L"probe partial");
	seen = badge.visibility();
	check(seen.state == QLatin1String("partly-covered") && seen.exitCode() == 3 && seen.coveredPercent > 0
	          && seen.coveredPercent < 100,
	      "a window over half of it is a partial cover, exit 3", &seen);
	logged.clear();
	badge.watchVisibility();
	check(above(half, own) && logged.size() == 1 && logged.first().startsWith(QLatin1String("badge-visibility state=partly-covered")),
	      "a partial cover is logged as a change and not raised over");
	const QPoint underHalf(rect.left + (rect.right - rect.left) / 4, middle.y());
	const QPoint besideHalf(rect.right - (rect.right - rect.left) / 4, middle.y());
	check(!shownAt(&badge, underHalf) && shownAt(&badge, besideHalf),
	      "the hover test sees the badge only where the window does not hide it");
	DestroyWindow(half);

	// --- the idle hide, and a show after it, against the ordinary window
	badge.setState({});
	QApplication::processEvents();
	seen = badge.visibility();
	check(seen.state == QLatin1String("idle") && seen.exitCode() == 0, "nothing to show: hidden, idle, exit 0",
	      &seen);
	SetWindowPos(ordinary, HWND_TOP, 0, 0, 0, 0, SWP_NOACTIVATE | SWP_NOMOVE | SWP_NOSIZE);
	show(oneCpuBlock);
	seen = badge.visibility();
	check(seen.state == QLatin1String("visible") && seen.topmost && above(own, ordinary),
	      "after the idle hide the badge shows again above the ordinary window, still topmost", &seen);
	badge.hide();
	seen = badge.visibility();
	check(seen.state == QLatin1String("not-shown") && seen.exitCode() == 1,
	      "a block to show but a hidden window is not-shown, exit 1", &seen);
	badge.setState({});

	DestroyWindow(ordinary);
	UnregisterClassW(kProbeClass, GetModuleHandleW(nullptr));
	DeleteObject(windowClass.hbrBackground);
	check(GetForegroundWindow() == foreground, "the user's foreground window is the same as at the start");
	return failures == 0 ? 0 : 1;
}

#else

int runWindowProbe() {
	printf("SKIP  the window probe reads the Windows z-order\n");
	return 0;
}

#endif
