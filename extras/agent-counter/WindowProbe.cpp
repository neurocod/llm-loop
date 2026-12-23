// ---------------------------------------------------------------------------
// The window probe: a real, shown Badge against test windows this process
// creates itself — ordinary, topmost, translucent, per-pixel layered, shaped
// and fullscreen ones. It never moves, raises or activates a window it did
// not create, and it checks that the foreground window (the user's) is the
// same at the end as at the start: every test window is shown without
// activation and is a WS_EX_NOACTIVATE tool window, so it can take no focus
// and gets no taskbar button. The badge is moved off its usual place (top
// centre) to a spot of the primary monitor that no other process's topmost
// window overlaps; with no such spot, or with the shell in a quiet state
// (the watchdog would rightly not raise), the probe says BUSY and exits 75.
// ---------------------------------------------------------------------------
#include "WindowProbe.h"

#include <QApplication>
#include <QScreen>
#include <cstdio>

#include "Badge.h"
#include "WindowCheck.h"

#ifdef Q_OS_WIN

#include <windows.h>
#include <dwmapi.h>

namespace {

constexpr wchar_t kProbeClass[] = L"AgentCounterProbeWindow";
constexpr int kBusyExit = 75;
constexpr int kMargin = 16;  // test covers reach this far past the badge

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

RECT inflated(RECT rect, int by) {
	InflateRect(&rect, by, by);
	return rect;
}

constexpr DWORD kTestStyle = WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE;

void showOnTop(HWND window, DWORD exStyle) {
	ShowWindow(window, SW_SHOWNOACTIVATE);
	SetWindowPos(window, (exStyle & WS_EX_TOPMOST) ? HWND_TOPMOST : HWND_TOP, 0, 0, 0, 0,
	             SWP_NOACTIVATE | SWP_NOMOVE | SWP_NOSIZE);
}

HWND create(const RECT& rect, DWORD exStyle, const wchar_t* title, DWORD style = WS_POPUP) {
	return CreateWindowExW(exStyle | kTestStyle, kProbeClass, title, style, rect.left, rect.top,
	                       rect.right - rect.left, rect.bottom - rect.top, nullptr, nullptr,
	                       GetModuleHandleW(nullptr), nullptr);
}

// A solid test window over `rect`, shown WITHOUT activation and put on top
// of its band (the topmost band for `exStyle` with WS_EX_TOPMOST).
HWND testWindow(const RECT& rect, DWORD exStyle, const wchar_t* title) {
	const HWND window = create(rect, exStyle, title);
	if (window)
		showOnTop(window, exStyle);
	return window;
}

// A topmost per-pixel layered window (UpdateLayeredWindow), every pixel
// fully opaque: solid on screen, yet GetLayeredWindowAttributes cannot say so.
// `extraStyle` WS_EX_TRANSPARENT lets the mouse through it. Null when it could
// not be painted: an unpainted window would prove nothing.
HWND unclearWindow(const RECT& rect, DWORD extraStyle = 0) {
	const HWND window = create(rect, WS_EX_TOPMOST | WS_EX_LAYERED | extraStyle, L"probe unclear");
	if (!window)
		return nullptr;
	const int width = rect.right - rect.left;
	const int height = rect.bottom - rect.top;
	BITMAPINFO info{};
	info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
	info.bmiHeader.biWidth = width;
	info.bmiHeader.biHeight = -height;
	info.bmiHeader.biPlanes = 1;
	info.bmiHeader.biBitCount = 32;
	info.bmiHeader.biCompression = BI_RGB;
	const HDC screen = GetDC(nullptr);
	const HDC memory = CreateCompatibleDC(screen);
	void* bits = nullptr;
	const HBITMAP bitmap = CreateDIBSection(memory, &info, DIB_RGB_COLORS, &bits, nullptr, 0);
	bool painted = false;
	if (bitmap && bits) {
		auto* pixels = static_cast<DWORD*>(bits);
		for (int i = 0; i < width * height; ++i)
			pixels[i] = 0xFF1E5AA0;  // premultiplied ARGB, alpha 255
		const HGDIOBJ old = SelectObject(memory, bitmap);
		POINT target{rect.left, rect.top};
		SIZE size{width, height};
		POINT source{0, 0};
		BLENDFUNCTION blend{AC_SRC_OVER, 0, 255, AC_SRC_ALPHA};
		painted = UpdateLayeredWindow(window, screen, &target, &size, memory, &source, 0, &blend, ULW_ALPHA);
		SelectObject(memory, old);
		DeleteObject(bitmap);
	}
	DeleteDC(memory);
	ReleaseDC(nullptr, screen);
	if (!painted) {
		DestroyWindow(window);
		return nullptr;
	}
	showOnTop(window, WS_EX_TOPMOST);
	return window;
}

// `upper` is above `lower` in the z-order.
bool above(HWND upper, HWND lower) {
	HWND window = GetWindow(lower, GW_HWNDPREV);
	for (int i = 0; window && i < kMaxZOrderWalk; ++i, window = GetWindow(window, GW_HWNDPREV))
		if (window == upper)
			return true;
	return false;
}

// A visible topmost window of ANOTHER process overlapping `rect`: the
// probe's covers would meet it, so that spot is not the probe's.
bool foreignTopmostAt(const RECT& rect) {
	const DWORD self = GetCurrentProcessId();
	HWND window = GetTopWindow(nullptr);
	for (int i = 0; window && i < kMaxZOrderWalk; ++i, window = GetWindow(window, GW_HWNDNEXT)) {
		if (!(GetWindowLongPtrW(window, GWL_EXSTYLE) & WS_EX_TOPMOST))
			break;  // the topmost band is the head of the list
		DWORD pid = 0;
		GetWindowThreadProcessId(window, &pid);
		RECT frame{};
		RECT overlap{};
		if (pid != self && IsWindowVisible(window) && GetWindowRect(window, &frame)
		    && IntersectRect(&overlap, &frame, &rect))
			return true;
	}
	return false;
}

}  // namespace

int runWindowProbe() {
	int failures = 0;
	auto check = [&](bool ok, const char* description, const BadgeVisibility* seen = nullptr) {
		printf("%s  %s", ok ? "PASS" : "FAIL", description);
		if (seen)
			printf("  [state=%s topmost=%d covered=%d%% fullscreen=%d quiet=%s by=%s unclear=%s]",
			       seen->state.toUtf8().constData(), seen->topmost ? 1 : 0, seen->coveredPercent,
			       seen->fullscreenCover ? 1 : 0, seen->quiet.toUtf8().constData(), seen->coveredBy.toUtf8().constData(),
			       seen->unclearCovers.join(QStringLiteral(", ")).toUtf8().constData());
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
	auto cleanUp = [&] {
		UnregisterClassW(kProbeClass, GetModuleHandleW(nullptr));
		DeleteObject(windowClass.hbrBackground);
	};

	const HWND foreground = GetForegroundWindow();
	QStringList logged;
	Badge badge;
	badge.setEventLog([&logged](const QString& line) { logged << line; });
	const QRect area = QGuiApplication::primaryScreen()->availableGeometry();
	QPoint spot;
	// setState re-aims the badge at the top centre; the probe puts it back.
	auto show = [&](const CoreSummary& cores) {
		badge.setState({}, cores);
		badge.move(spot - QPoint(badge.width() / 2, badge.height() / 2));
		QApplication::processEvents();
	};
	const CoreSummary oneCpuBlock{true, 3, 16, 0};
	bool free = false;
	for (const QPointF& fraction : {QPointF(0.5, 0.5), QPointF(0.25, 0.4), QPointF(0.75, 0.4),
	                                QPointF(0.25, 0.7), QPointF(0.75, 0.7), QPointF(0.5, 0.8)}) {
		spot = QPoint(area.x() + int(area.width() * fraction.x()), area.y() + int(area.height() * fraction.y()));
		show(oneCpuBlock);
		if (!foreignTopmostAt(inflated(badgeRect(badge), 2 * kMargin))) {
			free = true;
			break;
		}
	}
	const QString quiet = badge.visibility().quiet;
	if (!free || !quiet.isEmpty()) {
		badge.setState({});
		cleanUp();
		printf("BUSY  %s\n", !free ? "other processes' topmost windows overlap every probe spot"
		                           : qPrintable(QStringLiteral("the shell is in a quiet state (%1): no raise "
		                                                       "would happen")
		                                            .arg(quiet)));
		return kBusyExit;
	}

	const HWND own = badgeHandle(badge);
	BadgeVisibility seen = badge.visibility();
	check(seen.state == QLatin1String("visible") && seen.topmost && seen.exitCode() == 0,
	      "one CPU block alone shows a visible, topmost badge", &seen);
	const RECT rect = badgeRect(badge);
	const RECT around = inflated(rect, kMargin);
	const QPoint middle((rect.left + rect.right) / 2, (rect.top + rect.bottom) / 2);
	const QPoint leftQuarter(rect.left + (rect.right - rect.left) / 4, middle.y());
	const QPoint rightQuarter(rect.right - (rect.right - rect.left) / 4, middle.y());
	check(shownAt(&badge, middle), "the hover test sees the badge under its own middle");

	// --- an ordinary window on top of the ordinary band stays under the badge
	const HWND ordinary = testWindow(around, 0, L"probe ordinary");
	seen = badge.visibility();
	check(ordinary && seen.state == QLatin1String("visible") && above(own, ordinary),
	      "an ordinary window raised over the badge's place stays under a topmost badge", &seen);

	// --- out of the band with nothing over it yet: repaired all the same
	SetWindowPos(own, HWND_NOTOPMOST, 0, 0, 0, 0, SWP_NOACTIVATE | SWP_NOMOVE | SWP_NOSIZE);
	seen = badge.visibility();
	logged.clear();
	badge.watchVisibility();
	BadgeVisibility after = badge.visibility();
	check(!seen.topmost && after.topmost && logged.size() == 1
	          && logged.first().startsWith(QLatin1String("badge-left-band topmost=0 raised=1")),
	      "a badge that left the topmost band uncovered is put back in it", &after);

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
	const HWND topmost = testWindow(around, WS_EX_TOPMOST, L"probe topmost");
	seen = badge.visibility();
	check(topmost && seen.state == QLatin1String("covered") && seen.topmost
	          && seen.coveredBy.contains(QLatin1String("topmost=1")),
	      "a newer topmost window covers a badge that is still flagged topmost", &seen);
	logged.clear();
	badge.watchVisibility();
	seen = badge.visibility();
	check(seen.state == QLatin1String("visible") && above(own, topmost) && logged.size() == 1,
	      "the watchdog raises it above that window too, with one log line", &seen);

	// --- the same window takes the top back: retry up to the cap, then yield
	for (int attempt = 2; attempt <= Badge::kRaiseAttempts; ++attempt) {
		SetWindowPos(topmost, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOACTIVATE | SWP_NOMOVE | SWP_NOSIZE);
		logged.clear();
		badge.watchVisibility();
		check(above(own, topmost) && logged.size() == 1
		          && logged.first().contains(QStringLiteral("attempt=%1/%2").arg(attempt).arg(Badge::kRaiseAttempts)),
		      "a returning cover gets another logged raise within its budget");
	}
	SetWindowPos(topmost, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOACTIVATE | SWP_NOMOVE | SWP_NOSIZE);
	logged.clear();
	badge.watchVisibility();
	badge.watchVisibility();
	badge.watchVisibility();
	check(above(topmost, own) && logged.size() == 1
	          && logged.first().startsWith(QLatin1String("badge-visibility state=covered yielded")),
	      "after the retry budget, a returning cover stays above the badge and is logged once");
	check(GetForegroundWindow() == foreground, "the foreground window still did not change");
	DestroyWindow(topmost);
	badge.watchVisibility();

	// --- a cover that fills its monitor (a fullscreen game, video, slide
	// show): never raised over. Shown for one check only.
	MONITORINFO monitor{};
	monitor.cbSize = sizeof(monitor);
	GetMonitorInfoW(MonitorFromWindow(own, MONITOR_DEFAULTTONEAREST), &monitor);
	// Reproduce a maximized desktop window with an auto-hidden taskbar, even
	// on a desktop that reserves work area for its taskbar. The outer frame
	// must extend beyond the monitor by the DPI-scaled invisible border.
	const UINT dpi = GetDpiForWindow(own);
	const int frameMargin = GetSystemMetricsForDpi(SM_CXSIZEFRAME, dpi)
	                        + GetSystemMetricsForDpi(SM_CXPADDEDBORDER, dpi) + 1;
	const RECT maximizedBounds = inflated(monitor.rcMonitor, frameMargin);
	const HWND maximized = create(maximizedBounds, WS_EX_TOPMOST, L"probe maximized", WS_OVERLAPPEDWINDOW);
	showOnTop(maximized, WS_EX_TOPMOST);
	SetWindowLongPtrW(maximized, GWL_STYLE, GetWindowLongPtrW(maximized, GWL_STYLE) | WS_MAXIMIZE);
	SetWindowPos(maximized, HWND_TOPMOST, maximizedBounds.left, maximizedBounds.top,
	             maximizedBounds.right - maximizedBounds.left, maximizedBounds.bottom - maximizedBounds.top,
	             SWP_NOACTIVATE);
	RECT frame{}, onMonitor{};
	check(IsZoomed(maximized) && SUCCEEDED(DwmGetWindowAttribute(maximized, DWMWA_EXTENDED_FRAME_BOUNDS,
	                                                            &frame, sizeof(frame)))
	          && IntersectRect(&onMonitor, &frame, &monitor.rcMonitor) && EqualRect(&onMonitor, &monitor.rcMonitor),
	      "the captioned probe window is maximized and paints the entire monitor");
	seen = badge.visibility();
	logged.clear();
	badge.watchVisibility();
	check(seen.state == QLatin1String("covered") && !seen.fullscreenCover
	          && above(own, maximized) && logged.size() == 1,
	      "a maximized captioned cover allows the badge to rise above it", &seen);
	DestroyWindow(maximized);

	const HWND fullscreen = testWindow(monitor.rcMonitor, WS_EX_TOPMOST, L"probe fullscreen");
	seen = badge.visibility();
	logged.clear();
	badge.watchVisibility();
	const bool fullscreenAbove = above(fullscreen, own);
	DestroyWindow(fullscreen);
	check(seen.state == QLatin1String("covered") && seen.fullscreenCover && fullscreenAbove
	          && logged.size() == 1 && logged.first().contains(QLatin1String("held=")),
	      "a fullscreen cover is diagnosed and not raised over", &seen);
	{
		BadgeVisibility fullscreenOnly = seen;
		fullscreenOnly.quiet.clear();
		check(fullscreenOnly.raiseHeldBy() == QLatin1String("fullscreen"),
		      "a fullscreen cover holds the raise even when the shell accepts notifications");
		BadgeVisibility quietCovered;
		quietCovered.state = QStringLiteral("covered");
		quietCovered.quiet = QStringLiteral("presentation");
		BadgeVisibility plainCovered;
		plainCovered.state = QStringLiteral("covered");
		check(!quietCovered.raiseHeldBy().isEmpty() && plainCovered.raiseHeldBy().isEmpty(),
		      "a quiet shell state (presentation, fullscreen D3D, busy) holds the raise");
	}
	badge.watchVisibility();

	// --- what must NOT raise: translucent, unclear and partial covers
	HWND glass = testWindow(around, WS_EX_TOPMOST | WS_EX_LAYERED, L"probe translucent");
	SetLayeredWindowAttributes(glass, 0, 128, LWA_ALPHA);
	seen = badge.visibility();
	check(seen.state == QLatin1String("visible") && above(glass, own),
	      "a translucent window over the badge is not a cover", &seen);
	logged.clear();
	badge.watchVisibility();
	check(above(glass, own) && logged.isEmpty() && shownAt(&badge, middle),
	      "the watchdog leaves the order as it is, and the hover sees through it");
	DestroyWindow(glass);

	const HWND unclear = unclearWindow(around);
	seen = badge.visibility();
	check(unclear && seen.state == QLatin1String("visible")
	          && seen.unclearCovers.join(QString()).contains(QLatin1String("AgentCounterProbeWindow")),
	      "a per-pixel layered window over the badge is named as unclear, not counted as a cover", &seen);
	logged.clear();
	badge.watchVisibility();
	badge.watchVisibility();
	check(above(unclear, own) && logged.size() == 1
	          && logged.first().startsWith(QLatin1String("badge-unclear-cover"))
	          && logged.first().contains(QLatin1String("AgentCounterProbeWindow")),
	      "the watchdog does not raise over it and names it in the log once");
	check(!shownAt(&badge, middle), "the hover does not react under an unclear window");
	DestroyWindow(unclear);

	// Click-through covers. One known to be opaque still blocks the hover ...
	const HWND solid = testWindow(around, WS_EX_TOPMOST | WS_EX_LAYERED | WS_EX_TRANSPARENT, L"probe solid");
	SetLayeredWindowAttributes(solid, 0, 255, LWA_ALPHA);
	check(solid && above(solid, own) && !shownAt(&badge, middle),
	      "the hover does not react under an opaque window, though the mouse passes through it");
	// ... also from above an overlay the hover ignores: the walk goes up from
	// the badge, so it meets the overlay first ...
	const HWND between = unclearWindow(around, WS_EX_TRANSPARENT);
	showOnTop(solid, WS_EX_TOPMOST);
	check(between && above(solid, between) && above(between, own) && !shownAt(&badge, middle),
	      "an ignored overlay does not end the search: an opaque window above it still blocks the hover");
	DestroyWindow(between);
	DestroyWindow(solid);
	// ... and an unclear one alone, as a desktop-wide overlay is, does not.
	const HWND overlay = unclearWindow(around, WS_EX_TRANSPARENT);
	seen = badge.visibility();
	check(overlay && above(overlay, own)
	          && seen.unclearCovers.join(QString()).contains(QLatin1String("AgentCounterProbeWindow")),
	      "a click-through per-pixel overlay over the badge is still named as unclear", &seen);
	check(shownAt(&badge, middle), "the hover works under an unclear window the mouse passes through");
	DestroyWindow(overlay);

	// A window whose rectangle covers the whole badge but whose region
	// (SetWindowRgn) only its left half.
	const HWND shaped = create(around, WS_EX_TOPMOST, L"probe shaped");
	SetWindowRgn(shaped, CreateRectRgn(0, 0, kMargin + (rect.right - rect.left) / 2, around.bottom - around.top),
	             TRUE);
	showOnTop(shaped, WS_EX_TOPMOST);
	seen = badge.visibility();
	check(seen.state == QLatin1String("partly-covered") && seen.exitCode() == 3 && seen.coveredPercent > 0
	          && seen.coveredPercent < 100,
	      "a shaped window over half of it is a partial cover, exit 3", &seen);
	logged.clear();
	badge.watchVisibility();
	check(above(shaped, own) && logged.size() == 1
	          && logged.first().startsWith(QLatin1String("badge-visibility state=partly-covered")),
	      "a partial cover is logged as a change and not raised over");
	check(!shownAt(&badge, leftQuarter) && shownAt(&badge, rightQuarter),
	      "the hover test sees the badge only where the shaped window does not paint");
	DestroyWindow(shaped);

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
	cleanUp();
	check(GetForegroundWindow() == foreground, "the user's foreground window is the same as at the start");
	return failures == 0 ? 0 : 1;
}

#else

int runWindowProbe() {
	printf("SKIP  the window probe reads the Windows z-order\n");
	return 0;
}

#endif
