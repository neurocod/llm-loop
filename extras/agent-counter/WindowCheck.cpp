#include "WindowCheck.h"

#include <QCursor>
#include <QRegion>

#ifdef Q_OS_WIN
#include <windows.h>
#include <dwmapi.h>
#endif

int BadgeVisibility::exitCode() const {
	if (ok())
		return 0;
	return state == QLatin1String("partly-covered") ? 3 : 1;
}

QJsonObject BadgeVisibility::toJson() const {
	return {{QStringLiteral("state"), state},
	        {QStringLiteral("reason"), reason},
	        {QStringLiteral("needed"), needed},
	        {QStringLiteral("topmost"), topmost},
	        {QStringLiteral("covered_by"), coveredBy},
	        {QStringLiteral("covered_percent"), coveredPercent}};
}

BadgeVisibility BadgeVisibility::fromJson(const QJsonObject& json) {
	BadgeVisibility out;
	out.state = json.value(QStringLiteral("state")).toString();
	out.reason = json.value(QStringLiteral("reason")).toString();
	out.needed = json.value(QStringLiteral("needed")).toBool();
	out.topmost = json.value(QStringLiteral("topmost")).toBool();
	out.coveredBy = json.value(QStringLiteral("covered_by")).toString();
	out.coveredPercent = json.value(QStringLiteral("covered_percent")).toInt();
	return out;
}

#ifdef Q_OS_WIN

namespace {

// The z-order walk's bound: a desktop has a few hundred top-level windows;
// the bound only guards against a list that changes under the walk.
constexpr int kMaxWindowsAbove = 4096;

HWND handleOf(const QWidget* window) {
	return window ? reinterpret_cast<HWND>(window->internalWinId()) : nullptr;
}

bool cloaked(HWND window) {
	DWORD value = 0;
	return SUCCEEDED(DwmGetWindowAttribute(window, DWMWA_CLOAKED, &value, sizeof(value))) && value != 0;
}

// What the window paints, not its input frame: a maximized window's
// GetWindowRect reaches 7 px past the monitor on every side (the invisible
// resize border), which would "cover" a badge sitting at the monitor's top
// edge from outside its own picture.
QRect visibleFrame(HWND window) {
	RECT rect{};
	if (FAILED(DwmGetWindowAttribute(window, DWMWA_EXTENDED_FRAME_BOUNDS, &rect, sizeof(rect))))
		GetWindowRect(window, &rect);
	return QRect(QPoint(rect.left, rect.top), QPoint(rect.right - 1, rect.bottom - 1));
}

QRect windowRect(HWND window) {
	RECT rect{};
	GetWindowRect(window, &rect);
	return QRect(QPoint(rect.left, rect.top), QPoint(rect.right - 1, rect.bottom - 1));
}

// A layered window the badge may show through: constant alpha below 255, a
// colour key, or per-pixel alpha (UpdateLayeredWindow, which
// GetLayeredWindowAttributes cannot read) — the full-screen click-through
// overlays of GPU and capture tools are of this last kind and must not count
// as a cover. Any other visible window is taken as opaque.
bool translucent(HWND window) {
	if (!(GetWindowLongPtrW(window, GWL_EXSTYLE) & WS_EX_LAYERED))
		return false;
	COLORREF key = 0;
	BYTE alpha = 255;
	DWORD flags = 0;
	if (!GetLayeredWindowAttributes(window, &key, &alpha, &flags))
		return true;
	return (flags & LWA_COLORKEY) || ((flags & LWA_ALPHA) && alpha < 255);
}

// A window above the badge that hides what is under it.
bool opaqueCover(HWND window) {
	return IsWindowVisible(window) && !IsIconic(window) && !cloaked(window) && !translucent(window);
}

bool topmost(HWND window) {
	return (GetWindowLongPtrW(window, GWL_EXSTYLE) & WS_EX_TOPMOST) != 0;
}

QString describe(HWND window) {
	DWORD pid = 0;
	GetWindowThreadProcessId(window, &pid);
	QString exe = QStringLiteral("pid %1").arg(pid);
	if (HANDLE process = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid)) {
		wchar_t path[MAX_PATH];
		DWORD size = MAX_PATH;
		if (QueryFullProcessImageNameW(process, 0, path, &size))
			exe = QString::fromWCharArray(path, static_cast<int>(size)).section(QLatin1Char('\\'), -1);
		CloseHandle(process);
	}
	wchar_t className[128] = {};
	GetClassNameW(window, className, 128);
	return QStringLiteral("%1 [%2] topmost=%3")
	    .arg(exe, QString::fromWCharArray(className))
	    .arg(topmost(window) ? 1 : 0);
}

qint64 area(const QRegion& region) {
	qint64 total = 0;
	for (const QRect& rect : region)
		total += qint64(rect.width()) * rect.height();
	return total;
}

}  // namespace

BadgeVisibility checkVisibility(const QWidget* window, bool needed) {
	BadgeVisibility out;
	out.needed = needed;
	const HWND badge = handleOf(window);
	const bool shown = badge && IsWindowVisible(badge);
	out.topmost = badge && topmost(badge);
	if (!needed) {
		out.state = shown ? QStringLiteral("shown-while-idle") : QStringLiteral("idle");
		out.reason = shown ? QStringLiteral("no agent or CPU block to show, yet the badge is on screen")
		                   : QStringLiteral("no agent or CPU block to show; the badge is hidden");
		return out;
	}
	if (!badge) {
		out.state = QStringLiteral("no-window");
		out.reason = QStringLiteral("a block should show, but the badge has no native window");
		return out;
	}
	if (!shown) {
		out.state = QStringLiteral("not-shown");
		out.reason = QStringLiteral("a block should show, but the badge window is hidden");
		return out;
	}
	if (IsIconic(badge)) {
		out.state = QStringLiteral("minimized");
		out.reason = QStringLiteral("the badge window is minimized");
		return out;
	}
	if (cloaked(badge)) {
		out.state = QStringLiteral("cloaked");
		out.reason = QStringLiteral("DWM cloaks the badge (another virtual desktop or a shell mode)");
		return out;
	}
	const QRect rect = windowRect(badge);
	const RECT native{rect.left(), rect.top(), rect.right() + 1, rect.bottom() + 1};
	MONITORINFO monitor{};
	monitor.cbSize = sizeof(monitor);
	const HMONITOR on = MonitorFromRect(&native, MONITOR_DEFAULTTONULL);
	if (!on || !GetMonitorInfoW(on, &monitor)
	    || !QRect(QPoint(monitor.rcMonitor.left, monitor.rcMonitor.top),
	              QPoint(monitor.rcMonitor.right - 1, monitor.rcMonitor.bottom - 1))
	            .contains(rect)) {
		out.state = QStringLiteral("off-screen");
		out.reason = QStringLiteral("the badge at %1,%2 %3x%4 is not wholly on one monitor")
		                 .arg(rect.x()).arg(rect.y()).arg(rect.width()).arg(rect.height());
		return out;
	}
	QRegion covered;
	HWND above = GetWindow(badge, GW_HWNDPREV);
	for (int i = 0; above && i < kMaxWindowsAbove; ++i, above = GetWindow(above, GW_HWNDPREV)) {
		if (!opaqueCover(above))
			continue;
		const QRect overlap = visibleFrame(above) & rect;
		if (overlap.isEmpty())
			continue;
		if (out.coveredBy.isEmpty())
			out.coveredBy = describe(above);
		covered += overlap;
	}
	const qint64 whole = qint64(rect.width()) * rect.height();
	out.coveredPercent = whole > 0 ? static_cast<int>(100 * area(covered) / whole) : 0;
	if (covered.isEmpty()) {
		out.state = QStringLiteral("visible");
		out.reason = QStringLiteral("the badge is on screen and nothing opaque is above it");
	} else if (area(covered) == whole) {  // not QRegion::contains: that answers "overlaps"
		out.state = QStringLiteral("covered");
		out.reason = QStringLiteral("opaque windows above the badge hide all of it (first: %1)").arg(out.coveredBy);
	} else {
		out.state = QStringLiteral("partly-covered");
		out.reason = QStringLiteral("opaque windows above the badge hide %1%% of it (first: %2)")
		                 .arg(out.coveredPercent)
		                 .arg(out.coveredBy);
	}
	return out;
}

bool raiseTopmost(const QWidget* window) {
	const HWND badge = handleOf(window);
	return badge
	       && SetWindowPos(badge, HWND_TOPMOST, 0, 0, 0, 0,
	                       SWP_NOACTIVATE | SWP_NOMOVE | SWP_NOSIZE | SWP_NOOWNERZORDER);
}

bool shownAt(const QWidget* window, const QPoint& physical) {
	const HWND badge = handleOf(window);
	if (!badge || !IsWindowVisible(badge) || !windowRect(badge).contains(physical))
		return false;
	HWND above = GetWindow(badge, GW_HWNDPREV);
	for (int i = 0; above && i < kMaxWindowsAbove; ++i, above = GetWindow(above, GW_HWNDPREV))
		if (opaqueCover(above) && visibleFrame(above).contains(physical))
			return false;
	return true;
}

QPoint physicalCursor() {
	POINT point{};
	GetCursorPos(&point);
	return QPoint(point.x, point.y);
}

#else

BadgeVisibility checkVisibility(const QWidget* window, bool needed) {
	BadgeVisibility out;
	out.needed = needed;
	const bool shown = window && window->isVisible();
	out.state = needed ? (shown ? QStringLiteral("visible") : QStringLiteral("not-shown"))
	                   : (shown ? QStringLiteral("shown-while-idle") : QStringLiteral("idle"));
	out.reason = QStringLiteral("only the window's own visibility is checked on this platform");
	return out;
}

bool raiseTopmost(const QWidget* window) {
	if (window)
		const_cast<QWidget*>(window)->raise();
	return window != nullptr;
}

bool shownAt(const QWidget* window, const QPoint& physical) {
	return window && window->isVisible() && window->geometry().contains(physical);
}

QPoint physicalCursor() {
	return QCursor::pos();
}

#endif
