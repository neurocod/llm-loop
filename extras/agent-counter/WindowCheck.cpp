#include "WindowCheck.h"

#include <QCursor>
#include <QJsonArray>
#include <QRegion>

#ifdef Q_OS_WIN
#include <windows.h>
#include <dwmapi.h>
#include <shellapi.h>

#include <vector>
#endif

int BadgeVisibility::exitCode() const {
	if (ok())
		return 0;
	if (state == QLatin1String("partly-covered"))
		return 3;
	return state == QLatin1String("session-inactive") ? 4 : 1;
}

QString BadgeVisibility::raiseHeldBy() const {
	if (!quiet.isEmpty())
		return QStringLiteral("quiet:") + quiet;
	if (fullscreenCover)
		return QStringLiteral("fullscreen");
	return {};
}

QJsonObject BadgeVisibility::toJson() const {
	return {{QStringLiteral("state"), state},
	        {QStringLiteral("reason"), reason},
	        {QStringLiteral("needed"), needed},
	        {QStringLiteral("topmost"), topmost},
	        {QStringLiteral("covered_by"), coveredBy},
	        {QStringLiteral("covered_percent"), coveredPercent},
	        {QStringLiteral("fullscreen_cover"), fullscreenCover},
	        {QStringLiteral("quiet"), quiet},
	        {QStringLiteral("unclear_covers"), QJsonArray::fromStringList(unclearCovers)}};
}

BadgeVisibility BadgeVisibility::fromJson(const QJsonObject& json) {
	BadgeVisibility out;
	out.state = json.value(QStringLiteral("state")).toString();
	out.reason = json.value(QStringLiteral("reason")).toString();
	out.needed = json.value(QStringLiteral("needed")).toBool();
	out.topmost = json.value(QStringLiteral("topmost")).toBool();
	out.coveredBy = json.value(QStringLiteral("covered_by")).toString();
	out.coveredPercent = json.value(QStringLiteral("covered_percent")).toInt();
	out.fullscreenCover = json.value(QStringLiteral("fullscreen_cover")).toBool();
	out.quiet = json.value(QStringLiteral("quiet")).toString();
	for (const QJsonValue& value : json.value(QStringLiteral("unclear_covers")).toArray())
		out.unclearCovers << value.toString();
	return out;
}

#ifdef Q_OS_WIN

namespace {

HWND handleOf(const QWidget* window) {
	return window ? reinterpret_cast<HWND>(window->internalWinId()) : nullptr;
}

bool cloaked(HWND window) {
	DWORD value = 0;
	return SUCCEEDED(DwmGetWindowAttribute(window, DWMWA_CLOAKED, &value, sizeof(value))) && value != 0;
}

QRect fromRect(const RECT& rect) {
	return QRect(QPoint(rect.left, rect.top), QPoint(rect.right - 1, rect.bottom - 1));
}

QRect windowRect(HWND window) {
	RECT rect{};
	GetWindowRect(window, &rect);
	return fromRect(rect);
}

// What the window paints, not its input frame: a maximized window's
// GetWindowRect reaches 7 px past the monitor on every side (the invisible
// resize border), which would "cover" a badge sitting at the monitor's top
// edge from outside its own picture. A shaped window (SetWindowRgn) paints
// only its region.
QRegion paintedRegion(HWND window) {
	RECT frame{};
	if (FAILED(DwmGetWindowAttribute(window, DWMWA_EXTENDED_FRAME_BOUNDS, &frame, sizeof(frame))))
		GetWindowRect(window, &frame);
	QRegion painted(fromRect(frame));
	const HRGN shape = CreateRectRgn(0, 0, 0, 0);
	const int kind = GetWindowRgn(window, shape);
	if (kind == SIMPLEREGION || kind == COMPLEXREGION) {
		// The region is relative to the window rectangle's top left.
		const QPoint origin = windowRect(window).topLeft();
		const DWORD size = GetRegionData(shape, 0, nullptr);
		std::vector<char> buffer(size);
		auto* data = reinterpret_cast<RGNDATA*>(buffer.data());
		QRegion region;
		if (size && GetRegionData(shape, size, data)) {
			const RECT* rects = reinterpret_cast<const RECT*>(data->Buffer);
			for (DWORD i = 0; i < data->rdh.nCount; ++i)
				region += fromRect(rects[i]).translated(origin);
		}
		painted &= region;
	}
	DeleteObject(shape);
	return painted;
}

enum class Paint { Opaque, Translucent, Unclear };

// A layered window may let the badge show through: constant alpha below 255
// or a colour key is translucent. Per-pixel alpha (UpdateLayeredWindow) is
// UNCLEAR: GetLayeredWindowAttributes cannot read it, and such windows range
// from the full-screen click-through overlays of GPU and capture tools to
// solid-looking frameless apps (Qt's WA_TranslucentBackground, Electron).
// Any other window is taken as opaque.
Paint paintOf(HWND window) {
	if (!(GetWindowLongPtrW(window, GWL_EXSTYLE) & WS_EX_LAYERED))
		return Paint::Opaque;
	COLORREF key = 0;
	BYTE alpha = 255;
	DWORD flags = 0;
	if (!GetLayeredWindowAttributes(window, &key, &alpha, &flags))
		return Paint::Unclear;
	return (flags & LWA_COLORKEY) || ((flags & LWA_ALPHA) && alpha < 255) ? Paint::Translucent : Paint::Opaque;
}

// The mouse goes to whatever is under this window, wherever it is: a LAYERED
// one with WS_EX_TRANSPARENT (on others that style is about paint order only).
// Without the style a layered window still passes the mouse where its pixels
// have alpha 0; that is not read here.
bool clickThrough(HWND window) {
	constexpr LONG_PTR kBoth = WS_EX_LAYERED | WS_EX_TRANSPARENT;
	return (GetWindowLongPtrW(window, GWL_EXSTYLE) & kBoth) == kBoth;
}

// The predicate a window must pass to be seen at all: the badge's own, and
// every candidate cover's.
bool onScreen(HWND window) {
	return IsWindowVisible(window) && !IsIconic(window) && !cloaked(window);
}

bool topmost(HWND window) {
	return (GetWindowLongPtrW(window, GWL_EXSTYLE) & WS_EX_TOPMOST) != 0;
}

bool fillsMonitor(HWND window) {
	// With an auto-hidden taskbar, a maximized Explorer window can paint the
	// entire monitor. Its standard caption still distinguishes it from a
	// fullscreen window, which can also carry WS_MAXIMIZE without a caption.
	if (IsZoomed(window) && (GetWindowLongPtrW(window, GWL_STYLE) & WS_CAPTION) == WS_CAPTION)
		return false;
	MONITORINFO monitor{};
	monitor.cbSize = sizeof(monitor);
	if (!GetMonitorInfoW(MonitorFromWindow(window, MONITOR_DEFAULTTONEAREST), &monitor))
		return false;
	const QRect screen = fromRect(monitor.rcMonitor);
	return (QRegion(screen) - paintedRegion(window)).isEmpty();
}

QString describe(HWND window, bool withTopmost) {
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
	QString out = QStringLiteral("%1 [%2]").arg(exe, QString::fromWCharArray(className));
	if (withTopmost)
		out += QStringLiteral(" topmost=%1").arg(topmost(window) ? 1 : 0);
	return out;
}

qint64 area(const QRegion& region) {
	qint64 total = 0;
	for (const QRect& rect : region)
		total += qint64(rect.width()) * rect.height();
	return total;
}

BOOL CALLBACK addMonitor(HMONITOR, HDC, LPRECT rect, LPARAM all) {
	*reinterpret_cast<QRegion*>(all) += fromRect(*rect);
	return TRUE;
}

// Locked, or a secure desktop / screen saver holds the input: the input
// desktop of an unlocked interactive session is "Default".
bool sessionActive() {
	const HDESK desktop = OpenInputDesktop(0, FALSE, DESKTOP_READOBJECTS);
	if (!desktop)
		return false;
	wchar_t name[64] = {};
	DWORD size = 0;
	const bool ok = GetUserObjectInformationW(desktop, UOI_NAME, name, sizeof(name), &size)
	                && _wcsicmp(name, L"Default") == 0;
	CloseDesktop(desktop);
	return ok;
}

// SHQueryUserNotificationState, "" when it accepts notifications; "away"
// for QUNS_NOT_PRESENT (locked, screen saver, another user).
QString quietState() {
	QUERY_USER_NOTIFICATION_STATE state = QUNS_ACCEPTS_NOTIFICATIONS;
	if (FAILED(SHQueryUserNotificationState(&state)))
		return {};
	switch (state) {
	case QUNS_ACCEPTS_NOTIFICATIONS: return {};
	case QUNS_NOT_PRESENT: return QStringLiteral("away");
	case QUNS_BUSY: return QStringLiteral("busy");
	case QUNS_RUNNING_D3D_FULL_SCREEN: return QStringLiteral("d3d-fullscreen");
	case QUNS_PRESENTATION_MODE: return QStringLiteral("presentation");
	case QUNS_QUIET_TIME: return QStringLiteral("quiet-time");
	case QUNS_APP: return QStringLiteral("app");
	}
	return QStringLiteral("state-%1").arg(static_cast<int>(state));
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
	out.quiet = quietState();
	if (!sessionActive() || out.quiet == QLatin1String("away")) {
		out.state = QStringLiteral("session-inactive");
		out.reason = QStringLiteral("the session is locked or another desktop has the input; nobody can look");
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
	QRegion monitors;
	EnumDisplayMonitors(nullptr, nullptr, addMonitor, reinterpret_cast<LPARAM>(&monitors));
	if (!(QRegion(rect) - monitors).isEmpty()) {
		out.state = QStringLiteral("off-screen");
		out.reason = QStringLiteral("the badge at %1,%2 %3x%4 is not wholly on the monitors")
		                 .arg(rect.x()).arg(rect.y()).arg(rect.width()).arg(rect.height());
		return out;
	}
	QRegion covered;
	HWND above = GetWindow(badge, GW_HWNDPREV);
	for (int i = 0; above && i < kMaxZOrderWalk; ++i, above = GetWindow(above, GW_HWNDPREV)) {
		// Cheapest first: the rectangle before any DWM call.
		if (!IsWindowVisible(above) || !windowRect(above).intersects(rect) || !onScreen(above))
			continue;
		const Paint paint = paintOf(above);
		if (paint == Paint::Translucent)
			continue;
		const QRegion painted = paintedRegion(above) & rect;
		if (painted.isEmpty())
			continue;
		if (paint == Paint::Unclear) {
			out.unclearCovers << describe(above, false);
			continue;
		}
		if (out.coveredBy.isEmpty()) {
			out.coveredBy = describe(above, true);
			out.coverId = reinterpret_cast<quintptr>(above);
		}
		out.fullscreenCover = out.fullscreenCover || fillsMonitor(above);
		covered += painted;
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
	if (!out.unclearCovers.isEmpty())
		out.reason += QStringLiteral("; per-pixel layered windows over it, opacity unknown: ")
		              + out.unclearCovers.join(QStringLiteral(", "));
	if (!out.raiseHeldBy().isEmpty())
		out.reason += QStringLiteral("; no raise now (%1)").arg(out.raiseHeldBy());
	return out;
}

bool raiseTopmost(const QWidget* window) {
	const HWND badge = handleOf(window);
	return badge
	       && SetWindowPos(badge, HWND_TOPMOST, 0, 0, 0, 0,
	                       SWP_NOACTIVATE | SWP_NOMOVE | SWP_NOSIZE | SWP_NOOWNERZORDER);
}

bool shownAt(const QWidget* window, const QPoint& physical) {
	const HWND own = handleOf(window);
	if (!own || !windowRect(own).contains(physical) || !onScreen(own))
		return false;
	HWND above = GetWindow(own, GW_HWNDPREV);
	for (int i = 0; above && i < kMaxZOrderWalk; ++i, above = GetWindow(above, GW_HWNDPREV)) {
		// The rectangle first: the DWM calls only for the few windows at the point.
		if (!IsWindowVisible(above) || !windowRect(above).contains(physical) || !onScreen(above))
			continue;
		const Paint paint = paintOf(above);
		// An unclear window may be solid where the cursor is: no hover there.
		// Unless it is click-through: that is an overlay, usually see-through,
		// and one that stays over the whole screen (the Windows handwriting
		// canvas of TabTip.exe) would switch the hover off for good. The price,
		// accepted: under a click-through overlay that IS solid there the popup
		// opens for a badge nobody sees.
		if (paint == Paint::Translucent || (paint == Paint::Unclear && clickThrough(above)))
			continue;
		if (paintedRegion(above).contains(physical))
			return false;
	}
	return true;
}

std::optional<QPoint> physicalCursor() {
	POINT point{};
	if (!GetCursorPos(&point))
		return std::nullopt;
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

std::optional<QPoint> physicalCursor() {
	return QCursor::pos();
}

#endif
