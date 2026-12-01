// ---------------------------------------------------------------------------
// Whether the badge can actually be SEEN: shown, not minimized or cloaked, on
// a monitor, and not covered by an opaque window above it in the z-order —
// and the one repair the counter is allowed, re-asserting its topmost place
// without activating it (`raiseTopmost`).
//
// Read by `--check-visible` (through the running counter, op `visibility`),
// by the badge's own watchdog (Badge::watchVisibility) and by the hover poll,
// which must not react to a cursor over a badge that some window hides.
// Windows only; elsewhere every check reports a visible badge.
// ---------------------------------------------------------------------------
#pragma once

#include <QJsonObject>
#include <QPoint>
#include <QString>
#include <QWidget>

struct BadgeVisibility {
	// "idle"            nothing to show and the window is hidden — as it should be;
	// "visible"         shown, and no opaque window above covers any of it
	//                   (a translucent one may: the badge still shows through);
	// "partly-covered"  shown, opaque windows above cover part of it;
	// "covered"         opaque windows above cover all of it;
	// "not-shown"       a block should show but the window is hidden;
	// "shown-while-idle" nothing to show, yet the window is visible;
	// "minimized", "cloaked" (DWM hides it: another virtual desktop, a shell
	// mode), "off-screen" (not wholly on one monitor), "no-window".
	QString state;
	QString reason;          // one sentence for a human
	bool needed = false;     // at least one agent or CPU block should show
	bool topmost = false;    // WS_EX_TOPMOST at the time of the check
	QString coveredBy;       // the first opaque window above it: "exe [class] topmost=0|1"
	int coveredPercent = 0;  // of the badge's area, by opaque windows above it

	bool ok() const { return state == QLatin1String("idle") || state == QLatin1String("visible"); }
	// `--check-visible`'s exit code: 0 visible or idle, 3 partly covered,
	// 1 any other state (the badge cannot be seen though it should, or the
	// reverse). 2 is the client's own: no counter, or no usable answer.
	int exitCode() const;
	QJsonObject toJson() const;
	static BadgeVisibility fromJson(const QJsonObject& json);
};

// The check itself, on `window` (a shown or hidden top-level), `needed` =
// whether at least one block should show. Never changes the z-order.
BadgeVisibility checkVisibility(const QWidget* window, bool needed);

// SetWindowPos(HWND_TOPMOST) with SWP_NOACTIVATE: back to the top of the
// topmost band, focus untouched. False if the call failed.
bool raiseTopmost(const QWidget* window);

// Whether `window` is what one sees at `physical` (device pixels, the
// coordinates of GetCursorPos): inside its rectangle, and no opaque window
// above it contains the point. False for a hidden window.
bool shownAt(const QWidget* window, const QPoint& physical);
// The cursor, in the device pixels `shownAt` takes.
QPoint physicalCursor();
