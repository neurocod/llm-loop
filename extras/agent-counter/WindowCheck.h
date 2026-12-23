// ---------------------------------------------------------------------------
// Whether the badge can actually be SEEN: shown, not minimized or cloaked, on
// the monitors, and not covered by an opaque window above it in the z-order —
// and the repair the counter can attempt, re-asserting its topmost place
// without activating it (`raiseTopmost`).
//
// Read by `--check-visible` (through the running counter, op `visibility`),
// by the badge's own watchdog (Badge::watchVisibility) and by the hover poll,
// which must not react to a cursor over a badge that some window hides, as
// far as `shownAt` can tell.
// Windows only; elsewhere the checks know the window's own visibility alone.
// ---------------------------------------------------------------------------
#pragma once

#include <QJsonObject>
#include <QPoint>
#include <QString>
#include <QStringList>
#include <QWidget>

#include <optional>

// The z-order walks' bound: a desktop has a few hundred top-level windows;
// the bound only guards against a list that changes under the walk.
constexpr int kMaxZOrderWalk = 4096;

struct BadgeVisibility {
	// "idle"            nothing to show and the window is hidden — as it should be;
	// "visible"         shown, and no opaque window above covers any of it
	//                   (a translucent one may: the badge still shows through);
	// "partly-covered"  shown, opaque windows above cover part of it;
	// "covered"         opaque windows above cover all of it;
	// "not-shown"       a block should show but the window is hidden;
	// "shown-while-idle" nothing to show, yet the window is visible;
	// "session-inactive" the session is locked, or another desktop (secure
	//                   desktop, screen saver) has the input: nobody can look;
	// "minimized", "cloaked" (DWM hides it: another virtual desktop, a shell
	// mode), "off-screen" (not wholly on the monitors), "no-window".
	QString state;
	QString reason;          // one sentence for a human
	bool needed = false;     // at least one agent or CPU block should show
	bool topmost = false;    // WS_EX_TOPMOST at the time of the check
	QString coveredBy;       // the first opaque window above it: "exe [class] topmost=0|1"
	quintptr coverId = 0;    // that window's handle, for the watchdog's retry budget
	int coveredPercent = 0;  // of the badge's area, by opaque windows above it
	// An opaque fullscreen cover such as a game, video, slide show, Win+Tab,
	// or capture overlay. See fillsMonitor for the desktop-window exception.
	bool fullscreenCover = false;
	// SHQueryUserNotificationState when it is not "accepts notifications"
	// ("busy", "d3d-fullscreen", "presentation", "quiet-time", "app"); empty
	// otherwise. The shell's own rule for when a pop-up is unwelcome: the
	// watchdog does not raise then.
	QString quiet;
	// Per-pixel layered windows above it that overlap it ("exe [class]"):
	// GetLayeredWindowAttributes cannot say how much they paint (Qt's
	// translucent background, frameless Electron windows), so they decide no
	// raise, block the hover where they are unless they are click-through
	// (WS_EX_TRANSPARENT), and are logged by name.
	QStringList unclearCovers;

	bool ok() const { return state == QLatin1String("idle") || state == QLatin1String("visible"); }
	// `--check-visible`'s exit code: 0 visible or idle, 3 partly covered,
	// 4 session inactive, 1 any other state (the badge cannot be seen though
	// it should, or the reverse). 2 is the client's own: no counter, or no
	// usable answer.
	int exitCode() const;
	// Why the watchdog must not raise now (quiet shell state, a fullscreen
	// cover); empty = it may.
	QString raiseHeldBy() const;
	QJsonObject toJson() const;
	static BadgeVisibility fromJson(const QJsonObject& json);
};

// The check itself, on `window` (a shown or hidden top-level), `needed` =
// whether at least one block should show. Never changes the z-order.
BadgeVisibility checkVisibility(const QWidget* window, bool needed);

// SetWindowPos(HWND_TOPMOST) with SWP_NOACTIVATE: back to the top of the
// topmost band, focus untouched. False if the call failed.
bool raiseTopmost(const QWidget* window);

// Whether `window` is taken to be what one sees at `physical` (device pixels,
// the coordinates of GetCursorPos): shown, not minimized or cloaked, inside its
// rectangle, and no window above it paints the point — an opaque one, or an
// unclear one that is not click-through (WS_EX_TRANSPARENT).
bool shownAt(const QWidget* window, const QPoint& physical);
// The cursor, in the device pixels `shownAt` takes; none when it cannot be
// read (a secure desktop has the input).
std::optional<QPoint> physicalCursor();
