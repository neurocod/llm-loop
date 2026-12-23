// ---------------------------------------------------------------------------
// One icon + count block per running provider, at the top centre of the screen;
// the provider's weekly-limit figure joins the count as a second line.
// The window is translucent, click-through and hidden while no agents run;
// a cursor resting on it opens the broker's table beside it (RunsPopup).
// ---------------------------------------------------------------------------
#pragma once

#include <QElapsedTimer>
#include <QFont>
#include <QHash>
#include <QPixmap>
#include <QSet>
#include <QTimer>
#include <QWidget>

#include <functional>

#include "Registry.h"
#include "WindowCheck.h"

// A provider block shows its weekly figure under the count WHENEVER the
// provider reported one — no threshold (user decision 2026-11-06, replacing
// the first "below 25 %"). A block without a figure keeps the one-line look.
bool showsWeekLeft(const AgentGroup& group);

// The weekly line as each provider's own site states it (user, 2026-11-06):
// Codex counts the REMAINDER down ("↓76%"), Claude counts USE up
// ("↑24%" = 100 − remainder). The wire carries the remainder for both
// (`week_left`); an untyped sender gets the bare remainder, no arrow.
QString weekFigureText(const QString& agentType, int weekLeft);

// The cores block's count column: "leased/total".
QString coresText(const CoreSummary& cores);

// When the hover popup is open, from the polled cursor alone: the badge is
// click-through (WindowTransparentForInput), so it gets no enter/leave events
// and the cursor's position is read on a timer instead. "Over the badge" is
// what one SEES under the cursor as far as `shownAt` can tell, not its
// rectangle: a badge that an opaque window hides does not open its popup.
// Opens once the
// cursor has stayed over the badge kOpenMs — a pass across the top of the
// screen to a tab or a title bar must not flash a window; stays open while
// the cursor is over the badge or the popup; closes the moment it is over
// neither.
struct HoverTracker {
	static constexpr qint64 kOpenMs = 500;
	qint64 enteredMs = -1;  // when the cursor came over the badge; < 0 = not over it
	bool open = false;
	// One poll; returns `open`.
	bool step(bool overBadge, bool overPopup, qint64 nowMs);
};

// Where the popup goes: centred under the badge and touching it, inside
// `screen` (shifted left/right to fit; above the badge when there is no room
// below, which only a badge on a short screen's bottom edge would need).
QRect popupGeometry(const QRect& badge, const QSize& popup, const QRect& screen);

// The hover popup: the broker's table (`coreTable`) in a monospace font, on
// an OPAQUE background — the badge's see-through fill would leave rows of
// small text unreadable over a busy window. Click-through like the badge,
// and never activated: it is read, not used.
class RunsPopup : public QWidget {
	Q_OBJECT
public:
	RunsPopup();
	// Resizes to fit the text, but never past `bound` (when valid): rows
	// beyond it fold into a "+N more" line, the width is clipped.
	void setText(const QString& text, const QSize& bound = {});
	// The same, with the table's `struck` lines (ended runs) drawn struck through.
	void setTable(const CoreTable& table, const QSize& bound = {});
	QString text() const { return m_text; }
	QSet<int> struck() const { return m_struck; }

protected:
	void paintEvent(QPaintEvent* event) override;

private:
	QString m_text;
	QSet<int> m_struck;  // line indices of m_text
	QFont m_font;
};

class Badge : public QWidget {
	Q_OBJECT
public:
	Badge();
	~Badge() override;

	// The hover popup's text, asked when it opens and once a second while it
	// is open (`coreTable` of the live registry, main.cpp).
	void setPopupSource(std::function<CoreTable()> source) { m_popupSource = std::move(source); }
	RunsPopup* popup() const { return m_popup; }

	// `oldestSeconds` is not decoration: the window is click-through, so there
	// is no click, and colour is the only at-a-glance channel to tell
	// "an agent is working" from "an agent has been stuck since this morning"
	// (the hover popup, `HoverTracker`, is for a closer look).
	//
	// `cores`, when shown, adds one block after the providers: the text "CPU"
	// in the icon slot, on the baseline of "leased/total" in the count column
	// (CoreSummary::shown says when it is shown). Its colour is the
	// broker's state, not an age: slate while every request is served, amber
	// while anyone waits, red once forced grants put the leases over the
	// machine (CoreBroker::settle).
	void setState(const QVector<AgentGroup>& groups, const CoreSummary& cores = {});

	// Whether the badge can be seen now (WindowCheck.h); `needed` = it has a
	// block to show.
	BadgeVisibility visibility() const;
	// Where the watchdog writes its state changes (Registry::logEvent).
	void setEventLog(std::function<void(const QString&)> log) { m_log = std::move(log); }
	// One watchdog step, run every kWatchMs while the badge shows (public for
	// the window probe, WindowProbe.cpp): a badge that opaque windows cover
	// COMPLETELY is put back on top of the topmost band without activation and
	// checked again, and so is a badge that left the topmost band; a partial,
	// translucent or unclear cover is left alone, and so is everything while
	// a fullscreen cover or a quiet shell state holds the raise. Every change
	// of state is one log line.
	void watchVisibility();
	static constexpr int kWatchMs = 2000;
	// Three raises per cover per showing, one attempt per poll. A cover that
	// keeps taking the top can win once the budget is exhausted.
	static constexpr int kRaiseAttempts = 3;

protected:
	void paintEvent(QPaintEvent* event) override;

private:
	void reposition();
	// One cursor poll: HoverTracker decides, this shows, refreshes or hides.
	void pollHover();
	void hidePopup();

	QVector<AgentGroup> m_groups;
	CoreSummary m_cores;
	QPixmap m_claudeIcon;
	QPixmap m_codexIcon;
	RunsPopup* m_popup = nullptr;  // a top-level window of its own, owned here
	std::function<CoreTable()> m_popupSource;
	HoverTracker m_hover;
	QTimer m_hoverPoll;
	QElapsedTimer m_clock;
	qint64 m_refreshedMs = 0;  // m_clock at the popup's last text
	QTimer m_watch;
	std::function<void(const QString&)> m_log;
	// The watchdog's last logged state; "visible" before the first check, so
	// an ordinary show logs nothing.
	QString m_watchedState = QStringLiteral("visible");
	QString m_loggedUnclear;    // the unclear covers last named in the log
	// Attempts per cover while this showing lasts (0 = the badge only left
	// the band); cleared by the idle hide.
	QHash<quintptr, int> m_raiseAttempts;
};
