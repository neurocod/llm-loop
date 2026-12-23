#include "Badge.h"

#include "EventLog.h"

#include <QCursor>
#include <QFontDatabase>
#include <QFontMetrics>
#include <QGuiApplication>
#include <QPainter>
#include <QScreen>

#include <algorithm>

namespace {

constexpr int kHeight = 30;      // logical px; Qt scales it per monitor DPI
// 22 px icon, gap and a 36 px text column: room for three count glyphs, and
// for the week line ("↑76%": arrow, two digits and "%") at nearly its full
// 11 px ink height — at 60 px (27 px column) that line shrank to ~8 px (2026-11-06).
constexpr int kBlockWidth = 68;
constexpr int kColumnLeft = 28;  // from the block's left; the icon ends at 27
constexpr int kColumnWidth = 36; // ends 4 px inside the 8 px rounded corner
constexpr int kGap = 4;
// The cores block's "CPU" label: the icon's place (x 3..27 of the block).
constexpr int kLabelLeft = 3;
constexpr int kLabelWidth = 24;
constexpr int kLabelInk = 8;  // cap height of "CPU", logical px
constexpr int kFillAlpha = 190;   // enough to read white digits, still see-through

// The count's pixel size when it is the block's only line.
constexpr int kCountPixels = 18;

// Two lines (count over weekly remainder) are laid out by INK, not by the
// font's line box: ascent and descent keep room for accents and descenders
// (the tail of a "q") that digits, "+" and "%" never use, and a 9 px font
// centred in half the block left most of the block empty (user, 2026-11-06).
// Each line gets an 11 px tall box of ink: 3 px margin, 11, a 2 px gap, 11,
// 3 px margin = the 30 px block. BadgeTest's isTwoLine reads the gap rows.
constexpr int kTwoLineMargin = 3;
constexpr int kTwoLineGap = 2;
constexpr int kTwoLineInk = (kHeight - 2 * kTwoLineMargin - kTwoLineGap) / 2;

// The largest pixel size whose ink for `text` fits `height` x `width`; `font`
// comes back set to it. Width shrinks only the line that needs it.
QRect fitInk(QFont& font, const QString& text, int height, int width) {
	QRect ink;
	for (int pixels = 2 * height; pixels > 4; --pixels) {
		font.setPixelSize(pixels);
		ink = QFontMetrics(font).tightBoundingRect(text);
		if (ink.height() <= height && ink.width() <= width)
			break;
	}
	return ink;
}

// The week line's leading arrow is PAINTED, not typed: the font's U+2191/2193
// is a thin glyph that reaches below the baseline, so as text it both looked
// unlike the bold digits and, being taller than them, shrank the whole line
// (measured 2026-11-06 on the badge preview). Drawn at the digits' own ink
// height with the digits' stroke, it matches them.
constexpr double kArrowWidthPerHeight = 0.6;
constexpr int kArrowGap = 1;

void drawArrow(QPainter& painter, const QRectF& ink, bool up) {
	const double x = ink.center().x();
	const double head = ink.width() * 0.9;
	const double tip = up ? ink.top() : ink.bottom();
	const double tail = up ? ink.bottom() : ink.top();
	const double base = up ? tip + head : tip - head;
	painter.save();
	painter.setPen(QPen(Qt::white, qMax(1.5, ink.width() * 0.3), Qt::SolidLine, Qt::FlatCap));
	painter.drawLine(QPointF(x, tail), QPointF(x, base));
	painter.setPen(Qt::NoPen);
	painter.setBrush(Qt::white);
	const QPointF triangle[3] = {QPointF(x, tip), QPointF(ink.left(), base), QPointF(ink.right(), base)};
	painter.drawPolygon(triangle, 3);
	painter.restore();
}

// One line laid out by ink in `box`, centred on that ink: ascent and descent
// are not part of it (see kTwoLineMargin). A leading arrow from
// weekFigureText is drawn by drawArrow beside the fitted digits.
void drawInkFitted(QPainter& painter, QFont font, const QRect& box, const QString& text) {
	const bool up = text.startsWith(QChar(0x2191));
	const bool arrow = up || text.startsWith(QChar(0x2193));
	const QString digits = arrow ? text.mid(1) : text;
	const int arrowWidth = arrow ? qRound(box.height() * kArrowWidthPerHeight) : 0;
	const int lead = arrow ? arrowWidth + kArrowGap : 0;
	const QRect ink = fitInk(font, digits, box.height(), box.width() - lead);
	painter.setFont(font);
	// The arrow keeps the digits' height even when width shrank them, so its
	// width follows the fitted ink, not the box (`lead` only bounded the fit).
	const double arrowDrawn = arrow ? ink.height() * kArrowWidthPerHeight + kArrowGap : 0.0;
	const double left = box.left() + (box.width() - arrowDrawn - ink.width()) / 2.0;
	const double top = box.top() + (box.height() - ink.height()) / 2.0;
	if (arrow)
		drawArrow(painter, QRectF(left, top, arrowDrawn - kArrowGap, ink.height()), up);
	// tightBoundingRect is relative to the baseline origin, so its left/top
	// offsets are subtracted to put the ink, not the origin, where it belongs.
	painter.drawText(QPointF(left + arrowDrawn - ink.left(), top - ink.top()), digits);
}

// Age thresholds behind each provider block's colour. A turn of a couple of minutes
// is ordinary; ten minutes is either a very large review or something wedged,
// and either way it is what the operator wants to notice from across the room.
constexpr int kAmberSeconds = 120;
constexpr int kRedSeconds = 600;

QColor ageColour(int seconds) {
	if (seconds >= kRedSeconds)
		return QColor(198, 40, 40);
	if (seconds >= kAmberSeconds)
		return QColor(249, 168, 37);
	return QColor(46, 125, 50);
}

// The mark painted when the build embedded no provider icon (CMakeLists.txt,
// AGENT_COUNTER_ICON_DIR): a disc with a letter, original to this project so
// that it ships under the project's own licence. Painted at 3x the 22 px icon
// box, so the downscale in paintEvent stays smooth on a high-DPI monitor.
// The two marks differ in colour AND letter: the block behind them is already
// coloured by age, so a letter alone would be the only cue on a red block.
QPixmap neutralIcon(QChar letter, const QColor& disc, const QColor& ink) {
	constexpr int kSide = 66;
	QPixmap pixmap(kSide, kSide);
	pixmap.fill(Qt::transparent);
	QPainter painter(&pixmap);
	painter.setRenderHint(QPainter::Antialiasing);
	painter.setPen(Qt::NoPen);
	painter.setBrush(disc);
	painter.drawEllipse(QRectF(1, 1, kSide - 2, kSide - 2));
	QFont font;
	font.setBold(true);
	font.setPixelSize(kSide * 6 / 10);
	painter.setFont(font);
	painter.setPen(ink);
	painter.drawText(QRect(0, 0, kSide, kSide), Qt::AlignCenter, QString(letter));
	return pixmap;
}

// The build's embedded icon if there is one, else the neutral mark.
QPixmap providerIcon(const QString& resource, QChar letter, const QColor& disc, const QColor& ink) {
	QPixmap embedded(resource);
	return embedded.isNull() ? neutralIcon(letter, disc, ink) : embedded;
}

}  // namespace

bool showsWeekLeft(const AgentGroup& group) {
	return group.weekLeft.has_value();
}

QString coresText(const CoreSummary& cores) {
	return QStringLiteral("%1/%2").arg(cores.leased).arg(cores.total);
}

bool HoverTracker::step(bool overBadge, bool overPopup, qint64 nowMs) {
	if (overBadge) {
		if (enteredMs < 0)
			enteredMs = nowMs;
		if (nowMs - enteredMs >= kOpenMs)
			open = true;
	} else {
		enteredMs = -1;
		// Over the popup it stays open (one may read its lower rows there);
		// it never OPENS from the popup, which is not shown then.
		open = open && overPopup;
	}
	return open;
}

QRect popupGeometry(const QRect& badge, const QSize& popup, const QRect& screen) {
	// Touching the badge, no gap: the cursor moving from the badge onto the
	// popup must never be over neither, or HoverTracker closes it on the way.
	int x = badge.center().x() - popup.width() / 2;
	x = std::max(screen.left(), std::min(x, screen.right() + 1 - popup.width()));
	int y = badge.bottom() + 1;
	if (y + popup.height() > screen.bottom() + 1)
		y = badge.top() - popup.height();
	return QRect(QPoint(x, std::max(screen.top(), y)), popup);
}

namespace {

// Popup padding around the text, logical px.
constexpr int kPopupPad = 8;
// How often the cursor is read: 10 Hz makes the 500 ms open delay land
// within a tenth of a second of its mark. A tick costs one cheap call, and a
// walk of the windows above only while the cursor is over the badge or popup.
constexpr int kHoverPollMs = 100;
// An open popup's text is rebuilt this often: its waits and ages count in
// whole seconds.
constexpr qint64 kPopupRefreshMs = 1000;

}  // namespace

RunsPopup::RunsPopup()
    : QWidget(nullptr, Qt::ToolTip | Qt::FramelessWindowHint | Qt::WindowStaysOnTopHint
                           | Qt::WindowDoesNotAcceptFocus | Qt::WindowTransparentForInput) {
	setAttribute(Qt::WA_ShowWithoutActivating);
	m_font = QFontDatabase::systemFont(QFontDatabase::FixedFont);
	m_font.setPointSize(9);
}

void RunsPopup::setText(const QString& text, const QSize& bound) {
	setTable(CoreTable{text.split(QLatin1Char('\n')), {}}, bound);
}

void RunsPopup::setTable(const CoreTable& table, const QSize& bound) {
	const QFontMetrics metrics(m_font);
	QStringList lines = table.lines;
	// Lines from here on are table lines; the "+N more" line, if any, is not.
	qsizetype kept = lines.size();
	// Twenty runs and a long queue must not grow a window past the screen:
	// the rows that do not fit become one "+N more" line (`cores status
	// --table` has them all). The width is clipped instead — the columns
	// that matter are on the left.
	if (bound.isValid()) {
		const int fits = std::max(2, (bound.height() - 2 * kPopupPad) / metrics.lineSpacing());
		if (lines.size() > fits) {
			kept = fits - 1;
			const qsizetype hidden = lines.size() - kept;
			lines = lines.mid(0, kept);
			lines << QStringLiteral("+%1 more (cores status --table)").arg(hidden);
		}
	}
	m_text = lines.join(QLatin1Char('\n'));
	m_struck.clear();
	for (const int index : table.struck)
		if (index >= 0 && index < kept)
			m_struck.insert(index);
	int width = 0;
	for (const QString& line : lines)
		width = std::max(width, metrics.horizontalAdvance(line));
	width += 2 * kPopupPad;
	if (bound.isValid())
		width = std::min(width, bound.width());
	setFixedSize(width, static_cast<int>(lines.size()) * metrics.lineSpacing() + 2 * kPopupPad);
	update();
}

void RunsPopup::paintEvent(QPaintEvent*) {
	QPainter painter(this);
	painter.fillRect(rect(), QColor(33, 37, 41));
	painter.setPen(QColor(96, 125, 139));
	painter.drawRect(rect().adjusted(0, 0, -1, -1));
	painter.setFont(m_font);
	painter.setPen(QColor(236, 239, 241));
	const QFontMetrics metrics(m_font);
	QFont struckFont = m_font;
	struckFont.setStrikeOut(true);
	int y = kPopupPad + metrics.ascent();
	int index = 0;
	for (const QString& line : m_text.split(QLatin1Char('\n'))) {
		painter.setFont(m_struck.contains(index++) ? struckFont : m_font);
		painter.drawText(kPopupPad, y, line);
		y += metrics.lineSpacing();
	}
}

QString weekFigureText(const QString& agentType, int weekLeft) {
	if (agentType == QLatin1String("claude"))
		return QStringLiteral("↑%1%").arg(100 - weekLeft);
	if (agentType == QLatin1String("codex"))
		return QStringLiteral("↓%1%").arg(weekLeft);
	return QStringLiteral("%1%").arg(weekLeft);
}

Badge::Badge()
    : QWidget(nullptr,
              Qt::FramelessWindowHint | Qt::WindowStaysOnTopHint | Qt::Tool
                  | Qt::WindowDoesNotAcceptFocus | Qt::WindowTransparentForInput),
      m_claudeIcon(providerIcon(QStringLiteral(":/agents/claude.png"), QLatin1Char('C'),
                                QColor(245, 240, 232), QColor(176, 84, 52))),
      m_codexIcon(providerIcon(QStringLiteral(":/agents/codex.png"), QLatin1Char('X'),
                               QColor(24, 24, 24), Qt::white)) {
	// Three attributes, three separate ways this window would otherwise be a
	// nuisance rather than a hint:
	//   WA_TranslucentBackground  - without it the "transparent" corners paint
	//                               the theme's window colour as a grey square;
	//   WA_ShowWithoutActivating  - without it the badge STEALS FOCUS at the
	//                               moment an agent starts, which is exactly
	//                               when the operator is typing something else;
	//   WindowTransparentForInput - the top centre of the screen is the browser
	//                               tab strip and the title bar of every
	//                               maximised window, so clicks must pass
	//                               through (see Badge.h on what this costs).
	setAttribute(Qt::WA_TranslucentBackground);
	setAttribute(Qt::WA_ShowWithoutActivating);
	setFixedSize(kBlockWidth, kHeight);
	reposition();
	m_popup = new RunsPopup;
	m_clock.start();
	m_hoverPoll.setInterval(kHoverPollMs);
	connect(&m_hoverPoll, &QTimer::timeout, this, &Badge::pollHover);
	m_watch.setInterval(kWatchMs);
	connect(&m_watch, &QTimer::timeout, this, &Badge::watchVisibility);
}

Badge::~Badge() {
	delete m_popup;
}

void Badge::pollHover() {
	// No cursor (a secure desktop has the input) is over nothing.
	const std::optional<QPoint> cursor = physicalCursor();
	const bool overPopup = cursor && m_popup->isVisible() && shownAt(m_popup, *cursor);
	// Not the rectangle alone: a badge behind a window still has one, and
	// opening a popup over that window for a badge nobody can see is the
	// defect this replaced (user, 2026-12-01). Nor WindowFromPoint: the badge
	// is click-through (WS_EX_TRANSPARENT), so hit-testing never returns it,
	// and it asks the window under the cursor (WM_NCHITTEST), which a hung
	// application answers only after seconds.
	if (!m_hover.step(cursor && shownAt(this, *cursor), overPopup, m_clock.elapsed())) {
		hidePopup();
		return;
	}
	const qint64 now = m_clock.elapsed();
	if (m_popup->isVisible() && now - m_refreshedMs < kPopupRefreshMs)
		return;
	m_refreshedMs = now;
	const QScreen* screen = QGuiApplication::screenAt(geometry().center());
	if (screen == nullptr)
		screen = QGuiApplication::primaryScreen();
	const QRect area = screen ? screen->availableGeometry() : QRect();
	// The room beside the badge, above or below whichever is larger.
	const QSize bound(area.width(),
	                  std::max(geometry().top() - area.top(), area.bottom() - geometry().bottom()));
	m_popup->setTable(m_popupSource ? m_popupSource()
	                                : CoreTable{{QStringLiteral("no broker attached")}, {}},
	                  area.isValid() ? bound : QSize());
	m_popup->setGeometry(popupGeometry(geometry(), m_popup->size(), area));
	m_popup->show();
}

void Badge::hidePopup() {
	if (m_popup->isVisible())
		m_popup->hide();
}

void Badge::setState(const QVector<AgentGroup>& groups, const CoreSummary& cores) {
	m_groups.clear();
	for (const AgentGroup& group : groups)
		if (group.count > 0)
			m_groups.append(group);
	m_cores = cores;
	const int blocks = static_cast<int>(m_groups.size()) + (m_cores.shown ? 1 : 0);
	if (blocks == 0) {
		m_hoverPoll.stop();
		m_watch.stop();
		m_watchedState = QStringLiteral("visible");
		m_loggedUnclear.clear();
		m_raiseAttempts.clear();
		m_hover = {};
		hidePopup();
		hide();
		return;
	}
	// Polled only while the badge shows: a hidden badge has nothing to hover
	// and nothing to keep in sight.
	if (!m_hoverPoll.isActive())
		m_hoverPoll.start();
	if (!m_watch.isActive())
		m_watch.start();
	setFixedSize(blocks * (kBlockWidth + kGap) - kGap, kHeight);
	// Re-aimed on every change rather than wired to screen signals: the badge
	// only matters while it is visible, and this covers a resolution change, a
	// taskbar that moved and a different primary monitor with one call.
	reposition();
	show();
	update();
}

BadgeVisibility Badge::visibility() const {
	return checkVisibility(this, !m_groups.isEmpty() || m_cores.shown);
}

void Badge::watchVisibility() {
	const BadgeVisibility seen = visibility();
	auto logLine = [this](const QString& line) {
		if (m_log)
			m_log(line);
	};
	// One line per change of `state`, however many kWatchMs it lasts.
	auto logChange = [&](const QString& state) {
		if (state != m_watchedState)
			logLine(QStringLiteral("badge-visibility state=%1 topmost=%2 covered=%3% ")
			            .arg(state)
			            .arg(seen.topmost ? 1 : 0)
			            .arg(seen.coveredPercent)
			        + logField("reason", seen.reason));
		m_watchedState = state;
	};
	// The windows whose opacity cannot be read are named whenever the set
	// changes: if one of them is what hides the badge, the next report says so.
	const QString unclear = seen.unclearCovers.join(QStringLiteral(", "));
	if (unclear != m_loggedUnclear && !unclear.isEmpty())
		logLine(QStringLiteral("badge-unclear-cover ") + logField("by", unclear));
	m_loggedUnclear = unclear;

	const bool covered = seen.state == QLatin1String("covered");
	const bool onScreen = covered || seen.state == QLatin1String("visible")
	                      || seen.state == QLatin1String("partly-covered");
	// Out of the band is repaired even when nothing covers it yet: the next
	// ordinary window over its place would.
	const bool leftBand = onScreen && !seen.topmost;
	if (!covered && !leftBand) {
		logChange(seen.state);
		return;
	}
	// Never over a fullscreen window or while the shell says pop-ups are
	// unwelcome (a game, a video, a slide show, Win+Tab, a capture overlay):
	// raising there would put a badge over the user's whole picture and push
	// an exclusive-fullscreen D3D app out of exclusive mode.
	const QString held = seen.raiseHeldBy();
	if (!held.isEmpty()) {
		logChange(seen.state + QStringLiteral(" held=") + held);
		return;
	}
	const quintptr cover = covered ? seen.coverId : 0;
	int& attempts = m_raiseAttempts[cover];
	if (attempts >= kRaiseAttempts) {
		logChange(seen.state + QStringLiteral(" yielded"));
		return;
	}
	++attempts;
	// Why a topmost badge ends up under another window, though nothing here
	// lowers it: Qt sets HWND_TOPMOST ONCE, when the native window is created
	// (QWindowsWindow::initialize); showing is ShowWindow(SW_SHOWNOACTIVATE)
	// and every move or resize is SWP_NOZORDER, and the idle hide and the
	// show after it keep the band (WindowProbe.cpp checks it). Nothing
	// re-asserts it either, and Windows offers two ways past it, both
	// reproduced by the probe:
	//   * topmost is a BAND, not a promise: inside it the window raised last
	//     wins, so a later topmost window over the badge's place (a terminal
	//     set "always on top", a helper that brought a window forward with
	//     HWND_TOPMOST and never cleared it) covers a badge that still carries
	//     WS_EX_TOPMOST — what was seen on 2026-11-30;
	//   * a window placed after a non-topmost one, or given HWND_NOTOPMOST,
	//     leaves the band (SetWindowPos documents both), and then any ordinary
	//     window covers it — by another process only: this one never does.
	// Which one it was is in the line below: `topmost` before the raise, and
	// the first cover's process, class and own topmost flag. Re-asserting
	// HWND_TOPMOST answers both, and without activation the focus stays where
	// the user left it.
	const bool called = raiseTopmost(this);
	const BadgeVisibility after = visibility();
	logLine(QStringLiteral("%1 topmost=%2 raised=%3 after=%4 after_topmost=%5 attempt=%6/%7 ")
	            .arg(covered ? QStringLiteral("badge-covered") : QStringLiteral("badge-left-band"))
	            .arg(seen.topmost ? 1 : 0)
	            .arg(called ? 1 : 0)
	            .arg(after.state)
	            .arg(after.topmost ? 1 : 0)
	            .arg(attempts)
	            .arg(kRaiseAttempts)
	        + logField("by", seen.coveredBy));
	m_watchedState = after.state;
}

void Badge::reposition() {
	const QScreen* screen = QGuiApplication::primaryScreen();
	if (!screen)
		return;
	// availableGeometry, not geometry: on a desktop whose taskbar sits at the
	// top, geometry would put the badge underneath it.
	const QRect area = screen->availableGeometry();
	move(area.x() + (area.width() - width()) / 2, area.y());
}

void Badge::paintEvent(QPaintEvent*) {
	QPainter painter(this);
	painter.setRenderHint(QPainter::Antialiasing);
	painter.setRenderHint(QPainter::SmoothPixmapTransform);
	int x = 0;
	for (const AgentGroup& group : m_groups) {
		const QRect block(x, 0, kBlockWidth, kHeight);
		QColor fill = ageColour(group.oldestSeconds);
		fill.setAlpha(kFillAlpha);
		painter.setBrush(fill);
		painter.setPen(Qt::NoPen);
		painter.drawRoundedRect(block.adjusted(1, 1, -1, -1), 8, 8);

		const QRect iconRect(x + 5, 4, 22, 22);
		const QPixmap* icon = nullptr;
		if (group.agentType == QLatin1String("claude"))
			icon = &m_claudeIcon;
		else if (group.agentType == QLatin1String("codex"))
			icon = &m_codexIcon;
		QFont numerals = font();
		numerals.setBold(true);
		numerals.setPixelSize(kCountPixels);
		painter.setFont(numerals);
		painter.setPen(Qt::white);
		if (icon && !icon->isNull())
			painter.drawPixmap(iconRect, *icon);
		else
			// Older senders without type metadata still count; never brand them
			// as one provider based on a caller-controlled label.
			painter.drawText(iconRect, Qt::AlignCenter, QStringLiteral("?"));

		const QString text = group.count > 99 ? QStringLiteral("99+") : QString::number(group.count);
		const QRect column(x + kColumnLeft, 0, kColumnWidth, kHeight);
		if (showsWeekLeft(group)) {
			// Count on top, remainder below, each centred in its half; the
			// block keeps its width so a provider crossing the threshold
			// does not shift its neighbour.
			const QRect top(column.left(), kTwoLineMargin, column.width(), kTwoLineInk);
			drawInkFitted(painter, numerals, top, text);
			drawInkFitted(painter, numerals, top.translated(0, kTwoLineInk + kTwoLineGap),
			              weekFigureText(group.agentType, *group.weekLeft));
		} else {
			numerals.setPixelSize(text.size() > 2 ? 13 : kCountPixels);
			painter.setFont(numerals);
			painter.drawText(column, Qt::AlignCenter, text);
		}
		x += kBlockWidth + kGap;
	}
	if (m_cores.shown) {
		const QRect block(x, 0, kBlockWidth, kHeight);
		QColor fill = m_cores.leased > m_cores.total ? QColor(198, 40, 40)
		              : m_cores.queued > 0           ? QColor(249, 168, 37)
		                                             : QColor(69, 90, 100);
		fill.setAlpha(kFillAlpha);
		painter.setBrush(fill);
		painter.setPen(Qt::NoPen);
		painter.drawRoundedRect(block.adjusted(1, 1, -1, -1), 8, 8);
		painter.setPen(Qt::white);
		// The figure fills the count column like a count does, centred by its
		// ink; the label "CPU" is TEXT on the figure's own baseline, where a
		// provider's icon would sit. Centring each by its own ink put the label
		// visibly lower (user, 2026-11-15): the figure's "/" reaches below the
		// baseline, so its centred ink lifts the digits, and the capitals of a
		// separately centred label do not follow.
		QFont figureFont = font();
		figureFont.setBold(true);
		const QString figure = coresText(m_cores);
		const QRect column(x + kColumnLeft, (kHeight - kTwoLineInk) / 2, kColumnWidth, kTwoLineInk);
		const QRect figureInk = fitInk(figureFont, figure, column.height(), column.width());
		const double baseline =
		    column.top() + (column.height() - figureInk.height()) / 2.0 - figureInk.top();
		painter.setFont(figureFont);
		painter.drawText(QPointF(column.left() + (column.width() - figureInk.width()) / 2.0
		                             - figureInk.left(),
		                         baseline),
		                 figure);
		QFont labelFont = font();
		labelFont.setBold(true);
		const QString label = QStringLiteral("CPU");
		// Smaller than the figure (a caption, not a number), and 2 px short of
		// its box so it does not touch a wide figure ("12/16").
		const QRect labelInk = fitInk(labelFont, label, kLabelInk, kLabelWidth - 2);
		painter.setFont(labelFont);
		painter.drawText(QPointF(x + kLabelLeft + (kLabelWidth - labelInk.width()) / 2.0 - labelInk.left(),
		                         baseline),
		                 label);
	}
}
