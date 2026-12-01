#include "BadgeTest.h"

#include "Badge.h"

#include <QFontDatabase>
#include <QFontMetrics>
#include <QImage>
#include <QJsonArray>
#include <QJsonObject>
#include <QPainter>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <optional>

namespace {

constexpr int kBlockHeight = 30;  // Badge.cpp's kHeight, in logical px

// Which logical rows of the FIRST block's text column (x 28..64, Badge.cpp's
// kColumnLeft/kColumnWidth) carry white
// ink. That is how the layout is told apart without duplicating the paint
// code: one 18 px line crosses the block's middle, two lines leave the 2 px
// gap between them (rows 14..15, Badge.cpp's kTwoLineGap) blank with ink
// above and below.
QVector<bool> inkRows(const QImage& image) {
	QVector<bool> rows(kBlockHeight, false);
	const double dpr = image.devicePixelRatio();
	const int left = qRound(28 * dpr);
	const int right = qMin(image.width(), qRound(64 * dpr));
	for (int y = 0; y < image.height(); ++y) {
		for (int x = left; x < right; ++x) {
			const QColor c = image.pixelColor(x, y);
			if (c.alpha() > 200 && c.red() > 200 && c.green() > 200 && c.blue() > 200) {
				rows[qMin(kBlockHeight - 1, static_cast<int>(y / dpr))] = true;
				break;
			}
		}
	}
	return rows;
}

bool inkIn(const QVector<bool>& rows, int from, int to) {
	for (int y = from; y < to; ++y)
		if (rows[y])
			return true;
	return false;
}

// Two lines: nothing in the middle band, something in each half.
bool isTwoLine(const QImage& image) {
	const QVector<bool> rows = inkRows(image);
	return !inkIn(rows, 14, 16) && inkIn(rows, 0, 14) && inkIn(rows, 16, kBlockHeight);
}

bool isOneLine(const QImage& image) {
	return inkIn(inkRows(image), 14, 16);
}

// The two lines fill the block: ink reaches within 4 px of its top and bottom
// edges, which a font laid out by its line box (ascent/descent) did not.
bool fillsTheBlock(const QImage& image) {
	const QVector<bool> rows = inkRows(image);
	return inkIn(rows, 0, 5) && inkIn(rows, kBlockHeight - 5, kBlockHeight);
}

bool white(const QColor& c) {
	return c.alpha() > 200 && c.red() > 200 && c.green() > 200 && c.blue() > 200;
}

// The lowest device row with white ink among columns [left, right) (device
// px), or -1.
int lowestInk(const QImage& image, int left, int right) {
	for (int y = image.height() - 1; y >= 0; --y)
		for (int x = left; x < right; ++x)
			if (white(image.pixelColor(x, y)))
				return y;
	return -1;
}

// The cores block's "CPU" label and the figure's LAST digit end on one row:
// both are text on one baseline. The last digit, not the whole figure: the
// figure's "/" reaches below the baseline.
bool labelOnFigureBaseline(const QImage& image) {
	const double dpr = image.devicePixelRatio();
	const int columnLeft = qRound(28 * dpr);
	const int columnRight = qMin(image.width(), qRound(64 * dpr));
	int rightmost = -1;
	for (int x = columnRight - 1; x >= columnLeft && rightmost < 0; --x)
		for (int y = 0; y < image.height(); ++y)
			if (white(image.pixelColor(x, y))) {
				rightmost = x;
				break;
			}
	if (rightmost < 0)
		return false;
	const int digit = lowestInk(image, rightmost - qRound(3 * dpr), rightmost + 1);
	const int label = lowestInk(image, qRound(3 * dpr), qRound(27 * dpr));
	return digit >= 0 && label >= 0 && std::abs(digit - label) <= qMax(1, qRound(dpr / 2));
}

AgentGroup group(const char* type, int count, std::optional<int> weekLeft) {
	AgentGroup out{QString::fromLatin1(type), count, 0};
	out.weekLeft = weekLeft;
	return out;
}

}  // namespace

int runBadgeSelfTest(const QString& previewPath) {
	int failures = 0;
	auto check = [&](bool ok, const char* description) {
		printf("%s  %s\n", ok ? "PASS" : "FAIL", description);
		if (!ok)
			++failures;
	};
#ifdef AGENT_COUNTER_PROVIDER_ICONS
	check(!QPixmap(QStringLiteral(":/agents/claude.png")).isNull(), "Claude icon is embedded and decodes");
	check(!QPixmap(QStringLiteral(":/agents/codex.png")).isNull(), "Codex icon is embedded and decodes");
#else
	// No AGENT_COUNTER_ICON_DIR: nothing may be embedded, so the badge paints
	// its own marks (the "provider identity" check below tells them apart).
	check(QPixmap(QStringLiteral(":/agents/claude.png")).isNull()
	          && QPixmap(QStringLiteral(":/agents/codex.png")).isNull(),
	      "no provider icon is embedded; the neutral marks are painted");
#endif

	Badge badge;
	// Keep the native platform's fonts/DPI while preventing any desktop window.
	// Qt's generic offscreen plugin can silently render digits as missing glyphs.
	badge.setAttribute(Qt::WA_DontShowOnScreen);
	const QFontMetrics metrics(badge.font());
	bool hasGlyphs = true;
	for (const QChar glyph : QStringLiteral("0123456789+?%↑↓/CPU"))
		hasGlyphs = hasGlyphs && metrics.inFont(glyph);
	check(hasGlyphs, "the platform font contains every badge glyph");
	badge.setState({{QStringLiteral("claude"), 1, 0}});
	const int singleWidth = badge.width();
	const QImage claude = badge.grab().toImage();
	check(!badge.isHidden(), "one active provider shows the badge");
	badge.setState({{QStringLiteral("codex"), 1, 0}});
	const QImage codex = badge.grab().toImage();
	check(claude != codex && badge.width() == singleWidth,
	      "provider identity changes the rendered icon, not the block width");
	badge.setState({{QStringLiteral("claude"), 2, 0}, {QStringLiteral("codex"), 3, 120}});
	check(badge.width() > 2 * singleWidth, "mixed providers have two blocks with a gap");
	const QImage mixed = badge.grab().toImage();
	badge.setState({{QStringLiteral("claude"), 12, 120}, {QStringLiteral("codex"), 123, 600}});
	const QImage crowded = badge.grab().toImage();
	check(mixed.size() == crowded.size(), "large counts keep provider block geometry stable");
	badge.setState({{QStringLiteral("claude"), 0, 0}, {QStringLiteral("codex"), 1, 0}});
	check(badge.width() == singleWidth, "the empty provider block disappears");
	badge.setState({{QStringLiteral("unknown"), 1, 0}});
	const QImage unknown = badge.grab().toImage();
	check(unknown != codex && unknown != claude, "untyped senders have an unbranded marker");
	badge.setState({});
	check(badge.isHidden(), "no running agents hides the whole badge");

	// --- the weekly figure: shown whenever reported, no threshold
	badge.setState({group("claude", 2, std::nullopt)});
	const QImage plain = badge.grab().toImage();
	check(isOneLine(plain), "without a figure the count is one line across the middle");

	badge.setState({group("claude", 2, 24)});
	const QImage low = badge.grab().toImage();
	check(isTwoLine(low) && badge.width() == singleWidth,
	      "a figure draws count over percent, at the same block width");
	check(fillsTheBlock(low), "the two lines are sized by their ink and fill the block's height");
	badge.setState({group("claude", 2, 17)});
	check(badge.grab().toImage() != low, "the drawn percent is the reported one");
	check(weekFigureText(QStringLiteral("claude"), 24) == QStringLiteral("↑76%")
	          && weekFigureText(QStringLiteral("codex"), 24) == QStringLiteral("↓24%")
	          && weekFigureText(QStringLiteral("unknown"), 24) == QStringLiteral("24%"),
	      "Claude shows use counting up, Codex the remainder counting down, untyped the bare remainder");
	check(weekFigureText(QStringLiteral("claude"), 0) == QStringLiteral("↑100%")
	          && weekFigureText(QStringLiteral("claude"), 100) == QStringLiteral("↑0%"),
	      "Claude's use is 100 minus the remainder at both ends");
	badge.setState({group("codex", 2, 24)});
	const QImage lowCodex = badge.grab().toImage();
	check(isTwoLine(lowCodex) && fillsTheBlock(lowCodex), "a Codex remainder draws the same two lines");
	badge.setState({group("claude", 2, 0)});
	check(isTwoLine(badge.grab().toImage()), "0 % left shows");
	badge.setState({group("claude", 2, 100)});
	check(isTwoLine(badge.grab().toImage()), "100 % left shows too: there is no threshold");
	badge.setState({group("claude", 123, 100), group("codex", 3, std::nullopt)});
	const QImage lowMixed = badge.grab().toImage();
	check(badge.width() == 2 * singleWidth + 4,
	      "a two-line block and a plain one keep both block widths");
	badge.setState({});

	// --- the core broker's block
	badge.setState({}, CoreSummary{false, 0, 16, 0});
	check(badge.isHidden(), "a core summary that is not shown keeps an idle badge hidden");
	badge.setState({}, CoreSummary{true, 12, 16, 0});
	check(!badge.isHidden() && badge.width() == singleWidth,
	      "leases alone show one block, as wide as a provider's");
	const QImage cores = badge.grab().toImage();
	check(coresText(CoreSummary{true, 12, 16, 0}) == QStringLiteral("12/16"),
	      "the cores block reads leased/total");
	check(labelOnFigureBaseline(cores), "\"CPU\" is text on the figure's baseline (12/16)");
	badge.setState({}, CoreSummary{true, 0, 16, 0});
	const QImage coresEnded = badge.grab().toImage();
	check(labelOnFigureBaseline(coresEnded), "and on it at 0/16 too");
	badge.setState({}, CoreSummary{true, 12, 16, 1});
	const QImage coresQueued = badge.grab().toImage();
	badge.setState({}, CoreSummary{true, 18, 16, 0});
	const QImage coresOver = badge.grab().toImage();
	check(cores != coresQueued && coresQueued != coresOver && cores != coresOver,
	      "served, waiting and over-committed brokers paint three different blocks");
	badge.setState({group("claude", 2, std::nullopt)}, CoreSummary{true, 12, 16, 0});
	const QImage agentsAndCores = badge.grab().toImage();
	check(badge.width() == 2 * singleWidth + 4, "agents and leases sit side by side");
	badge.setState({group("claude", 2, std::nullopt)});
	check(badge.width() == singleWidth, "a hello holds no cores: agents alone keep their old badge");
	badge.setState({});

	// --- the hover popup: its timing and place, without a real cursor
	{
		HoverTracker hover;
		check(!hover.step(true, false, 1000) && !hover.step(true, false, 1499),
		      "the popup does not open before the cursor has rested 0.5 s on the badge");
		check(hover.step(true, false, 1500), "it opens at 0.5 s");
		check(hover.step(false, true, 1600), "it stays open while the cursor is over the popup");
		check(!hover.step(false, false, 1700), "and closes the moment the cursor is over neither");
		check(!hover.step(false, true, 1800), "the popup never opens from its own rectangle");
		hover.step(true, false, 2000);
		hover.step(false, false, 2300);
		check(!hover.step(true, false, 2600), "a pass across the badge restarts the 0.5 s");
		check(hover.step(true, false, 3100), "and a fresh rest opens it again");

		const QRect screen(0, 0, 1920, 1040);
		const QRect badgeRect(926, 0, 68, 30);
		const QRect below = popupGeometry(badgeRect, QSize(600, 200), screen);
		check(below.top() == badgeRect.bottom() + 1
		          && std::abs(below.center().x() - badgeRect.center().x()) <= 1
		          && !below.intersects(badgeRect),
		      "the popup sits centred under the badge, touching it: no gap the cursor could "
		      "be over neither in");
		const QRect clamped = popupGeometry(QRect(1880, 0, 40, 30), QSize(600, 200), screen);
		check(clamped.right() == screen.right() && screen.contains(clamped),
		      "near the screen's edge it is shifted inside the screen");
		const QRect above = popupGeometry(QRect(926, 1000, 68, 30), QSize(600, 200), screen);
		check(above.bottom() == 999 && screen.contains(above), "with no room below it opens above, touching");
	}
	RunsPopup popup;
	popup.setText(QStringLiteral("CPU 12/16 leased\n\nSLOT  RUN\nwt3   mutations core"));
	const QImage popupImage = popup.grab().toImage();
	const QFontMetrics popupMetrics(QFontDatabase::systemFont(QFontDatabase::FixedFont));
	check(popup.width() > 100 && popup.height() > 3 * popupMetrics.height(),
	      "the popup is sized to its lines of text");
	check(popupImage.pixelColor(2, popupImage.height() / 2).alpha() == 255
	          && popupImage.pixelColor(popupImage.width() / 2, 2).alpha() == 255,
	      "the popup is opaque, unlike the badge");
	{
		RunsPopup bounded;
		QStringList many;
		for (int i = 0; i < 100; ++i)
			many << QStringLiteral("row %1 ").arg(i).repeated(20);
		bounded.setText(many.join(QLatin1Char('\n')), QSize(400, 200));
		check(bounded.height() <= 200 && bounded.width() <= 400
		          && bounded.text().contains(QLatin1String(" more (cores status --table)"))
		          && bounded.text().startsWith(QLatin1String("row 0")),
		      "a table taller than the room folds its tail into a \"+N more\" line and is clipped");
		bounded.setTable(CoreTable{many, {1, 99}}, QSize(400, 200));
		check(bounded.struck() == QSet<int>{1},
		      "a struck row folded into \"+N more\" is gone, and the fold line is not struck");
	}
	{
		// An ended run's row (CoreTable::struck) is drawn struck through: a
		// line across the whole row, spaces included — and only that row.
		const QStringList lines{QStringLiteral("SLOT  RUN       NOTE"),
		                        QStringLiteral("wt3   ended run       ended 12s ago")};
		RunsPopup plainPopup, struckPopup;
		plainPopup.setTable(CoreTable{lines, {}});
		struckPopup.setTable(CoreTable{lines, {1}});
		const QImage plainRows = plainPopup.grab().toImage();
		const QImage struckRows = struckPopup.grab().toImage();
		int firstChanged = -1, widest = 0;
		for (int y = 0; y < struckRows.height() && plainRows.size() == struckRows.size(); ++y) {
			int changed = 0;
			for (int x = 0; x < struckRows.width(); ++x)
				changed += struckRows.pixel(x, y) != plainRows.pixel(x, y) ? 1 : 0;
			if (changed > 0 && firstChanged < 0)
				firstChanged = y;
			widest = std::max(widest, changed);
		}
		check(plainRows.size() == struckRows.size() && firstChanged >= struckRows.height() / 2
		          && widest >= struckRows.width() * 6 / 10,
		      "a struck row gets a line across it, spaces included, and the row above is untouched");
	}

	if (!previewPath.isEmpty()) {
		// Render the real widget at 3x on both desktop backgrounds; do not
		// duplicate its paint logic in a mock-up that could hide layout defects.
		const QVector<QImage> samples{claude, codex, mixed, crowded, unknown, low, lowCodex, lowMixed,
		                              agentsAndCores, coresQueued, coresEnded};
		// Columns fit two 68 px blocks and their gap at 3x (420 px) plus margins.
		constexpr int kSheetColumn = 460;
		QImage sheet(2 * kSheetColumn, 25 + 125 * static_cast<int>(samples.size()),
		             QImage::Format_ARGB32_Premultiplied);
		sheet.fill(QColor(35, 35, 35));
		QPainter painter(&sheet);
		painter.fillRect(kSheetColumn, 0, kSheetColumn, sheet.height(), QColor(240, 240, 240));
		for (int column = 0; column < 2; ++column) {
			int y = 20;
			for (const QImage& sample : samples) {
				const QSize logical = sample.deviceIndependentSize().toSize();
				painter.drawImage(QRect(QPoint(column * kSheetColumn + 15, y), logical * 3), sample);
				y += 125;
			}
		}
		painter.end();
		check(sheet.save(previewPath), "badge preview image saved");
		// The popup beside the sheet, with a table as the live broker draws
		// it (`coreTable`), so a preview shows its real layout.
		const QJsonObject run{{QStringLiteral("slot"), QStringLiteral("wt3")},
		                      {QStringLiteral("run"), QStringLiteral("mutations core")},
		                      {QStringLiteral("done"), 37}, {QStringLiteral("total"), 148},
		                      {QStringLiteral("cores"), 8}, {QStringLiteral("used"), 6.1},
		                      {QStringLiteral("leases"), 74}, {QStringLiteral("waited_s"), 130.0},
		                      {QStringLiteral("waiting"), 0}, {QStringLiteral("age_s"), 842.0}};
		const QJsonObject lease{{QStringLiteral("slot"), QStringLiteral("wt1")},
		                        {QStringLiteral("label"), QStringLiteral("build server Release")},
		                        {QStringLiteral("cores"), 8}, {QStringLiteral("used"), 0.4},
		                        {QStringLiteral("idle_held"), true}, {QStringLiteral("waited_s"), 0.0},
		                        {QStringLiteral("age_s"), 95.0}};
		const QJsonObject waiter{{QStringLiteral("slot"), QStringLiteral("wt2")},
		                         {QStringLiteral("run"), QStringLiteral("selftest")},
		                         {QStringLiteral("label"), QStringLiteral("selftest RelWithDebInfo")},
		                         {QStringLiteral("want"), 4}, {QStringLiteral("min"), 2},
		                         {QStringLiteral("age_s"), 42.0}};
		const QJsonObject between{{QStringLiteral("slot"), QStringLiteral("wt4")},
		                          {QStringLiteral("run"), QStringLiteral("mutations car")},
		                          {QStringLiteral("state"), QStringLiteral("between")},
		                          {QStringLiteral("between_s"), 14.0},
		                          {QStringLiteral("done"), 12}, {QStringLiteral("total"), 40},
		                          {QStringLiteral("cores"), 0}, {QStringLiteral("leases"), 25},
		                          {QStringLiteral("waited_s"), 3.0}, {QStringLiteral("age_s"), 610.0}};
		const QJsonObject ended{{QStringLiteral("slot"), QStringLiteral("wt2")},
		                        {QStringLiteral("run"), QStringLiteral("selftest RelWithDebInfo")},
		                        {QStringLiteral("state"), QStringLiteral("ended")},
		                        {QStringLiteral("ended_by"), QStringLiteral("exit")},
		                        {QStringLiteral("ended_s"), 75.0},
		                        {QStringLiteral("cores"), 0}, {QStringLiteral("leases"), 2},
		                        {QStringLiteral("waited_s"), 0.0}, {QStringLiteral("age_s"), 300.0}};
		popup.setTable(coreTableLines({{QStringLiteral("leased"), 16}, {QStringLiteral("total"), 16},
		                               {QStringLiteral("machine"), 16}, {QStringLiteral("free"), 0},
		                               {QStringLiteral("foreign"), 1.5}, {QStringLiteral("idle"), 3.2},
		                               {QStringLiteral("runs"), QJsonArray{run, between, ended}},
		                               {QStringLiteral("leases"), QJsonArray{lease}},
		                               {QStringLiteral("queued"), QJsonArray{waiter}}}));
		QString popupPath = previewPath;
		popupPath.insert(popupPath.lastIndexOf(QLatin1Char('.')), QStringLiteral("-popup"));
		check(popup.grab().save(popupPath), "popup preview image saved");
	}
	return failures == 0 ? 0 : 1;
}
