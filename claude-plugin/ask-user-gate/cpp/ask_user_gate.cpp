// PreToolUse gate, C++ port of ../hooks/ask_user_gate.py.
//
// The Python script stays the NORMATIVE reference: it carries the full
// rationale for every rule (why each shape defeats the allow-list rather than
// merely missing it, why the list is deliberately short, why the chain finding
// needs a `cd` to survive). Read it first; the comments here cover only what is
// specific to the port. This file must produce byte-identical verdicts and
// byte-identical refusal text -- except the `Blocked by <path>` line, which
// names whichever copy ran -- and `cpp/parity_check.py` is the gate that says
// so: it feeds one corpus to the reference `scan()`/`render()` and to this
// binary and diffs the output.
//
// Why a port at all: the hook runs before EVERY shell call. Measured on this
// machine, the interpreter start alone is ~70 ms and this binary is ~7 ms; at
// the user's ~100k calls a month that is roughly two hours of wall clock a
// month spent starting Python. Nothing else about the gate changes.
//
// Consequences of that budget, both visible in the code below:
//   * no <regex>. std::regex would cost construction time on the hot path, and
//     MSVC's backtracking matcher recurses -- a 10 000-character command is
//     exactly the input this gate must survive, not crash on. The reference's
//     patterns are compiled at build time by CTRE (third_party/ctre.hpp)
//     instead, in the reference's own spelling; see the matchers for the one
//     change that spelling needed.
//   * a hand-written JSON reader, for the same reason plus dependency-freedom:
//     the payload only ever needs three strings out of it.
//
// Install: build with cpp/build.py, which drops the binary next to hooks.json
// (see CMakeLists.txt). That location is not decoration -- `HERE` is the
// binary's own directory, and the `../bin/<tool>` paths the refusals name
// resolve from it, exactly as they do for the script. Point the PreToolUse hook
// at the .exe instead of `python ...ask_user_gate.py` and nothing else changes.
//
// This binary is NOT what a marketplace install delivers, and does not try to
// be: the plugin ships the script, and building this is something an enthusiast
// opts into on one machine. That is why checkRouting() is thinner than the
// reference's check_wiring() -- see the comment there.
//
// Standalone use (same verdict, exit 1 when denied):
//   ask_user_gate --check "git add -A && git commit -m x"
//   ask_user_gate --check "Get-Item a; Get-Item b" --shell powershell
//   ask_user_gate --check-file cmd.txt   // multi-line commands
//   ask_user_gate --check=               // the empty command
//   ask_user_gate --self-test

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "third_party/ctre.hpp"

namespace fs = std::filesystem;

namespace {

// ---------------------------------------------------------------------------
// Strings, paths and other small helpers
// ---------------------------------------------------------------------------

// fs::path's char constructor reads the NATIVE narrow encoding on Windows, not
// UTF-8, so a path with a non-ASCII component would round-trip wrong through
// std::string. Everything outside these two helpers is UTF-8 bytes.
fs::path pathFromUtf8(std::string_view text) {
	return fs::path(std::u8string(reinterpret_cast<const char8_t*>(text.data()), text.size()));
}

std::string pathToUtf8(const fs::path& path) {
	const std::u8string native = path.u8string();
	return std::string(reinterpret_cast<const char*>(native.data()), native.size());
}

bool startsWith(std::string_view text, std::string_view prefix) {
	return text.size() >= prefix.size() && text.compare(0, prefix.size(), prefix) == 0;
}

bool endsWith(std::string_view text, std::string_view suffix) {
	return text.size() >= suffix.size()
		&& text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string toLowerAscii(std::string_view text) {
	std::string out(text);
	for (char& c : out)
		if (c >= 'A' && c <= 'Z')
			c = static_cast<char>(c - 'A' + 'a');
	return out;
}

// Python's `\s` under re.ASCII, over the bytes this scanner sees. A UTF-8
// continuation byte is never one of these, so byte-wise scanning of a UTF-8
// command is safe. whitespaceSplit() also uses it for the reference's
// `str.split()`, which splits on Unicode whitespace too (\x1c-\x1f, NBSP,
// U+2003 ...) -- a known gap: `sed<NBSP>-i x '` is refused there, allowed here.
bool isSpaceChar(char c) {
	return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}


// `len(command)` in Python counts code points; std::string counts bytes. The
// two only differ above the analyser's limit and in reported offsets, but an
// off-by-a-few refusal reads as a port bug, so count what the reference counts.
size_t codePointCount(std::string_view text) {
	size_t count = 0;
	for (char c : text)
		if ((static_cast<unsigned char>(c) & 0xC0) != 0x80)
			++count;
	return count;
}

// Validate the entire hook stream before interpreting JSON, including fields
// the gate never inspects. JSON string escapes are parsed separately.
bool validUtf8(std::string_view text) {
	for (size_t i = 0; i < text.size();) {
		const unsigned char lead = text[i++];
		if (lead < 0x80)
			continue;
		if (lead < 0xc2 || lead > 0xf4)
			return false;
		const size_t tails = lead < 0xe0 ? 1 : lead < 0xf0 ? 2 : 3;
		if (text.size() - i < tails)
			return false;
		const unsigned char second = text[i];
		// Exclude overlong forms, surrogates, and values past U+10FFFF.
		if ((lead == 0xe0 && second < 0xa0) || (lead == 0xed && second >= 0xa0) ||
				(lead == 0xf0 && second < 0x90) || (lead == 0xf4 && second >= 0x90))
			return false;
		for (size_t n = 0; n < tails; ++n)
			if ((static_cast<unsigned char>(text[i++]) & 0xc0) != 0x80)
				return false;
	}
	return true;
}

// fopen for a filesystem path. Narrow fopen would read a UTF-8 path in the ANSI
// codepage on Windows -- the same trap pathFromUtf8() exists for.
//
// stdio and not <fstream> throughout this file, for size: the iostream and
// locale machinery an ifstream drags into a statically linked binary is a third
// of the image, and /OPT:REF cannot drop it, because it IS referenced.
std::FILE* openFile(const fs::path& path, const char* mode) {
#ifdef _WIN32
	const std::wstring wideMode(mode, mode + std::strlen(mode));
	std::FILE* handle = nullptr;
	if (_wfopen_s(&handle, path.c_str(), wideMode.c_str()) != 0)
		return nullptr;
	return handle;
#else
	return std::fopen(path.c_str(), mode);
#endif
}

std::optional<std::string> readFile(const fs::path& path) {
	std::FILE* handle = openFile(path, "rb");
	if (!handle)
		return std::nullopt;
	std::string content;
	char buffer[8192];
	size_t got = 0;
	while ((got = std::fread(buffer, 1, sizeof(buffer), handle)) > 0)
		content.append(buffer, got);
	std::fclose(handle);
	return content;
}

// Absolute path of the running binary -- what the refusal names, and the anchor
// every other path in this file is measured from.
std::string executablePath() {
#ifdef _WIN32
	std::wstring buffer(32768, L'\0');
	const DWORD written = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
	buffer.resize(written);
	const int bytes = WideCharToMultiByte(CP_UTF8, 0, buffer.data(), static_cast<int>(buffer.size()),
		nullptr, 0, nullptr, nullptr);
	std::string utf8(static_cast<size_t>(bytes), '\0');
	WideCharToMultiByte(CP_UTF8, 0, buffer.data(), static_cast<int>(buffer.size()),
		utf8.data(), bytes, nullptr, nullptr);
	return utf8;
#else
	char buffer[4096];
	const ssize_t written = readlink("/proc/self/exe", buffer, sizeof(buffer) - 1);
	if (written > 0) {
		buffer[written] = '\0';
		return std::string(buffer);
	}
	return pathToUtf8(fs::current_path() / "ask_user_gate");
#endif
}

bool isWindowsHost() {
#ifdef _WIN32
	return true;
#else
	return false;
#endif
}

const std::string kSelf = executablePath();
const std::string kHere = pathToUtf8(pathFromUtf8(kSelf).parent_path());

// ---------------------------------------------------------------------------
// Constants mirrored from the reference
// ---------------------------------------------------------------------------

// The scripts the refusals below send the caller to. They ship in ../bin.
constexpr std::string_view kShippedTools[] = {"replace_in_file.py", "try_patch.py"};

// What a `tools/<name>.py` in a checkout must contain to be recognised as a
// stand-in for one of those rather than an unrelated script of the same name.
constexpr std::string_view kToolMarker = "ask-user-gate";

// The marker that turns the gate off for one command, matched case-insensitively.
constexpr std::string_view kMarker = "allowaskuser";

// Hard limit of the command analyser inside Claude Code (MAX_COMMAND_LENGTH).
constexpr size_t kMaxCommandLength = 10000;

constexpr std::string_view kBashTools[] = {"Bash"};
constexpr std::string_view kPowerShellTools[] = {"PowerShell"};
// Monitor carries a `command` of its own and runs it in the same local shell,
// under a tool name allow-rules written `Bash(...)` do not cover.
constexpr std::string_view kMonitorTools[] = {"Monitor"};

template <size_t N>
bool contains(const std::string_view (&list)[N], std::string_view value) {
	for (std::string_view item : list)
		if (item == value)
			return true;
	return false;
}

// The shell's working directory, from the hook payload. Empty in standalone
// use, where the process's own directory is the same thing. See callerDir().
std::string gCallerCwd;

constexpr std::string_view kSleepFix = R"GATE(wait with a tool, not with the clock. Three replacements, in order:
       (1) run the long command in the FOREGROUND with the tool's `timeout` parameter (up to 600000 ms) -- the call blocks for you, so there is nothing left to sleep for;
       (2) wait for a CONDITION with the Monitor tool (it is deferred: run ToolSearch("select:Monitor") first, then give it an until-loop);
       (3) start the work with the tool's `run_in_background` parameter and let the completion notification reach you.
       A SUBAGENT is not woken by its own background job -- only the main loop is -- so for a subagent (3) means no wakeup at all: run it in the foreground instead. A wait longer than the 10-minute foreground cap is the orchestrator's work, not the subagent's: report and hand it back.
       If you truly must idle, one long call costs one prompt and a loop of short ones costs a prompt per iteration.)GATE";

constexpr std::string_view kMonitorSleepFix = R"GATE(a one-shot wait (`break` when the thing is done) is not what Monitor is for -- its own description sends that case to a foreground call or to Bash `run_in_background`.
       (1) run the work itself in the FOREGROUND with the tool's `timeout` parameter (up to 600000 ms) instead of starting it detached and watching for its death;
       (2) if you are a SUBAGENT, this is the only option: background events do not re-invoke you, so a Monitor armed by a subagent notifies nobody and only burns its timeout. A wait longer than the foreground cap is the orchestrator's work -- report and hand it back.
       Note also that allow-rules are written `Bash(...)` and do not cover Monitor, so its command asks the human even when the same text would have been allowed as a Bash call.)GATE";

// TASK_FOLLOW_FIX: the refusal that is not about a prompt -- `tail -f` on a
// background task's output file outlives the task. Rationale in the reference.
constexpr std::string_view kTaskFollowFix = R"GATE(a background task's output file stops growing when the task ends, but `tail -f` on it never ends: the watcher outlives the job, and a headless `claude -p` run does not exit while its own Monitor or background shell is alive, so the loop that started it stalls after `done` until the timeout.
       (1) you already get the task's completion notification: wait for it, then Read the output file;
       (2) if you need the lines as they come, run the work in the FOREGROUND with the tool's `timeout` parameter instead of detaching it and following its file;
       (3) a SUBAGENT gets no notification from its own background job, so for it only (2) applies.)GATE";

// TAIL_WORD_BREAK / TAIL_COMMAND_END.
constexpr std::string_view kTailWordBreak = " \t\n;&|(){}";
constexpr std::string_view kTailCommandEnd = "|;&\n";

constexpr std::string_view kChainFix = R"GATE(this chain also moves the working directory, so where the rest of it runs stops being a static fact and no relative path in it can be resolved. Name the directory with the tool's own flag (--cwd / --prefix / -C) or an absolute path instead of `cd X && ...`, and keep one command per call.)GATE";

constexpr std::string_view kChainFixWindowsNote = R"GATE( On Windows this one is unappealable: the write target is relative, and under Git Bash the working directory a chain ends in cannot be determined statically, so the analyser cannot check that target and refuses to delegate the decision at all.)GATE";

constexpr std::string_view kBraceFix = R"GATE(keep the payload out of the command line: write it to a file with the Write tool and let the command be a call to that file, or quote the whole argument so the braces sit inside a string.)GATE";

constexpr std::string_view kBackgroundFix = R"GATE(use the tool's run_in_background parameter instead of detaching with `&`.)GATE";

constexpr std::string_view kLengthFix = R"GATE(above that limit the command cannot be parsed at all and the decision is forced to 'ask the human' whatever the allow-rules say. Move the payload into a file written with the Write tool and keep the command a short call to it.)GATE";

// ---------------------------------------------------------------------------
// Where the refusals point
// ---------------------------------------------------------------------------

// The directory a relative path in a refusal will be resolved against: the
// shell's, from the payload, not the project root.
std::string callerDir() {
	if (!gCallerCwd.empty())
		return gCallerCwd;
	return pathToUtf8(fs::current_path());
}

// Is that OUR script, or something else that happens to share its name?
bool isOurCopy(const fs::path& path) {
	std::FILE* handle = openFile(path, "rb");
	if (!handle)
		return false;
	std::string head(4096, '\0');
	const size_t got = std::fread(head.data(), 1, head.size(), handle);
	std::fclose(handle);
	head.resize(got);
	return head.find(kToolMarker) != std::string::npos;
}

// Where one of kShippedTools sits on THIS machine, absolute. The layout
// `hooks/<this binary>` beside `bin/<tool>` is a fact about the plugin, so the
// `..` hop is too; checkPaths() asks the filesystem whether it still holds.
std::string shippedPath(std::string_view name) {
	return pathToUtf8((pathFromUtf8(kHere) / ".." / "bin" / pathFromUtf8(name)).lexically_normal());
}

// How to spell one of kShippedTools so that THIS machine can run it. A checkout
// that keeps its own stand-ins under `tools/` gets the short, already-familiar
// path -- but only when that path resolves from where the command will actually
// run. Anywhere else gets the absolute path to the copy that shipped here.
std::string toolPath(std::string_view name, std::optional<std::string> base = std::nullopt) {
	const std::string resolved = base ? *base : callerDir();
	if (isOurCopy(pathFromUtf8(resolved) / "tools" / pathFromUtf8(name)))
		return std::string("tools/") + std::string(name);
	return shippedPath(name);
}

// ---------------------------------------------------------------------------
// The four patterns of the reference, compiled by CTRE
//
// Each pattern is the reference's source verbatim, save for one character:
// every `\s*` is written possessive, `\s*+`. That is what makes CTRE usable on
// this input at all. Its greedy repeat backtracks by RECURSION, one frame per
// character consumed, so a long run of whitespace blows the stack -- an SEH
// exception `catch (...)` in main() never sees, i.e. a dead hook instead of one
// that fails open. CTRE makes a greedy repeat possessive on its own when it can
// prove nothing after it starts the same way, but it cannot see through a
// lookahead: with a plain `\s*`, `echo >` plus 1M spaces exited 0xC00000FD in
// RELATIVE_REDIRECT (measured 2026-09-23; parity_check.py has the case). A
// possessive repeat is a loop, and it matches exactly what the greedy one does
// here, because what must match after every `\s*` cannot start with
// whitespace (in RELATIVE_REDIRECT that is the class after the lookahead), so
// max-munch is the only viable split.
//
// Python's `\s`, `\d`, `\b` and `\w` are what re.ASCII makes them, and so are
// CTRE's over `char`: `\s` is [ \t\n\v\f\r], `\d` is [0-9], `\b` borders
// [A-Za-z0-9_], and a UTF-8 byte of a non-ASCII character is none of these --
// NBSP stays a word character's neighbour, not a separator, and `sleep ٣٠` is
// not a duration. CTRE's `^` and `$` outside multiline mode are the subject's
// ends; Python's `$` also matches before a final `\n`, which cannot differ in
// CD_COMMAND because its `$` sits in `(?:\s|$)` and `\s` takes that `\n` anyway.
// re.IGNORECASE becomes ctre::case_insensitive, which folds ASCII letters only,
// as re.ASCII makes Python do (the Kelvin sign is not a `k`).
// ---------------------------------------------------------------------------

// CD_COMMAND
bool matchesCdCommand(std::string_view text) {
	return static_cast<bool>(ctre::search<
		R"((?:^|[;&|(){}\n])\s*+(?:cd|pushd|popd|chdir|[Ss]et-[Ll]ocation|sl)(?:\s|$))">(text));
}

// SLEEP_COMMAND. The `\b(?:do|then|else)\s` alternative CONSUMES the
// whitespace, which is how `; do sleep 30` is caught -- the shape that smuggles
// a foreground `sleep` past the Bash tool's own block on it.
bool matchesSleepCommand(std::string_view text) {
	return static_cast<bool>(ctre::search<
		R"((?:^|[;&|(){}\n]|\b(?:do|then|else)\s)\s*+sleep\b\s*+[\d$])">(text));
}

// START_SLEEP_COMMAND, re.IGNORECASE. The flag covers the WHOLE pattern, so
// `THEN Start-Sleep` is caught here while SLEEP_COMMAND, which carries no
// flag, requires a lowercase `then`.
bool matchesStartSleepCommand(std::string_view text) {
	return static_cast<bool>(ctre::search<
		R"((?:^|[;&|(){}\n]|\b(?:do|then|else)\s)\s*+start-sleep\b)",
		ctre::case_insensitive>(text));
}

// RELATIVE_REDIRECT. Only used to explain the chain finding better on Windows.
// The trailing `+` is possessive too: only whether a match exists is asked, and
// the class it repeats has nothing after it to give characters back to.
bool matchesRelativeRedirect(std::string_view text) {
	return static_cast<bool>(ctre::search<
		R"(>>?\s*+(?!/|[A-Za-z]:[\\/]|&)([^\s|;&<>()]++))">(text));
}

// ---------------------------------------------------------------------------
// The scanner
// ---------------------------------------------------------------------------

struct Finding {
	std::string reason;
	std::string fix;
	// Chain findings survive only when the command also moves the working
	// directory; everything else is refused on its own.
	bool chain = false;
	// Refused because the command would outlive its job, not because it would
	// ask. render() words the refusal for this case when it is the only one.
	bool hang = false;
};

// Walk the command outside quotes, reporting separators and heredocs. A
// PowerShell `$( ... )` inside a double-quoted string counts as outside: it is
// command text. Quote tracking is what makes this usable: `python -c 'a; b'` keeps its semicolon
// inside a string and is not a chain, while `a; b` is. The escape character
// differs per shell -- backslash in sh, backtick in PowerShell, where a
// trailing backslash in a Windows path would otherwise eat the closing quote
// and desynchronise the whole scan.
std::vector<Finding> scanShellSyntax(const std::string& command, std::string_view shell,
		bool windows, std::string_view sleepFix) {
	const char escape = (shell == "bash") ? '\\' : '`';
	std::vector<Finding> findings;
	std::vector<std::string> seen;

	auto report = [&](std::string_view token, size_t index, std::string reason,
			std::string fix, bool chain = false) {
		// One line per kind of violation, not per occurrence.
		std::string key(token);
		if (std::find(seen.begin(), seen.end(), key) != seen.end())
			return;
		seen.push_back(std::move(key));
		reason += " (at offset " + std::to_string(codePointCount(std::string_view(command).substr(0, index))) + ")";
		findings.push_back(Finding{std::move(reason), std::move(fix), chain});
	};

	std::string chainFix(kChainFix);
	if (windows && matchesRelativeRedirect(command))
		chainFix += kChainFixWindowsNote;
	const auto heredocFix = [] {
		return "write files with the Write tool, edit them with Edit, and do "
		"scripted replacements with " + toolPath("replace_in_file.py") + ". If the content must "
		"be produced by a program, let the script write the file and keep the command a call to "
		"that script.";
	};

	size_t i = 0;
	const size_t n = command.size();
	char quote = '\0';
	int braces = 0;              // depth of `{ ... }` outside quotes, for the Bash quote rule
	std::string plain;           // the command with quoted runs blanked out
	plain.reserve(n);
	const bool powershell = shell == "powershell";
	// PowerShell only: the open groups, innermost last -- '(' a paren, '$' a
	// subexpression opened INSIDE a double-quoted string (its `)` reopens that
	// string), '{' a brace group (a `)` inside one closes nothing). A string's
	// `$( ... )` is executable text with a quote state of its own, so `"$(Start-Sleep 1)"` waits and
	// `"$(Write-Output '"')"` does not close the outer string on its inner `"`.
	// A hash literal `@{ ... }` is scanned as ordinary command text on purpose:
	// its newlines do separate commands and a value after `=` is executable
	// (`@{ a =\n Start-Sleep 1 }` waits), so exempting its `;`/newline/keys
	// opened bypasses for a rare false refusal (reverted 2026-11-29).
	std::vector<char> nest;
	while (i < n) {
		const char c = command[i];
		if (quote != '\0') {
			if (c == escape && quote == '"' && i + 1 < n) {
				i += 2;
				continue;
			}
			if (powershell && quote == '"' && c == '$' && i + 1 < n && command[i + 1] == '(') {
				// Known limits: a `)` in a `<# ... #>` comment ends it early
				// (`"$(<# ) #> Start-Sleep 1)"` passes); text glued after the
				// closing `)` can read as a command word (`"$(Get-Date)"x`).
				nest.push_back('$');
				quote = '\0';
				plain.push_back('(');  // the subexpression starts a command
				i += 2;
				continue;
			}
			if (c == quote)
				quote = '\0';
			i += 1;
			continue;
		}
		// From here on we are at top level, so `plain` gets this character -- a
		// quoted run collapses to one space, which keeps words apart without
		// letting a string body look like a command word.
		plain.push_back((c == '\'' || c == '"') ? ' ' : c);
		if (c == escape && i + 1 < n) {
			i += 2;  // escaped char, including a line continuation
			continue;
		}
		if (c == '\'' || c == '"') {
			if (braces > 0 && shell == "bash") {
				// The analyser reads a quote inside unquoted braces as expansion
				// obfuscation and asks a human. `awk '{print "x"}'` is fine (the
				// braces are inside the quotes, not the other way round); a
				// heredoc body or a bare ${VAR:-"x"} is not.
				// Bash only: in PowerShell `{ ... }` is a script block, where
				// quotes are ordinary -- `Where-Object { $_.Name -match 'x' }`
				// passed the harness without a prompt (measured 2026-11-29).
				report("{", i, "quote character inside unquoted `{ ... }` -- read as expansion "
					"obfuscation", std::string(kBraceFix));
			}
			quote = c;
			i += 1;
			continue;
		}
		if (c == '{') {
			braces += 1;
			if (powershell)
				nest.push_back('{');
			i += 1;
			continue;
		}
		if (c == '}') {
			braces = std::max(0, braces - 1);
			if (powershell && !nest.empty() && nest.back() == '{')
				nest.pop_back();
			i += 1;
			continue;
		}
		if (powershell && c == '(') {
			nest.push_back('(');
			i += 1;
			continue;
		}
		if (powershell && c == ')') {
			if (!nest.empty() && (nest.back() == '(' || nest.back() == '$')) {
				if (nest.back() == '$')
					quote = '"';  // back inside the string the `$(` was in
				nest.pop_back();
			}
			i += 1;
			continue;
		}
		if (c == '#' && (i == 0 || command[i - 1] == ' ' || command[i - 1] == '\t'
				|| command[i - 1] == '\n')) {
			const size_t newline = command.find('\n', i);
			if (newline == std::string::npos)
				break;
			i = newline;  // the newline itself is still a top-level separator
			continue;
		}

		const std::string_view two = std::string_view(command).substr(i, 2);
		if (two == "&&" || two == "||") {
			report(two, i, "shell chain operator `" + std::string(two) + "` in a chain that "
				"changes directory", chainFix, true);
			i += 2;
			continue;
		}
		if (two == "<<") {
			if (std::string_view(command).substr(i, 3) == "<<<") {
				i += 3;  // here-string: one line, not a file body
				continue;
			}
			report("<<", i, "heredoc (`<<`) -- a file written by the command body", heredocFix());
			i += 2;
			continue;
		}
		if ((two == "@'" || two == "@\"") && powershell) {
			report("@'", i, "PowerShell here-string -- a file written by the command body",
				heredocFix());
			i += 2;
			continue;
		}
		if (c == ';') {
			report(";", i, "command separator `;` in a chain that changes directory", chainFix, true);
			i += 1;
			continue;
		}
		if (c == '\n') {
			report("\n", i, "newline outside quotes -- a second command on its own line, in a "
				"chain that changes directory", chainFix, true);
			i += 1;
			continue;
		}
		if (c == '&') {
			// `2>&1`, `&>file`, `|&` are redirections, not backgrounding.
			//
			// `i == 0` is the third exemption and it is load-bearing, not an
			// off-by-one: the reference spells the guard `prev not in "><|"`
			// with `prev = command[i - 1] if i else ""`, and in Python the
			// EMPTY string is a substring of every string, so a leading `&` is
			// never reported there. Which is the right answer -- a command
			// starting with `&` is not backgrounding anything, it is
			// PowerShell's call operator, the spelling the PowerShell tool's own
			// description recommends for an exe path with spaces. Dropping this
			// turned `& "C:\Program Files\App\app.exe"` into a refusal that told
			// the agent to use run_in_background.
			//
			// A PowerShell call operator past offset 0 (`{ & 'Get-Date' }`) is
			// refused too: exempting "an `&` where a command starts" let `x= &`
			// and `` `; & `` detach, and a quoted command name is blanked out of
			// `plain`, hiding `& 'Start-Sleep' 1` (reverted 2026-11-29).
			const char previous = i ? command[i - 1] : '\0';
			const bool redirect = i == 0 || previous == '>' || previous == '<'
				|| previous == '|' || (i + 1 < n && command[i + 1] == '>');
			if (!redirect)
				report("&", i, "backgrounding `&`", std::string(kBackgroundFix));
			i += 1;
			continue;
		}
		i += 1;
	}

	// Offsets are deliberately absent here: `plain` drops quoted runs rather
	// than blanking them, so its indices are not the command's.
	if (matchesSleepCommand(plain) || matchesStartSleepCommand(plain))
		findings.push_back(Finding{"waiting by the clock (`sleep`)", std::string(sleepFix), false});
	if (!matchesCdCommand(plain)) {
		// A chain of allow-listed commands appears to be matched fine; it is the
		// directory change that defeats the analyser. See CD_COMMAND.
		std::erase_if(findings, [](const Finding& finding) { return finding.chain; });
	}
	return findings;
}

// shlex.split(command, posix=True). Raises on an unterminated quote or a
// dangling escape, which the caller answers with a plain whitespace split --
// the same fallback the reference takes.
bool shlexSplit(const std::string& command, std::vector<std::string>& tokens) {
	// shlex.whitespace is exactly ' \t\r\n' -- NOT isSpaceChar's set, which also
	// carries `\v` and `\f`. With those in, `sed\v-i x` split into two tokens
	// here and stayed one word in the reference, so the port refused a command
	// the reference allowed.
	auto isShlexSpace = [](char c) {
		return c == ' ' || c == '\t' || c == '\r' || c == '\n';
	};
	tokens.clear();
	std::string token;
	bool started = false;  // a quoted empty string is still a token
	size_t i = 0;
	const size_t n = command.size();
	while (i < n) {
		const char c = command[i];
		if (isShlexSpace(c)) {
			if (started) {
				tokens.push_back(token);
				token.clear();
				started = false;
			}
			++i;
			continue;
		}
		started = true;
		if (c == '\\') {
			if (i + 1 >= n)
				return false;  // ValueError: No escaped character
			token.push_back(command[i + 1]);
			i += 2;
			continue;
		}
		if (c == '\'') {
			const size_t close = command.find('\'', i + 1);
			if (close == std::string::npos)
				return false;  // ValueError: No closing quotation
			token.append(command, i + 1, close - i - 1);
			i = close + 1;
			continue;
		}
		if (c == '"') {
			++i;
			bool closed = false;
			while (i < n) {
				if (command[i] == '"') {
					closed = true;
					++i;
					break;
				}
				if (command[i] == '\\') {
					if (i + 1 >= n)
						return false;
					// Inside double quotes a backslash escapes only `"` and `\`
					// (shlex.escapedquotes is '"', shlex.escape is '\\');
					// anything else, `'` included, keeps the backslash too.
					const char next = command[i + 1];
					if (next != '"' && next != '\\')
						token.push_back('\\');
					token.push_back(next);
					i += 2;
					continue;
				}
				token.push_back(command[i]);
				++i;
			}
			if (!closed)
				return false;
			continue;
		}
		token.push_back(c);
		++i;
	}
	if (started)
		tokens.push_back(token);
	return true;
}

void whitespaceSplit(const std::string& command, std::vector<std::string>& tokens) {
	tokens.clear();
	size_t i = 0;
	while (i < command.size()) {
		while (i < command.size() && isSpaceChar(command[i]))
			++i;
		const size_t start = i;
		while (i < command.size() && !isSpaceChar(command[i]))
			++i;
		if (i > start)
			tokens.push_back(command.substr(start, i - start));
	}
}

// `sed -i` -- a file rewritten by the command body, and on no allow-list.
std::vector<Finding> scanSedInPlace(const std::string& command) {
	std::vector<std::string> tokens;
	if (!shlexSplit(command, tokens))
		whitespaceSplit(command, tokens);
	for (size_t index = 0; index < tokens.size(); ++index) {
		const std::string& token = tokens[index];
		if (token != "sed" && !endsWith(token, "/sed"))
			continue;
		for (size_t rest = index + 1; rest < tokens.size(); ++rest) {
			const std::string& arg = tokens[rest];
			if (arg == "|" || arg == ";" || arg == "&&" || arg == "||")
				break;
			if (arg != "--in-place" && !startsWith(arg, "--in-place=")) {
				// A short-flag cluster carrying `i`, with `-i.bak`'s suffix cut off.
				std::string head = arg.substr(0, arg.find('.'));
				const size_t dashes = head.find_first_not_of('-');
				head = (dashes == std::string::npos) ? std::string() : head.substr(dashes);
				const bool shortFlagWithI = arg.size() > 1 && arg[0] == '-' && arg[1] != '-'
					&& head.find('i') != std::string::npos;
				if (!shortFlagWithI)
					continue;
			}
			return {Finding{"`sed -i`",
				"use " + toolPath("replace_in_file.py") + " (it refuses to write when the match "
				"count is not the one you named, so a wrong pattern cannot pass as a successful "
				"edit), or " + toolPath("try_patch.py") + " when the edit is temporary and must "
				"be undone after a test run.", false}};
		}
	}
	return {};
}

// is_follow_flag: `-f`, `-F`, a short cluster carrying one, or `--follow[=...]`.
bool isFollowFlag(std::string_view token) {
	if (token == "--follow" || startsWith(token, "--follow="))
		return true;
	if (token.size() < 2 || token[0] != '-' || token[1] == '-')
		return false;
	bool follow = false;
	for (size_t i = 1; i < token.size(); ++i) {
		const char c = token[i];
		const bool alnum = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
		if (!alnum)
			return false;
		if (c == 'f' || c == 'F')
			follow = true;
	}
	return follow;
}

// is_task_output: does the path end in `tasks/<name>.output`, either slash?
bool isTaskOutput(std::string_view token) {
	std::string path(token);
	std::replace(path.begin(), path.end(), '\\', '/');
	const size_t last = path.rfind('/');
	if (last == std::string::npos)
		return false;
	const std::string_view name = std::string_view(path).substr(last + 1);
	const std::string_view parent = std::string_view(path).substr(0, last);
	const size_t before = parent.rfind('/');
	const std::string_view dir = before == std::string_view::npos ? parent : parent.substr(before + 1);
	static constexpr std::string_view suffix = ".output";
	return dir == "tasks" && name.size() > suffix.size() && endsWith(name, suffix);
}

// tail_arguments: the words of the simple command after a `tail` at `start`,
// quotes stripped and backslashes kept literally.
std::vector<std::string> tailArguments(const std::string& command, size_t start) {
	std::vector<std::string> tokens;
	std::string token;
	bool started = false;
	char quote = '\0';
	for (size_t i = start; i < command.size(); ++i) {
		const char c = command[i];
		if (quote != '\0') {
			if (c == quote)
				quote = '\0';
			else
				token.push_back(c);
		} else if (c == '\'' || c == '"') {
			quote = c;
			started = true;
		} else if (kTailCommandEnd.find(c) != std::string_view::npos) {
			break;
		} else if (c == ' ' || c == '\t') {
			if (started) {
				tokens.push_back(token);
				token.clear();
				started = false;
			}
		} else {
			token.push_back(c);
			started = true;
		}
	}
	if (started)
		tokens.push_back(token);
	return tokens;
}

// scan_task_follow: `tail -f` on a background task's output file.
std::vector<Finding> scanTaskFollow(const std::string& command) {
	char quote = '\0';
	const size_t n = command.size();
	for (size_t i = 0; i < n; ++i) {
		const char c = command[i];
		if (quote != '\0') {
			if (c == quote)
				quote = '\0';
		} else if (c == '\'' || c == '"') {
			quote = c;
		} else if ((i == 0 || kTailWordBreak.find(command[i - 1]) != std::string_view::npos)
				&& command.compare(i, 4, "tail") == 0
				&& i + 4 < n && (command[i + 4] == ' ' || command[i + 4] == '\t')) {
			const std::vector<std::string> words = tailArguments(command, i + 4);
			const bool follow = std::any_of(words.begin(), words.end(),
				[](const std::string& word) { return isFollowFlag(word); });
			const bool task = std::any_of(words.begin(), words.end(),
				[](const std::string& word) { return isTaskOutput(word); });
			if (follow && task) {
				Finding finding{"following a background task's output file with `tail -f` (at offset "
					+ std::to_string(codePointCount(std::string_view(command).substr(0, i))) + ")",
					std::string(kTaskFollowFix), false};
				finding.hang = true;
				return {finding};
			}
		}
	}
	return {};
}

constexpr std::string_view kReadFix = "Use the Read tool.";
constexpr std::string_view kEncodingFix = "Use the Read tool, or pass -Encoding utf8 for UTF-8 files "
	"or -Encoding Default for files in the system ANSI code page.";

bool localProbePath(const fs::path& path) {
#ifdef _WIN32
	// Reject network shares and device namespaces lexically, including when
	// a relative argument inherited its root from the hook payload's cwd.
	const auto drive = path.root_name().native();
	if (!path.is_absolute() || drive.size() != 2 || drive[1] != L':')
		return false;
	const UINT type = GetDriveTypeW((drive + L"\\").c_str());
	return type != DRIVE_REMOTE && type != DRIVE_UNKNOWN && type != DRIVE_NO_ROOT_DIR;
#else
	(void)path;
	return false;
#endif
}

// Claude Code prefers pwsh.exe on PATH, then falls back to powershell.exe.
// https://code.claude.com/docs/en/tools-reference#enable-the-powershell-tool
// CLAUDE_CODE_SHELL selects the Bash tool's shell only.
bool legacyPowerShellOnPath() {
#ifdef _WIN32
	std::wstring value(32768, L'\0');
	const DWORD size = GetEnvironmentVariableW(L"PATH", value.data(), static_cast<DWORD>(value.size()));
	if (!size || size >= value.size())
		return false;
	std::wstring_view remaining(value.data(), size);
	bool legacyFound = false;
	while (!remaining.empty()) {
		const size_t end = remaining.find(L';');
		auto entry = remaining.substr(0, end);
		remaining.remove_prefix(end == remaining.npos ? remaining.size() : end + 1);
		if (entry.starts_with(L'"') && entry.ends_with(L'"') && entry.size() >= 2)
			entry = entry.substr(1, entry.size() - 2);
		if (entry.empty())
			continue;
		const fs::path dir(entry);
		if (!localProbePath(dir))
			return false;
		std::error_code ec;
		if (fs::is_regular_file(dir / L"pwsh.exe", ec))
			return false;
		legacyFound = legacyFound || fs::is_regular_file(dir / L"powershell.exe", ec);
	}
	return legacyFound;
#else
	return false;
#endif
}

bool usesLegacyPowerShell(std::string_view executable) {
	if (!executable.empty())
		return toLowerAscii(pathToUtf8(pathFromUtf8(executable).filename())) == "powershell.exe";
	static const bool legacy = legacyPowerShellOnPath();
	return legacy;
}

std::string_view contentEncodingAdvice(const fs::path& path, const std::string& executable) {
	if (!localProbePath(path) || !usesLegacyPowerShell(executable))
		return {};
	std::error_code error;
	if (!fs::is_regular_file(path, error))
		return {};
	// First high byte at offset <= 684 in all 84 non-ASCII docs/*.md (recursive, 2026-12-01).
	char buffer[4096];
	std::ifstream file(path, std::ios::binary);
	file.read(buffer, sizeof buffer);
	if (file.bad())
		return {};
	const std::string_view sample(buffer, static_cast<size_t>(file.gcount()));
	using namespace std::string_view_literals;
	// Keep embedded NULs in UTF-32 BOMs and check the longer marks first.
	if (sample.starts_with("\x00\x00\xfe\xff"sv) || sample.starts_with("\xff\xfe\x00\x00"sv) ||
			sample.starts_with("\xef\xbb\xbf") || sample.starts_with("\xff\xfe") ||
			sample.starts_with("\xfe\xff"))
		return {};
	if (std::none_of(sample.begin(), sample.end(), [](unsigned char c) { return c >= 128; }))
		return {};
	// BOM-less encodings can share identical bytes. Non-whitespace C0
	// controls (including NUL) may be halves of UTF-16 code units.
	const bool hasControl = std::any_of(sample.begin(), sample.end(), [](unsigned char byte) {
		return byte < 32 && !(byte >= 9 && byte <= 13);
	});
	return hasControl ? kReadFix : kEncodingFix;
}

std::string_view probeWithDeadline(fs::path path, std::string executable) {
	// The slower Python twin took 70 and 78 ms for a cold local drive/PATH/4 KiB probe
	// (2026-12-01). Even a fixed drive can redirect an open through a network junction.
	constexpr auto deadline = std::chrono::milliseconds(500);
	std::packaged_task<std::string_view()> task([path = std::move(path), executable = std::move(executable)] {
		return contentEncodingAdvice(path, executable);
	});
	auto result = task.get_future();
	// A packaged_task future, unlike the last std::async future, never joins on destruction.
	std::thread(std::move(task)).detach();
	return result.wait_for(deadline) == std::future_status::ready ? result.get() : std::string_view{};
}

// shlexSplit consumes Windows backslashes and scanShellSyntax masks quoted
// paths. Only inspect a file after matching the entire literal invocation.
std::string_view needsEncoding(std::string_view command, std::string_view executable) {
	const auto prefix = ctre::starts_with<
		R"READ([ \t]*(?:get-content|gc|cat|type)[ \t]+(?:-raw[ \t]+)?(?:(?:-literalpath|-path)[ \t]+)?)READ", ctre::case_insensitive>(command);
	if (!prefix)
		return {};
	command.remove_prefix(prefix.size());
	const auto pathWord = ctre::starts_with<
		R"READ("[^"$`\x00-\x1f]+"|'[^'\x00-\x1f]+'|[a-z0-9_.:/\\\-\x80-\xff]+)READ",
		ctre::case_insensitive>(command);
	if (!pathWord)
		return {};
	command.remove_prefix(pathWord.size());
	const auto options = ctre::starts_with<
		R"((?:[ \t]+(?:-raw|-(?:totalcount|tail|head)[ \t]+[0-9]+))?[ \t]*)",
		ctre::case_insensitive>(command);
	command.remove_prefix(options.size());
	if (!ctre::match<R"((?:\|[ \t]*select-object[ \t]+-(?:first|last)[ \t]+[0-9]+[ \t]*)?(?:\r?\n)?)",
			ctre::case_insensitive>(command))
		return {};
	std::string_view name = pathWord.to_view();
	if (name.front() == '\'' || name.front() == '"') {
		name = name.substr(1, name.size() - 2);
	} else {
		// The bare-word regex consumes UTF-8 bytes. Reject Unicode argument
		// separators (ASCII space already ended the word) and parameter dashes.
		const std::u8string_view utf8(reinterpret_cast<const char8_t*>(name.data()), name.size());
		for (const char32_t ch : ctre::utf8_range(utf8))
			if ((ch >= 0x2000 && ch <= 0x200a) ||
					std::u32string_view(U"\u0085\u00a0\u1680\u2028\u2029\u202f\u205f\u3000").find(ch)
						!= std::u32string_view::npos)
				return {};
		if (startsWith(name, "–") || startsWith(name, "—") || startsWith(name, "―"))
			return {};
	}
	if (std::string_view("-~/\\").find(name.front()) != name.npos ||
			name.find_first_of("*?[]`") != name.npos)
		return {};
	for (std::string_view quote : {"‘", "’", "‚", "‛", "“", "”", "„"})
		if (name.find(quote) != name.npos)
			return {};
	const fs::path cwd = pathFromUtf8(callerDir());
	if (name.find(':') != name.npos) {
		if (!ctre::match<R"([a-zA-Z]:[^:]+)">(name))
			return {};
		if (name[2] != '/' && name[2] != '\\') {
			// The payload gives us only the current drive's working directory.
			if (toLowerAscii(pathToUtf8(cwd.root_name())) != toLowerAscii(name.substr(0, 2)))
				return {};
			name.remove_prefix(2);
		}
	}
	return probeWithDeadline(cwd / pathFromUtf8(name), std::string(executable));
}

// All reasons this command would stop for a human, or an empty list.
std::vector<Finding> scan(const std::string& command, std::string_view shell,
		std::optional<bool> windows = std::nullopt, std::string_view tool = "Bash",
		bool allowMarker = true, std::string_view executable = {}) {
	if (allowMarker && toLowerAscii(command).find(kMarker) != std::string::npos)
		return {};
	const bool onWindows = windows ? *windows : isWindowsHost();
	const std::string_view sleepFix = contains(kMonitorTools, tool) ? kMonitorSleepFix : kSleepFix;
	std::vector<Finding> findings;
	const size_t length = codePointCount(command);
	if (length > kMaxCommandLength) {
		findings.push_back(Finding{
			"the command is " + std::to_string(length) + " characters, over the analyser's "
			+ std::to_string(kMaxCommandLength) + "-character limit",
			std::string(kLengthFix), false});
	}
	const std::vector<Finding> syntax = scanShellSyntax(command, shell, onWindows, sleepFix);
	findings.insert(findings.end(), syntax.begin(), syntax.end());
	if (findings.empty() && onWindows && shell == "powershell") {
		const auto advice = needsEncoding(command, executable);
		if (!advice.empty())
			findings.push_back(Finding{"This BOM-less file contains non-ASCII bytes", std::string(advice), false});
	}
	if (shell == "bash") {
		const std::vector<Finding> sed = scanSedInPlace(command);
		findings.insert(findings.end(), sed.begin(), sed.end());
		const std::vector<Finding> follow = scanTaskFollow(command);
		findings.insert(findings.end(), follow.begin(), follow.end());
	}
	return findings;
}

// The refusal the agent reads, in place of the dialog the user would.
std::string render(const std::vector<Finding>& findings, bool includeEscapeHatch = true) {
	// Resolved, not hardcoded: the same gate is a plugin on one machine and a
	// loose hook on another, and a reader who has never seen this plugin needs
	// to know where the thing refusing their command lives.
	// A refusal made only of `hang` findings is not about a prompt.
	const bool hangOnly = std::all_of(findings.begin(), findings.end(),
		[](const Finding& finding) { return finding.hang; });
	const bool encodingOnly = findings.size() == 1 &&
		(findings.front().fix == kEncodingFix || findings.front().fix == kReadFix);
	std::string out = encodingOnly
		? "Blocked by " + kSelf + ": reading this file requires an explicit encoding.\n\n"
		: hangOnly
		? "Blocked by " + kSelf + ": this command would outlive the job it watches, so it was "
			"not run.\n\n"
		: "Blocked by " + kSelf + ": this command would stop the session on a permission prompt, "
			"so it was not run.\n\n";
	std::vector<std::string> said;  // several findings usually share one remedy
	for (const Finding& finding : findings) {
		out += "  - " + finding.reason + "\n";
		if (std::find(said.begin(), said.end(), finding.fix) == said.end()) {
			said.push_back(finding.fix);
			out += "    -> " + finding.fix + "\n";
		}
	}
	if (includeEscapeHatch) {
		out += hangOnly || encodingOnly
			? "\nIf you want this exact command anyway, add the marker `allowAskUser` to it (e.g. "
				"append ` # allowAskUser`) and it will be passed through unchanged."
			: "\nIf you want this exact command anyway and accept that the user will be asked, add "
				"the marker `allowAskUser` to it (e.g. append ` # allowAskUser`) and it will be passed "
				"through unchanged.";
	} else if (!out.empty() && out.back() == '\n') {
		out.pop_back();
	}
	return out;
}

std::optional<std::string> shellForTool(std::string_view toolName) {
	if (contains(kBashTools, toolName) || contains(kMonitorTools, toolName))
		return std::string("bash");
	if (contains(kPowerShellTools, toolName))
		return std::string("powershell");
	return std::nullopt;
}

// ---------------------------------------------------------------------------
// JSON: three strings out of the payload, a handful out of the hook configs,
// and one object back. Hand-written to keep the process free of dependencies
// and of anything that has to be constructed before the first useful byte.
// ---------------------------------------------------------------------------

struct Json {
	enum class Type { Null, Bool, Number, String, Array, Object };
	Type type = Type::Null;
	bool boolean = false;
	std::string text;
	std::vector<Json> items;
	std::vector<std::pair<std::string, Json>> members;

	// The LAST entry with that key, not the first: json.load() builds a dict, so
	// a repeated key keeps the last value, and the reference reads that dict.
	// Measured before it was a guess -- {"tool_name":"Read","tool_name":"Bash"}
	// had the reference denying and this port passing the command through.
	const Json* member(std::string_view key) const {
		if (type != Type::Object)
			return nullptr;
		for (size_t index = members.size(); index-- > 0;)
			if (members[index].first == key)
				return &members[index].second;
		return nullptr;
	}
	// The value at `key` if it is a string, else an empty string. Mirrors the
	// reference's `.get(key, "")` -- a payload of the wrong shape is not an
	// error, it is a call this gate has nothing to say about.
	std::string memberString(std::string_view key) const {
		const Json* found = member(key);
		return (found && found->type == Type::String) ? found->text : std::string();
	}
};

class JsonParser {
public:
	explicit JsonParser(std::string_view source) : source_(source) {}

	// Returns false on malformed input rather than throwing: every caller
	// answers a parse failure with "leave this call alone".
	bool parse(Json& out) {
		skipSpace();
		if (!parseValue(out))
			return false;
		skipSpace();
		return index_ >= source_.size();
	}

private:
	std::string_view source_;
	size_t index_ = 0;
	int depth_ = 0;

	// Recursion is the ONE failure this file cannot absorb. Everything else
	// unexpected reaches `catch (...)` in main() and fails open; a blown stack
	// is an SEH exception on Windows that `catch (...)` does not see, so the
	// process dies and the hook returns nothing at all. Measured before the
	// limit existed: 20 000 nested arrays exited 0xC00000FD, where the
	// reference merely hit RecursionError and failed open.
	//
	// A real payload nests three deep (`tool_input.command`), so this is not a
	// budget to tune -- it is a wall far enough away that no legitimate caller
	// can reach it. It is not fixed by swapping in a JSON library either:
	// nlohmann/json crashed the same way in the same test, because the
	// recursion that matters is in walking and destroying the tree.
	static constexpr int kMaxDepth = 200;

	class Nesting {
	public:
		explicit Nesting(int& depth) : depth_(depth) { ++depth_; }
		~Nesting() { --depth_; }
		bool tooDeep() const { return depth_ > kMaxDepth; }
	private:
		int& depth_;
	};

	// JSON's own whitespace, which is narrower than isSpaceChar: `\v` and `\f`
	// are NOT insignificant here, and accepting them would parse a payload the
	// reference's json.load rejects -- one half denying where the other fails
	// open is exactly the divergence this port must not have.
	void skipSpace() {
		while (index_ < source_.size()) {
			const char c = source_[index_];
			if (c != ' ' && c != '\t' && c != '\n' && c != '\r')
				return;
			++index_;
		}
	}

	bool literal(std::string_view word) {
		if (source_.compare(index_, word.size(), word) != 0)
			return false;
		index_ += word.size();
		return true;
	}

	static void appendUtf8(std::string& out, unsigned int code) {
		if (code < 0x80) {
			out.push_back(static_cast<char>(code));
		} else if (code < 0x800) {
			out.push_back(static_cast<char>(0xC0 | (code >> 6)));
			out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
		} else if (code < 0x10000) {
			out.push_back(static_cast<char>(0xE0 | (code >> 12)));
			out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
			out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
		} else {
			out.push_back(static_cast<char>(0xF0 | (code >> 18)));
			out.push_back(static_cast<char>(0x80 | ((code >> 12) & 0x3F)));
			out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
			out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
		}
	}

	bool parseHex4(unsigned int& value) {
		if (index_ + 4 > source_.size())
			return false;
		value = 0;
		for (int digit = 0; digit < 4; ++digit) {
			const char c = source_[index_ + static_cast<size_t>(digit)];
			value <<= 4;
			if (c >= '0' && c <= '9')
				value |= static_cast<unsigned int>(c - '0');
			else if (c >= 'a' && c <= 'f')
				value |= static_cast<unsigned int>(c - 'a' + 10);
			else if (c >= 'A' && c <= 'F')
				value |= static_cast<unsigned int>(c - 'A' + 10);
			else
				return false;
		}
		index_ += 4;
		return true;
	}

	bool parseString(std::string& out) {
		if (index_ >= source_.size() || source_[index_] != '"')
			return false;
		++index_;
		while (index_ < source_.size()) {
			const char c = source_[index_];
			if (c == '"') {
				++index_;
				return true;
			}
			// json.load is strict by default: a raw control character inside a
			// string is an error there, so it must be one here.
			if (static_cast<unsigned char>(c) < 0x20)
				return false;
			if (c != '\\') {
				out.push_back(c);
				++index_;
				continue;
			}
			++index_;
			if (index_ >= source_.size())
				return false;
			const char escape = source_[index_++];
			switch (escape) {
			case '"': out.push_back('"'); break;
			case '\\': out.push_back('\\'); break;
			case '/': out.push_back('/'); break;
			case 'b': out.push_back('\b'); break;
			case 'f': out.push_back('\f'); break;
			case 'n': out.push_back('\n'); break;
			case 'r': out.push_back('\r'); break;
			case 't': out.push_back('\t'); break;
			case 'u': {
				unsigned int code = 0;
				if (!parseHex4(code))
					return false;
				if (code >= 0xD800 && code <= 0xDBFF && index_ + 1 < source_.size()
						&& source_[index_] == '\\' && source_[index_ + 1] == 'u') {
					const size_t saved = index_;
					index_ += 2;
					unsigned int low = 0;
					if (parseHex4(low) && low >= 0xDC00 && low <= 0xDFFF)
						code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
					else
						index_ = saved;
				}
				appendUtf8(out, code);
				break;
			}
			default:
				return false;
			}
		}
		return false;
	}

	bool parseValue(Json& out) {
		const Nesting nesting(depth_);
		if (nesting.tooDeep())
			return false;
		if (index_ >= source_.size())
			return false;
		const char c = source_[index_];
		if (c == '"') {
			out.type = Json::Type::String;
			return parseString(out.text);
		}
		if (c == '{') {
			out.type = Json::Type::Object;
			++index_;
			skipSpace();
			if (index_ < source_.size() && source_[index_] == '}') {
				++index_;
				return true;
			}
			while (true) {
				skipSpace();
				std::string key;
				if (!parseString(key))
					return false;
				skipSpace();
				if (index_ >= source_.size() || source_[index_] != ':')
					return false;
				++index_;
				skipSpace();
				Json value;
				if (!parseValue(value))
					return false;
				out.members.emplace_back(std::move(key), std::move(value));
				skipSpace();
				if (index_ < source_.size() && source_[index_] == ',') {
					++index_;
					continue;
				}
				if (index_ < source_.size() && source_[index_] == '}') {
					++index_;
					return true;
				}
				return false;
			}
		}
		if (c == '[') {
			out.type = Json::Type::Array;
			++index_;
			skipSpace();
			if (index_ < source_.size() && source_[index_] == ']') {
				++index_;
				return true;
			}
			while (true) {
				skipSpace();
				Json value;
				if (!parseValue(value))
					return false;
				out.items.push_back(std::move(value));
				skipSpace();
				if (index_ < source_.size() && source_[index_] == ',') {
					++index_;
					continue;
				}
				if (index_ < source_.size() && source_[index_] == ']') {
					++index_;
					return true;
				}
				return false;
			}
		}
		if (c == 't') {
			out.type = Json::Type::Bool;
			out.boolean = true;
			return literal("true");
		}
		if (c == 'f') {
			out.type = Json::Type::Bool;
			out.boolean = false;
			return literal("false");
		}
		if (c == 'n') {
			out.type = Json::Type::Null;
			return literal("null");
		}
		// Numbers are accepted as json.load accepts them: JSON's number grammar
		// (json.scanner's NUMBER_RE spells it), the three constants it takes by
		// default, and Python's cap on integer literals below. A laxer reader
		// (strtod took `+1`, `01`, `1.`) denied payloads the reference fails
		// open on, and refusing NaN passed ones it denies. The value itself is
		// never read.
		out.type = Json::Type::Number;
		const std::string_view rest = source_.substr(index_);
		for (std::string_view constant : {std::string_view("NaN"), std::string_view("Infinity"),
				std::string_view("-Infinity")}) {
			if (startsWith(rest, constant)) {
				index_ += constant.size();
				return true;
			}
		}
		const auto number = ctre::starts_with<
			R"((-?(?:0|[1-9]\d*+))(\.\d++)?+([eE][+\-]?\d++)?+)">(rest);
		if (!number)
			return false;
		// A number with no fraction and no exponent becomes a Python int, and
		// int() refuses a string of more digits than sys.get_int_max_str_digits()
		// -- a ValueError the reference's bare `except` turns into fail-open.
		// Floats have no such cap, so `1…1.5` of any length parses on both sides.
		if (!number.get<2>() && !number.get<3>()) {
			const std::string_view integer = number.get<1>().to_view();
			const size_t digits = integer.size() - (startsWith(integer, "-") ? 1 : 0);
			const size_t limit = intMaxStrDigits();
			if (limit != 0 && digits > limit)
				return false;
		}
		index_ += number.size();
		return true;
	}

	// CPython's default for sys.get_int_max_str_digits(), or the environment's
	// override, which the reference inherits: the hook command starts it with
	// no -X option, so PYTHONINTMAXSTRDIGITS is the only other knob. 0 lifts
	// the cap. Read lazily: only an integer over 640 digits (Python's floor for
	// the setting) can get here with a question worth asking.
	static size_t intMaxStrDigits() {
		constexpr size_t kDefault = 4300;
		char value[32] = {};
#ifdef _WIN32
		const DWORD length = GetEnvironmentVariableA("PYTHONINTMAXSTRDIGITS", value, sizeof(value));
		if (length == 0 || length >= sizeof(value))
			return kDefault;
#else
		const char* found = std::getenv("PYTHONINTMAXSTRDIGITS");
		if (!found || std::strlen(found) >= sizeof(value))
			return kDefault;
		std::strcpy(value, found);
#endif
		size_t parsed = 0;
		for (const char* c = value; *c; ++c) {
			if (*c < '0' || *c > '9')
				return kDefault;
			parsed = parsed * 10 + static_cast<size_t>(*c - '0');
		}
		return value[0] ? parsed : kDefault;
	}
};

std::string jsonEscape(std::string_view text) {
	std::string out;
	out.reserve(text.size() + 16);
	for (char c : text) {
		switch (c) {
		case '"': out += "\\\""; break;
		case '\\': out += "\\\\"; break;
		case '\n': out += "\\n"; break;
		case '\r': out += "\\r"; break;
		case '\t': out += "\\t"; break;
		case '\b': out += "\\b"; break;
		case '\f': out += "\\f"; break;
		default:
			if (static_cast<unsigned char>(c) < 0x20) {
				char buffer[7];
				std::snprintf(buffer, sizeof(buffer), "\\u%04x", static_cast<unsigned char>(c));
				out += buffer;
			} else {
				out.push_back(c);
			}
		}
	}
	return out;
}

// ---------------------------------------------------------------------------
// Self-test
// ---------------------------------------------------------------------------

// One scanner case. The rows are generated from the reference's
// SELF_TEST_CASES by cpp/build.py (SELF_TEST_INC there says why the file is
// committed); edit the script's list, not the .inc.
struct SelfTestCase {
	std::string command;
	std::string shell;
	bool denied;
	std::string tool;
};

std::vector<SelfTestCase> selfTestCases() {
	return {
#include "kSelfTestCases.inc"
	};
}

std::vector<std::string> handledTools() {
	return {"Bash", "Monitor", "PowerShell"};  // sorted, as in the reference
}

// Every tool routed here must reach a shell, and nothing else may.
//
// The reference's check_wiring() does MORE than this: it opens every config
// that could be running the gate and asks whether the PreToolUse matcher names
// all three tools -- a check that exists because Monitor once missing from that
// matcher let the shape this gate refuses walk straight into a dialog. That
// half is deliberately NOT ported.
//
// It is a question about the MACHINE, not about an implementation: the answer
// is the same whichever copy asks it, and the script is always present (it is
// the reference, and it ships in the plugin) while this binary is a build an
// enthusiast opts into. Porting it would duplicate the one check whose output
// is not a verdict, teach a hand-written JSON reader to walk arbitrary
// settings.json files, and leave two places to keep in step for no coverage.
// cpp/parity_check.py runs the script's --self-test, so the wiring is still
// checked on every run of the gate that guards this pair.
std::pair<std::vector<std::string>, int> checkRouting() {
	std::vector<std::string> problems;
	const std::vector<std::string> handled = handledTools();
	const int checks = static_cast<int>(handled.size()) + 1;
	for (const std::string& tool : handled)
		if (!shellForTool(tool))
			problems.push_back("shellForTool(" + tool + ") is empty");
	if (shellForTool("Read"))
		problems.push_back("shellForTool routes a tool that carries no command");
	return {problems, checks};
}

// Both spellings toolPath() can produce must land on a real file.
//
// Without this the resolver is untestable in the only way that matters: its
// output is prose inside a refusal, which nothing compiles and nobody diffs, so
// a rename in ../bin or a wrong `..` hop would surface as an agent searching for
// a file that is not there. The last case is the one that earns the rest --
// `base` unset, the only spelling the hook ever uses.
std::pair<std::vector<std::string>, int> checkPaths() {
	std::vector<std::string> problems;
	int checks = 0;
	std::error_code error;
	fs::path root;
	for (int attempt = 0; attempt < 8; ++attempt) {
		const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
		root = fs::temp_directory_path(error) / ("ask_user_gate_selftest_"
			+ std::to_string(static_cast<unsigned long long>(stamp)) + "_" + std::to_string(attempt));
		if (!error && fs::create_directories(root, error) && !error)
			break;
		root.clear();
	}
	if (root.empty())
		return {{"cannot create a temporary directory to check the paths in"}, 1};
	fs::create_directories(root / "tools", error);
	const std::string rootUtf8 = pathToUtf8(root);

	// Give the fake checkout a `tools/<name>`, ours or a stranger's. The two
	// bodies differ only by the marker, which is the whole question isOurCopy()
	// answers -- writing them apart is how a test ends up planting a marked file
	// and asserting the unmarked answer.
	auto plant = [&](std::string_view name, bool ours) {
		const std::string body = ours
			? "# a stand-in, marked " + std::string(kToolMarker) + "\n"
			: std::string("# someone else's script of the same name\n");
		if (std::FILE* handle = openFile(root / "tools" / pathFromUtf8(name), "wb")) {
			std::fwrite(body.data(), 1, body.size(), handle);
			std::fclose(handle);
		}
	};

	for (std::string_view name : kShippedTools) {
		checks += 4;
		const std::string shipped = shippedPath(name);
		if (!fs::is_regular_file(pathFromUtf8(shipped), error))
			problems.push_back(std::string(name) + " is named in a refusal but is not shipped at "
				+ shipped);
		const std::string away = toolPath(name, rootUtf8);
		if (away != shipped)
			problems.push_back(std::string(name) + ": outside a repository the refusal names '"
				+ away + "', not the shipped copy");
		plant(name, true);
		// Not `near`: <windows.h> still defines it as an empty 16-bit macro.
		const std::string inRepo = toolPath(name, rootUtf8);
		if (inRepo != std::string("tools/") + std::string(name))
			problems.push_back(std::string(name) + ": a checkout with its own stand-in is told '"
				+ inRepo + "', not the short path");
		plant(name, false);
		const std::string stranger = toolPath(name, rootUtf8);
		if (stranger != shipped)
			problems.push_back(std::string(name) + ": an unrelated tools/" + std::string(name)
				+ " is handed out as '" + stranger + "' instead of being ignored");
		fs::remove(root / "tools" / pathFromUtf8(name), error);
	}

	// The default base, which is the only one the hook uses.
	checks += 2;
	const std::string restore = gCallerCwd;
	gCallerCwd = rootUtf8;
	{
		const std::string_view name = kShippedTools[0];  // the branch is the same for either name
		if (toolPath(name) != shippedPath(name))
			problems.push_back(std::string(name) + ": with no base given the resolver does not "
				"fall back to the shipped copy");
		plant(name, true);
		if (toolPath(name) != std::string("tools/") + std::string(name))
			problems.push_back(std::string(name) + ": with no base given the resolver does not "
				"read the caller's directory");
		// ... and standalone, where no payload said where the caller is.
		checks += 1;
		const fs::path here = fs::current_path(error);
		gCallerCwd.clear();
		fs::current_path(root, error);
		if (toolPath(name) != std::string("tools/") + std::string(name))
			problems.push_back(std::string(name) + ": with no payload the resolver does not fall "
				"back to the process's own directory");
		fs::current_path(here, error);
	}
	gCallerCwd = restore;
	fs::remove_all(root, error);
	return {problems, checks};
}

int selfTest() {
	int failures = 0;
	const std::vector<SelfTestCase> cases = selfTestCases();
	int checks = static_cast<int>(cases.size());
	const std::pair<std::vector<std::string>, int> groups[] = {checkRouting(), checkPaths()};
	const char* labels[] = {"routing", "paths"};
	for (size_t group = 0; group < std::size(groups); ++group) {
		checks += groups[group].second;
		for (const std::string& problem : groups[group].first) {
			failures += 1;
			std::fprintf(stderr, "FAIL [%s] %s\n", labels[group], problem.c_str());
		}
	}
	for (const SelfTestCase& test : cases) {
		const bool denied = !scan(test.command, test.shell, true, test.tool).empty();
		if (denied == test.denied)
			continue;
		failures += 1;
		const std::string shown = test.command.size() < 60 ? test.command
			: test.command.substr(0, 57) + "...";
		std::fprintf(stderr, "FAIL [%s/%s] '%s': %s, expected %s\n", test.shell.c_str(),
			test.tool.c_str(), shown.c_str(), denied ? "denied" : "allowed",
			test.denied ? "denied" : "allowed");
	}
	std::printf("%d/%d checks pass\n", checks - failures, checks);
	return failures ? 1 : 0;
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

std::string readAllStdin() {
#ifdef _WIN32
	_setmode(_fileno(stdin), _O_BINARY);
#endif
	std::string out;
	char buffer[8192];
	size_t got = 0;
	while ((got = std::fread(buffer, 1, sizeof(buffer), stdin)) > 0)
		out.append(buffer, got);
	return out;
}

void writeStdout(std::string_view text) {
	std::fwrite(text.data(), 1, text.size(), stdout);
}

constexpr std::string_view kUsage = R"GATE(usage: ask_user_gate [--check COMMAND | --check-file PATH | --self-test]
                     [--shell {bash,powershell}] [--tool NAME]
                     [--platform {auto,windows,posix}]

Refuse shell commands that would stop for a human permission prompt. Reads a
PreToolUse hook payload on stdin unless --check/--check-file/--self-test is
given. Exit 1 when a checked command is denied.

  --check COMMAND    scan one command and print the verdict; the empty command
                     is --check= (PowerShell 5.1 drops the "" of --check "")
  --check-file PATH  scan the command stored in a file (for the multi-line ones
                     an argument cannot carry)
  --shell SHELL      shell to assume (default: bash)
  --tool NAME        tool the command came from; only Monitor differs (its
                     remedy is not the same one) (default: Bash)
  --platform HOST    host the command would run on; only the Git Bash note
                     depends on it (default: auto)
  --self-test        run the built-in scanner, routing and path-resolver cases
                     (the hook WIRING is checked by ask_user_gate.py, which owns
                     that question for both halves)
)GATE";

// The command line. Its contract is the reference's build_parser(), token for
// token, so these are argparse's rules (_parse_optional and consume_optional)
// plus the two the reference's _Parser pins, and not a simpler set of our own:
//
//   * An unambiguous prefix of a long option IS that option (`--sh bash`,
//     `--t=Monitor`); a prefix of several, and any `-=`-led token, is refused
//     where parsing reaches it. Abbreviations stay on in the reference, not
//     off in both halves: off would narrow a public CLI people already type
//     abbreviated, and _Parser.__init__ refuses it for its pinned rules' sake.
//   * A token nothing claims is collected and reported AFTER the loop, as
//     argparse's "unrecognized arguments" is, while every other refusal (a
//     missing or rejected value, an ambiguous prefix) stops at its position.
//     So `-x --help` prints the help, and `--help -x` does too, but
//     `--shell zsh --help` does not.
//   * A flag that takes no value refuses one given with `=`, even an empty
//     one (argparse's "ignored explicit argument"): `--help=x`, `--self-test=`.
//   * `--` ends the options, and since nothing here takes a positional, it and
//     everything after it are unrecognised.
//   * `-h` glued to more h's is that many -h, and glued to anything else
//     (`-hx`, `-h x`, `-hhx`, `-h=`) it is refused where reached: the reading
//     the reference's _Parser._parse_optional pins over argparse's, which
//     moved between versions (the reason is there).
//
// Pinned by parity_check's ARGV_CASES, per option by its _option_rows.

// One entry per reference option string, with whether it takes a value.
// Generated from the reference's build_parser() by cpp/build.py (OPTIONS_INC
// there says why the file is committed); edit the script, not the .inc.
enum class Arity { None, Value };
struct CliOption {
	std::string_view name;
	Arity arity;
};
constexpr CliOption kOptions[] = {
#include "kOptions.inc"
};

// What one argv token is to argparse before anything is done with it.
struct CliToken {
	enum class Kind {
		Value,         // positional: the value of the option before it, else unrecognised
		Option,        // one of kOptions, spelled out or abbreviated
		Ambiguous,     // a prefix of several options, or `-=`-led: refused when reached
		Unknown,       // flag-shaped, but no option's: unrecognised
		EndOfOptions,  // `--`
	};
	Kind kind = Kind::Value;
	const CliOption* option = nullptr;
	std::optional<std::string_view> inlineValue;  // after `=`
	std::string_view glued;                       // after a short option, no `=`
};

// argparse's _parse_optional over kOptions. Telling a flag from a value is
// what this is for: taking any next token as the value, as the first parser
// did, broke the --check contract exactly where it bites -- PowerShell 5.1
// turns `--check "" --platform=windows` into `--check --platform=windows`, and
// the port scanned the flag as the COMMAND and printed "allowed" while the
// reference refused the run (the empty command is `--check=`; the reason is at
// the reference's --check add_argument).
CliToken classifyArgument(std::string_view token) {
	using Kind = CliToken::Kind;
	if (token == "--")
		return {Kind::EndOfOptions};
	if (token.size() < 2 || token[0] != '-')
		return {Kind::Value};
	for (const CliOption& option : kOptions)
		if (option.name == token)
			return {Kind::Option, &option};
	const size_t equals = token.find('=');
	if (equals != std::string_view::npos)
		for (const CliOption& option : kOptions)
			if (option.name == token.substr(0, equals))
				return {Kind::Option, &option, token.substr(equals + 1)};
	// A single dash is matched by the text before `=` too, and `-=...` leaves
	// just `-` there, a prefix of every option (_Parser._get_option_tuples).
	if (startsWith(token, "-="))
		return {Kind::Ambiguous};
	const bool longForm = token[1] == '-';
	const std::string_view prefix = token.substr(0, equals);
	const CliOption* match = nullptr;
	int matches = 0;
	for (const CliOption& option : kOptions) {
		const bool gluedShort = !longForm && option.name == token.substr(0, 2);
		if (gluedShort || startsWith(option.name, prefix)) {
			match = &option;
			++matches;
		}
	}
	if (matches > 1)
		return {Kind::Ambiguous};
	if (matches == 1) {
		if (!longForm)
			return {Kind::Option, match, std::nullopt, token.substr(2)};
		if (equals == std::string_view::npos)
			return {Kind::Option, match};
		return {Kind::Option, match, token.substr(equals + 1)};
	}
	// A negative number, and anything with a space in it, is a value. The
	// negative-number shape is the reference's own _Parser.NEGATIVE_NUMBER, not
	// argparse's, which moved between Python versions (the reason is there):
	// a dash, ASCII digits, at most one dot, nothing after -- no exponent, no
	// Unicode digit, no trailing newline.
	const auto isDigit = [](char c) { return c >= '0' && c <= '9'; };
	const std::string_view body = token.substr(1);
	const size_t dot = body.find('.');
	const std::string_view whole = body.substr(0, dot);
	const std::string_view fraction = dot == std::string_view::npos ? "" : body.substr(dot + 1);
	const bool negativeNumber = std::all_of(whole.begin(), whole.end(), isDigit)
		&& std::all_of(fraction.begin(), fraction.end(), isDigit)
		&& (dot == std::string_view::npos ? !whole.empty() : !fraction.empty());
	if (negativeNumber || token.find(' ') != std::string_view::npos)
		return {Kind::Value};
	return {Kind::Unknown};
}

// What the command line asked for; the defaults are the reference's.
struct CommandLine {
	std::optional<std::string> checkCommand;
	std::optional<std::string> checkFile;
	std::string shell = "bash";
	std::string tool = "Bash";
	std::string platform = "auto";
	bool selfTest = false;
};

int refuseUnhandledOption(std::string_view name) {
	std::fprintf(stderr, "ask_user_gate: %.*s is in kOptions but not handled\n",
		static_cast<int>(name.size()), name.data());
	return 2;
}

// argparse's parse_args by the rules above kOptions. Returns the exit code when
// the command line itself ends the run: 0 after the help, 2 on a usage error.
std::optional<int> parseCommandLine(int argc, char** argv, CommandLine& options) {
	using Kind = CliToken::Kind;
	std::vector<std::string> unrecognised;
	for (int i = 1; i < argc; ++i) {
		const CliToken token = classifyArgument(argv[i]);
		if (token.kind == Kind::EndOfOptions) {
			unrecognised.insert(unrecognised.end(), argv + i, argv + argc);
			break;
		}
		if (token.kind == Kind::Value || token.kind == Kind::Unknown) {
			unrecognised.push_back(argv[i]);
			continue;
		}
		if (token.kind == Kind::Ambiguous) {
			std::fprintf(stderr, "ask_user_gate: ambiguous option: %s\n", argv[i]);
			return 2;
		}
		const std::string_view name = token.option->name;
		if (token.option->arity == Arity::None) {
			if (token.inlineValue || token.glued.find_first_not_of('h') != std::string_view::npos) {
				std::fprintf(stderr, "ask_user_gate: %.*s takes no value (%s)\n",
					static_cast<int>(name.size()), name.data(), argv[i]);
				return 2;
			}
			if (name == "--self-test") {
				options.selfTest = true;
				continue;
			}
			if (name == "-h" || name == "--help") {
				writeStdout(kUsage);
				return 0;
			}
			return refuseUnhandledOption(name);
		}
		std::string value;
		if (token.inlineValue) {
			value = *token.inlineValue;
		} else if (!token.glued.empty()) {
			value = token.glued;
		} else if (i + 1 < argc && classifyArgument(argv[i + 1]).kind == Kind::Value) {
			value = argv[++i];
		} else {
			std::fprintf(stderr, "ask_user_gate: %.*s needs a value%s\n",
				static_cast<int>(name.size()), name.data(),
				name == "--check" ? " (the empty command is --check=)" : "");
			return 2;
		}
		if (name == "--check") {
			options.checkCommand = value;
		} else if (name == "--check-file") {
			options.checkFile = value;
		} else if (name == "--shell") {
			if (value != "bash" && value != "powershell") {
				std::fprintf(stderr, "ask_user_gate: --shell must be bash or powershell\n");
				return 2;
			}
			options.shell = value;
		} else if (name == "--tool") {
			options.tool = value;
		} else if (name == "--platform") {
			if (value != "auto" && value != "windows" && value != "posix") {
				std::fprintf(stderr, "ask_user_gate: --platform must be auto, windows or posix\n");
				return 2;
			}
			options.platform = value;
		} else {
			return refuseUnhandledOption(name);
		}
	}
	if (!unrecognised.empty()) {
		std::string list;
		for (const std::string& argument : unrecognised)
			list += (list.empty() ? "" : " ") + argument;
		std::fprintf(stderr, "ask_user_gate: unrecognised arguments: %s\n", list.c_str());
		writeStdout(kUsage);
		return 2;
	}
	return std::nullopt;
}

int run(int argc, char** argv) {
	CommandLine options;
	if (const std::optional<int> exitCode = parseCommandLine(argc, argv, options))
		return *exitCode;

	if (options.selfTest)
		return selfTest();

	const bool windows = (options.platform == "auto") ? isWindowsHost()
		: (options.platform == "windows");

	std::optional<std::string> command = options.checkCommand;
	if (options.checkFile) {
		const std::optional<std::string> content = readFile(pathFromUtf8(*options.checkFile));
		if (!content) {
			std::fprintf(stderr, "ask_user_gate: cannot read %s\n", options.checkFile->c_str());
			return 2;
		}
		// Universal newlines, because the reference opens this file in TEXT
		// mode. Reading the bytes instead shifts every reported offset by one
		// per preceding CRLF, and offsets are part of the contract.
		std::string text;
		text.reserve(content->size());
		for (size_t i = 0; i < content->size(); ++i) {
			if ((*content)[i] == '\r') {
				if (i + 1 < content->size() && (*content)[i + 1] == '\n')
					++i;
				text.push_back('\n');
				continue;
			}
			text.push_back((*content)[i]);
		}
		command = std::move(text);
	}
	if (command) {
		const std::vector<Finding> findings = scan(*command, options.shell, windows, options.tool);
		if (findings.empty()) {
			writeStdout("allowed\n");
			return 0;
		}
		writeStdout(render(findings) + "\n");
		return 1;
	}

	// Hook mode. Anything unexpected here must fail OPEN: a broken gate that
	// blocked every command would be worse than the prompts it prevents.
	const std::string payloadText = readAllStdin();
	Json payload;
	if (!validUtf8(payloadText) || !JsonParser(payloadText).parse(payload) || payload.type != Json::Type::Object)
		return 0;
	const std::string toolName = payload.memberString("tool_name");
	const std::optional<std::string> payloadShell = shellForTool(toolName);
	if (!payloadShell)
		return 0;
	const std::string cwd = payload.memberString("cwd");
	if (!cwd.empty())
		gCallerCwd = cwd;
	// Monitor's other form is `ws` (a socket, no shell); a missing `command`
	// then means there is nothing to scan, not that something went wrong.
	const Json* toolInput = payload.member("tool_input");
	if (!toolInput || toolInput->type != Json::Type::Object)
		return 0;
	const Json* commandValue = toolInput->member("command");
	if (!commandValue || commandValue->type != Json::Type::String)
		return 0;
	bool includeEscapeHatch = true;
#ifdef _WIN32
	char reviewGate[2] = {};
	const DWORD length = GetEnvironmentVariableA("CLAUDE_AGENT_REVIEW_GATE", reviewGate,
		sizeof(reviewGate));
	includeEscapeHatch = length != 1 || reviewGate[0] != '1';
#else
	const char* reviewGate = std::getenv("CLAUDE_AGENT_REVIEW_GATE");
	includeEscapeHatch = !reviewGate || std::strcmp(reviewGate, "1") != 0;
#endif
	std::string executable = toolInput->memberString("shell");
	if (executable.empty())
		executable = payload.memberString("shell");
	const std::vector<Finding> findings = scan(commandValue->text, *payloadShell, std::nullopt,
		toolName, includeEscapeHatch, executable);
	if (findings.empty())
		return 0;

	writeStdout("{\"hookSpecificOutput\": {\"hookEventName\": \"PreToolUse\", "
		"\"permissionDecision\": \"deny\", \"permissionDecisionReason\": \""
		+ jsonEscape(render(findings, includeEscapeHatch)) + "\"}}");
	return 0;
}

}  // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
	_setmode(_fileno(stdout), _O_BINARY);
#endif
	try {
		return run(argc, argv);
	} catch (...) {
		// Same contract as the reference's bare `except`: never turn a bug in
		// the gate into a wall in front of every shell call.
		return 0;
	}
}
