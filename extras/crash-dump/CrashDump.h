// Post-mortem capture for small native tools, header-only and Windows-only (a
// no-op elsewhere): on an unhandled fault write a minidump, say where on
// stderr, and end the process with the fault's own exit code — never a modal
// error box waiting for a click on somebody's desktop.
//
//   int main(int argc, char** argv) {
//       crashdump::install(L"my-tool");          // first line of main
//       crashdump::selfTestIfAsked(argc, argv);  // `--crash-selftest [kind]`
//       ...
//
// Dumps go to %CRASH_DUMP_DIR% when set, else %LOCALAPPDATA%\<tool>\dumps, as
// `<exe>-<pid>-<yyyyMMdd-HHmmss>.dmp` (the crash's local time), so a runner
// that knows the child's pid finds its dump without parsing anything; the line
// on stderr is `crashdump: wrote <path>`, printed after the dump is complete.
//
// What it does NOT catch: fail-fast exits (/GS cookie, heap corruption under
// the release CRT, `__fastfail`, the tail of abort()) go through the kernel to
// WER, never to an in-process filter. WER keeps them (its LocalDumps key is
// the way to a dump for those); this only takes WER's UI away.
//
// Read a dump: cdb -z <dump> -y <dir with the .pdb> -c ".ecxr; kb 8; q"
#pragma once

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <crtdbg.h>
#include <dbghelp.h>
#include <stdlib.h>
#include <wchar.h>
#include <werapi.h>
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>

namespace crashdump {

// Dumps kept per directory, this run's included. A dump with these flags is a
// few MB (stacks and what they point at, no heap); twenty bound the directory
// to tens of MB and still keep the first fault of a crash loop beside its last
// ones for a while.
inline constexpr int kKeepDumps = 20;

inline constexpr const char* kSelfTestFlag = "--crash-selftest";

#ifdef _WIN32

namespace detail {

// Stack the faulting thread keeps for the handler after an overflow. Without
// it the filter runs on the one guard page Windows hands back (4-12 KB), too
// little even to hand off; with it the handler only signals and waits.
inline constexpr ULONG kStackGuaranteeBytes = 64 * 1024;

// How long a faulting thread waits for the capture. Bounded so a hung
// dbghelp cannot keep a dead process alive; a dump of a small tool takes
// about a second.
inline constexpr DWORD kCaptureWaitMs = 60000;

// Decided at install: a handler running on a broken heap must not allocate.
inline wchar_t g_dumpDir[MAX_PATH * 2] = {};
inline wchar_t g_stem[MAX_PATH] = {};
inline wchar_t g_dumpPath[MAX_PATH * 3] = {};
using WriteDumpFn = BOOL(WINAPI*)(HANDLE, DWORD, HANDLE, MINIDUMP_TYPE,
                                  PMINIDUMP_EXCEPTION_INFORMATION,
                                  PMINIDUMP_USER_STREAM_INFORMATION,
                                  PMINIDUMP_CALLBACK_INFORMATION);
inline WriteDumpFn g_writeDump = nullptr;
inline volatile LONG g_claimed = 0;
inline HANDLE g_captureRequested = nullptr;
// Manual-reset: "the capture is over" is a state every later fault must see.
inline HANDLE g_captureDone = nullptr;
inline HANDLE g_captureThread = nullptr;
inline DWORD g_captureThreadId = 0;
// `--crash-selftest in-capture`: the capture thread faults before capturing.
inline volatile bool g_faultInCapture = false;
// Written by the faulting thread before it signals, read by the capture
// thread after; the faulting thread then waits, so nothing else is needed.
inline EXCEPTION_POINTERS* g_pointers = nullptr;
inline DWORD g_faultThread = 0;

inline void writeStderr(const char* text) {
	const HANDLE err = GetStdHandle(STD_ERROR_HANDLE);
	if (!err || err == INVALID_HANDLE_VALUE)
		return;
	DWORD written = 0;
	WriteFile(err, text, DWORD(strlen(text)), &written, nullptr);
}

inline void writeStderrWide(const wchar_t* text) {
	char buffer[MAX_PATH * 9] = {};
	if (WideCharToMultiByte(CP_UTF8, 0, text, -1, buffer, int(sizeof(buffer)), nullptr, nullptr) > 0)
		writeStderr(buffer);
}

// Keep the newest kKeepDumps; run after a capture, so this run's dump counts
// and a broken capture deletes nothing. One pass per deletion over the whole
// directory: no list to allocate on a broken heap, and a directory is never
// longer than kKeepDumps plus whatever another writer left between runs.
inline void pruneOldDumps() {
	wchar_t pattern[MAX_PATH * 3];
	swprintf(pattern, std::size(pattern), L"%ls\\*.dmp", g_dumpDir);
	for (;;) {
		WIN32_FIND_DATAW data;
		const HANDLE search = FindFirstFileW(pattern, &data);
		if (search == INVALID_HANDLE_VALUE)
			return;
		int count = 0;
		FILETIME oldestTime = {};
		wchar_t oldest[MAX_PATH] = {};
		do {
			if (data.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)
				continue;
			++count;
			if (!oldest[0] || CompareFileTime(&data.ftLastWriteTime, &oldestTime) < 0) {
				oldestTime = data.ftLastWriteTime;
				wcsncpy_s(oldest, data.cFileName, _TRUNCATE);
			}
		} while (FindNextFileW(search, &data));
		FindClose(search);
		if (count <= kKeepDumps || !oldest[0])
			return;
		wchar_t path[MAX_PATH * 3];
		swprintf(path, std::size(path), L"%ls\\%ls", g_dumpDir, oldest);
		if (_wcsicmp(path, g_dumpPath) == 0 || !DeleteFileW(path))
			return;  // never this run's dump; a file that will not go stops the loop
	}
}

inline void crashAccess();

// Runs on the capture thread, whose stack is untouched by the fault.
inline void capture() {
	if (g_faultInCapture)
		crashAccess();
	const DWORD code = g_pointers && g_pointers->ExceptionRecord
	                       ? g_pointers->ExceptionRecord->ExceptionCode
	                       : 0;
	bool saved = false;
	if (g_writeDump && g_dumpDir[0]) {
		SYSTEMTIME now;
		GetLocalTime(&now);
		swprintf(g_dumpPath, std::size(g_dumpPath), L"%ls\\%ls-%lu-%04u%02u%02u-%02u%02u%02u.dmp",
		         g_dumpDir, g_stem, GetCurrentProcessId(), now.wYear, now.wMonth, now.wDay,
		         now.wHour, now.wMinute, now.wSecond);
		const HANDLE file = CreateFileW(g_dumpPath, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
		                                FILE_ATTRIBUTE_NORMAL, nullptr);
		if (file != INVALID_HANDLE_VALUE) {
			MINIDUMP_EXCEPTION_INFORMATION info = {};
			info.ThreadId = g_faultThread;
			info.ExceptionPointers = g_pointers;
			// Stacks plus the memory they point at: `this` and the objects
			// locals name are readable, the heap at large is not.
			const auto flags = MINIDUMP_TYPE(MiniDumpWithIndirectlyReferencedMemory
			                                 | MiniDumpWithThreadInfo | MiniDumpWithDataSegs
			                                 | MiniDumpWithUnloadedModules);
			saved = g_writeDump(GetCurrentProcess(), GetCurrentProcessId(), file, flags,
			                    g_pointers ? &info : nullptr, nullptr, nullptr) != FALSE;
			CloseHandle(file);
			if (saved)
				pruneOldDumps();
			else
				DeleteFileW(g_dumpPath);
		}
	}
	// The files first: a stderr nobody reads (a full pipe, a dead parent) may
	// block, and must cost neither the one artefact that outlives the process
	// nor the bound on how many of them there are.
	char line[96];
	sprintf_s(line, "crashdump: caught exception 0x%08lX\r\n", static_cast<unsigned long>(code));
	writeStderr(line);
	if (saved) {
		writeStderr("crashdump: wrote ");
		writeStderrWide(g_dumpPath);
		writeStderr("\r\n");
	} else {
		writeStderr("crashdump: no dump written\r\n");
	}
}

inline DWORD WINAPI captureThread(LPVOID) {
	WaitForSingleObject(g_captureRequested, INFINITE);
	capture();
	SetEvent(g_captureDone);
	return 0;
}

inline LONG WINAPI onUnhandled(EXCEPTION_POINTERS* pointers) {
	// The capture itself faulted: nobody else can finish it, so waiting for
	// it would only hold the process for kCaptureWaitMs. End it now.
	if (g_captureThreadId != 0 && GetCurrentThreadId() == g_captureThreadId)
		return EXCEPTION_EXECUTE_HANDLER;
	if (InterlockedExchange(&g_claimed, 1) != 0) {
		// A second fault (another thread, or the capture's own echo): the first
		// one's dump is the interesting one. Wait for it to be complete rather
		// than ending the process under it.
		if (g_captureDone)
			WaitForSingleObject(g_captureDone, kCaptureWaitMs);
		return EXCEPTION_EXECUTE_HANDLER;
	}
	g_pointers = pointers;
	g_faultThread = GetCurrentThreadId();
	if (g_captureThread) {
		SetEvent(g_captureRequested);
		WaitForSingleObject(g_captureDone, kCaptureWaitMs);
	} else {
		// No thread was made at install. Capturing here instead has no
		// deadline (a hung dbghelp would keep the process alive) and, after a
		// stack overflow, no stack: skip the dump and say so, last, since a
		// stderr nobody reads may block.
		char line[128];
		sprintf_s(line, "crashdump: caught exception 0x%08lX; no dump: the capture thread did not start\r\n",
		          static_cast<unsigned long>(pointers && pointers->ExceptionRecord
		                                         ? pointers->ExceptionRecord->ExceptionCode
		                                         : 0));
		writeStderr(line);
	}
	// End here with the exception code as the exit code, instead of handing
	// the fault on to WER and its dialog.
	return EXCEPTION_EXECUTE_HANDLER;
}

}  // namespace detail

// Install the filter and turn every error UI off. Call once, first thing in
// main and on the main thread: whatever runs before it is unprotected, and a
// thread other than this one overflowing its stack may be too short of stack
// to reach the filter (it lacks the guarantee set here).
inline void install(const wchar_t* tool) {
	using namespace detail;
	// The error mode is inherited by children, which is what a runner wants
	// too; WER keeps its fail-fast reports (and LocalDumps), without UI.
	SetErrorMode(GetErrorMode() | SEM_FAILCRITICALERRORS | SEM_NOOPENFILEERRORBOX);
	WerSetFlags(WER_FAULT_REPORTING_NO_UI);
	_set_abort_behavior(0, _WRITE_ABORT_MSG);
#ifdef _DEBUG
	// The debug CRT's assert and error reports are message boxes by default.
	for (const int kind : {_CRT_WARN, _CRT_ERROR, _CRT_ASSERT}) {
		_CrtSetReportMode(kind, _CRTDBG_MODE_FILE | _CRTDBG_MODE_DEBUG);
		_CrtSetReportFile(kind, _CRTDBG_FILE_STDERR);
	}
#endif
	ULONG guarantee = kStackGuaranteeBytes;
	SetThreadStackGuarantee(&guarantee);

	// Loaded now, not in the handler: LoadLibrary takes the loader lock.
	if (const HMODULE dbghelp = LoadLibraryW(L"dbghelp.dll"))
		g_writeDump = reinterpret_cast<WriteDumpFn>(
		    reinterpret_cast<void*>(GetProcAddress(dbghelp, "MiniDumpWriteDump")));

	const DWORD custom = GetEnvironmentVariableW(L"CRASH_DUMP_DIR", g_dumpDir, DWORD(std::size(g_dumpDir)));
	if (custom == 0 || custom >= std::size(g_dumpDir)) {
		g_dumpDir[0] = 0;
		wchar_t local[MAX_PATH] = {};
		const DWORD got = GetEnvironmentVariableW(L"LOCALAPPDATA", local, MAX_PATH);
		if (got != 0 && got < MAX_PATH) {
			swprintf(g_dumpDir, std::size(g_dumpDir), L"%ls\\%ls", local, tool);
			CreateDirectoryW(g_dumpDir, nullptr);
			wcscat_s(g_dumpDir, L"\\dumps");
		}
	}
	if (g_dumpDir[0])
		CreateDirectoryW(g_dumpDir, nullptr);

	wchar_t exe[MAX_PATH] = {};
	GetModuleFileNameW(nullptr, exe, MAX_PATH);
	const wchar_t* base = wcsrchr(exe, L'\\');
	base = base ? base + 1 : exe;
	wcsncpy_s(g_stem, base, _TRUNCATE);
	if (wchar_t* dot = wcsrchr(g_stem, L'.'))
		*dot = 0;

	// Parked until a fault: the faulting thread may have no stack left to run
	// MiniDumpWriteDump on, this one has all of its own.
	g_captureRequested = CreateEventW(nullptr, FALSE, FALSE, nullptr);
	g_captureDone = CreateEventW(nullptr, TRUE, FALSE, nullptr);
	if (g_captureRequested && g_captureDone)
		g_captureThread = CreateThread(nullptr, 0, captureThread, nullptr, 0, &g_captureThreadId);
	SetUnhandledExceptionFilter(onUnhandled);
}

#else

inline void install(const wchar_t*) {}

#endif

namespace detail {

// Dereference null. Not inlined, so the dump's top frame names it.
#ifdef _MSC_VER
__declspec(noinline)
#endif
inline void crashAccess() {
	volatile int* nowhere = nullptr;
	*nowhere = 1;
}

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4717)  // recursive on all paths: the specification
__declspec(noinline)
#endif
inline int crashStackStep(int depth) {
	// A volatile local and a used result: under /O2 this must not become a loop.
	volatile char pad[512];
	pad[0] = char(depth);
	return pad[0] + crashStackStep(depth + 1);
}
#ifdef _MSC_VER
#pragma warning(pop)
#endif

}  // namespace detail

// `--crash-selftest [access|stack|in-capture|no-helper]`: fault on purpose
// (access by default) and never return; without the flag return at once. An
// unknown kind exits 2. `in-capture` faults on the capture thread too (the
// process must end at once, not after kCaptureWaitMs); `no-helper` pretends
// the capture thread never started (no dump, a line on stderr).
inline void selfTestIfAsked(int argc, char** argv) {
	for (int i = 1; i < argc; ++i) {
		if (std::strcmp(argv[i], kSelfTestFlag) != 0)
			continue;
		const char* kind = i + 1 < argc ? argv[i + 1] : "access";
		if (std::strcmp(kind, "stack") == 0) {
			volatile int sink = detail::crashStackStep(0);
			(void)sink;
		} else if (std::strcmp(kind, "access") == 0 || std::strncmp(kind, "--", 2) == 0) {
			detail::crashAccess();
#ifdef _WIN32
		} else if (std::strcmp(kind, "in-capture") == 0) {
			detail::g_faultInCapture = true;
			detail::crashAccess();
		} else if (std::strcmp(kind, "no-helper") == 0) {
			detail::g_captureThread = nullptr;  // parked for good, never signalled
			detail::crashAccess();
#endif
		} else {
			std::fprintf(stderr, "crashdump: unknown %s kind \"%s\" (access|stack|in-capture|no-helper)\n",
			             kSelfTestFlag, kind);
			std::exit(2);
		}
		std::fprintf(stderr, "crashdump: %s %s did not fault\n", kSelfTestFlag, kind);
		std::exit(3);
	}
}

}  // namespace crashdump
