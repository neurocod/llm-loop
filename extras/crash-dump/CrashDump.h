// Post-mortem capture for small native tools, header-only and Windows-only (a
// no-op elsewhere): on an unhandled fault write a minidump, say where on
// stderr, and end the process with the fault's own exit code — never a modal
// error box waiting for a click on somebody's desktop.
//
//   int main(int argc, char** argv) {
//       crashdump::install(L"my-tool");          // first line of main
//       if (crashdump::wantsSelfTest(argc, argv))
//           crashdump::crashSelfTest();          // `--crash-selftest`
//       ...
//
// Dumps go to %CRASH_DUMP_DIR% when set, else %LOCALAPPDATA%\<tool>\dumps, as
// `<exe>-<pid>-<yyyyMMdd-HHmmss>.dmp`, so a runner that knows the child's pid
// finds its dump without parsing anything; the line on stderr is
// `crashdump: wrote <path>`.
//
// What it does NOT catch: fail-fast exits (/GS cookie, heap corruption under
// the release CRT, `__fastfail`, the tail of abort()) go through the kernel to
// WER, never to an in-process filter. WER keeps them (its LocalDumps key is
// the way to a dump for those); this only takes WER's UI away. A stack
// overflow is dumped from the faulting thread's last guard page, which may not
// be enough.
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
#include <cstring>
#include <iterator>

namespace crashdump {

// Dumps kept per directory, the one this run may write included. A dump with
// these flags is a few MB (stacks and what they point at, no heap); twenty
// bound the directory to tens of MB and still keep the first fault of a crash
// loop beside its last ones for a while.
inline constexpr int kKeepDumps = 20;

inline constexpr const char* kSelfTestFlag = "--crash-selftest";

#ifdef _WIN32

namespace detail {

// Decided at install: a handler running on a broken heap must not format.
inline wchar_t g_dumpPath[MAX_PATH * 2] = {};
inline wchar_t g_dumpDir[MAX_PATH * 2] = {};
using WriteDumpFn = BOOL(WINAPI*)(HANDLE, DWORD, HANDLE, MINIDUMP_TYPE,
                                  PMINIDUMP_EXCEPTION_INFORMATION,
                                  PMINIDUMP_USER_STREAM_INFORMATION,
                                  PMINIDUMP_CALLBACK_INFORMATION);
inline WriteDumpFn g_writeDump = nullptr;
inline volatile LONG g_claimed = 0;

inline void writeStderr(const char* text) {
	const HANDLE err = GetStdHandle(STD_ERROR_HANDLE);
	if (!err || err == INVALID_HANDLE_VALUE)
		return;
	DWORD written = 0;
	WriteFile(err, text, DWORD(strlen(text)), &written, nullptr);
}

inline void writeStderrWide(const wchar_t* text) {
	char buffer[MAX_PATH * 6] = {};
	if (WideCharToMultiByte(CP_UTF8, 0, text, -1, buffer, int(sizeof(buffer)), nullptr, nullptr) > 0)
		writeStderr(buffer);
}

// Newest kKeepDumps - 1 stay, leaving room for this run's.
inline void pruneOldDumps() {
	struct Found {
		FILETIME time;
		wchar_t name[MAX_PATH];
	};
	static Found found[256];
	int count = 0;
	wchar_t pattern[MAX_PATH * 2];
	swprintf(pattern, std::size(pattern), L"%ls\\*.dmp", g_dumpDir);
	WIN32_FIND_DATAW data;
	const HANDLE search = FindFirstFileW(pattern, &data);
	if (search == INVALID_HANDLE_VALUE)
		return;
	do {
		if (count < int(std::size(found))) {
			found[count].time = data.ftLastWriteTime;
			wcsncpy_s(found[count].name, data.cFileName, _TRUNCATE);
			++count;
		}
	} while (FindNextFileW(search, &data));
	FindClose(search);
	for (int excess = count - (kKeepDumps - 1); excess > 0; --excess) {
		int oldest = -1;
		for (int i = 0; i < count; ++i)
			if (found[i].name[0]
			    && (oldest < 0 || CompareFileTime(&found[i].time, &found[oldest].time) < 0))
				oldest = i;
		if (oldest < 0)
			return;
		wchar_t path[MAX_PATH * 2];
		swprintf(path, std::size(path), L"%ls\\%ls", g_dumpDir, found[oldest].name);
		DeleteFileW(path);
		found[oldest].name[0] = 0;
	}
}

inline LONG WINAPI onUnhandled(EXCEPTION_POINTERS* pointers) {
	if (InterlockedExchange(&g_claimed, 1) != 0)
		return EXCEPTION_EXECUTE_HANDLER;  // a second fault: keep the first dump
	char line[96];
	const DWORD code = pointers && pointers->ExceptionRecord ? pointers->ExceptionRecord->ExceptionCode : 0;
	sprintf_s(line, "crashdump: caught exception 0x%08lX\r\n", static_cast<unsigned long>(code));
	writeStderr(line);
	if (g_writeDump && g_dumpPath[0]) {
		const HANDLE file = CreateFileW(g_dumpPath, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
		                                FILE_ATTRIBUTE_NORMAL, nullptr);
		if (file != INVALID_HANDLE_VALUE) {
			MINIDUMP_EXCEPTION_INFORMATION info = {};
			info.ThreadId = GetCurrentThreadId();
			info.ExceptionPointers = pointers;
			// Stacks plus the memory they point at: `this` and the objects
			// locals name are readable, the heap at large is not.
			const auto flags = MINIDUMP_TYPE(MiniDumpWithIndirectlyReferencedMemory
			                                 | MiniDumpWithThreadInfo | MiniDumpWithDataSegs
			                                 | MiniDumpWithUnloadedModules);
			const BOOL saved = g_writeDump(GetCurrentProcess(), GetCurrentProcessId(), file, flags,
			                               pointers ? &info : nullptr, nullptr, nullptr);
			CloseHandle(file);
			if (saved) {
				writeStderr("crashdump: wrote ");
				writeStderrWide(g_dumpPath);
				writeStderr("\r\n");
			}
		}
	}
	// End here with the exception code as the exit code, instead of handing
	// the fault on to WER and its dialog.
	return EXCEPTION_EXECUTE_HANDLER;
}

}  // namespace detail

// Install the filter and turn every error UI off. Call once, first thing in
// main: whatever runs before it is unprotected.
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
	SetUnhandledExceptionFilter(onUnhandled);

	// Loaded now, not in the handler: LoadLibrary takes the loader lock.
	if (const HMODULE dbghelp = LoadLibraryW(L"dbghelp.dll"))
		g_writeDump = reinterpret_cast<WriteDumpFn>(
		    reinterpret_cast<void*>(GetProcAddress(dbghelp, "MiniDumpWriteDump")));

	const DWORD custom = GetEnvironmentVariableW(L"CRASH_DUMP_DIR", g_dumpDir, DWORD(std::size(g_dumpDir)));
	if (custom == 0 || custom >= std::size(g_dumpDir)) {
		wchar_t local[MAX_PATH] = {};
		const DWORD got = GetEnvironmentVariableW(L"LOCALAPPDATA", local, MAX_PATH);
		if (got == 0 || got >= MAX_PATH)
			return;
		swprintf(g_dumpDir, std::size(g_dumpDir), L"%ls\\%ls", local, tool);
		CreateDirectoryW(g_dumpDir, nullptr);
		wcscat_s(g_dumpDir, L"\\dumps");
	}
	CreateDirectoryW(g_dumpDir, nullptr);
	pruneOldDumps();

	wchar_t exe[MAX_PATH] = {};
	GetModuleFileNameW(nullptr, exe, MAX_PATH);
	const wchar_t* base = wcsrchr(exe, L'\\');
	base = base ? base + 1 : exe;
	wchar_t stem[MAX_PATH] = {};
	wcsncpy_s(stem, base, _TRUNCATE);
	if (wchar_t* dot = wcsrchr(stem, L'.'))
		*dot = 0;
	SYSTEMTIME now;
	GetLocalTime(&now);
	swprintf(g_dumpPath, std::size(g_dumpPath), L"%ls\\%ls-%lu-%04u%02u%02u-%02u%02u%02u.dmp",
	         g_dumpDir, stem, GetCurrentProcessId(), now.wYear, now.wMonth, now.wDay, now.wHour,
	         now.wMinute, now.wSecond);
}

#else

inline void install(const wchar_t*) {}

#endif

inline bool wantsSelfTest(int argc, char** argv) {
	for (int i = 1; i < argc; ++i)
		if (std::strcmp(argv[i], kSelfTestFlag) == 0)
			return true;
	return false;
}

// Dereference null on purpose. Not inlined, so the dump's top frame names it.
[[noreturn]]
#ifdef _MSC_VER
__declspec(noinline)
#endif
inline void crashSelfTest() {
	volatile int* nowhere = nullptr;
	*nowhere = 1;
	for (;;) {
	}
}

}  // namespace crashdump
