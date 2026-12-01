// Post-mortem capture for small native tools, header-only and Windows-only (a
// no-op elsewhere): on an unhandled fault write a minidump, say where on
// stderr, and end the process with the fault's own exit code — never a modal
// error box waiting for a click on somebody's desktop.
//
//   int main(int argc, char** argv) {
//       crashdump::install(L"my-tool");          // first line of main
//       crashdump::selfTestIfAsked(argc, argv);  // `--crash-selftest [kind]`
//       ...
//   void workerEntry() {
//       crashdump::guardThreadStack();           // first line of a thread you start
//
// Dumps go to %CRASH_DUMP_DIR% when set, else %LOCALAPPDATA%\<tool>\dumps, as
// `<exe>-<pid>-<yyyyMMdd-HHmmss>.dmp` (the crash's local time), so a runner
// that knows the child's pid finds its dump without parsing anything; the line
// on stderr is `crashdump: wrote <path>`, printed after the dump is complete.
//
// Who writes the dump: a WATCHER, this same executable started by install()
// as a detached child (`crashdump::watcher`), which calls MiniDumpWriteDump on
// the crashed process from outside. Inside the crashed process the dump would
// need the process heap (CreateFileW, dbghelp) and the loader lock (the module
// list): a fault while either is held — a corrupted heap's own HeapAlloc, a
// DllMain — would make it wait out kCaptureWaitMs and leave nothing. Without a
// watcher (it failed to start, died, or CRASH_DUMP_NO_WATCHER=1) the dump is
// written in-process as before.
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

// Stack a thread keeps for the handler after an overflow. Without it the
// filter runs on the one guard page Windows hands back (4-12 KB), too little
// even to hand off; with it the handler only signals and waits.
inline constexpr ULONG kStackGuaranteeBytes = 64 * 1024;

// How long a faulting thread waits for the capture. Bounded so a hung
// dbghelp cannot keep a dead process alive; a dump of a small tool takes
// about a second.
inline constexpr DWORD kCaptureWaitMs = 60000;

// Stacks plus the memory they point at: `this` and the objects locals name
// are readable, the heap at large is not.
inline constexpr MINIDUMP_TYPE kDumpFlags = MINIDUMP_TYPE(
    MiniDumpWithIndirectlyReferencedMemory | MiniDumpWithThreadInfo | MiniDumpWithDataSegs
    | MiniDumpWithUnloadedModules);

using WriteDumpFn = BOOL(WINAPI*)(HANDLE, DWORD, HANDLE, MINIDUMP_TYPE,
                                  PMINIDUMP_EXCEPTION_INFORMATION,
                                  PMINIDUMP_USER_STREAM_INFORMATION,
                                  PMINIDUMP_CALLBACK_INFORMATION);

// A terminated copy that touches no CRT: the callers run on a broken process.
template <size_t N>
inline void copyWide(wchar_t (&to)[N], const wchar_t* from) {
	size_t i = 0;
	for (; from && from[i] && i + 1 < N; ++i)
		to[i] = from[i];
	to[i] = 0;
}

// Keep the newest `keep` *.dmp of `dir`, never `current`. One pass per
// deletion over the whole directory: no list to allocate, and a directory is
// never longer than `keep` plus whatever another writer left between runs.
inline void pruneOldDumps(const wchar_t* dir, const wchar_t* current, int keep) {
	wchar_t pattern[MAX_PATH * 3];
	swprintf(pattern, std::size(pattern), L"%ls\\*.dmp", dir);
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
		if (count <= keep || !oldest[0])
			return;
		wchar_t path[MAX_PATH * 3];
		swprintf(path, std::size(path), L"%ls\\%ls", dir, oldest);
		if (_wcsicmp(path, current) == 0 || !DeleteFileW(path))
			return;  // never this run's dump; a file that will not go stops the loop
	}
}

}  // namespace detail

/**
 * Keep kStackGuaranteeBytes of the calling thread's stack for the fault
 * handler. install() does it for its own thread; call it first thing in every
 * thread you start. Margin, not a measured necessity: an overflow on a thread
 * without it (`--crash-selftest worker-stack-bare`) still dumped, 0.12 s
 * (2026-12-01), because the faulting thread's part — the filter's hand-off —
 * is small; it is what keeps that true when the hand-off grows. Threads a
 * library starts and you cannot enter stay without it.
 */
inline void guardThreadStack() {
	ULONG guarantee = detail::kStackGuaranteeBytes;
	SetThreadStackGuarantee(&guarantee);
}

/**
 * The out-of-process dump writer. install() runs it for a tool; a host with
 * its own fault handlers (and its own file names) drives it directly:
 *
 *   main():   crashdump::watcher::serveIfAsked();   // before anything else
 *   install:  crashdump::watcher::start();
 *   handler:  watcher::capture(request) == Outcome::Absent -> dump in-process
 *
 * The watcher is this executable again (`--crash-dump-watcher <handles>`),
 * detached: no console, no inherited std handles, so a runner reading the
 * parent's pipes to EOF is not held by it. It holds the parent's process
 * handle and exits when the parent does, crashed or not; it is in the same
 * job, so a tree kill ends it too.
 */
namespace watcher {

inline constexpr const wchar_t* kFlag = L"--crash-dump-watcher";

// How long a fault waits for a watcher that has not reported ready yet (a
// fault in the first moments of the process). A self-test that faults right
// after install, watcher start included, ends in 0.06 s (a test exe, Release)
// to 0.11 s (a Qt server, Debug), measured 2026-12-01; 5 s is the bound, not
// the expectation. Starting it costs the parent ~2.5 ms of wall time (a short
// test run: median 15.9 ms with it, 13.4 ms without).
inline constexpr DWORD kReadyWaitMs = 5000;

/** One fault's job, all of it decided in the crashed process. */
struct Request {
	EXCEPTION_POINTERS* pointers = nullptr;  // in the crashed process
	DWORD threadId = 0;
	const wchar_t* dumpPath = nullptr;
	MINIDUMP_TYPE flags = detail::kDumpFlags;
	// After a saved dump keep the newest `keep` *.dmp of `pruneDir`; 0 = no pruning.
	const wchar_t* pruneDir = nullptr;
	int keep = 0;
	// A companion text file, written by the watcher too (it is a file open
	// the crashed process cannot make on a locked heap). Optional.
	const wchar_t* textPath = nullptr;
	const char* text = nullptr;
	size_t textBytes = 0;
};

enum class Outcome {
	Absent,  // no live watcher took it: the caller dumps in-process
	Saved,
	Failed,  // the watcher took it and failed or timed out: an in-process try would too
};

namespace state {

struct Shared {
	ULONG64 pointers;
	DWORD threadId;
	DWORD flags;
	LONG keep;
	LONG saved;
	DWORD textBytes;
	wchar_t dumpPath[MAX_PATH * 3];
	wchar_t pruneDir[MAX_PATH * 3];
	wchar_t textPath[MAX_PATH * 3];
	char text[8192];
};

inline Shared* g_shared = nullptr;
inline HANDLE g_process = nullptr;  // the watcher
inline HANDLE g_request = nullptr;
inline HANDLE g_done = nullptr;     // manual-reset
inline HANDLE g_ready = nullptr;    // manual-reset

}  // namespace state

/**
 * The watcher's only way out: TerminateProcess, not ExitProcess, so none of
 * the host program's static destructors run in a process that never ran the
 * program (a server's log flush, a counter's registry write).
 */
[[noreturn]] inline void quit(UINT code) {
	TerminateProcess(GetCurrentProcess(), code);
	ExitProcess(code);  // not reached
}

/**
 * In the watcher: wait for the parent's fault or its exit, and on a fault
 * write the dump from outside. Called with the parsed handles; never returns.
 */
[[noreturn]] inline void serve(HANDLE parent, HANDLE mapping, HANDLE request, HANDLE done,
                               HANDLE ready) {
	SetErrorMode(GetErrorMode() | SEM_FAILCRITICALERRORS | SEM_NOOPENFILEERRORBOX);
	WerSetFlags(WER_FAULT_REPORTING_NO_UI);
	auto* shared = static_cast<state::Shared*>(
	    MapViewOfFile(mapping, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(state::Shared)));
	detail::WriteDumpFn writeDump = nullptr;
	if (const HMODULE dbghelp = LoadLibraryW(L"dbghelp.dll"))
		writeDump = reinterpret_cast<detail::WriteDumpFn>(
		    reinterpret_cast<void*>(GetProcAddress(dbghelp, "MiniDumpWriteDump")));
	if (!shared || !writeDump)
		quit(1);  // the parent sees the watcher gone and dumps in-process
	SetEvent(ready);
	const HANDLE waits[] = {request, parent};
	if (WaitForMultipleObjects(2, waits, FALSE, INFINITE) != WAIT_OBJECT_0)
		quit(0);  // the parent ended without a fault

	bool saved = false;
	const HANDLE file = CreateFileW(shared->dumpPath, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
	                                FILE_ATTRIBUTE_NORMAL, nullptr);
	if (file != INVALID_HANDLE_VALUE) {
		MINIDUMP_EXCEPTION_INFORMATION info = {};
		info.ThreadId = shared->threadId;
		info.ExceptionPointers = reinterpret_cast<EXCEPTION_POINTERS*>(shared->pointers);
		// The pointers are the crashed process's: dbghelp reads them from there.
		info.ClientPointers = TRUE;
		saved = writeDump(parent, GetProcessId(parent), file, MINIDUMP_TYPE(shared->flags),
		                  shared->pointers ? &info : nullptr, nullptr, nullptr) != FALSE;
		CloseHandle(file);
		if (!saved)
			DeleteFileW(shared->dumpPath);
		else if (shared->keep > 0 && shared->pruneDir[0])
			detail::pruneOldDumps(shared->pruneDir, shared->dumpPath, shared->keep);
	}
	if (shared->textPath[0]) {
		const HANDLE text = CreateFileW(shared->textPath, GENERIC_WRITE, FILE_SHARE_READ, nullptr,
		                                CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
		if (text != INVALID_HANDLE_VALUE) {
			DWORD written = 0;
			WriteFile(text, shared->text, shared->textBytes, &written, nullptr);
			CloseHandle(text);
		}
	}
	shared->saved = saved ? 1 : 0;
	SetEvent(done);
	quit(0);
}

/**
 * Become the watcher when this process was started as one; otherwise return
 * at once. Call first thing in main: a watcher must not run the program.
 * Only the token right after the program name counts, so an argument that
 * merely contains the flag is the program's, not ours.
 */
inline void serveIfAsked() {
	const wchar_t* line = GetCommandLineW();
	if (!line)
		return;
	if (*line == L'"') {
		line = wcschr(line + 1, L'"');
		if (!line)
			return;
		++line;
	} else {
		while (*line && *line != L' ' && *line != L'\t')
			++line;
	}
	while (*line == L' ' || *line == L'\t')
		++line;
	const size_t flagLength = wcslen(kFlag);
	if (wcsncmp(line, kFlag, flagLength) != 0)
		return;
	unsigned long long handles[5] = {};
	if (swscanf_s(line + flagLength, L"%llx %llx %llx %llx %llx", &handles[0], &handles[1],
	              &handles[2], &handles[3], &handles[4]) != 5)
		quit(2);
	serve(HANDLE(handles[0]), HANDLE(handles[1]), HANDLE(handles[2]), HANDLE(handles[3]),
	      HANDLE(handles[4]));
}

/** Start the watcher; false (and dumps stay in-process) when it cannot. */
inline bool start() {
	using namespace state;
	if (g_process)
		return true;
	SECURITY_ATTRIBUTES inheritable = {sizeof(inheritable), nullptr, TRUE};
	const HANDLE mapping = CreateFileMappingW(INVALID_HANDLE_VALUE, &inheritable, PAGE_READWRITE,
	                                          0, sizeof(Shared), nullptr);
	if (!mapping)
		return false;
	auto* shared = static_cast<Shared*>(MapViewOfFile(mapping, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(Shared)));
	const HANDLE request = CreateEventW(&inheritable, FALSE, FALSE, nullptr);
	const HANDLE done = CreateEventW(&inheritable, TRUE, FALSE, nullptr);
	const HANDLE ready = CreateEventW(&inheritable, TRUE, FALSE, nullptr);
	HANDLE self = nullptr;
	DuplicateHandle(GetCurrentProcess(), GetCurrentProcess(), GetCurrentProcess(), &self, 0, TRUE,
	                DUPLICATE_SAME_ACCESS);
	const HANDLE inherit[] = {self, mapping, request, done, ready};

	bool started = false;
	PROCESS_INFORMATION child = {};
	SIZE_T listBytes = 0;
	InitializeProcThreadAttributeList(nullptr, 1, 0, &listBytes);
	alignas(16) unsigned char listStorage[256];
	wchar_t exe[MAX_PATH] = {};
	const DWORD exeLength = GetModuleFileNameW(nullptr, exe, MAX_PATH);
	if (shared && request && done && ready && self && listBytes <= sizeof(listStorage)
	    && exeLength > 0 && exeLength < MAX_PATH) {
		auto* list = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(listStorage);
		if (InitializeProcThreadAttributeList(list, 1, 0, &listBytes)) {
			// Exactly these handles, not every inheritable one the process
			// holds: a pipe end inherited by the watcher would keep a runner
			// that reads the parent's output to EOF waiting.
			if (UpdateProcThreadAttribute(list, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, (void*)inherit,
			                              sizeof(inherit), nullptr, nullptr)) {
				wchar_t command[MAX_PATH + 256];
				swprintf(command, std::size(command), L"\"%ls\" %ls %llx %llx %llx %llx %llx", exe,
				         kFlag, (unsigned long long)self, (unsigned long long)mapping,
				         (unsigned long long)request, (unsigned long long)done,
				         (unsigned long long)ready);
				STARTUPINFOEXW startup = {};
				startup.StartupInfo.cb = sizeof(startup);
				startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;  // all three null
				startup.lpAttributeList = list;
				started = CreateProcessW(exe, command, nullptr, nullptr, TRUE,
				                         EXTENDED_STARTUPINFO_PRESENT | DETACHED_PROCESS, nullptr,
				                         nullptr, &startup.StartupInfo, &child)
				          != FALSE;
			}
			DeleteProcThreadAttributeList(list);
		}
	}
	if (self)
		CloseHandle(self);
	if (!started) {
		for (const HANDLE handle : {mapping, request, done, ready})
			if (handle)
				CloseHandle(handle);
		if (shared)
			UnmapViewOfFile(shared);
		return false;
	}
	CloseHandle(child.hThread);
	// Ours from here on: a child this process starts later with inheritance
	// on (QProcess does) must not get them.
	for (const HANDLE handle : {mapping, request, done, ready})
		SetHandleInformation(handle, HANDLE_FLAG_INHERIT, 0);
	g_shared = shared;
	g_request = request;
	g_done = done;
	g_ready = ready;
	g_process = child.hProcess;
	return true;
}

/**
 * Hand one fault to the watcher and wait for it. Runs on a crashed process:
 * no allocation, no CRT, no loader — events, waits and plain copies only.
 */
inline Outcome capture(const Request& job) {
	using namespace state;
	if (!g_process || !g_shared || !job.dumpPath || !job.dumpPath[0])
		return Outcome::Absent;
	const HANDLE startup[] = {g_ready, g_process};
	if (WaitForMultipleObjects(2, startup, FALSE, kReadyWaitMs) != WAIT_OBJECT_0)
		return Outcome::Absent;  // died, or never came up
	g_shared->pointers = reinterpret_cast<ULONG64>(job.pointers);
	g_shared->threadId = job.threadId;
	g_shared->flags = DWORD(job.flags);
	g_shared->keep = job.keep;
	g_shared->saved = 0;
	detail::copyWide(g_shared->dumpPath, job.dumpPath);
	detail::copyWide(g_shared->pruneDir, job.pruneDir);
	detail::copyWide(g_shared->textPath, job.textPath);
	size_t bytes = 0;
	for (; job.text && bytes < job.textBytes && bytes < sizeof(g_shared->text); ++bytes)
		g_shared->text[bytes] = job.text[bytes];
	g_shared->textBytes = DWORD(bytes);
	SetEvent(g_request);
	const HANDLE finish[] = {g_done, g_process};
	const DWORD waited = WaitForMultipleObjects(2, finish, FALSE, detail::kCaptureWaitMs);
	if (waited == WAIT_OBJECT_0)
		return g_shared->saved ? Outcome::Saved : Outcome::Failed;
	// Died before finishing: nothing was written, and the time is still ours.
	if (waited == WAIT_OBJECT_0 + 1 && WaitForSingleObject(g_done, 0) != WAIT_OBJECT_0)
		return Outcome::Absent;
	return Outcome::Failed;
}

/** Whether the environment asks for in-process dumps only (CRASH_DUMP_NO_WATCHER=1). */
inline bool disabledByEnvironment() {
	wchar_t value[8] = {};
	const DWORD got = GetEnvironmentVariableW(L"CRASH_DUMP_NO_WATCHER", value, DWORD(std::size(value)));
	return got > 0 && got < std::size(value) && !(value[0] == L'0' && value[1] == 0);
}

}  // namespace watcher

namespace detail {

// Decided at install: a handler running on a broken heap must not allocate.
inline wchar_t g_dumpDir[MAX_PATH * 2] = {};
inline wchar_t g_stem[MAX_PATH] = {};
inline wchar_t g_dumpPath[MAX_PATH * 3] = {};
inline WriteDumpFn g_writeDump = nullptr;
inline volatile LONG g_claimed = 0;
inline HANDLE g_captureRequested = nullptr;
// Manual-reset: "the capture is over" is a state every later fault must see.
inline HANDLE g_captureDone = nullptr;
inline HANDLE g_captureThread = nullptr;
inline DWORD g_captureThreadId = 0;
// Set by the capture thread once the loader and the CRT are done with it.
inline HANDLE g_captureReady = nullptr;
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

inline void crashAccess();

// Runs on the capture thread, whose stack is untouched by the fault.
inline void capture() {
	if (g_faultInCapture)
		crashAccess();
	const DWORD code = g_pointers && g_pointers->ExceptionRecord
	                       ? g_pointers->ExceptionRecord->ExceptionCode
	                       : 0;
	bool saved = false;
	bool inProcess = false;
	if (g_dumpDir[0]) {
		SYSTEMTIME now;
		GetLocalTime(&now);
		swprintf(g_dumpPath, std::size(g_dumpPath), L"%ls\\%ls-%lu-%04u%02u%02u-%02u%02u%02u.dmp",
		         g_dumpDir, g_stem, GetCurrentProcessId(), now.wYear, now.wMonth, now.wDay,
		         now.wHour, now.wMinute, now.wSecond);
		watcher::Request job;
		job.pointers = g_pointers;
		job.threadId = g_faultThread;
		job.dumpPath = g_dumpPath;
		job.pruneDir = g_dumpDir;
		job.keep = kKeepDumps;
		const watcher::Outcome outcome = watcher::capture(job);
		saved = outcome == watcher::Outcome::Saved;
		inProcess = outcome == watcher::Outcome::Absent;
	}
	if (inProcess && g_writeDump) {
		// CreateFileW and dbghelp allocate from the process heap and take the
		// loader lock: a fault that holds either waits here kCaptureWaitMs.
		const HANDLE file = CreateFileW(g_dumpPath, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
		                                FILE_ATTRIBUTE_NORMAL, nullptr);
		if (file != INVALID_HANDLE_VALUE) {
			MINIDUMP_EXCEPTION_INFORMATION info = {};
			info.ThreadId = g_faultThread;
			info.ExceptionPointers = g_pointers;
			saved = g_writeDump(GetCurrentProcess(), GetCurrentProcessId(), file, kDumpFlags,
			                    g_pointers ? &info : nullptr, nullptr, nullptr) != FALSE;
			CloseHandle(file);
			if (saved)
				pruneOldDumps(g_dumpDir, g_dumpPath, kKeepDumps);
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
	if (inProcess)
		writeStderr("crashdump: no watcher; capturing in-process\r\n");
	if (saved) {
		writeStderr("crashdump: wrote ");
		writeStderrWide(g_dumpPath);
		writeStderr("\r\n");
	} else {
		writeStderr("crashdump: no dump written\r\n");
	}
}

inline DWORD WINAPI captureThread(LPVOID) {
	// The CRT's per-thread data is made on a thread's first formatting call,
	// from the process heap: made now, so capture()'s own formatting does not
	// wait on a heap the fault holds (`--crash-selftest heap-lock`).
	char warm[16];
	sprintf_s(warm, "%08lX", 0ul);
	wchar_t warmWide[16];
	swprintf(warmWide, std::size(warmWide), L"%ls%lu", L"", 0ul);
	SetEvent(g_captureReady);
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

// Install the filter, start the watcher and turn every error UI off. Call
// once, first thing in main and on the main thread: whatever runs before it
// is unprotected, and in a watcher process this call IS the program (it does
// not return). Threads you start need guardThreadStack() themselves.
inline void install(const wchar_t* tool) {
	using namespace detail;
	watcher::serveIfAsked();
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
	guardThreadStack();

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

	if (g_dumpDir[0] && !watcher::disabledByEnvironment())
		watcher::start();
	// Parked until a fault: the faulting thread may have no stack left to run
	// even the hand-off to the watcher on, this one has all of its own.
	g_captureRequested = CreateEventW(nullptr, FALSE, FALSE, nullptr);
	g_captureDone = CreateEventW(nullptr, TRUE, FALSE, nullptr);
	g_captureReady = CreateEventW(nullptr, TRUE, FALSE, nullptr);
	if (g_captureRequested && g_captureDone && g_captureReady)
		g_captureThread = CreateThread(nullptr, 0, captureThread, nullptr, 0, &g_captureThreadId);
	// Wait until it is parked: a new thread's start runs the loader and the
	// CRT's thread attach, which allocate from the process heap, so a fault
	// holding the heap lock right after install would otherwise leave it
	// stuck before it ever waits (`heap-lock` measured exactly that: 60 s, no
	// dump). Sub-millisecond in practice; bounded like the watcher's start.
	if (g_captureThread)
		WaitForSingleObject(g_captureReady, watcher::kReadyWaitMs);
	SetUnhandledExceptionFilter(onUnhandled);
}

#else

inline void install(const wchar_t*) {}
inline void guardThreadStack() {}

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

#ifdef _WIN32
// The two worker kinds: an overflow on a thread this process started, with
// and without guardThreadStack() at its entry.
inline DWORD WINAPI crashWorkerStack(LPVOID guard) {
	if (guard)
		guardThreadStack();
	volatile int sink = crashStackStep(0);
	return DWORD(sink);
}

// The fault happens while the faulting thread holds `lock`: the heap's or
// the loader's, which an in-process dump would need.
#ifdef _MSC_VER
__declspec(noinline)
#endif
inline void crashUnderLoaderLock() {
	using LockFn = LONG(NTAPI*)(ULONG, ULONG*, ULONG_PTR*);
	const auto lockLoader = reinterpret_cast<LockFn>(reinterpret_cast<void*>(
	    GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "LdrLockLoaderLock")));
	if (!lockLoader) {
		std::fprintf(stderr, "crashdump: no LdrLockLoaderLock in ntdll\n");
		std::exit(2);
	}
	ULONG disposition = 0;
	ULONG_PTR cookie = 0;
	lockLoader(0, &disposition, &cookie);
	crashAccess();
}

#ifdef _MSC_VER
__declspec(noinline)
#endif
inline void crashUnderHeapLock() {
	HeapLock(GetProcessHeap());
	crashAccess();
}
#endif

}  // namespace detail

// `--crash-selftest [kind]`: fault on purpose (access by default) and never
// return; without the flag return at once. An unknown kind exits 2.
//   access, stack        a fault / an overflow on the main thread
//   worker-stack         an overflow on a started thread with guardThreadStack()
//   worker-stack-bare    the same without it (what a library's thread gets)
//   heap-lock            a fault holding the process heap's lock
//   loader-lock          a fault holding the loader lock
//   in-capture           the capture thread faults too: the process must end
//                        at once, not after kCaptureWaitMs
//   no-helper            the capture thread never started: no dump, a line
// CRASH_DUMP_NO_WATCHER=1 runs any of them with the in-process capture.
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
		} else if (std::strcmp(kind, "worker-stack") == 0
		           || std::strcmp(kind, "worker-stack-bare") == 0) {
			void* guard = std::strcmp(kind, "worker-stack") == 0 ? reinterpret_cast<void*>(1) : nullptr;
			const HANDLE worker = CreateThread(nullptr, 0, detail::crashWorkerStack, guard, 0, nullptr);
			if (worker)
				WaitForSingleObject(worker, INFINITE);
		} else if (std::strcmp(kind, "heap-lock") == 0) {
			detail::crashUnderHeapLock();
		} else if (std::strcmp(kind, "loader-lock") == 0) {
			detail::crashUnderLoaderLock();
		} else if (std::strcmp(kind, "in-capture") == 0) {
			detail::g_faultInCapture = true;
			detail::crashAccess();
		} else if (std::strcmp(kind, "no-helper") == 0) {
			detail::g_captureThread = nullptr;  // parked for good, never signalled
			detail::crashAccess();
#endif
		} else {
			std::fprintf(stderr,
			             "crashdump: unknown %s kind \"%s\" (access|stack|worker-stack|"
			             "worker-stack-bare|heap-lock|loader-lock|in-capture|no-helper)\n",
			             kSelfTestFlag, kind);
			std::exit(2);
		}
		std::fprintf(stderr, "crashdump: %s %s did not fault\n", kSelfTestFlag, kind);
		std::exit(3);
	}
}

}  // namespace crashdump
