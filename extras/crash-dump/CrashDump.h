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
// WER, never to an in-process filter. WER keeps them: with the machine's
// LocalDumps key present (HKLM\SOFTWARE\Microsoft\Windows\Windows Error
// Reporting\LocalDumps, even empty) it writes `<exe>.<pid>.dmp` into
// %LOCALAPPDATA%\CrashDumps. install() takes WER's UI away for this process.
// A parent may hand down SEM_NOGPFAULTERRORBOX (Git Bash and Node's libuv do),
// with which WER skips the process and leaves no dump at all; install(...,
// allowWerDumps = true) clears it. Opt-in, because children inherit the
// cleared bit but NOT the NO_UI flag: a child of yours that crashes may then
// raise WER's or a JIT debugger's prompt (AeDebug) on the desktop.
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
#include <psapi.h>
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

// Every path the watcher is handed, in wide characters with the terminator:
// as long as the longest a host stores (GameServer's dump and report paths
// are 1024), so a host's path is never cut to a different, shorter one.
inline constexpr size_t kPathChars = 1024;

// A terminated copy that touches no CRT: the callers run on a broken process.
// False, with `to` emptied, when `from` does not fit: a cut path names
// another file (a report cut to its dump's name would overwrite the dump).
template <size_t N>
inline bool copyWide(wchar_t (&to)[N], const wchar_t* from) {
	size_t i = 0;
	for (; from && from[i]; ++i) {
		if (i + 1 >= N) {
			to[0] = 0;
			return false;
		}
		to[i] = from[i];
	}
	to[i] = 0;
	return true;
}

// `<dir>\<stem>-<pid>-<yyyyMMdd-HHmmss>.dmp`, the local time now: the one name
// both writers give a dump named from a directory and a stem.
inline void formatDumpPath(wchar_t (&to)[kPathChars], const wchar_t* dir, const wchar_t* stem,
                           DWORD pid) {
	SYSTEMTIME now;
	GetLocalTime(&now);
	swprintf(to, kPathChars, L"%ls\\%ls-%lu-%04u%02u%02u-%02u%02u%02u.dmp", dir, stem, pid,
	         now.wYear, now.wMonth, now.wDay, now.wHour, now.wMinute, now.wSecond);
}

// Delete older *.dmp files beyond the retention limit, protecting current.
// Hosts whose debugger writes <stem>.stack.txt may opt in to deleting that
// companion after its dump. Scan once per deletion to avoid allocating a list.
inline void pruneOldDumps(const wchar_t* dir, const wchar_t* current, int keep,
                          bool pruneStackReports = false) {
	wchar_t pattern[kPathChars + 8];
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
		wchar_t path[kPathChars + MAX_PATH + std::size(L".stack.txt")];
		swprintf(path, std::size(path), L"%ls\\%ls", dir, oldest);
		if (_wcsicmp(path, current) == 0 || !DeleteFileW(path))
			return;  // never this run's dump; a file that will not go stops the loop
		wchar_t* extension = wcsrchr(path, L'.');
		if (pruneStackReports && extension && _wcsicmp(extension, L".dmp") == 0) {
			wcscpy_s(extension, std::size(path) - (extension - path), L".stack.txt");
			DeleteFileW(path);
		}
	}
}

}  // namespace detail

/**
 * Whether WER should still add its own dump after a host wrote one (a host
 * that suppresses WER's copy by setting SEM_NOGPFAULTERRORBOX once its own
 * dump is saved asks this first). `keepEnv` is %CRASH_DUMP_KEEP_WER_COPY%
 * (null when unset); `perAppType` and `globalType` are LocalDumps' DumpType
 * for this exe and for all (null when absent). A positive keepEnv (set, not
 * "0") keeps WER's copy; otherwise LocalDumps decides, the per-application
 * value over the global one: DumpType 2 (full memory) holds the heap a
 * minidump leaves out, so WER's copy is kept. "0" in the environment never
 * hides a full-dump setting.
 */
inline bool keepWerCopy(const wchar_t* keepEnv, const unsigned long* perAppType,
                        const unsigned long* globalType) {
	if (keepEnv && keepEnv[0] && !(keepEnv[0] == L'0' && keepEnv[1] == 0))
		return true;
	const unsigned long* type = perAppType ? perAppType : globalType;
	return type && *type == 2;
}

/** keepWerCopy for this process: its environment and HKLM's LocalDumps. */
inline bool keepWerCopy() {
	wchar_t env[64] = {};
	const DWORD got = GetEnvironmentVariableW(L"CRASH_DUMP_KEEP_WER_COPY", env, DWORD(std::size(env)));
	// A value that does not fit is set and long: positive.
	const wchar_t* keepEnv = got == 0 ? nullptr : got < std::size(env) ? env : L"1";
	wchar_t exe[MAX_PATH] = {};
	GetModuleFileNameW(nullptr, exe, MAX_PATH);
	const wchar_t* base = wcsrchr(exe, L'\\');
	constexpr const wchar_t* kKey = L"SOFTWARE\\Microsoft\\Windows\\Windows Error Reporting\\LocalDumps";
	wchar_t perAppKey[MAX_PATH + 96] = {};
	swprintf(perAppKey, std::size(perAppKey), L"%ls\\%ls", kKey, base ? base + 1 : exe);
	DWORD perApp = 0;
	DWORD global = 0;
	DWORD size = sizeof(DWORD);
	const bool hasPerApp = RegGetValueW(HKEY_LOCAL_MACHINE, perAppKey, L"DumpType", RRF_RT_REG_DWORD,
	                                    nullptr, &perApp, &size) == ERROR_SUCCESS;
	size = sizeof(DWORD);
	const bool hasGlobal = RegGetValueW(HKEY_LOCAL_MACHINE, kKey, L"DumpType", RRF_RT_REG_DWORD, nullptr,
	                                    &global, &size) == ERROR_SUCCESS;
	const unsigned long perAppType = perApp;
	const unsigned long globalType = global;
	return keepWerCopy(keepEnv, hasPerApp ? &perAppType : nullptr, hasGlobal ? &globalType : nullptr);
}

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
 * The watcher is this executable again (`--crash-dump-watcher <5 handles>`),
 * detached: no console, no inherited std handles, so a runner reading the
 * parent's pipes to EOF is not held by it. What ends it is the parent's
 * process handle, which it waits on: it exits when the parent does, crashed
 * or not, and a capture that stalls is abandoned at a deadline (serve()).
 */
namespace watcher {

inline constexpr const wchar_t* kFlag = L"--crash-dump-watcher";

// How long a fault waits for a watcher that has not reported ready yet (a
// fault in the first moments of the process). A self-test that faults right
// after install, watcher start included, ends in 0.06 s (a test exe, Release)
// to 0.11 s (a Qt server, Debug), measured 2026-12-01. The watcher's own
// start to its first decision (its whole DLL set loaded, Qt included for
// GameServer): median 20 ms, worst 126 ms of 15 (GameServer Debug, the
// heaviest; `<exe> --crash-dump-watcher 0 0 0 0 0`, which loads everything
// and then refuses). 5 s is the bound, not the expectation.
// Starting it costs the parent ~2.5 ms of wall time (a short test run:
// median 15.9 ms with it, 13.4 ms without).
inline constexpr DWORD kReadyWaitMs = 5000;

// How long the watcher gives one capture before it gives up and leaves: the
// parent's own wait plus slack, so a parent that is still waiting is never
// abandoned first, and a stalled dbghelp or disk cannot keep a watcher alive
// past it.
inline constexpr DWORD kServeDeadlineMs = detail::kCaptureWaitMs + 5000;

/** One fault's job, all of it decided in the crashed process. */
struct Request {
	EXCEPTION_POINTERS* pointers = nullptr;  // in the crashed process
	DWORD threadId = 0;
	// The dump's file: `dumpPath` exactly, or, when it is null, named by the
	// watcher `<dumpDir>\<stem>-<pid>-<yyyyMMdd-HHmmss>.dmp` (local time):
	// formatting and the clock stay out of the crashed process.
	const wchar_t* dumpPath = nullptr;
	const wchar_t* dumpDir = nullptr;
	const wchar_t* stem = nullptr;
	MINIDUMP_TYPE flags = detail::kDumpFlags;
	// After a saved dump keep the newest `keep` *.dmp of `dumpDir`; 0 = no pruning.
	int keep = 0;
	// A companion text file, written by the watcher too (it is a file open
	// the crashed process cannot make on a locked heap). Optional. When
	// `faultAddress` is set the watcher appends `module: <file>+0x<offset>`:
	// naming a module takes the loader's structures, which are the crashed
	// process's to lock.
	const wchar_t* textPath = nullptr;
	const char* text = nullptr;
	size_t textBytes = 0;
	const void* faultAddress = nullptr;
	bool pruneStackReports = false;
};

enum class Outcome {
	Absent,  // no live watcher took it, or a path did not fit: the caller dumps in-process
	Saved,
	Failed,  // the watcher took it and failed or timed out: an in-process try would too
};

namespace state {

struct Shared {
	ULONG64 pointers;
	ULONG64 faultAddress;
	DWORD threadId;
	DWORD flags;
	LONG keep;
	BOOL pruneStackReports;
	volatile LONG saved;  // set by the watcher once the dump is published
	DWORD textBytes;
	wchar_t dumpPath[detail::kPathChars];  // in: exact or empty; out: the file written
	wchar_t dumpDir[detail::kPathChars];
	wchar_t stem[MAX_PATH];
	wchar_t textPath[detail::kPathChars];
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

namespace serving {

// The watcher's own state: it is a healthy process, so globals and the CRT are fine here.
inline HANDLE g_parent = nullptr;
inline state::Shared* g_shared = nullptr;
inline detail::WriteDumpFn g_writeDump = nullptr;

inline void writeAll(HANDLE file, const char* data, size_t bytes) {
	DWORD written = 0;
	WriteFile(file, data, DWORD(bytes), &written, nullptr);
}

/** `module: <file>+0x<offset>` for the parent's address, or nothing. */
inline void writeModuleLine(HANDLE text, ULONG64 address) {
	HMODULE modules[1024];
	DWORD needed = 0;
	if (!address || !K32EnumProcessModules(g_parent, modules, sizeof(modules), &needed))
		return;
	const DWORD count = needed / sizeof(HMODULE) < std::size(modules)
	                        ? needed / sizeof(HMODULE)
	                        : DWORD(std::size(modules));
	for (DWORD i = 0; i < count; ++i) {
		MODULEINFO info = {};
		if (!K32GetModuleInformation(g_parent, modules[i], &info, sizeof(info)))
			continue;
		const ULONG64 base = reinterpret_cast<ULONG64>(info.lpBaseOfDll);
		if (address < base || address >= base + info.SizeOfImage)
			continue;
		wchar_t name[MAX_PATH] = {};
		K32GetModuleFileNameExW(g_parent, modules[i], name, MAX_PATH);
		char line[MAX_PATH * 4 + 64];
		const bool fresh = !g_shared->textBytes || g_shared->text[g_shared->textBytes - 1] == '\n';
		const int head = sprintf_s(line, fresh ? "module: " : "\r\nmodule: ");
		const int path = WideCharToMultiByte(CP_UTF8, 0, name, -1, line + head,
		                                     int(sizeof(line)) - head - 24, nullptr, nullptr);
		const int used = head + (path > 0 ? path - 1 : 0);
		const int tail = sprintf_s(line + used, sizeof(line) - size_t(used), "+0x%llx\r\n",
		                           address - base);
		writeAll(text, line, size_t(used + (tail > 0 ? tail : 0)));
		return;
	}
}

/**
 * Write the dump under a temporary name that is deleted unless published:
 * the file is delete-pending from its creation, so whatever ends this process
 * before the publish (serve()'s deadline, the parent's death) removes it with
 * the handle — nobody has to touch a possibly stalled filesystem for that.
 * Once MiniDumpWriteDump succeeds the deletion is cancelled and the file
 * renamed to its real name in place; from then on it is a whole dump, and a
 * stall in the report or the pruning cannot take it back.
 */
inline bool writePublished(state::Shared* shared) {
	wchar_t temporary[detail::kPathChars + 16];
	swprintf(temporary, std::size(temporary), L"%ls.partial", shared->dumpPath);
	const HANDLE file = CreateFileW(temporary, GENERIC_WRITE | DELETE, 0, nullptr, CREATE_ALWAYS,
	                                FILE_ATTRIBUTE_NORMAL, nullptr);
	if (file == INVALID_HANDLE_VALUE)
		return false;
	FILE_DISPOSITION_INFO dispose = {TRUE};
	SetFileInformationByHandle(file, FileDispositionInfo, &dispose, sizeof(dispose));
	MINIDUMP_EXCEPTION_INFORMATION info = {};
	info.ThreadId = shared->threadId;
	info.ExceptionPointers = reinterpret_cast<EXCEPTION_POINTERS*>(shared->pointers);
	// The pointers are the crashed process's: dbghelp reads them from there.
	info.ClientPointers = TRUE;
	bool published = g_writeDump(g_parent, GetProcessId(g_parent), file, MINIDUMP_TYPE(shared->flags),
	                             shared->pointers ? &info : nullptr, nullptr, nullptr) != FALSE;
	if (published) {
		dispose.DeleteFile = FALSE;
		alignas(FILE_RENAME_INFO) unsigned char renameBuffer[sizeof(FILE_RENAME_INFO)
		                                                      + detail::kPathChars * sizeof(wchar_t)];
		auto* rename = reinterpret_cast<FILE_RENAME_INFO*>(renameBuffer);
		*rename = {};
		rename->ReplaceIfExists = TRUE;
		rename->FileNameLength = DWORD(wcslen(shared->dumpPath) * sizeof(wchar_t));
		memcpy(rename->FileName, shared->dumpPath, rename->FileNameLength + sizeof(wchar_t));
		published = SetFileInformationByHandle(file, FileDispositionInfo, &dispose, sizeof(dispose))
		            && SetFileInformationByHandle(file, FileRenameInfo, rename, sizeof(renameBuffer));
		if (!published) {
			dispose.DeleteFile = TRUE;  // undo the cancel: a half-published file goes too
			SetFileInformationByHandle(file, FileDispositionInfo, &dispose, sizeof(dispose));
		}
	}
	CloseHandle(file);
	return published;
}

inline DWORD WINAPI dumpThread(LPVOID) {
	guardThreadStack();
	state::Shared* shared = g_shared;
	if (!shared->dumpPath[0])
		detail::formatDumpPath(shared->dumpPath, shared->dumpDir, shared->stem, GetProcessId(g_parent));
	if (writePublished(shared)) {
		// Told at once: the parent reads it even if what follows stalls.
		InterlockedExchange(&shared->saved, 1);
		if (shared->keep > 0 && shared->dumpDir[0])
			detail::pruneOldDumps(shared->dumpDir, shared->dumpPath, shared->keep,
			                      shared->pruneStackReports);
	}
	if (shared->textPath[0]) {
		const HANDLE text = CreateFileW(shared->textPath, GENERIC_WRITE, FILE_SHARE_READ, nullptr,
		                                CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
		if (text != INVALID_HANDLE_VALUE) {
			writeAll(text, shared->text, shared->textBytes);
			writeModuleLine(text, shared->faultAddress);
			CloseHandle(text);
		}
	}
	return 0;
}

}  // namespace serving

/**
 * In the watcher: wait for the parent's fault or its exit, and on a fault
 * write the dump from outside. Called with the parsed handles; never returns.
 * The capture runs on a thread of its own while this one keeps watching the
 * parent and the deadline: a stalled MiniDumpWriteDump or file write must not
 * leave a watcher behind its parent. This thread then only exits — no file
 * system call that could stall too: an unpublished dump goes with its
 * delete-pending handle, a published one stays (writePublished).
 */
[[noreturn]] inline void serve(HANDLE parent, HANDLE mapping, HANDLE request, HANDLE done,
                               HANDLE ready) {
	SetErrorMode(GetErrorMode() | SEM_FAILCRITICALERRORS | SEM_NOOPENFILEERRORBOX);
	WerSetFlags(WER_FAULT_REPORTING_NO_UI);
#ifdef _DEBUG
	for (const int kind : {_CRT_WARN, _CRT_ERROR, _CRT_ASSERT}) {
		_CrtSetReportMode(kind, _CRTDBG_MODE_DEBUG);
		_CrtSetReportFile(kind, _CRTDBG_INVALID_HFILE);
	}
#endif
	guardThreadStack();
	auto* shared = static_cast<state::Shared*>(
	    MapViewOfFile(mapping, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(state::Shared)));
	if (const HMODULE dbghelp = LoadLibraryW(L"dbghelp.dll"))
		serving::g_writeDump = reinterpret_cast<detail::WriteDumpFn>(
		    reinterpret_cast<void*>(GetProcAddress(dbghelp, "MiniDumpWriteDump")));
	if (!shared || !serving::g_writeDump)
		quit(1);  // the parent sees the watcher gone and dumps in-process
	serving::g_parent = parent;
	serving::g_shared = shared;
	SetEvent(ready);
	const HANDLE waits[] = {request, parent};
	if (WaitForMultipleObjects(2, waits, FALSE, INFINITE) != WAIT_OBJECT_0)
		quit(0);  // the parent ended without a fault

	const HANDLE worker = CreateThread(nullptr, 0, serving::dumpThread, nullptr, 0, nullptr);
	if (!worker)
		quit(3);
	const HANDLE finish[] = {worker, parent};
	if (WaitForMultipleObjects(2, finish, FALSE, kServeDeadlineMs) != WAIT_OBJECT_0)
		quit(4);
	SetEvent(done);
	quit(0);
}

/**
 * Become the watcher when this process was started as one; otherwise return
 * at once. Call first thing in main: a watcher must not run the program.
 * Only the whole first argument counts, followed by exactly five handles —
 * anything else is the program's own command line (or a broken watcher
 * line, which ends the process rather than run the program by mistake).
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
	if (wcsncmp(line, kFlag, flagLength) != 0
	    || (line[flagLength] != 0 && line[flagLength] != L' ' && line[flagLength] != L'\t'))
		return;
	line += flagLength;
	unsigned long long handles[5] = {};
	for (unsigned long long& handle : handles) {
		while (*line == L' ' || *line == L'\t')
			++line;
		wchar_t* end = nullptr;
		handle = wcstoull(line, &end, 16);
		if (end == line || (*end != 0 && *end != L' ' && *end != L'\t'))
			quit(2);
		line = end;
	}
	while (*line == L' ' || *line == L'\t')
		++line;
	if (*line)
		quit(2);  // a sixth argument: not a line start() wrote
	serve(HANDLE(handles[0]), HANDLE(handles[1]), HANDLE(handles[2]), HANDLE(handles[3]),
	      HANDLE(handles[4]));
}

/**
 * Start the watcher; false (and dumps stay in-process) when it cannot.
 *
 * Call it before the program starts threads of its own (install() is the
 * first line of main): the five handles are inheritable from their creation
 * until SetHandleInformation below, and a child another thread spawned with
 * inheritance on in that window would get them too. This child gets exactly
 * these five (PROC_THREAD_ATTRIBUTE_HANDLE_LIST). The parent handle carries
 * only what dumping needs: reading memory and module lists, duplicating
 * handles (MiniDumpWithHandleData), and waiting for the parent's end.
 */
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
	DuplicateHandle(GetCurrentProcess(), GetCurrentProcess(), GetCurrentProcess(), &self,
	                PROCESS_QUERY_INFORMATION | PROCESS_VM_READ | PROCESS_DUP_HANDLE | SYNCHRONIZE,
	                TRUE, 0);
	const HANDLE inherit[] = {self, mapping, request, done, ready};

	bool started = false;
	PROCESS_INFORMATION child = {};
	SIZE_T listBytes = 0;
	InitializeProcThreadAttributeList(nullptr, 1, 0, &listBytes);
	alignas(16) unsigned char listStorage[256];
	wchar_t exe[MAX_PATH] = {};
	const DWORD exeLength = GetModuleFileNameW(nullptr, exe, MAX_PATH);
	// Not the parent's current directory: the watcher must not hold a
	// directory the program (or its runner) may want to delete or rename.
	wchar_t directory[MAX_PATH] = {};
	const UINT directoryLength = GetSystemDirectoryW(directory, MAX_PATH);
	if (shared && request && done && ready && self && listBytes <= sizeof(listStorage)
	    && exeLength > 0 && exeLength < MAX_PATH && directoryLength > 0 && directoryLength < MAX_PATH) {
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
				                         directory, &startup.StartupInfo, &child)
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
 * no allocation, no CRT, no loader, no clock — events, waits and plain
 * copies only. On Saved, `written` (when given) receives the dump's path.
 */
template <size_t N = 1>
inline Outcome capture(const Request& job, wchar_t (*written)[N] = nullptr) {
	using namespace state;
	if (!g_process || !g_shared || !((job.dumpPath && job.dumpPath[0]) || (job.dumpDir && job.stem)))
		return Outcome::Absent;
	const HANDLE startup[] = {g_ready, g_process};
	if (WaitForMultipleObjects(2, startup, FALSE, kReadyWaitMs) != WAIT_OBJECT_0)
		return Outcome::Absent;  // died, or never came up
	g_shared->pointers = reinterpret_cast<ULONG64>(job.pointers);
	g_shared->faultAddress = reinterpret_cast<ULONG64>(job.faultAddress);
	g_shared->threadId = job.threadId;
	g_shared->flags = DWORD(job.flags);
	g_shared->keep = job.keep;
	g_shared->pruneStackReports = job.pruneStackReports;
	g_shared->saved = 0;
	// A path that does not fit is refused before any file is opened.
	if (!detail::copyWide(g_shared->dumpPath, job.dumpPath)
	    || !detail::copyWide(g_shared->dumpDir, job.dumpDir)
	    || !detail::copyWide(g_shared->stem, job.stem)
	    || !detail::copyWide(g_shared->textPath, job.textPath))
		return Outcome::Absent;
	size_t bytes = 0;
	for (; job.text && bytes < job.textBytes && bytes < sizeof(g_shared->text); ++bytes)
		g_shared->text[bytes] = job.text[bytes];
	g_shared->textBytes = DWORD(bytes);
	SetEvent(g_request);
	const HANDLE finish[] = {g_done, g_process};
	const DWORD waited = WaitForMultipleObjects(2, finish, FALSE, detail::kCaptureWaitMs);
	// `saved` is set the moment the dump is published under its name, before
	// the report and the pruning: a watcher that stalls or dies after that
	// point still leaves a whole dump, and it is reported as one.
	if (InterlockedCompareExchange(&g_shared->saved, 0, 0) != 0) {
		if (written && !detail::copyWide(*written, g_shared->dumpPath))
			(*written)[0] = 0;
		return Outcome::Saved;
	}
	// Died before publishing: nothing was written, and the time is still ours.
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
inline bool g_pruneStackReports = false;
inline wchar_t g_stem[MAX_PATH] = {};
inline wchar_t g_dumpPath[kPathChars] = {};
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

}  // namespace detail

namespace selftest {
inline void crashAccess();  // `in-capture`'s own fault; defined with the other kinds below
}  // namespace selftest

namespace detail {

// Runs on the capture thread, whose stack is untouched by the fault.
inline void capture() {
	if (g_faultInCapture)
		selftest::crashAccess();
	const DWORD code = g_pointers && g_pointers->ExceptionRecord
	                       ? g_pointers->ExceptionRecord->ExceptionCode
	                       : 0;
	bool saved = false;
	bool inProcess = false;
	if (g_dumpDir[0]) {
		// Named by the watcher: the clock and the formatting stay out of here.
		watcher::Request job;
		job.pointers = g_pointers;
		job.threadId = g_faultThread;
		job.dumpDir = g_dumpDir;
		job.stem = g_stem;
		job.keep = kKeepDumps;
		job.pruneStackReports = g_pruneStackReports;
		const watcher::Outcome outcome = watcher::capture(job, &g_dumpPath);
		saved = outcome == watcher::Outcome::Saved;
		inProcess = outcome == watcher::Outcome::Absent;
	}
	if (inProcess && g_writeDump) {
		formatDumpPath(g_dumpPath, g_dumpDir, g_stem, GetCurrentProcessId());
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
				pruneOldDumps(g_dumpDir, g_dumpPath, kKeepDumps, g_pruneStackReports);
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
		writeStderr("crashdump: no watcher; captured in-process\r\n");
	if (saved) {
		writeStderr("crashdump: wrote ");
		writeStderrWide(g_dumpPath);
		writeStderr("\r\n");
	} else {
		writeStderr("crashdump: no dump written\r\n");
	}
}

inline DWORD WINAPI captureThread(LPVOID) {
	guardThreadStack();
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
// `allowWerDumps`: clear an inherited SEM_NOGPFAULTERRORBOX so a fail-fast
// leaves WER's LocalDumps dump (see the top of this file for the price).
inline void install(const wchar_t* tool, bool pruneStackReports = false,
                    bool allowWerDumps = false) {
	using namespace detail;
	watcher::serveIfAsked();
	g_pruneStackReports = pruneStackReports;
	// The error mode is inherited by children, which is what a runner wants too.
	const bool noUi = SUCCEEDED(WerSetFlags(WER_FAULT_REPORTING_NO_UI));
	UINT mode = GetErrorMode() | SEM_FAILCRITICALERRORS | SEM_NOOPENFILEERRORBOX;
	// With the bit, a fail-fast left exit 0xC0000409 and nothing on disk
	// (measured 2026-12-04 under Git Bash). Cleared only with WER's UI off:
	// the bit is what kept it away until then.
	if (allowWerDumps && noUi)
		mode &= ~UINT(SEM_NOGPFAULTERRORBOX);
	SetErrorMode(mode);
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
	if (g_dumpDir[0]) {
		// Absolute now, against THIS process's current directory: the watcher
		// runs in the system directory, where a relative override would name
		// another place (or nothing it may write).
		wchar_t absolute[std::size(g_dumpDir)];
		const DWORD full = GetFullPathNameW(g_dumpDir, DWORD(std::size(absolute)), absolute, nullptr);
		if (full == 0 || full >= std::size(absolute))
			g_dumpDir[0] = 0;  // no dumps rather than dumps somewhere else
		else
			wcscpy_s(g_dumpDir, absolute);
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

inline void install(const wchar_t*, bool = false, bool = false) {}
inline void guardThreadStack() {}

#endif

/**
 * Deliberate faults for `--crash-selftest [kind]`, one row of kKinds per kind,
 * and that row is all that names it: selfTestIfAsked() dispatches by it, its
 * refusal and printKinds() (a host's usage text) list from it, and a host with
 * fault handlers of its own (GameServer's `--crashtest`) runs the rows that are
 * not `installOnly` by name. A new kind is one row here.
 *
 * Every body is noinline, so the top frame of a dump names it: the hosts'
 * dump tests look for crashAccess and crashStackStep by name (a release build
 * may enter crashAccess from crashHeapLock as a tail call).
 * CRASH_DUMP_NO_WATCHER=1 runs any of them with the in-process capture.
 */
namespace selftest {

#if defined(_MSC_VER)
#define CRASHDUMP_NOINLINE __declspec(noinline)
#elif defined(__GNUC__)
#define CRASHDUMP_NOINLINE __attribute__((noinline))
#else
#define CRASHDUMP_NOINLINE
#endif

// Dereference null.
CRASHDUMP_NOINLINE inline void crashAccess() {
	volatile int* nowhere = nullptr;
	*nowhere = 1;
}

// Recursive on all paths: the specification, so the compilers' warning is off.
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4717)
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpragmas"  // a GCC before 12 has no -Winfinite-recursion
#ifdef __clang__
#pragma clang diagnostic ignored "-Wunknown-warning-option"
#endif
#pragma GCC diagnostic ignored "-Winfinite-recursion"
#endif
CRASHDUMP_NOINLINE inline int crashStackStep(int depth) {
	// The call's result goes through a volatile and this frame's volatile local
	// is read after it: the call is no tail call, so neither /O2 nor -O2 may
	// turn the recursion into a loop (which would hang instead of overflow).
	volatile char pad[512];
	pad[0] = char(depth);
	volatile int below = crashStackStep(depth + 1);
	return pad[0] + below;
}
#if defined(_MSC_VER)
#pragma warning(pop)
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

CRASHDUMP_NOINLINE inline void crashStack() {
	volatile int sink = crashStackStep(0);
	(void)sink;
}

#ifdef _WIN32
// heap-lock / loader-lock could not take their lock: no fault at all, rather
// than an ordinary one that a dump test would pass as the locked kind.
// Distinct from 2 (unknown kind) and 3 (did not fault).
inline constexpr int kLockNotHeldExit = 4;

inline DWORD WINAPI stackWorker(LPVOID guard) {
	if (guard)
		guardThreadStack();
	volatile int sink = crashStackStep(0);
	return DWORD(sink);
}

inline void overflowOnWorker(bool guard) {
	const HANDLE worker = CreateThread(nullptr, 0, stackWorker,
	                                   guard ? reinterpret_cast<void*>(1) : nullptr, 0, nullptr);
	if (worker)
		WaitForSingleObject(worker, INFINITE);
}

// An overflow on a thread this process started, as a pool's worker would hit
// it: with guardThreadStack() at its entry, and without, as a library's thread
// has it.
CRASHDUMP_NOINLINE inline void crashWorkerStack() {
	overflowOnWorker(true);
}

CRASHDUMP_NOINLINE inline void crashWorkerStackBare() {
	overflowOnWorker(false);
}

// A fault while this thread holds the process heap's lock, which is where a
// corrupted heap's own HeapAlloc faults: whatever a dump writer in THIS process
// allocates (CreateFileW's path conversion does) waits for it.
CRASHDUMP_NOINLINE inline void crashHeapLock() {
	if (!HeapLock(GetProcessHeap())) {
		std::fprintf(stderr, "crashdump: HeapLock failed (error %lu); no fault without the lock\n",
		             static_cast<unsigned long>(GetLastError()));
		std::exit(kLockNotHeldExit);
	}
	crashAccess();
}

// A fault while this thread holds the loader lock (a DllMain's situation):
// naming a module or opening dbghelp in THIS process would wait for it.
CRASHDUMP_NOINLINE inline void crashLoaderLock() {
	using LockFn = LONG(NTAPI*)(ULONG, ULONG*, ULONG_PTR*);
	const auto lockLoader = reinterpret_cast<LockFn>(reinterpret_cast<void*>(
	    GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "LdrLockLoaderLock")));
	if (!lockLoader) {
		std::fprintf(stderr, "crashdump: no LdrLockLoaderLock in ntdll\n");
		std::exit(2);
	}
	ULONG disposition = 0;
	ULONG_PTR cookie = 0;
	// Flags 0 wait for the lock; disposition 1 is LDR_LOCK_LOADER_LOCK_DISPOSITION_LOCK_ACQUIRED.
	const LONG status = lockLoader(0, &disposition, &cookie);
	if (status < 0 || disposition != 1) {
		std::fprintf(stderr,
		             "crashdump: LdrLockLoaderLock failed (status 0x%08lX, disposition %lu); "
		             "no fault without the lock\n",
		             static_cast<unsigned long>(status), static_cast<unsigned long>(disposition));
		std::exit(kLockNotHeldExit);
	}
	crashAccess();
}

inline void crashInCapture() {
	detail::g_faultInCapture = true;
	crashAccess();
}

inline void crashWithoutHelper() {
	detail::g_captureThread = nullptr;  // parked for good, never signalled
	crashAccess();
}

// No fault: read stdin to its end, then exit 0. A test sees the watcher alive
// meanwhile, and then that it leaves with us.
inline void exitAtStdinEnd() {
	char buffer[256];
	DWORD got = 0;
	const HANDLE in = GetStdHandle(STD_INPUT_HANDLE);
	while (in && in != INVALID_HANDLE_VALUE && ReadFile(in, buffer, sizeof(buffer), &got, nullptr)
	       && got > 0) {
	}
	std::exit(0);
}
#else
// The Windows-only faults keep their names elsewhere and do nothing: the
// caller's "did not fault" path decides (selfTestIfAsked exits 3, GameServer's
// crashNow aborts, which is a core file all the same).
inline void notOnThisPlatform() {}
inline void crashWorkerStack() { notOnThisPlatform(); }
inline void crashWorkerStackBare() { notOnThisPlatform(); }
inline void crashHeapLock() { notOnThisPlatform(); }
inline void crashLoaderLock() { notOnThisPlatform(); }
#endif

struct Kind {
	const char* name;
	void (*run)();  // faults and never returns; a return means it did not fault
	const char* about;
	// Exercises this header's install() itself: a host with handlers of its
	// own does not offer it.
	bool installOnly;
};

inline constexpr Kind kKinds[] = {
    {"access", crashAccess, "a fault on the main thread (the default)", false},
    {"stack", crashStack, "an overflow on the main thread", false},
    {"worker-stack", crashWorkerStack, "an overflow on a started thread with guardThreadStack()", false},
    {"worker-stack-bare", crashWorkerStackBare, "the same without it (what a library's thread gets)", false},
    {"heap-lock", crashHeapLock, "a fault holding the process heap's lock", false},
    {"loader-lock", crashLoaderLock, "a fault holding the loader lock", false},
#ifdef _WIN32
    // The process must end at once, not after kCaptureWaitMs.
    {"in-capture", crashInCapture, "the capture thread faults too: the process ends at once", true},
    {"no-helper", crashWithoutHelper, "the capture thread never started: no dump, a line", true},
    {"clean-exit", exitAtStdinEnd, "no fault: exit 0 at stdin EOF (the watcher must follow)", true},
#endif
};

#undef CRASHDUMP_NOINLINE

/** The row named `name`, or null. */
inline const Kind* find(const char* name) {
	for (const Kind& kind : kKinds)
		if (std::strcmp(kind.name, name) == 0)
			return &kind;
	return nullptr;
}

/** The names as `a|b|c`, for a refusal. */
inline void printNames(std::FILE* out) {
	for (const Kind& kind : kKinds)
		std::fprintf(out, "%s%s", &kind == kKinds ? "" : "|", kind.name);
}

/** One `<indent><name>  <about>` line per kind, for a host's usage text. */
inline void printKinds(std::FILE* out, const char* indent) {
	for (const Kind& kind : kKinds)
		std::fprintf(out, "%s%-18s %s\n", indent, kind.name, kind.about);
}

}  // namespace selftest

// `--crash-selftest [kind]`: fault on purpose (access by default) and never
// return; without the flag return at once. An unknown kind exits 2, one that
// did not fault 3, a lock kind that did not get its lock 4
// (selftest::kLockNotHeldExit). The kinds: selftest::kKinds.
inline void selfTestIfAsked(int argc, char** argv) {
	for (int i = 1; i < argc; ++i) {
		if (std::strcmp(argv[i], kSelfTestFlag) != 0)
			continue;
		const char* name =
		    i + 1 < argc && std::strncmp(argv[i + 1], "--", 2) != 0 ? argv[i + 1] : "access";
		const selftest::Kind* kind = selftest::find(name);
		if (!kind) {
			std::fprintf(stderr, "crashdump: unknown %s kind \"%s\" (", kSelfTestFlag, name);
			selftest::printNames(stderr);
			std::fprintf(stderr, ")\n");
			std::exit(2);
		}
		kind->run();
		std::fprintf(stderr, "crashdump: %s %s did not fault\n", kSelfTestFlag, name);
		std::exit(3);
	}
}

}  // namespace crashdump
