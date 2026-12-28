"""Windows job-object primitives shared by every job in both packages:
`llm_agents.child_job.ChildJob`, `llm_agents.cores.Job` and
`llm_agents.git.live_workers.WorkerJob`. A leaf of `llm_loop` — standard
library only — so `llm_agents` imports it without `llm_loop` importing back.

The shared step is getting a child INTO the job:
`start` (or `adopt`, for a caller that runs its own `Popen`) creates it
SUSPENDED, assigns it, and only then resumes it, so not even a grandchild
spawned in the child's first instruction can begin outside the job. A
`Popen` followed by an assignment leaves that window open, and what is
spawned in it outlives the job. A child that cannot be put in the job is
killed and reaped before the error is raised: it never runs uncontained.

On Windows 10+ the default launcher assigns at creation via JOB_LIST.
Only injected launchers and older Windows need post-creation assignment,
where owner death before assignment can strand a suspended child.

Windows only: every function here needs `ctypes.wintypes`, imported inside
them so that importing this module stays harmless elsewhere (before Python
3.12 `ctypes.wintypes` raises on import off Windows).
"""
from __future__ import annotations

import subprocess
import sys
from typing import Optional, Sequence

# Keep the launcher identity check and the lazily imported JobPopen base
# on the same class even when a caller patches subprocess.Popen.
NativePopen = subprocess.Popen
CREATE_SUSPENDED = 0x00000004
KILL_ON_JOB_CLOSE = 0x00002000
BREAKAWAY_OK = 0x00000800
_EXTENDED_LIMIT_INFORMATION = 9


def kernel32():
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                              wintypes.DWORD, ctypes.c_void_p]
    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k32.OpenJobObjectW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    k32.OpenJobObjectW.restype = wintypes.HANDLE
    k32.GetCurrentProcess.argtypes = []
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.IsProcessInJob.argtypes = [wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL)]
    k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                            wintypes.DWORD]
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    k32.ResumeThread.argtypes = [wintypes.HANDLE]
    k32.ResumeThread.restype = wintypes.DWORD  # failure is 0xFFFFFFFF, not signed -1
    k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    k32.WaitForSingleObject.restype = wintypes.DWORD
    k32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    return k32


def in_job(process: int, job: int) -> bool:
    """True only for verified membership in this job. A null job would
    ask Windows about *any* job, including an unrelated outer one."""
    import ctypes
    from ctypes import wintypes

    inside = wintypes.BOOL()
    return bool(job and kernel32().IsProcessInJob(process, job, ctypes.byref(inside)) and inside.value)


def assign_current(job: int) -> None:
    """Join the calling process to a caller-owned job or raise OSError."""
    kernel = kernel32()
    _assign(kernel, job, kernel.GetCurrentProcess())


def set_limits(handle: int, flags: int) -> None:
    """Replace the job's limit flags with `flags` (the other limits stay
    zero: none of the jobs here sets one). OSError when Windows refuses."""
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", Basic),
                    ("IoInfo", ctypes.c_ulonglong * 6),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    info = Extended()
    info.BasicLimitInformation.LimitFlags = flags
    if not kernel32().SetInformationJobObject(handle, _EXTENDED_LIMIT_INFORMATION,
                                              ctypes.byref(info), ctypes.sizeof(info)):
        raise ctypes.WinError(ctypes.get_last_error())


_BASIC_PROCESS_ID_LIST = 3
_SYNCHRONIZE = 0x00100000
_WAIT_OBJECT_0 = 0
# A job of a build holds MSBuild, cl /MP and link: a few dozen at most.
_MAX_LISTED = 4096


def empty(handle: int) -> bool:
    """True only if no process in this job can still spawn or run work."""
    import ctypes
    from ctypes import wintypes

    # Room for the two DWORD counts and one PID. A larger list fails
    # conservatively: we only need proof of an empty list.
    listed = (wintypes.DWORD * 4)()
    query = kernel32().QueryInformationJobObject
    return bool(query(handle, _BASIC_PROCESS_ID_LIST, ctypes.byref(listed),
                      ctypes.sizeof(listed), None) and listed[0] == 0)


def terminate_and_wait(handle: int, code: int, timeout_ms: int) -> bool:
    """Terminate every process of the job and wait, up to `timeout_ms`, until
    each has EXITED — its process object signalled, so its files are closed.
    `TerminateJobObject` alone only starts that, and the job's own
    ActiveProcesses count reaches 0 before the processes are signalled
    (measured 2026-12-01: 0 while a terminated grandchild still waited), so
    the waits are on the processes themselves, opened BEFORE the termination
    (afterwards their ids could already be reused); one the job gains in
    between is ended too, not waited for. True when all of them exited in
    time; False on the timeout or when Windows will not list them."""
    import ctypes
    from ctypes import wintypes

    class IdList(ctypes.Structure):
        _fields_ = [("NumberOfAssignedProcesses", wintypes.DWORD),
                    ("NumberOfProcessIdsInList", wintypes.DWORD),
                    ("ProcessIdList", ctypes.c_size_t * _MAX_LISTED)]

    k32 = kernel32()
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.GetTickCount64.restype = ctypes.c_uint64
    listed = IdList()
    known = k32.QueryInformationJobObject(handle, _BASIC_PROCESS_ID_LIST, ctypes.byref(listed),
                                          ctypes.sizeof(listed), None)
    processes = []
    if known:
        for index in range(listed.NumberOfProcessIdsInList):
            opened = k32.OpenProcess(_SYNCHRONIZE, False, listed.ProcessIdList[index])
            if opened:  # not opened: it has exited already
                processes.append(opened)
    try:
        k32.TerminateJobObject(handle, code)
        if not known:
            return False
        deadline = k32.GetTickCount64() + timeout_ms
        for opened in processes:
            left = max(0, deadline - k32.GetTickCount64())
            if k32.WaitForSingleObject(opened, left) != _WAIT_OBJECT_0:
                return False
        return True
    finally:
        for opened in processes:
            k32.CloseHandle(opened)


def create(name: Optional[str], flags: int) -> int:
    """A new job handle (named `name`, or anonymous for None) with `flags`;
    OSError when Windows will not make one. The handle is not inheritable:
    a child holding it would keep a kill-on-close job alive."""
    import ctypes

    k32 = kernel32()
    handle = k32.CreateJobObjectW(None, name)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        set_limits(handle, flags)
    except BaseException:  # a Ctrl+C too: nobody else knows of the handle
        k32.CloseHandle(handle)
        raise
    return handle


class ObservingJob:
    """Track descendants without taking responsibility for ending them.

    A build may leave reusable workers behind. Allow explicit breakaway and
    never set KILL_ON_JOB_CLOSE, even temporarily. Close after the last query
    or when abandoning observation, including after a refused start.
    """

    def __init__(self):
        self._handle = create(None, BREAKAWAY_OK)

    def _open_handle(self) -> int:
        if not self._handle:
            raise ValueError("observation job is closed")
        return self._handle

    def start(self, argv: Sequence[str], **options):
        return start(self._open_handle(), argv, **options)

    def empty(self) -> bool:
        return empty(self._open_handle())

    def close(self) -> None:
        if self._handle:
            handle, self._handle = self._handle, 0
            kernel32().CloseHandle(handle)


def _operation_error(operation: str, code: int) -> OSError:
    import ctypes

    return ctypes.WinError(code, f"{operation} failed: {ctypes.FormatError(code).strip()}")


def _assign(k32, job: int, process: int) -> None:
    import ctypes

    if not k32.AssignProcessToJobObject(job, process):
        raise _operation_error("AssignProcessToJobObject", ctypes.get_last_error())


def abort_start(process: int, code: int) -> None:
    """Terminate and reap a failed launch. The caller still owns the handle."""
    # Independent of kernel32(): even binding the job APIs can fail.
    import _winapi

    try:
        _winapi.TerminateProcess(process, code)
    except OSError as error:
        # Access denied can also mean the process has already exited.
        # With only SYNCHRONIZE rights a live child may stay suspended forever.
        if _winapi.WaitForSingleObject(process, 0) == _WAIT_OBJECT_0:
            return
        raise _operation_error("TerminateProcess", error.winerror) from error
    if _winapi.WaitForSingleObject(process, _winapi.INFINITE) != _WAIT_OBJECT_0:
        raise OSError("WaitForSingleObject did not confirm child exit")


class StartCleanupError(OSError):
    """A suspended launch failed and cleanup could not confirm child exit."""

    def __init__(self, start_error: OSError, cleanup_error: OSError):
        self.start_error = start_error
        self.cleanup_error = cleanup_error
        if getattr(cleanup_error, "winerror", None) is not None:
            super().__init__(cleanup_error.errno, cleanup_error.strerror, None, cleanup_error.winerror)
        else:
            super().__init__(*cleanup_error.args)


def assign_and_resume(job: int, process_handle: int, thread_handle: int, *,
                      already_assigned: bool = False, failure_code: int = 1) -> None:
    """Start a suspended CreateProcessW child. Skip assignment only when
    JOB_LIST put it in the job at creation. On failure terminate and wait
    for the child even if it never joined the job. Both handles stay owned
    by the caller on every path. Two OS failures raise StartCleanupError
    with both original errors. A startup interrupt still propagates."""
    try:
        import ctypes

        k32 = kernel32()
        if not already_assigned:
            _assign(k32, job, process_handle)
        if k32.ResumeThread(thread_handle) == 0xFFFFFFFF:
            raise _operation_error("ResumeThread", ctypes.get_last_error())
    except BaseException as start_error:
        try:
            abort_start(process_handle, failure_code)
        except OSError as cleanup_error:
            if not isinstance(start_error, OSError):
                raise start_error from cleanup_error
            raise StartCleanupError(start_error, cleanup_error) from start_error
        raise


def adopt(handle: int, child, *, outer: int = 0) -> None:
    """Assign a `Popen` started with CREATE_SUSPENDED to the job and resume
    it. ANY way out before the resume succeeded — a refusal, a Ctrl+C, any
    BaseException — kills and reaps the child, then re-raises: the caller
    has no Popen yet to clean up (`start` has not returned), and a suspended
    child left behind, one in its own process group least of all, would
    outlive everyone. `outer` is `start`'s."""
    import ctypes

    try:
        process = int(child._handle)
        for job in (outer, handle) if outer else (handle,):
            _assign(kernel32(), job, process)
        # NtResumeProcess: the one call that resumes a whole process from its
        # handle (Popen keeps no thread handle to ResumeThread).
        if ctypes.WinDLL("ntdll").NtResumeProcess(ctypes.c_void_p(process)) != 0:
            raise OSError("cannot resume the child after putting it in the job")
    except BaseException:
        try:
            child.kill()
        except OSError:
            pass  # it has exited already
        child.wait()
        raise


def start(handle: int, argv: Sequence[str], popen=None, *, outer: int = 0, **options):
    """`popen(argv, **options)` started suspended, in the job, then resumed
    (`adopt`); the caller's own `creationflags` are kept. OSError from the
    start itself or from `adopt`. `popen` None: `subprocess.Popen`, looked
    up at the call, so a test patching it there sees the start. `outer`: a job
    the child enters first, so that `handle`, still empty, nests in it."""
    options["creationflags"] = options.get("creationflags", 0) | CREATE_SUSPENDED
    launcher = popen or subprocess.Popen
    if launcher is NativePopen and sys.getwindowsversion().major >= 10:
        from ._job_popen import JobPopen

        return JobPopen(argv, job=handle, outer=outer, **options)
    child = launcher(argv, **options)
    if getattr(child, "_handle", None) is None and popen is None:
        return child  # a test double for subprocess.Popen has no process
    try:
        adopt(handle, child, outer=outer)
    except OSError as error:
        error.job_refused = True
        raise
    return child
