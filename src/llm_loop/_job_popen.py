"""Windows only. Add JOB_LIST alongside Popen's own HANDLE_LIST."""
from __future__ import annotations

import _winapi
import ctypes as c
from ctypes import wintypes as w
import subprocess
import sys
from types import FunctionType

from . import win_job

_close_handle = _winapi.CloseHandle
_JOB_LIST = 0x0002000D
_HANDLE_LIST = 0x00020002
_EXTENDED_STARTUPINFO_PRESENT = 0x80000
_CREATE_UNICODE_ENVIRONMENT = 0x400


class _StartupInfoEx(c.Structure):
    _fields_ = [
        ("cb", w.DWORD), ("lpReserved", w.LPWSTR), ("lpDesktop", w.LPWSTR),
        ("lpTitle", w.LPWSTR), ("position_size_counts_fill", w.DWORD * 7),
        ("dwFlags", w.DWORD), ("wShowWindow", w.WORD), ("cbReserved2", w.WORD),
        ("lpReserved2", c.c_void_p), ("hStdInput", w.HANDLE),
        ("hStdOutput", w.HANDLE), ("hStdError", w.HANDLE),
        ("lpAttributeList", c.c_void_p),
    ]


class _ProcessInfo(c.Structure):
    _fields_ = [("process", w.HANDLE), ("thread", w.HANDLE),
                ("pid", w.DWORD), ("tid", w.DWORD)]


_kernel = c.WinDLL("kernel32", use_last_error=True)
_kernel.InitializeProcThreadAttributeList.argtypes = [
    c.c_void_p, w.DWORD, w.DWORD, c.POINTER(c.c_size_t)]
_kernel.UpdateProcThreadAttribute.argtypes = [
    c.c_void_p, w.DWORD, c.c_size_t, c.c_void_p, c.c_size_t, c.c_void_p, c.c_void_p]
_kernel.DeleteProcThreadAttributeList.argtypes = [c.c_void_p]
_kernel.DeleteProcThreadAttributeList.restype = None
_kernel.CreateProcessW.argtypes = [
    w.LPCWSTR, w.LPWSTR, c.c_void_p, c.c_void_p, w.BOOL, w.DWORD,
    c.c_void_p, w.LPCWSTR, c.POINTER(_StartupInfoEx), c.POINTER(_ProcessInfo)]
_kernel.CompareStringOrdinal.argtypes = [w.LPCWSTR, c.c_int, w.LPCWSTR, c.c_int, w.BOOL]


def _environment(env):
    if env is None:
        return None
    keys = list(env.keys())
    for key in keys:
        if not isinstance(key, str):
            raise TypeError("environment can only contain strings")
        if "\0" in key:
            raise ValueError("embedded null character")
        if not key or "=" in key[1:]:
            raise ValueError("illegal environment variable name")

    # CPython _winapi.normalize_environment landed in 3.11.8 and 3.12.2.
    # Earlier releases pass entries in mapping order, including duplicates.
    if (3, 11, 8) <= sys.version_info < (3, 12) or sys.version_info >= (3, 12, 2):
        keys.sort(key=lambda k: _winapi.LCMapStringEx("", _winapi.LCMAP_UPPERCASE, k))
        keys = [k for i, k in enumerate(keys) if i + 1 == len(keys) or
                _kernel.CompareStringOrdinal(k, -1, keys[i + 1], -1, True) != 2]
    entries = []
    for key in keys:
        value = env[key]
        if not isinstance(value, str):
            raise TypeError("environment can only contain strings")
        if "\0" in value:
            raise ValueError("embedded null character")
        entries.append(key + "=" + value)
    return c.create_unicode_buffer("\0".join(entries) + "\0")


class _PendingHandle(subprocess.Handle):
    # A temporary Handle can be destroyed between construction and
    # STORE_ATTR. Let it own the process only once Popen has stored it.
    closed = True


class _JobAPI:
    STARTF_USESTDHANDLES = _winapi.STARTF_USESTDHANDLES
    STARTF_USESHOWWINDOW = _winapi.STARTF_USESHOWWINDOW
    SW_HIDE = _winapi.SW_HIDE

    def __init__(self, job, outer):
        self.job = job
        self.jobs = [outer, job] if outer else [job]  # assigned in this order
        # CreateProcessW fills this even if Ctrl+C interrupts its return.
        # Keep ownership across attribute cleanup and Popen's pipe cleanup.
        self.info = _ProcessInfo()

    def CloseHandle(self, handle):
        if handle != self.info.thread:
            raise RuntimeError("unexpected Popen handle close")
        self.close_thread()

    def close_thread(self):
        # Constructor cleanup owns the thread until we detach it. An async
        # interruption in finally itself, before entering _close_handle, can
        # leak it. Never retry after detaching: an interruption on return
        # from CloseHandle looks the same and Windows may reuse the value.
        thread = self.info.thread
        try:
            self.info.thread = None
        finally:
            if not self.info.thread:
                _close_handle(thread)

    def CreateProcess(self, exe, command, process_sa, thread_sa, inherit, flags, env, cwd, si):
        if process_sa is not None or thread_sa is not None:
            raise TypeError("unexpected Popen security attributes")
        for value in (exe, command, cwd):
            if value is not None and "\0" in value:
                raise ValueError("embedded null character")
        sys.audit("_winapi.CreateProcess", exe, command, cwd)
        block = _environment(env)
        startup = _StartupInfoEx(cb=c.sizeof(_StartupInfoEx), dwFlags=si.dwFlags,
                                 wShowWindow=si.wShowWindow, hStdInput=si.hStdInput,
                                 hStdOutput=si.hStdOutput, hStdError=si.hStdError)
        # UpdateProcThreadAttribute borrows both arrays until deletion.
        attributes = [(_JOB_LIST, (w.HANDLE * len(self.jobs))(*self.jobs))]
        handles = (si.lpAttributeList or {}).get("handle_list")
        if handles:
            attributes.append((_HANDLE_LIST, (w.HANDLE * len(handles))(*handles)))

        info = self.info
        size = c.c_size_t()
        init = _kernel.InitializeProcThreadAttributeList
        init(None, len(attributes), 0, c.byref(size))
        storage = c.create_string_buffer(size.value)
        if not init(storage, len(attributes), 0, c.byref(size)):
            raise c.WinError(c.get_last_error())
        try:
            startup.lpAttributeList = c.addressof(storage)
            for key, array in attributes:
                if not _kernel.UpdateProcThreadAttribute(
                        storage, 0, key, array, c.sizeof(array), None, None):
                    error = c.WinError(c.get_last_error())
                    if key == _JOB_LIST and error.winerror in (5, 50):
                        error.job_refused = True
                    raise error
            if not _kernel.CreateProcessW(
                    exe, c.create_unicode_buffer(command), None, None, inherit,
                    flags | _EXTENDED_STARTUPINFO_PRESENT | _CREATE_UNICODE_ENVIRONMENT,
                    block, cwd, c.byref(startup), c.byref(info)):
                # Even access denied / unsupported here can refer to the
                # executable. Never retry an ambiguous failure unowned.
                raise c.WinError(c.get_last_error())
        finally:
            _kernel.DeleteProcThreadAttributeList(storage)
        win_job.assign_and_resume(self.job, info.process, info.thread, already_assigned=True)
        return info.process, info.thread, info.pid, info.tid


def _report_cleanup_failure(start_error: BaseException, cleanup_error: OSError) -> None:
    # Preserve any existing cause, including an earlier cleanup failure.
    try:
        note = f"Failed to clean up the child after launch failure: {cleanup_error}"
        if sys.version_info >= (3, 11):
            BaseException.add_note(start_error, note)
        else:
            print(note, file=sys.stderr)
    except Exception:
        pass  # Formatting, malformed __notes__ or a broken stderr can all fail.


class JobPopen(win_job.NativePopen):
    def __init__(self, args, *, job, outer=0, **options):
        self._api = _JobAPI(job, outer)
        try:
            super().__init__(args, **options)
            self._handle.closed = False
        except BaseException as start_error:
            self._child_created = False
            process = self._api.info.process
            if process:
                if hasattr(self, "_handle"):
                    self._handle.closed = True
                try:
                    win_job.abort_start(process, 1)
                except OSError as cleanup_error:
                    # assign_and_resume may already have attempted cleanup.
                    # A retry must not replace its first failure or an interrupt.
                    if isinstance(start_error, OSError) and not isinstance(start_error, win_job.StartCleanupError):
                        raise win_job.StartCleanupError(start_error, cleanup_error) from start_error
                    _report_cleanup_failure(start_error, cleanup_error)
                finally:
                    try:
                        _close_handle(process)
                    finally:
                        if self._api.info.thread:
                            _close_handle(self._api.info.thread)
            raise

    def _execute_child(self, *args, **kwargs):
        # Keep the running interpreter's quoting, shell lookup, handle
        # filtering and pipe cleanup. Only this invocation sees our API.
        base = super()._execute_child.__func__
        if not {"_winapi", "CreateProcess", "Handle", "CloseHandle"}.issubset(base.__code__.co_names):
            raise RuntimeError("unsupported Windows Popen implementation")
        namespace = dict(base.__globals__, _winapi=self._api, Handle=_PendingHandle)
        execute = FunctionType(base.__code__, namespace, base.__name__,
                               base.__defaults__, base.__closure__)
        execute.__kwdefaults__ = base.__kwdefaults__
        execute(self, *args, **kwargs)
