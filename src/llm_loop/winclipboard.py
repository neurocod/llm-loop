"""winclipboard.py - put text on the Windows clipboard, and know that it landed.

Win32 rather than the OSC 52 escape `termio.Terminal.copy` uses elsewhere: the
classic console ignores that escape, and no terminal answers it, so a copy that
did not happen would look like one that did.
"""

import ctypes
import time
from ctypes import wintypes

__all__ = ["copy"]

_CF_UNICODETEXT = 13
_GMEM_MOVEABLE = 0x0002
_HWND_MESSAGE = -3

# Another process may hold the clipboard for a moment (a clipboard manager reads
# every change). The painter thread waits here, so the total stays under one
# periodic frame (`painter.REFRESH_SECONDS`).
_OPEN_ATTEMPTS = 10
_OPEN_RETRY_SECONDS = 0.02


def _api():
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    user32.CreateWindowExW.argtypes = [
        wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.HWND,
        wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID]
    user32.CreateWindowExW.restype = wintypes.HWND
    user32.DestroyWindow.argtypes = [wintypes.HWND]
    user32.OpenClipboard.argtypes = [wintypes.HWND]
    user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
    user32.SetClipboardData.restype = wintypes.HANDLE
    kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
    kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
    kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalLock.restype = wintypes.LPVOID
    kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
    kernel32.GlobalFree.argtypes = [wintypes.HGLOBAL]
    return user32, kernel32


def copy(text: str) -> bool:
    """True once the clipboard holds `text`; False leaves the reason unsaid."""
    user32, kernel32 = _api()
    # SetClipboardData needs an owner window: EmptyClipboard after
    # OpenClipboard(NULL) leaves none, which is documented to fail it.
    window = user32.CreateWindowExW(0, "STATIC", None, 0, 0, 0, 0, 0,
                                    _HWND_MESSAGE, None, None, None)
    if not window:
        return False
    try:
        for attempt in range(_OPEN_ATTEMPTS):
            if user32.OpenClipboard(window):
                break
            time.sleep(_OPEN_RETRY_SECONDS)
        else:
            return False
        try:
            return _set_text(user32, kernel32, text)
        finally:
            user32.CloseClipboard()
    finally:
        user32.DestroyWindow(window)


def _set_text(user32, kernel32, text: str) -> bool:
    """(clipboard open) Replace its contents."""
    data = text.encode("utf-16-le", "surrogatepass") + b"\0\0"
    memory = kernel32.GlobalAlloc(_GMEM_MOVEABLE, len(data))
    if not memory:
        return False
    address = kernel32.GlobalLock(memory)
    if address:
        ctypes.memmove(address, data, len(data))
        kernel32.GlobalUnlock(memory)
        # From a successful SetClipboardData on, the memory is the system's.
        if user32.EmptyClipboard() and user32.SetClipboardData(
                _CF_UNICODETEXT, memory):
            return True
    kernel32.GlobalFree(memory)
    return False
