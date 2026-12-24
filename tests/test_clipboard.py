"""The two ways `termio.Terminal.copy` reaches a clipboard."""

import base64
import io
import os
import subprocess
import sys
from pathlib import Path

import pytest

from llm_loop import termio

SRC = Path(__file__).resolve().parents[1] / "src"
TEXT = "& 'C:\\Program Files\\py.exe' run.py 'пример 🚀'"

# In a window station of its own: that is what a clipboard belongs to, so the
# one of whoever runs the suite is neither read nor replaced.
_ROUND_TRIP = """
import ctypes, sys
from ctypes import wintypes
sys.path.insert(0, sys.argv[1])
from llm_loop import winclipboard
user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
user32.CreateWindowStationW.restype = wintypes.HANDLE
user32.CreateWindowStationW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD,
                                        wintypes.DWORD, wintypes.LPVOID]
user32.SetProcessWindowStation.argtypes = [wintypes.HANDLE]
user32.CreateDesktopW.restype = wintypes.HANDLE
user32.CreateDesktopW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR,
                                  wintypes.LPVOID, wintypes.DWORD,
                                  wintypes.DWORD, wintypes.LPVOID]
user32.SetThreadDesktop.argtypes = [wintypes.HANDLE]
user32.GetClipboardData.restype = wintypes.HANDLE
kernel32.GlobalLock.restype = wintypes.LPVOID
kernel32.GlobalLock.argtypes = [wintypes.HANDLE]
# An unnamed station is one per logon, so two suites running at once share it.
kernel32.CreateMutexW.restype = wintypes.HANDLE
kernel32.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL,
                                  wintypes.LPCWSTR]
kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
mutex = kernel32.CreateMutexW(None, False, "Local\\\\llm-loop-test-clipboard")
if kernel32.WaitForSingleObject(mutex, 30000) not in (0, 0x80):
    sys.exit("another suite held the clipboard for 30 s")
station = user32.CreateWindowStationW(None, 0, 0x37F, None)
if not station or not user32.SetProcessWindowStation(station):
    raise ctypes.WinError(ctypes.get_last_error())
desktop = user32.CreateDesktopW("clip", None, None, 0, 0x1FF, None)
if not desktop or not user32.SetThreadDesktop(desktop):
    raise ctypes.WinError(ctypes.get_last_error())
for text in ("replaced by the next copy", sys.argv[2]):
    if not winclipboard.copy(text):
        sys.exit("copy failed")
if not user32.OpenClipboard(None):
    raise ctypes.WinError(ctypes.get_last_error())
got = ctypes.wstring_at(kernel32.GlobalLock(user32.GetClipboardData(13)))
if got != sys.argv[2]:
    sys.exit(f"clipboard holds {got!a}")
"""


@pytest.mark.skipif(os.name != "nt", reason="Win32 clipboard")
def test_windows_copy_lands_on_the_clipboard():
    done = subprocess.run([sys.executable, "-c", _ROUND_TRIP, str(SRC), TEXT],
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr


@pytest.mark.skipif(os.name == "nt", reason="Windows does not use OSC 52")
def test_posix_copy_hands_the_terminal_an_osc_52():
    stream = io.StringIO()
    assert termio.Terminal(stream).copy(TEXT) is termio.CopyResult.SENT
    head, tail = termio.CLIPBOARD_SET.split("{}")
    payload = stream.getvalue().removeprefix(head).removesuffix(tail)
    assert base64.b64decode(payload).decode("utf-8") == TEXT


def test_a_null_terminal_copies_nothing():
    assert termio.NullTerminal().copy(TEXT) is termio.CopyResult.FAILED
