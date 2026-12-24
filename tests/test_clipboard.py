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
station = user32.CreateWindowStationW(None, 0, 0x37F, None)
if not station or not user32.SetProcessWindowStation(station):
    raise ctypes.WinError(ctypes.get_last_error())
desktop = user32.CreateDesktopW("clip", None, None, 0, 0x1FF, None)
if not desktop or not user32.SetThreadDesktop(desktop):
    raise ctypes.WinError(ctypes.get_last_error())
assert winclipboard.copy("replaced by the next copy")
assert winclipboard.copy(sys.argv[2])
assert user32.OpenClipboard(None)
address = kernel32.GlobalLock(user32.GetClipboardData(13))
assert ctypes.wstring_at(address) == sys.argv[2]
"""


@pytest.mark.skipif(os.name != "nt", reason="Win32 clipboard")
def test_windows_copy_lands_on_the_clipboard():
    done = subprocess.run([sys.executable, "-c", _ROUND_TRIP, str(SRC), TEXT],
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr


@pytest.mark.skipif(os.name == "nt", reason="Windows does not use OSC 52")
def test_posix_copy_hands_the_terminal_an_osc_52():
    stream = io.StringIO()
    assert termio.Terminal(stream).copy(TEXT)
    head, tail = termio.CLIPBOARD_SET.split("{}")
    payload = stream.getvalue().removeprefix(head).removesuffix(tail)
    assert base64.b64decode(payload).decode("utf-8") == TEXT


def test_a_null_terminal_copies_nothing():
    assert termio.NullTerminal().copy(TEXT) is False
