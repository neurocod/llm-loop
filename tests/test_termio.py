"""Tests for the terminal front end: the keys, and how they are spelt.

The decoder is the half of `termio` that needs no terminal at all — feed it
characters, read back symbolic `Key`s — so its pins live next to it rather than
among the status-line tests, which drive the same events through a StatusApp.
What the OUT half writes is still asserted over there, where a pinned region and
a run to pin it under are already staged.
"""

import re

import pytest

from llm_loop import termio as tio


def test_escape_decoder_names_the_special_keys_on_both_platforms():
    posix = tio._EscapeDecoder(scan_codes=False)

    assert [e.char for e in posix.feed("s")] == ["s"]
    assert posix.feed("\x1b") == [] and posix.feed("[") == []
    assert [e.char for e in posix.feed("A")] == ["up"]
    assert posix.feed("\x1b") == []
    assert [e.char for e in posix.flush()] == ["\x1b"]     # a bare Esc

    windows = tio._EscapeDecoder(scan_codes=True)
    assert windows.feed("\xe0") == []
    assert [e.char for e in windows.feed("K")] == ["left"]


def test_the_word_wise_arrows_are_named_on_both_platforms():
    """Ctrl+Left/Right: two unrelated spellings, one symbolic key, so the line
    editor never learns which platform it is on."""
    posix = tio._EscapeDecoder(scan_codes=False)
    for char in "\x1b[1;5":
        assert posix.feed(char) == []
    assert [e.char for e in posix.feed("D")] == ["wordleft"]

    windows = tio._EscapeDecoder(scan_codes=True)
    assert windows.feed("\xe0") == []
    assert [e.char for e in windows.feed("t")] == ["wordright"]
    # …and the same letter without the lead byte is still just a letter.
    assert [e.char for e in windows.feed("t")] == ["t"]


def test_the_decoder_rejoins_a_utf16_surrogate_pair():
    """msvcrt hands over code UNITS: an emoji in a pasted line arrives as two
    lone surrogates, each unprintable on its own and therefore dropped."""
    windows = tio._EscapeDecoder(scan_codes=True)

    assert windows.feed("\ud83d") == []
    assert [e.char for e in windows.feed("\ude80")] == ["🚀"]

    # A half pair that never completes is not a keypress, and must not glue
    # itself to whatever is typed next.
    windows.feed("\ud83d")
    assert windows.flush() == []
    assert [e.char for e in windows.feed("a")] == ["a"]


def test_escape_decoder_drops_sequences_nothing_understands():
    decoder = tio._EscapeDecoder(scan_codes=False)

    for char in "\x1b[200~":                 # bracketed paste: not a keypress
        events = decoder.feed(char)

    assert events == []


class _Screen:
    """Just enough of a terminal to read what `Terminal.reserve` leaves on it."""

    _TOKEN = re.compile(r"\x1b\[([\d;]*)([A-Za-z])|\x1b([78])|(\n)|([^\x1b\n]+)")

    def __init__(self, lines):
        self.rows = [""] * lines
        self.row = self.col = 0
        self.bottom = lines - 1
        self.saved = (0, 0)

    def write(self, text):
        for args, final, save, newline, chars in self._TOKEN.findall(text):
            numbers = [int(n) for n in args.split(";") if n]
            if newline:
                self.col = 0
                if self.row == self.bottom:
                    self.rows.insert(self.bottom + 1, "")
                    del self.rows[0]
                else:
                    self.row += 1
            elif chars:
                line = self.rows[self.row].ljust(self.col)
                self.rows[self.row] = (line[:self.col] + chars
                                       + line[self.col + len(chars):])
                self.col += len(chars)
            elif save == "7":
                self.saved = (self.row, self.col)
            elif save == "8":
                self.row, self.col = self.saved
            elif final == "H":
                self.row, self.col = numbers[0] - 1, numbers[1] - 1
            elif final == "A":
                self.row = max(0, self.row - numbers[0])
            elif final == "B":
                self.row = min(self.bottom, self.row + numbers[0])
            elif final == "J":
                self.rows[self.row:] = [""] * (len(self.rows) - self.row)
            elif final == "K":
                self.rows[self.row] = ""
            elif final == "r":
                self.bottom, self.row, self.col = numbers[1] - 1, 0, 0
            else:
                raise AssertionError(f"unknown escape {final!r}")

    def flush(self):
        pass


def _pin(terminal, rows):
    assert terminal.reserve(rows)
    assert terminal.paint([f"pinned {i}" for i in range(rows)])


@pytest.mark.parametrize("heights", [(9, 5), (9, 5, 5), (9, 7, 5), (9, 5, 7, 5)])
def test_recutting_the_region_leaves_the_output_whole(monkeypatch, heights):
    """A panel that opens and closes in the middle of the output: no stale row
    of it stays behind, and no line of output is lost, gapped or overwritten."""
    screen = _Screen(30)
    terminal = tio.Terminal(screen)
    monkeypatch.setattr(terminal, "size", lambda: (80, 30))
    _pin(terminal, 5)
    screen.write("\n".join(f"line {i}" for i in range(40)))
    last = "line 39"

    for rows in heights:
        _pin(terminal, rows)
        assert screen.rows[-rows:] == [f"pinned {i}" for i in range(rows)]
        assert screen.bottom == 29 - rows
        # Opening nine rows scrolled the output to row 20; nothing after it
        # needs more room, so there it stays.
        screen.write("+")
        last += "+"
        assert screen.rows[:21] == [f"line {i}" for i in range(19, 39)] + [last]
        assert not any(screen.rows[21:30 - rows])

    screen.write("\nnext")
    assert screen.rows[20:22] == [last, "next"]


def test_a_region_on_a_resized_screen_parks_at_its_bottom(monkeypatch):
    """The text may have been reflowed: a cursor put back where it was could
    stand among the old pinned rows, or inside the new region."""
    screen = _Screen(30)
    terminal = tio.Terminal(screen)
    size = [80, 30]
    monkeypatch.setattr(terminal, "size", lambda: tuple(size))
    _pin(terminal, 9)
    size[0] = 60
    screen.row = 27
    _pin(terminal, 9)
    assert (screen.row, screen.col) == (20, 0)

    # Wider, so a wrapped panel needs fewer rows: the others are not output.
    size[0] = 160
    _pin(terminal, 7)
    assert not any(screen.rows[:23])
    assert (screen.row, screen.col) == (20, 0)
