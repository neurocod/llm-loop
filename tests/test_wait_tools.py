"""agent-tools' waiters: they end by themselves, on the marker or the timeout."""

import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "agent-tools"

# Every case below ends in well under a second; the cap only stops a hung
# waiter from stalling the suite.
CAP_S = 60


def _first_line(proc: subprocess.Popen) -> str:
    """The waiter's first output line, or a test failure after CAP_S -- a bare
    readline() would hang the suite on a waiter that stopped flushing."""
    lines: "queue.Queue[str]" = queue.Queue()
    threading.Thread(target=lambda: lines.put(proc.stdout.readline()), daemon=True).start()
    try:
        return lines.get(timeout=CAP_S)
    except queue.Empty:
        pytest.fail(f"no output line within {CAP_S} s")


def _run(script: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(TOOLS / script), *args],
                          capture_output=True, text=True, encoding="utf-8",
                          check=False, timeout=CAP_S)


def test_follow_file_stops_on_the_built_in_task_preset(tmp_path):
    log = tmp_path / "task.out"
    log.write_text("working\n[exited with code 0]\n", encoding="utf-8")
    done = _run("follow_file.py", str(log), "--preset", "task", "--poll", "0.05")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "working" in done.stdout


def test_follow_file_takes_a_preset_the_caller_defines(tmp_path):
    log = tmp_path / "run.txt"
    log.write_text("a\n=== summary ===\n", encoding="utf-8")
    done = _run("follow_file.py", str(log), "--define-preset", "batch",
                "=== summary ===", "--preset", "batch", "--poll", "0.05",
                "--timeout", "30")
    assert done.returncode == 0, done.stdout + done.stderr


def test_follow_file_define_preset_extends_a_built_in_one(tmp_path):
    log = tmp_path / "task.out"
    log.write_text("[exited with code 3]\n", encoding="utf-8")
    done = _run("follow_file.py", str(log), "--define-preset", "task", "never",
                "--preset", "task", "--poll", "0.05", "--timeout", "30")
    assert done.returncode == 0, done.stdout + done.stderr


def test_follow_file_refuses_an_invalid_regex_when_it_is_defined(tmp_path):
    done = _run("follow_file.py", str(tmp_path / "x"), "--define-preset", "bad",
                "(", "--timeout", "30")
    assert done.returncode == 2
    assert "--define-preset bad: invalid regex" in done.stderr


def test_follow_file_refuses_an_unknown_preset_by_name(tmp_path):
    done = _run("follow_file.py", str(tmp_path / "x"), "--preset", "nope")
    assert done.returncode == 2
    assert "unknown preset nope" in done.stderr
    assert "task" in done.stderr


def test_follow_file_times_out_with_exit_1(tmp_path):
    done = _run("follow_file.py", str(tmp_path / "never"), "--until", "x",
                "--poll", "0.05", "--timeout", "0.2")
    assert done.returncode == 1, done.stdout + done.stderr
    assert "timeout" in done.stdout


def test_follow_file_idle_timeout_ends_a_silent_wait_with_exit_3(tmp_path):
    log = tmp_path / "typecheck.txt"
    log.write_text("82 jobs ok in 417.2 s\n", encoding="utf-8")
    done = _run("follow_file.py", str(log), "--until", "^never$", "--quiet",
                "--poll", "0.05", "--idle-timeout", "0.3", "--timeout", "30")
    assert done.returncode == 3, done.stdout + done.stderr
    assert "idle after" in done.stdout
    # A quiet wait prints the last lines it saw: they say why it went silent.
    assert "82 jobs ok" in done.stdout


def test_follow_file_idle_timeout_is_reset_by_a_partial_line(tmp_path):
    log = tmp_path / "build.txt"
    log.write_text("step 0\n", encoding="utf-8")
    waiter = subprocess.Popen(
        [sys.executable, str(TOOLS / "follow_file.py"), str(log), "--until", "^done$",
         "--poll", "0.05", "--idle-timeout", "2", "--timeout", "30"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
    try:
        # The waiter has read `step 0` before the clock below starts, so it
        # cannot meet `done` early. Whole lines 2.4 s apart, past the 2 s bound; only the partial line
        # written between them keeps the wait alive. A waiter counting whole
        # lines alone exits 3 here. 0.8 s of slack each side for the writer's
        # own scheduling (bound and gaps chosen, not measured: no timing table
        # on this box for sleep jitter under load).
        assert _first_line(waiter).startswith("step 0")
        time.sleep(1.2)
        with log.open("a", encoding="utf-8", newline="") as handle:
            handle.write("progress 50%")
        time.sleep(1.2)
        with log.open("a", encoding="utf-8", newline="") as handle:
            handle.write("\ndone\n")
        out, _ = waiter.communicate(timeout=CAP_S)
    finally:
        if waiter.poll() is None:
            waiter.kill()
            waiter.wait()
    assert waiter.returncode == 0, out
    assert "idle after" not in out


def test_follow_file_idle_timeout_waits_out_a_settling_match(tmp_path):
    log = tmp_path / "done.txt"
    log.write_text("done\n", encoding="utf-8")
    done = _run("follow_file.py", str(log), "--until", "^done$", "--settle", "6",
                "--poll", "0.1", "--idle-timeout", "0.2", "--timeout", "30")
    assert done.returncode == 0, done.stdout + done.stderr


def test_follow_file_a_match_that_went_away_lets_the_idle_exit_through(tmp_path):
    log = tmp_path / "flip.txt"
    log.write_text("done\n", encoding="utf-8")
    waiter = subprocess.Popen(
        [sys.executable, str(TOOLS / "follow_file.py"), str(log), "--until", r"done\n\Z",
         "--settle", "200", "--poll", "0.05", "--idle-timeout", "0.5"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
    try:
        # Seen and settling (200 polls = 10 s, chosen wide: the append below
        # must land inside it) -- then the match goes away. No --timeout: a
        # stale settle count would wait forever (CAP_S stops it).
        assert _first_line(waiter).startswith("done")
        with log.open("a", encoding="utf-8", newline="") as handle:
            handle.write("more\n")
        out, _ = waiter.communicate(timeout=CAP_S)
    finally:
        if waiter.poll() is None:
            waiter.kill()
            waiter.wait()
    assert waiter.returncode == 3, out


def test_follow_file_a_late_settling_poll_does_not_outrun_the_timeout(tmp_path):
    log = tmp_path / "done.txt"
    log.write_text("done\n", encoding="utf-8")
    done = _run("follow_file.py", str(log), "--until", "^done$", "--settle", "2",
                "--poll", "1", "--timeout", "0.2")
    assert done.returncode == 1, done.stdout + done.stderr
    assert "still settling" in done.stdout


@pytest.mark.parametrize("regex", ["x{4294967296}", "(" * 5000])
def test_wait_file_appears_refuses_an_uncompilable_regex(tmp_path, regex):
    done = _run("wait_file_appears.py", str(tmp_path / "x"), "--contains", regex,
                "--timeout", "1")
    assert done.returncode == 2, done.stdout + done.stderr
    assert "invalid regex" in done.stderr


def test_follow_file_matches_a_marker_after_doubled_carriage_returns(tmp_path):
    log = tmp_path / "crcrlf.txt"
    log.write_bytes(b"work\r\r\ndone\r\r\n")
    done = _run("follow_file.py", str(log), "--until", "^done$", "--poll", "0.05",
                "--timeout", "30")
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.parametrize("flag", ["--until", "--grep", "--define-preset"])
def test_follow_file_refuses_an_oversized_repeat(tmp_path, flag):
    args = (["--define-preset", "p", "x{4294967296}"] if flag == "--define-preset"
            else [flag, "x{4294967296}"])
    done = _run("follow_file.py", str(tmp_path / "x"), *args, "--timeout", "30")
    assert done.returncode == 2, done.stdout + done.stderr
    assert "invalid regex" in done.stderr


def test_follow_file_explicit_tail_shows_the_unfinished_last_line(tmp_path):
    log = tmp_path / "bar.txt"
    log.write_text("start\nprogress 99%", encoding="utf-8")
    done = _run("follow_file.py", str(log), "--until", "^never$", "--quiet", "--tail", "1",
                "--poll", "0.05", "--idle-timeout", "0.3", "--timeout", "30")
    assert done.returncode == 3, done.stdout + done.stderr
    assert done.stdout.rstrip().endswith("progress 99%")


def test_follow_file_earlier_total_deadline_names_the_exit(tmp_path):
    done = _run("follow_file.py", str(tmp_path / "never"), "--until", "x",
                "--poll", "0.6", "--timeout", "0.2", "--idle-timeout", "0.5")
    assert done.returncode == 1, done.stdout + done.stderr
    assert "timeout after" in done.stdout


@pytest.mark.parametrize("flag", ["--timeout", "--idle-timeout"])
@pytest.mark.parametrize("value", ["nan", "inf", "0", "-1"])
def test_follow_file_refuses_a_bound_that_never_or_always_ends(tmp_path, flag, value):
    done = _run("follow_file.py", str(tmp_path / "x"), "--until", "x", flag, value)
    assert done.returncode == 2, done.stdout + done.stderr
    assert "finite number of seconds" in done.stderr


def test_follow_file_refuses_an_invalid_until_regex(tmp_path):
    done = _run("follow_file.py", str(tmp_path / "x"), "--until", "[", "--timeout", "30")
    assert done.returncode == 2
    assert "--until: invalid regex" in done.stderr


def test_follow_file_matches_a_line_anchored_marker_from_a_crlf_writer(tmp_path):
    log = tmp_path / "crlf.txt"
    log.write_bytes(b"work\r\ndone\r\n")
    done = _run("follow_file.py", str(log), "--until", "^done$", "--poll", "0.05",
                "--timeout", "30")
    assert done.returncode == 0, done.stdout + done.stderr


def test_follow_file_idle_tail_shows_the_unfinished_last_line(tmp_path):
    log = tmp_path / "bar.txt"
    log.write_text("start\nprogress 99%", encoding="utf-8")
    done = _run("follow_file.py", str(log), "--until", "^never$", "--quiet",
                "--poll", "0.05", "--idle-timeout", "0.3", "--timeout", "30")
    assert done.returncode == 3, done.stdout + done.stderr
    assert "progress 99%" in done.stdout


_PROBE_LOG = "boot\nFAIL one\nstep 2\nFAIL two\nVERDICT pass\n"


def test_follow_file_grep_streams_only_the_matching_lines(tmp_path):
    log = tmp_path / "probe.log"
    log.write_text(_PROBE_LOG, encoding="utf-8")
    done = _run("follow_file.py", str(log), "--until", "^VERDICT", "--grep", "^FAIL",
                "--grep", "^step", "--poll", "0.05", "--timeout", "30")
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.splitlines() == ["FAIL one", "step 2", "FAIL two", "VERDICT pass"]


def test_follow_file_grep_keeps_the_end_marker_it_does_not_match(tmp_path):
    log = tmp_path / "probe.log"
    log.write_text(_PROBE_LOG, encoding="utf-8")
    done = _run("follow_file.py", str(log), "--until", "^VERDICT", "--grep", "^FAIL",
                "--poll", "0.05", "--timeout", "30")
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.splitlines() == ["FAIL one", "FAIL two", "VERDICT pass"]


def test_follow_file_quiet_grep_streams_the_matches_and_then_the_tail(tmp_path):
    log = tmp_path / "probe.log"
    log.write_text(_PROBE_LOG, encoding="utf-8")
    done = _run("follow_file.py", str(log), "--until", "^VERDICT", "--grep", "^FAIL",
                "--quiet", "--tail", "2", "--poll", "0.05", "--timeout", "30")
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.splitlines() == ["FAIL one", "FAIL two", "VERDICT pass",
                                        "FAIL two", "VERDICT pass"]


def test_follow_file_grep_prints_a_marker_that_needs_its_newline(tmp_path):
    """Review of 9b35798: the end pattern is matched over the accumulated
    text, newline included; a per-line check without it missed `pass\\n`."""
    log = tmp_path / "probe.log"
    log.write_bytes(_PROBE_LOG.encode("utf-8"))
    done = _run("follow_file.py", str(log), "--until", "VERDICT pass\\n", "--grep", "^FAIL",
                "--poll", "0.05", "--timeout", "30")
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.splitlines() == ["FAIL one", "FAIL two", "VERDICT pass"]


def test_follow_file_grep_prints_every_line_of_a_multi_line_marker(tmp_path):
    log = tmp_path / "probe.log"
    log.write_bytes(_PROBE_LOG.encode("utf-8"))
    done = _run("follow_file.py", str(log), "--until", "^step 2\\nFAIL two\\nVERDICT",
                "--grep", "^boot", "--poll", "0.05", "--timeout", "30")
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.splitlines() == ["boot", "step 2", "FAIL two", "VERDICT pass"]


def test_follow_file_grep_cuts_a_long_line_around_the_match(tmp_path):
    """One line of a runner's JSON put 270 KB into the waiting agent's context."""
    log = tmp_path / "probe.log"
    lines = ["FAIL " + "h" * 995, "a" * 5000 + "FAIL" + "b" * 5000, "FAIL " + "s" * 395,
             "c" * 900 + "VERDICT pass"]
    log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    args = (str(log), "--until", "VERDICT", "--grep", "FAIL", "--poll", "0.05", "--timeout", "30")
    done = _run("follow_file.py", *args)
    assert done.returncode == 0, done.stdout + done.stderr
    head, middle, short, marker = done.stdout.splitlines()
    assert head == "FAIL " + "h" * 395 + " ... [600 chars cut]"
    assert middle == "[4900 chars cut] ... " + "a" * 100 + "FAIL" + "b" * 296 + " ... [4704 chars cut]"
    assert short == lines[2]  # exactly at the limit
    assert marker == "[800 chars cut] ... " + "c" * 100 + "VERDICT pass"
    done = _run("follow_file.py", *args, "--full-lines")
    assert done.stdout.splitlines() == lines


def test_follow_file_grep_keeps_a_far_marker_of_a_cut_line(tmp_path):
    out = tmp_path / "out"
    out.write_text("FAIL first" + "x" * 3000 + "[exited with code 3]" + "y" * 900 + "\n", encoding="utf-8")
    done = _run("follow_file.py", str(out), "--preset", "task", "--grep", "FAIL", "--timeout", "30")
    line, = done.stdout.splitlines()
    assert done.returncode == 0 and line.startswith("FAIL first") and "[exited with code 3]" in line
    assert len(line) < 500 and line.count("chars cut]") == 2
    cut = sum(int(n) for n in re.findall(r"\[(\d+) chars cut\]", line))
    kept = re.sub(r"( \.\.\. )?\[\d+ chars cut\]( \.\.\. )?", "", line)
    assert cut + len(kept) == len(out.read_text(encoding="utf-8")) - 1


def test_follow_file_grep_shows_the_match_of_every_pattern(tmp_path):
    out = tmp_path / "out"
    out.write_text("INFO" + "x" * 3000 + "FAIL" + "y" * 3000 + "DONE" + "z" * 900 + "\n", encoding="utf-8")
    done = _run("follow_file.py", str(out), "--until", "DONE", "--grep", "INFO", "--grep", "FAIL", "--timeout", "30")
    line, = done.stdout.splitlines()
    assert "INFO" in line and "FAIL" in line and "DONE" in line and len(line) < 520, line


def test_follow_file_grep_shows_the_end_of_a_match_longer_than_the_cut(tmp_path):
    out = tmp_path / "out"
    out.write_text("a" * 500 + "FAIL" + "x" * 3000 + "verdict" + "y" * 900 + "\nend\n", encoding="utf-8")
    done = _run("follow_file.py", str(out), "--until", "^end", "--grep", "FAIL.*verdict", "--timeout", "30")
    assert "verdict" in done.stdout and len(done.stdout.splitlines()[0]) < 500, done.stdout


@pytest.mark.parametrize("text, grep, marker", [
    ("FAIL" + "x" * 3000 + "[done 3]" + "y" * 3000, "FAIL.*", r"\[done \d\]"),
    ("a" * 900 + "BEGIN" + "x" * 3000 + "DONE" + "y" * 3000 + "END" + "z" * 900, "BEGIN.*END", "DONE"),
])
def test_follow_file_grep_shows_a_marker_inside_the_match(tmp_path, text, grep, marker):
    out = tmp_path / "out"
    out.write_text(text + "\n", encoding="utf-8")
    done = _run("follow_file.py", str(out), "--until", marker, "--grep", grep, "--timeout", "30")
    line, = done.stdout.splitlines()
    assert re.search(marker, line) and len(line) < 500, line
    cut = sum(int(n) for n in re.findall(r"\[(\d+) chars cut\]", line))
    assert cut + len(re.sub(r"( \.\.\. )?\[\d+ chars cut\]( \.\.\. )?", "", line)) == len(text)


def test_follow_file_grep_shows_a_marker_a_later_poll_ends_in_a_line_already_cut(tmp_path):
    out = tmp_path / "out"
    out.write_text("FAIL " + "x" * 3000 + "tests over\n", encoding="utf-8")
    with subprocess.Popen(
            [sys.executable, str(TOOLS / "follow_file.py"), str(out), "--until", r"tests over\nexit \d", "--grep", "FAIL",
             "--poll", "0.05", "--timeout", "30"],
            stdout=subprocess.PIPE, text=True, encoding="utf-8") as follower:
        assert follower.stdout.readline().startswith("FAIL xxx")
        with out.open("a", encoding="utf-8") as writer:
            writer.write("exit 3\n")
        rest, _ = follower.communicate(timeout=30)
    # The place alone, once.
    begun, end = rest.splitlines()
    assert begun.startswith("[") and begun.endswith("tests over") and len(begun) < 500 and end == "exit 3"


@pytest.mark.parametrize("wait", [["--quiet"], ["--grep", "nothing"]])
def test_follow_file_idle_tail_cuts_long_lines(tmp_path, wait):
    out = tmp_path / "out"
    text = "head" + "x" * 3000 + " 82 of 90 jobs".rjust(120, "=")
    out.write_text(text, encoding="utf-8")  # unfinished: a progress bar's end is its news
    args = [str(out), "--until", "^end", "--poll", "0.05", "--idle-timeout", "0.3", "--timeout", "30", *wait]
    done = _run("follow_file.py", *args)
    last = done.stdout.splitlines()[-1]
    assert done.returncode == 3 and last.startswith("head") and last.endswith(text[-120:]) and len(last) < 500, done.stdout
    # Whole by the flag, and where the caller asked for the tail.
    for whole in (["--full-lines"], ["--tail", "1"]):
        assert _run("follow_file.py", *args, *whole).stdout.splitlines()[-1] == text


def test_follow_file_refuses_an_invalid_grep_regex(tmp_path):
    done = _run("follow_file.py", str(tmp_path / "x"), "--grep", "(", "--timeout", "30")
    assert done.returncode == 2
    assert "--grep: invalid regex" in done.stderr


def test_follow_file_refuses_a_wait_that_never_ends(tmp_path):
    done = _run("follow_file.py", str(tmp_path / "x"))
    assert done.returncode == 2
    assert "never ends" in done.stderr


@pytest.mark.parametrize(("text", "contains", "code"), [
    ("ready\n", None, 0),
    ("ready\n", "re+ady", 0),
    ("ready\n", "absent", 1),
])
def test_wait_file_appears(tmp_path, text, contains, code):
    target = tmp_path / "done"
    target.write_text(text, encoding="utf-8")
    args = [str(target), "--poll", "0.05", "--timeout", "0.2"]
    if contains is not None:
        args += ["--contains", contains]
    done = _run("wait_file_appears.py", *args)
    assert done.returncode == code, done.stdout + done.stderr


def test_wait_file_appears_times_out_on_a_missing_file(tmp_path):
    done = _run("wait_file_appears.py", str(tmp_path / "never"),
                "--poll", "0.05", "--timeout", "0.2")
    assert done.returncode == 1, done.stdout + done.stderr
    assert "timeout" in done.stdout


def test_wait_file_gone_returns_at_once_for_an_absent_file(tmp_path):
    done = _run("wait_file_gone.py", str(tmp_path / "stop"))
    assert done.returncode == 0, done.stdout + done.stderr
    assert "already absent" in done.stdout


def test_wait_file_gone_waits_for_the_file_to_go(tmp_path):
    stop = tmp_path / "stop"
    stop.write_text("", encoding="utf-8")
    waiter = subprocess.Popen(
        [sys.executable, str(TOOLS / "wait_file_gone.py"), str(stop), "--poll", "0.05"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
    lines: "queue.Queue[str]" = queue.Queue()
    # A reader thread, so a waiter that stalls before its banner fails the test
    # after CAP_S instead of hanging a bare readline() forever.
    reader = threading.Thread(
        target=lambda: [lines.put(line) for line in waiter.stdout], daemon=True)
    reader.start()
    try:
        # The banner says the waiter saw the file, so the removal below is
        # what ends it rather than a race with its first check.
        banner = lines.get(timeout=CAP_S)
        assert "waiting for" in banner
        stop.unlink()
        waiter.wait(timeout=CAP_S)
        reader.join(timeout=CAP_S)
    finally:
        if waiter.poll() is None:
            waiter.kill()
        waiter.wait()
        waiter.stdout.close()
    out = "".join(lines.queue)
    assert waiter.returncode == 0, out
    assert "gone after" in out
