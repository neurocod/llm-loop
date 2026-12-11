"""agent-tools' waiters: they end by themselves, on the marker or the timeout."""

import queue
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
