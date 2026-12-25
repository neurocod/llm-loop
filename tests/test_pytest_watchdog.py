"""Run a wedged suite in a disposable interpreter under the actual plugin."""

import os
import sys
from pathlib import Path

import pytest

from _process_probe import run_probe


@pytest.mark.parametrize("owner", ["CI", "outer", "pytest-timeout", "faulthandler"])
def test_no_second_monitor(monkeypatch, owner):
    import _pytest_watchdog

    class Config:
        _env_timeout = 10 if owner == "pytest-timeout" else 0

        def getoption(self, name, default):
            return default

        def getini(self, name):
            return owner == "faulthandler"

        def add_cleanup(self, callback):
            pytest.fail("unexpected watchdog")

    monkeypatch.setenv("CI", "true" if owner == "CI" else "")
    monkeypatch.setattr(_pytest_watchdog, "_running", owner == "outer")
    _pytest_watchdog.pytest_configure(Config())


@pytest.mark.parametrize("phase", ["collection", "call"])
def test_timeout_survives_fd_capture_and_stops_children(tmp_path, phase):
    tests = Path(__file__).resolve().parent
    script = """
import os, sys
os.chdir(sys.argv[1])
sys.path[:0] = sys.argv[2:]
os.environ.update(AGENT_COUNTER_ENABLED="0", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
                  PYTEST_ADDOPTS="")
os.environ.pop("CI", None)
import pytest
import _pytest_watchdog

# A surviving child would hold the probe's stdout open past its deadline.
os.environ["ORIGINAL_OUT"] = str(os.dup(1))
_pytest_watchdog._STAGE_S = 2
sys.exit(pytest.main(["-q", "--capture=fd", "--basetemp=tmp", "test_delay.py"],
                     plugins=[_pytest_watchdog]))
"""
    (tmp_path / "test_delay.py").write_text(f"""
import os, subprocess, sys, time

def test_delay():
    subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                     stdout=int(os.environ["ORIGINAL_OUT"]))
    time.sleep(60)

if {phase == "collection"}:
    test_delay()
""", encoding="utf-8")
    # The intentional wait is 2 s. The same interpreter and monitor took
    # 10.9 s including a 10 s wait on Windows, 2026-12-26.
    done = run_probe([sys.executable, "-c", script, str(tmp_path), str(tests),
                      str(tests.parent / "src")], timeout=30)
    assert done.returncode == (124 if os.name == "nt" else -9), done
    message = (tmp_path / ".pytest_cache/timeouts.log").read_text(encoding="utf-8").strip()
    assert done.stderr.count("pytest timeout") == 1
    assert message in done.stderr
    expected = "collection" if phase == "collection" else "test_delay.py::test_delay (call)"
    assert f"{expected} took " in message
    assert " s (limit 2 s). Check OS resources" in message
