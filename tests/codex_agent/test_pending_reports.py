"""Synthetic main-thread notifications during a held worker resend."""

import gc
import tempfile
import weakref
from pathlib import Path
from unittest.mock import Mock

import pytest

from llm_agents.codex import held_report, protocol
from llm_agents.codex.report_snapshots import ReportSnapshots
from llm_agents.codex.turn import TurnRunner


@pytest.fixture
def spill(tmp_path, monkeypatch):
    directory = tmp_path / "spill"
    directory.mkdir()
    files = []
    create = tempfile.TemporaryFile

    def opened(**kwargs):
        stream = create(dir=directory, **kwargs)
        files.append(stream)
        return files[-1]

    monkeypatch.setattr(held_report, "_PENDING_BYTES", 0)
    monkeypatch.setattr(held_report, "TemporaryFile", opened)
    yield files
    assert files and all(file.closed for file in files)
    assert not list(directory.iterdir())


@pytest.fixture(params=["memory", "disk"])
def storage(request):
    if request.param == "disk":
        request.getfixturevalue("spill")


@pytest.fixture
def resend(tmp_path):
    return make_resend(tmp_path)


def make_resend(tmp_path):
    path = tmp_path / "report"
    path.write_bytes(b"checkpoint")
    reports = ReportSnapshots(report_restore=(path, path.read_bytes()))
    runner = TurnRunner()
    runner.outcome.thread_id = "thread"
    held = runner._held_checkpoint = held_report._HeldReport.from_checkpoint(reports, path, None)
    runner.turn_start_sent()

    def verdict(index, data, status="completed"):
        def send(method, state):
            runner.on_event({"method": method, "params": {
                "threadId": "thread", "turn": {"id": str(index), "status": state}}})

        send(protocol.N_TURN_STARTED, "inProgress")
        path.write_bytes(data)
        send(protocol.N_TURN_COMPLETED, status)

    return runner, held, verdict


@pytest.mark.parametrize("position", [0, 149, 299])
def test_delayed_reply_selects_exact_bytes(storage, resend, position):
    runner, held, verdict = resend
    for index in range(300):
        verdict(index, bytes(256) + str(index).encode())
    runner.turn_start_answered(str(position))
    assert held.selected
    assert held.reports.selected_report() == (held.report, bytes(256) + str(position).encode())
    assert held.report.read_bytes() == bytes(256) + b"299"


@pytest.mark.parametrize("replacement", [None, b"unfinished"])
def test_close_without_reply_recognizes_failed_draft(replacement, storage, resend):
    _, held, verdict = resend
    verdict(0, b"automatic")
    verdict(1, b"draft", "failed")
    if replacement is not None:
        held.report.write_bytes(replacement)
    held.finish_resend(held.reports, held, awaiting_reply=True)
    assert held.reports.report_restore == (held.report, b"automatic")
    assert held.reports.failed_draft == (held.report, replacement or b"draft")
    if replacement is None:
        assert not held.reports.snapshot_error
        assert not held.reports.preserve_file
    else:
        assert held.reports.snapshot_error == "AmbiguousReportWriter"
        assert held.reports.preserve_file
    assert held.report.read_bytes() == (replacement or b"draft")


@pytest.fixture
def small_budget(spill, monkeypatch):
    monkeypatch.setattr(held_report, "_PENDING_BYTES", 9)
    return spill


def test_budget_counts_shared_boundaries_once(small_budget, resend):
    runner, held, verdict = resend
    verdict(0, b"large")
    verdict(1, b"tiny")
    assert not small_budget
    verdict(2, b"new bytes")
    verdict(3, b"new bytes")
    assert len(small_budget) == 1
    assert small_budget[0].tell() == len(b"new bytes")
    runner.turn_start_answered("2")
    assert held.reports.selected_report() == (held.report, b"new bytes")


@pytest.mark.parametrize("answered", [True, False])
def test_release_deferred_reports(small_budget, resend, monkeypatch, answered):
    runner, held, verdict = resend
    read = Path.read_bytes
    discarded = []
    spilled = []

    class Payload(bytearray):
        """Track the lifetime of the actual read buffer without owning it."""

    def observe(path):
        data = read(path)
        if path == held.report and data in (b"discard", b"spilled report"):
            tracked = discarded if data == b"discard" else spilled
            data = Payload(data)
            tracked.append(weakref.ref(data))
        return data

    monkeypatch.setattr(Path, "read_bytes", observe)
    verdict(0, b"discard")
    verdict(1, b"spilled report")
    verdict(2, b"latest report")
    gc.collect()
    assert spilled and all(ref() is None for ref in spilled)
    assert discarded and any(ref() is not None for ref in discarded)
    if answered:
        runner.turn_start_answered("1")
    else:
        held.finish_resend(held.reports, held, awaiting_reply=True)

    # Keep the runner and its selected checkpoint live throughout cleanup.
    gc.collect()
    assert not held.pending
    assert all(ref() is None for ref in discarded)
    assert small_budget and all(file.closed for file in small_budget)
    expected = b"spilled report" if answered else b"latest report"
    assert held.reports.selected_report() == (held.report, expected)


@pytest.mark.parametrize("position", [0, 1])
def test_disk_refusal_after_checkpoint(monkeypatch, caplog, position, tmp_path):
    monkeypatch.setattr(held_report, "_PENDING_BYTES", 5)
    monkeypatch.setattr(held_report, "TemporaryFile", Mock(side_effect=PermissionError("denied")))
    runner, held, verdict = make_resend(tmp_path)
    verdict(0, b"first")
    verdict(1, b"middle")
    verdict(2, b"last")
    runner.turn_start_answered(str(position))
    assert "Cannot store pending report: denied" in caplog.text
    if position == 0:
        assert held.reports.selected_report() == (held.report, b"first")
    else:
        assert held.reports.report_error
        assert held.reports.selected_report() is None
        assert held.reports.preserve_file
    assert held.report.read_bytes() == b"last"


@pytest.mark.parametrize("fault", ["short", "corrupt", "write", "read"])
@pytest.mark.parametrize("persistent", [False, True])
def test_storage_failure(spill, resend, fault, persistent, caplog):
    runner, held, verdict = resend
    verdict(0, b"first")
    stream = spill[0]
    operation = "write" if fault in ("short", "write") else "read"
    original = getattr(stream, operation)
    failures = []

    def fail(size_or_data):
        if failures and not persistent:
            return original(size_or_data)
        failures.append(True)
        if fault == "short":
            return original(size_or_data[:1])
        if fault == "corrupt":
            return bytes(size_or_data)
        raise OSError("disk unavailable")

    setattr(stream, operation, fail)
    verdict(1, b"selected")
    verdict(2, b"last draft", "failed")
    runner.turn_start_answered("1")
    assert held.report.read_bytes() == b"last draft"
    assert failures
    if persistent:
        assert "Cannot replay pending report" in caplog.text
        assert held.reports.selected_report() is None
        assert held.reports.report_error == "OSError"
        assert held.reports.preserve_file
    else:
        assert held.reports.selected_report() == (held.report, b"selected")


@pytest.mark.parametrize("stage", ["read", "write", "close"])
def test_interrupt_cleans_up(spill, resend, stage):
    runner, held, verdict = resend
    verdict(0, b"first")
    operation = getattr(spill[0], stage)

    def interrupt(*args):
        setattr(spill[0], stage, operation)
        raise KeyboardInterrupt

    setattr(spill[0], stage, interrupt)
    with pytest.raises(KeyboardInterrupt):
        try:
            verdict(1, b"later")
            runner.turn_start_answered("0")
        finally:
            held.finish_resend(held.reports, held, awaiting_reply=runner._pending_usage is not None)
            held.reports.restore_report(stopped=True)
    assert held.report.read_bytes() == b"later"


@pytest.mark.parametrize("answered", [False, True])
def test_interrupted_close_preserves_unobserved_write(spill, resend, answered):
    runner, held, verdict = resend
    verdict(0, b"automatic")
    held.report.write_bytes(b"unobserved")
    close = spill[0].close

    def interrupt():
        spill[0].close = close
        raise KeyboardInterrupt

    spill[0].close = interrupt
    with pytest.raises(KeyboardInterrupt):
        try:
            if answered:
                runner.turn_start_answered("0")
        finally:
            held.finish_resend(held.reports, held, awaiting_reply=True)
    assert not held.pending and spill[0].closed
    assert held.reports.snapshot_error == "KeyboardInterrupt"
    held.reports.restore_report(stopped=True)
    assert held.report.read_bytes() == b"unobserved"


def test_interrupted_shutdown_read(spill, resend, monkeypatch):
    _, held, verdict = resend
    verdict(0, b"automatic")
    held.report.write_bytes(b"unobserved")
    monkeypatch.setattr(held.reports, "read", Mock(side_effect=KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        held.finish_resend(held.reports, held, awaiting_reply=True)
    held.reports.restore_report(stopped=True)
    assert held.report.read_bytes() == b"unobserved"


@pytest.mark.parametrize("locked", [False, True])
def test_late_child_after_shutdown(spill, resend, monkeypatch, locked):
    runner, held, verdict = resend
    verdict(0, b"automatic")
    held.finish_resend(held.reports, held, awaiting_reply=True)
    assert not held.pending and spill[0].closed
    held.report.write_bytes(b"late child")
    before = runner.subs.last_child_verdict
    with monkeypatch.context() as lock:
        if locked:
            lock.setattr(Path, "read_bytes", Mock(side_effect=PermissionError))
        runner.on_sub_agent_event({"method": protocol.N_TURN_COMPLETED, "params": {
            "threadId": "kid", "turn": {"id": "late", "status": "completed"}}})
    assert runner.subs.last_child_verdict != before
    assert not held.pending and len(spill) == 1
    assert held.reports.snapshot_error == ("PermissionError" if locked else "AmbiguousReportWriter")
    held.reports.restore_report(stopped=True)
    assert held.report.read_bytes() == b"late child"


@pytest.mark.parametrize("disarmed", [False, True])
def test_child_only_close(storage, resend, disarmed):
    runner, held, _ = resend
    if disarmed:
        held.checkpoint_hold()
        assert held.reports.report_restore is None
    held.report.write_bytes(b"child")
    runner.subs.last_child_verdict = ("kid", True, frozenset())
    held.child_completed(runner.subs, runner.turns, paused=False, awaiting_reply=True)
    assert held.checkpoint == (held.report, b"checkpoint")
    held.finish_resend(held.reports, held, awaiting_reply=True)
    assert held.reports.report_restore == (held.report, b"child")
    held.check_shutdown_report()
    assert held.reports.selected_report() == (held.report, b"child")
    assert held.report.read_bytes() == b"child"


@pytest.mark.parametrize("replacement", [None, "before_close", "after_close"])
def test_child_only_close_after_failed_sibling(storage, resend, replacement):
    runner, held, _ = resend
    held.checkpoint_hold()
    for name, success in (("child", True), ("draft", False)):
        held.report.write_bytes(name.encode())
        runner.subs.last_child_verdict = (name, success, frozenset())
        held.child_completed(runner.subs, runner.turns, paused=False, awaiting_reply=True)
    if replacement == "before_close":
        held.report.write_bytes(b"unannounced")
    held.finish_resend(held.reports, held, awaiting_reply=True)
    if replacement == "after_close":
        held.report.write_bytes(b"unannounced")
    held.check_shutdown_report()
    assert not held.pending
    if replacement:
        assert held.reports.snapshot_error == "AmbiguousReportWriter"
        assert held.reports.selected_report() is None
    else:
        assert held.reports.selected_report() == (held.report, b"child")
    held.reports.restore_report(stopped=True)
    assert held.report.read_bytes() == (b"unannounced" if replacement else b"child")


def test_unreadable_boundary_survives_spill(spill, monkeypatch, resend):
    runner, held, verdict = resend
    verdict(0, b"first")
    read = Path.read_bytes

    def locked(path):
        if path == held.report and read(path) == b"locked":
            raise PermissionError
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", locked)
    verdict(1, b"locked")
    verdict(2, b"baseline")
    verdict(3, b"later")
    runner.turn_start_answered("2")
    assert held.reports.snapshot_error == "PermissionError"
    assert held.reports.preserve_file
    assert held.report.read_bytes() == b"later"
