"""Synthetic main-thread notifications during a held worker resend."""

import pytest

from llm_agents.codex import held_report, protocol
from llm_agents.codex.report_snapshots import ReportSnapshots
from llm_agents.codex.turn import TurnRunner


@pytest.fixture
def resend(tmp_path):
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
def test_delayed_reply_selects_exact_bytes(resend, position):
    runner, held, verdict = resend
    for index in range(300):
        verdict(index, bytes(256) + str(index).encode())
    runner.turn_start_answered(str(position))
    assert held.selected
    assert held.reports.selected_report() == (held.report, bytes(256) + str(position).encode())
    assert held.report.read_bytes() == bytes(256) + b"299"


@pytest.mark.parametrize("replacement", [None, b"unfinished"])
def test_close_without_reply_recognizes_failed_draft(replacement, resend):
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
