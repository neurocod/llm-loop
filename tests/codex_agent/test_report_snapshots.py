"""Report restoration and cleanup under interruption."""

import os

import pytest

from llm_agents.codex import report_snapshots


@pytest.mark.parametrize("locked", [False, True])
def test_interrupt_staged_unlink(tmp_path, monkeypatch, caplog, locked):
    report = tmp_path / "report.md"
    attempt = report_snapshots.AttemptReport(confirmed_report=(report, b"complete"))
    interrupt = KeyboardInterrupt("unlink interrupted")
    unlink = type(report).unlink
    removals = []

    def interrupt_once(path, **kwargs):
        removals.append(path)
        if len(removals) == 1:
            assert path != report and path.samefile(report)
            raise interrupt
        if locked:
            raise PermissionError("cleanup denied")
        return unlink(path, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(type(report), "unlink", interrupt_once)
        with pytest.raises(KeyboardInterrupt) as caught:
            attempt.restore(only_if_missing=True)
    assert caught.value is interrupt
    assert report.read_bytes() == b"complete"
    staged = removals[0]
    assert staged.exists() == locked
    assert removals == [staged, staged]
    if locked:
        assert f"Cannot remove {staged}: cleanup denied" in caplog.text


@pytest.mark.parametrize("linked", [False, True])
@pytest.mark.parametrize("interrupted", [False, True])
@pytest.mark.parametrize("transient", [False, True])
def test_interrupt_missing_report_restore(tmp_path, monkeypatch, caplog, linked, interrupted, transient):
    report = tmp_path / "report.md"
    attempt = report_snapshots.AttemptReport(confirmed_report=(report, b"complete"))
    link = os.link
    unlink = type(report).unlink
    removals = []

    def interrupt(source, target):
        assert not report.exists()
        if linked:
            link(source, target)
        if interrupted:
            raise KeyboardInterrupt("link interrupted")
        if not linked:
            report.write_bytes(b"late")
            link(source, target)

    def fail_cleanup(path, **kwargs):
        removals.append(path)
        if transient and len(removals) == 2:
            return unlink(path, **kwargs)
        raise PermissionError("cleanup denied")

    with monkeypatch.context() as patch:
        patch.setattr(os, "link", interrupt)
        patch.setattr(type(report), "unlink", fail_cleanup)
        if interrupted:
            with pytest.raises(KeyboardInterrupt, match="link interrupted"):
                attempt.restore(only_if_missing=True)
        else:
            attempt.restore(only_if_missing=True)
    staged = removals[0]
    assert removals == [staged, staged]
    if transient:
        assert not staged.exists() and "Cannot remove" not in caplog.text
    else:
        assert staged.exists() and f"Cannot remove {staged}: cleanup denied" in caplog.text
    assert "Cannot restore" not in caplog.text
    if linked:
        assert report.read_bytes() == b"complete"
    elif not interrupted:
        assert report.read_bytes() == b"late"
    else:
        assert not report.exists()
