"""Observe failed launch cleanup without changing process timing with a test wait."""


def observe_abort_waits(monkeypatch):
    """Termination can finish immediately even if cleanup skips the wait."""
    import _winapi
    from llm_loop import win_job

    reaped = []
    abort = win_job.abort_start
    wait = _winapi.WaitForSingleObject

    def observe(process, code):
        def record(handle, timeout):
            result = wait(handle, timeout)
            if handle == process and timeout > 0 and result == _winapi.WAIT_OBJECT_0:
                reaped.append(handle)
            return result

        with monkeypatch.context() as patch:
            patch.setattr(_winapi, "WaitForSingleObject", record)
            return abort(process, code)

    monkeypatch.setattr(win_job, "abort_start", observe)
    return reaped
