"""Real Windows job launches. No provider CLI required."""
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from _runfixtures import DIRECT_PYTHON
from llm_agents.child_job import ChildJob
from llm_loop import win_job

pytestmark = pytest.mark.skipif(
    os.name != "nt" or sys.getwindowsversion().major < 10, reason="Windows JOB_LIST")

# Same bounds as test_win_job (Python startup ~30 ms, job exit 5.3 ms).
_START = 30
_EXIT = 10

_OWNER = """
import ctypes, pathlib, sys, time
from llm_loop import win_job
from llm_agents.child_job import ChildJob

def before_resume(frame, event, arg):
    if event == 'call' and frame.f_code is win_job.assign_and_resume.__code__:
        process = frame.f_locals['process_handle']
        pid = ctypes.windll.kernel32.GetProcessId(ctypes.c_void_p(process))
        path = pathlib.Path('writing')
        path.write_text(str(pid))
        path.rename('ready')
        time.sleep(60)
        raise TimeoutError('test did not stop owner')

job = ChildJob()
sys.setprofile(before_resume)
job.start([sys.executable, '-c', 'pass'], stdout=sys.stdout)
"""


def test_owner_death_before_resume_closes_child_and_pipe(tmp_path):
    import _winapi
    import msvcrt

    source = str(Path(win_job.__file__).parents[1])
    owner = subprocess.Popen([DIRECT_PYTHON, "-c", _OWNER], cwd=tmp_path,
                             env=dict(os.environ, PYTHONPATH=source), stdout=subprocess.PIPE)
    process = None
    try:
        ready = tmp_path / "ready"
        deadline = time.monotonic() + _START
        while not ready.exists():
            assert owner.poll() is None and time.monotonic() < deadline
            time.sleep(.01)
        process = _winapi.OpenProcess(0x100000 | 1,  # SYNCHRONIZE | PROCESS_TERMINATE
                                      False, int(ready.read_text()))
        assert _winapi.WaitForSingleObject(process, 0) == _winapi.WAIT_TIMEOUT
        owner.kill()
        owner.wait(timeout=_EXIT)
        assert _winapi.WaitForSingleObject(process, _EXIT * 1000) == _winapi.WAIT_OBJECT_0
        # A blocking read or communicate could hang on a leaked writer.
        with pytest.raises(BrokenPipeError):
            _winapi.PeekNamedPipe(msvcrt.get_osfhandle(owner.stdout.fileno()), 0)
    finally:
        owner.kill()
        owner.wait(timeout=_EXIT)
        owner.stdout.close()
        if process is not None:
            try:
                if _winapi.WaitForSingleObject(process, 0) == _winapi.WAIT_TIMEOUT:
                    _winapi.TerminateProcess(process, 1)
                    _winapi.WaitForSingleObject(process, _EXIT * 1000)
            finally:
                _winapi.CloseHandle(process)


def test_pipes_environment_and_handle_isolation(tmp_path):
    import _winapi

    allowed, private = os.pipe()
    handles = []
    job = ChildJob()
    try:
        import msvcrt
        for fd in (allowed, private):
            os.set_inheritable(fd, True)
            handles.append(msvcrt.get_osfhandle(fd))
        startup = subprocess.STARTUPINFO(lpAttributeList={"handle_list": handles[:1]})
        code = """
import os, sys, _winapi
print(os.getcwd(), os.getenv('MIX'), os.getenv('UNICODE'), input())
for handle in sys.argv[1:]:
    try:
        print(_winapi.GetFileType(int(handle)), file=sys.stderr)
    except OSError:
        print('closed', file=sys.stderr)
"""
        argv = [DIRECT_PYTHON, "-X", "utf8", "-c", code, *map(str, handles)]
        options = dict(stdin=-1, stdout=-1, stderr=-1, text=True, encoding="utf8",
                       env=dict(os.environ, Mix="one", MIX="two", UNICODE="🌐"),
                       startupinfo=startup, cwd=tmp_path, creationflags=subprocess.CREATE_NO_WINDOW)
        with subprocess.Popen(argv, **options) as plain:
            expected = plain.communicate("hello\n", timeout=_START)
            assert plain.returncode == 0 and "closed" in expected[1]
        child = job.start(argv, **options)
        assert child.communicate("hello\n", timeout=_START) == expected
        assert child.returncode == 0
    finally:
        job.close()
        os.close(allowed)
        os.close(private)


def test_shell_and_launch_errors():
    job = ChildJob()
    try:
        child = job.start("echo ok", shell=True, stdout=-1)
        assert child.communicate(timeout=_START)[0].strip() == b"ok"
        with pytest.raises(FileNotFoundError) as error:
            job.start(["missing-job-test-file.exe"])
        assert error.value.winerror == 2
        for env in ({"a=b": ""}, {"a": "x\0y"}, {"": ""}):
            with pytest.raises(ValueError):
                job.start([DIRECT_PYTHON, "-V"], env=env)
        with pytest.raises(TypeError):
            job.start([DIRECT_PYTHON, "-V"], env={"a": 1})
    finally:
        job.close()
