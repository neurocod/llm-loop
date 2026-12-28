"""Run a pool command for the worktree exclusion tests.

Touch `waiting` after resolving the slot, just before asking for its operation
lock. If `pause` names a worktree function, signal entry with `<pause>-reached`
and wait for the parent to create `<pause>-go`.
"""

import os
import sys
import threading
import time
from pathlib import Path

from pytest import MonkeyPatch

from llm_agents.git import live_workers, worktree
from pool_support import configure_child_git


def watch_owner(owner: int) -> None:
    # Stdin carries hook data. Exit if pytest dies while we wait at a
    # barrier or inside the operation lock.
    while os.getppid() == owner:
        time.sleep(0.1)
    os._exit(1)


def wait_for(barrier: Path, name: str) -> None:
    deadline = time.monotonic() + 120
    while not (barrier / name).exists():
        if time.monotonic() > deadline:
            sys.exit(f"contender: barrier {name} never came")
        time.sleep(0.02)


def main(owner: int, barrier: Path, pause: str, *argv: str) -> int:
    if os.name == "posix":
        threading.Thread(target=watch_owner, args=(owner,), daemon=True).start()

    with MonkeyPatch.context() as patch:
        configure_child_git(patch)
        if pause:
            real_pause = getattr(worktree, pause)

            def paused(*args, **kwargs):
                (barrier / f"{pause}-reached").touch()
                wait_for(barrier, f"{pause}-go")
                return real_pause(*args, **kwargs)

            patch.setattr(worktree, pause, paused)

        real_operation = live_workers.slot_operation

        def announced(*args, **kwargs):
            (barrier / "waiting").touch()
            return real_operation(*args, **kwargs)

        patch.setattr(live_workers, "slot_operation", announced)
        # Allow the parent to release the lock before the command times out.
        patch.setattr(live_workers, "OPERATION_WAIT_S", 120)
        patch.setattr(sys, "argv", ["worktree.py", *argv])
        return worktree.main()


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:]))
