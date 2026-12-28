"""Stand-in codex app-server for the offline wire tests."""
import json
import os
import sys
import time

SCENARIO = sys.argv[1]
WORK = sys.argv[2]
# The sentence a real drop carried, handed over rather than spelled again here:
# one string, so rewording the pin cannot leave the stand-in replaying a shape
# OpenAI never sent.
DROP_MESSAGE = sys.argv[3]
NETWORK_FIXTURE, NETWORK_TIMES = json.loads(sys.argv[4])

sys.stdin.reconfigure(encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8")

RECEIVED = os.path.join(WORK, "received.jsonl")
# Read by `wire.run_fake_turn`.
NEVER_CAME = "marker_never_came.txt"


# The `turn/start` accepted and not answered yet, None otherwise (`accept`).
PENDING_START = None
# The main turn in progress, as the last reply or `turn/started` named it.
main_turn_id = "t1"


def write(msg):
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def accept(turn_id):
    """Answer the pending `turn/start` with the id of the turn that runs."""
    global PENDING_START, main_turn_id
    request_id, PENDING_START = PENDING_START, None
    main_turn_id = turn_id
    write({"jsonrpc": "2.0", "id": request_id,
           "result": {"turn": {"id": turn_id, "status": "inProgress"}}})


def out(msg):
    """Send `msg`, after the reply to a pending `turn/start`: that names the
    main turn `msg` announces, or "t1" for a scenario that announces none."""
    if PENDING_START is not None:
        params = msg.get("params") or {}
        accept(params["turn"]["id"] if msg.get("method") == "turn/started"
               and params.get("threadId") == "th-fake" else "t1")
    write(msg)


def read():
    while True:
        line = sys.stdin.readline()
        if not line:
            return None
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        with open(RECEIVED, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(msg) + "\n")
        return msg


def note(method, params=None):
    global main_turn_id
    if method == "turn/started" and params.get("threadId") == "th-fake":
        main_turn_id = params["turn"]["id"]
    msg = {"jsonrpc": "2.0", "method": method, "params": params or {}}
    if SCENARIO == "sub-agent-live" and method == "turn/completed":
        # Advance the reader's clock on delivery. A server sleep can elapse
        # before the reader begins waiting. The follow-up is main work.
        elapsed = {"t-main": 0, "t-kid": 200, "t-wrap2": 1200}
        msg["emittedAtMs"] = NETWORK_TIMES[0] + elapsed[params["turn"]["id"]]
    out(msg)


def item(payload):
    note("item/completed", {"item": payload})


def ask(request_id, method, params=None):
    """Server-initiated request; blocks until the client answers it."""
    out({"jsonrpc": "2.0", "id": request_id, "method": method,
         "params": params or {}})
    while True:
        msg = read()
        if msg is None:
            sys.exit(0)
        if msg.get("id") == request_id and "method" not in msg:
            return msg


def arrives(path, limit=10.0):
    deadline = time.monotonic() + limit
    while time.monotonic() < deadline:
        if os.path.exists(path):
            return True
        time.sleep(0.02)
    return False


def wait_for(name):
    """Wait for the marker file `name` the test puts in WORK. One that never
    comes means the test did not stage what it meant to: said in
    `NEVER_CAME`, which `wire.run_fake_turn` turns into the test's failure,
    and the scenario stops here (`FAKE_MARKER_WAIT_S`: how long, for the test of
    this very rule)."""
    if not arrives(os.path.join(WORK, name),
                   float(os.environ.get("FAKE_MARKER_WAIT_S", "10"))):
        with open(os.path.join(WORK, NEVER_CAME), "w", encoding="utf-8") as handle:
            handle.write(name)
        sys.exit(f"the marker {name!r} never came")


def attempt_number():
    """Which attempt at this turn is running, counted on disk.

    A service-drop retry starts a FRESH server process, so an in-memory
    counter would say "1" every time.
    """
    path = os.path.join(WORK, "attempts.txt")
    seen = 0
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            seen = int(handle.read() or 0)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(str(seen + 1))
    return seen + 1


def turns_asked():
    """How many `turn/start`s were read so far, by every process of the test."""
    with open(RECEIVED, encoding="utf-8") as handle:
        return sum(json.loads(line).get("method") == "turn/start" for line in handle)


def occupancy(turn_id, tokens):
    note("thread/tokenUsage/updated", {"threadId": "th-fake", "turnId": turn_id,
                                       "tokenUsage": {"last": {"totalTokens": tokens},
                                                      "modelContextWindow": 258400}})


def usage(total_in, cached, out, occupied):
    """Report token usage the way the server does — CUMULATIVELY OVER THE
    THREAD, so a resumed turn carries on from the dropped one's numbers rather
    than restarting at zero. The pairs the callers pass are the real ones,
    lifted from the outage log either side of its resume."""
    note("thread/tokenUsage/updated", {"tokenUsage": {
        "total": {"inputTokens": total_in, "cachedInputTokens": cached,
                  "outputTokens": out},
        "last": {"totalTokens": occupied}, "modelContextWindow": 258400}})


def fail(message, info, reconnect=False, turn_id=""):
    """Fail the turn (the one in progress unless named) the way the 2026-09-13
    outage did: five reconnects with
    `willRetry` and the kind in its object spelling, then the terminal error
    with the kind degraded to `"other"`, then the failed `turn/completed`."""
    turn_id = turn_id or main_turn_id
    if reconnect:
        note("error", {"error": {
            "message": "Reconnecting... 5/5",
            "codexErrorInfo": {"responseStreamDisconnected":
                               {"httpStatusCode": None}},
            "additionalDetails": message, "misalignment": None},
            "willRetry": True, "threadId": "th-fake", "turnId": turn_id})
    error = {"message": message, "codexErrorInfo": info,
             "additionalDetails": None, "misalignment": None}
    note("error", {"error": error, "willRetry": False,
                   "threadId": "th-fake", "turnId": turn_id})
    note("turn/completed", {"threadId": "th-fake", "turn": {
        "id": turn_id, "items": [], "itemsView": "notLoaded", "status": "failed",
        "error": error, "durationMs": 179014}})


def sub_agent_turn(main_answer, drop=False):
    """Codex splitting a review: the main thread spawns a child, the child
    finishes FIRST with its subtask's answer, and only then does the main
    thread answer and complete. Shapes (and the three ids' relations) from
    `.codex-agents/review-a/events.jsonl`, lines 48-255 (2026-10-24):
    every notification declares its `threadId`, a child's turn carries the
    main turn as `rootTurnId`, and each thread reports its own cumulative
    token usage. `drop`: the service drops the main thread instead of letting
    it answer, after the children are done."""
    main = {"threadId": "th-fake", "turnId": "t-main"}
    child = {"threadId": "th-child", "turnId": "t-child"}
    late = {"threadId": "th-late", "turnId": "t-late"}
    note("turn/started", {"threadId": "th-fake", "turn": {
        "id": "t-main", "rootTurnId": "t-main", "status": "inProgress"}})
    note("item/completed", {**main, "item": {
        "type": "subAgentActivity", "kind": "started",
        "agentThreadId": "th-child", "agentPath": "/root/client_review"}})
    note("turn/started", {"threadId": "th-child", "turn": {
        "id": "t-child", "rootTurnId": "t-main", "status": "inProgress"}})
    # A second child, whose message arrives only AFTER the main thread's
    # final answer: routed as a main-thread item it would replace that answer
    # (a child that speaks first is overwritten by the main answer either way).
    note("item/completed", {**main, "item": {
        "type": "subAgentActivity", "kind": "started",
        "agentThreadId": "th-late", "agentPath": "/root/late_check"}})
    note("turn/started", {"threadId": "th-late", "turn": {
        "id": "t-late", "rootTurnId": "t-main", "status": "inProgress"}})
    note("item/completed", {**child, "item": {
        "type": "commandExecution", "command": "git show a", "exitCode": 0}})
    note("item/completed", {**child, "item": {
        "type": "agentMessage", "phase": "final_answer",
        "text": "## Findings\nnone in the client portion"}})
    # Not in that log: a child's terminal error, in the shape of
    # LOGGED_DROP — the main thread then completes the turn regardless.
    note("error", {**child, "error": {"message": "child stream broke",
                                      "codexErrorInfo": "other"},
                   "willRetry": False})
    # The main thread's last reading comes BEFORE the child's (lines 248
    # and 251), so a child reading taken as occupancy would be the last.
    note("thread/tokenUsage/updated", {**main, "tokenUsage": {
        "total": {"inputTokens": 501566, "cachedInputTokens": 435584,
                  "outputTokens": 2163},
        "last": {"totalTokens": 79835}, "modelContextWindow": 258400}})
    note("thread/tokenUsage/updated", {**child, "tokenUsage": {
        "total": {"inputTokens": 433471, "cachedInputTokens": 382336,
                  "outputTokens": 1837},
        "last": {"totalTokens": 85661}, "modelContextWindow": 258400}})
    note("item/completed", {**main, "item": {
        "type": "subAgentActivity", "kind": "completed",
        "agentThreadId": "th-child", "agentPath": "/root/client_review"}})
    note("turn/completed", {"threadId": "th-child", "turn": {
        "id": "t-child", "rootTurnId": "t-main", "status": "completed"}})
    note("item/completed", {**main, "item": {
        "type": "commandExecution", "command": "git show b", "exitCode": 0}})
    if drop:
        note("item/completed", {**main, "item": {
            "type": "subAgentActivity", "kind": "completed",
            "agentThreadId": "th-late", "agentPath": "/root/late_check"}})
        note("turn/completed", {"threadId": "th-late", "turn": {
            "id": "t-late", "rootTurnId": "t-main", "status": "completed"}})
        fail(DROP_MESSAGE, "other", reconnect=True)
        return
    note("item/completed", {**main, "item": {
        "type": "agentMessage", "phase": "final_answer", "text": main_answer}})
    note("item/completed", {**late, "item": {
        "type": "agentMessage", "phase": "final_answer",
        "text": "## Findings\nthe late child's subtask"}})
    note("item/completed", {**main, "item": {
        "type": "subAgentActivity", "kind": "completed",
        "agentThreadId": "th-late", "agentPath": "/root/late_check"}})
    note("turn/completed", {"threadId": "th-late", "turn": {
        "id": "t-late", "rootTurnId": "t-main", "status": "completed"}})
    note("turn/completed", {"threadId": "th-fake", "turn": {
        "id": "t-main", "rootTurnId": "t-main", "status": "completed"}})


# The scenarios where a child outlives the main answer (`live_child_turn`).
LIVE_CHILD_SCENARIOS = (
    "sub-agent-live", "sub-agent-gap", "sub-agent-stale", "sub-agent-stuck",
    "sub-agent-continue", "sub-agent-busy-continue", "sub-agent-late-root",
    "sub-agent-fail", "sub-agent-mixed", "sub-agent-deaf", "sub-agent-mute",
    "subrep-live", "subrep-fail", "subrep-timeout", "subrep-silent", "subrep-late",
    "subrep-chain",
    "sub-agent-revive",
    "sub-agent-idle-grand", "sub-agent-done-fail", "sub-agent-done-reject",
    "sub-agent-restart-timeout", "sub-agent-restart-spawn",
    "sub-agent-child-fail", "sub-agent-drain-done", "sub-agent-continue-fail",
    "sub-agent-long", "subrep-silent-gatefail", "sub-agent-stall")
# A child message past `subagents.ANSWER_CHARS`, with a mark at its very end.
LONG_ANSWER = "L" * 30000 + "TAIL-MARK"
# Children that never finish on their own: cut at the deadline.
STUCK_SCENARIOS = ("sub-agent-stuck", "sub-agent-deaf", "sub-agent-mute",
                   "sub-agent-revive", "sub-agent-restart-timeout",
                   "sub-agent-restart-spawn", "sub-agent-drain-done")
# What the last `turn/start` asked, for `wrapper_turn`.
TURN_TEXT = ""
# Names a turn the wrapper sends about its children may carry: results,
# paths and files of the scenarios below.
MARKERS = ("the kid's result", "the grand's result", "A's result",
           "/root/kid/grand", "/root/b", "kid.py", "grand.py", "a.py", "b.py",
           "restart it")


# The main thread's turns, in the children's shapes below.
def root_turn(turn_id):
    child_turn("th-fake", turn_id)


def root_says(text):
    child_says("th-fake", text)


def says_in(turn_id, text):
    """`root_says`, naming its turn, for where two of them overlap."""
    note("item/completed", {"threadId": "th-fake", "turnId": turn_id, "item": {
        "type": "agentMessage", "phase": "final_answer", "text": text}})


def root_done(turn_id):
    child_done("th-fake", turn_id)


def opener_overload(*, disconnect=True):
    marker = os.path.join(WORK, "opener-error")
    if os.path.exists(marker):
        return
    with open(marker, "w") as handle:
        handle.write("1")
    note("error", {"threadId": "th-fake", "willRetry": False,
                   "error": {"message": "live overload", "codexErrorInfo": "serverOverloaded"}})
    if disconnect:
        sys.exit(1)
    return True


def refuse_start(request_id):
    write({"jsonrpc": "2.0", "id": request_id, "error": {
        "code": -32600, "message": "no such thread"}})


def spawn(parent, thread, path, turn_id=""):
    """The parent's `subAgentActivity started` record (on the PARENT's
    thread, as a grandchild's is on its parent's), then — unless `turn_id`
    is withheld — the child's own `turn/started` (no `rootTurnId`, as in
    reviewer rev-a's log)."""
    note("item/completed", {"threadId": parent, "item": {
        "type": "subAgentActivity", "kind": "started",
        "agentThreadId": thread, "agentPath": path}})
    if turn_id:
        child_turn(thread, turn_id)


def child_turn(thread, turn_id):
    note("turn/started", {"threadId": thread, "turn": {
        "id": turn_id, "status": "inProgress"}})


def child_edit(thread, path):
    note("item/completed", {"threadId": thread, "item": {
        "type": "fileChange", "changes": [
            {"path": path, "kind": {"type": "update"}}]}})


def child_says(thread, text, phase="final_answer"):
    note("item/completed", {"threadId": thread, "item": {
        "type": "agentMessage", "phase": phase, "text": text}})


def child_done(thread, turn_id, text="", status="completed", error=None,
               verdict_text=""):
    """`verdict_text`: a message carried only inside the verdict's
    `turn.items`, as the real server repeats the final one there."""
    if text:
        child_says(thread, text)
    turn = {"id": turn_id, "status": status}
    if error:
        turn["error"] = {"message": error}
    if verdict_text:
        turn["items"] = [{"type": "agentMessage", "text": verdict_text}]
    note("turn/completed", {"threadId": thread, "turn": turn})


def wrapper_turn(text=None):
    """A turn the wrapper sent about the children. The stand-in has NO
    inbox: its answer names only what that turn's PROMPT carried, so a
    result the prompt left out is one the main thread never saw — the case
    of a grandchild (delivered to its parent only) and of a child whose
    result Codex routes after its terminal event."""
    seen = [marker for marker in MARKERS if marker in TURN_TEXT]
    turn_id = f"t-wrap{turns_asked()}"
    root_turn(turn_id)
    root_says(text or ("## Findings\nsaw: " + (", ".join(seen) or "nothing")))
    root_done(turn_id)


def live_child_turn():
    """The main thread answers while a child still runs — the shape of
    reviewer rev-a's log line 708. Turns after the first are the
    wrapper's (`wrapper_turn`), except where a scenario says otherwise."""
    report = os.environ.get("FAKE_REPORT_PATH", "")
    attempt = attempt_number()
    if attempt > 1:
        if SCENARIO == "subrep-silent-gatefail" and attempt > 2:
            # The gate follow-up, which fails.
            root_turn("t-gate")
            fail("You've hit your usage limit.", "usageLimitExceeded")
        elif SCENARIO == "sub-agent-mute":
            root_turn("t-wrap")
            root_done("t-wrap")
        elif SCENARIO == "sub-agent-revive":
            # The restart turn resumes the cut child on its OWN thread (Codex
            # v2 `followup_task`: a new turn there) and waits for it.
            root_turn("t-wrap")
            child_turn("th-kid", "t-kid2")
            child_edit("th-kid", "kid2.py")
            child_done("th-kid", "t-kid2", "the kid's second result")
            root_says("## Findings\nrestarted the kid")
            root_done("t-wrap")
        elif SCENARIO == "sub-agent-restart-spawn":
            # ... or starts a new child, and answers before it is done.
            root_turn("t-wrap")
            spawn("th-fake", "th-new", "/root/new", "t-new")
            child_edit("th-new", "new.py")
            root_says("## Findings\nstarted a new one")
            root_done("t-wrap")
        elif SCENARIO in ("sub-agent-restart-timeout", "sub-agent-done-reject"):
            root_turn("t-wrap")  # and never completes (rejected: never runs)
        elif SCENARIO == "sub-agent-done-fail":
            root_turn("t-wrap")
            fail("You've hit your usage limit.", "usageLimitExceeded")
        elif (SCENARIO in ("subrep-silent", "subrep-silent-gatefail")
              or (SCENARIO == "subrep-fail" and attempt > 2)):
            # Completes, answering in the message only: no new report.
            wrapper_turn("merged the kid's result in the message only")
        elif SCENARIO in ("subrep-late", "subrep-chain"):
            root_turn("t-wrap")
            spawn("th-fake", "th-late", "/root/late", "t-late")
            root_says("waiting for the last report")
            root_done("t-wrap")
            if SCENARIO == "subrep-chain":
                root_turn("peer")
                root_turn("brief")
                child_done("th-fake", "brief", status="failed")
                root_turn("last")
                says_in("last", "new answer")
                root_done("peer")
                root_done("last")
            child_done("th-late", "t-late", "finished the report")
        elif SCENARIO == "subrep-timeout":
            # Keeps rewriting the report until the wrapper stops the server.
            root_turn("t-wrap")
            for _ in range(200):
                with open(report, "w", encoding="utf-8", newline="") as handle:
                    handle.write("## Report\n### Done\npartial")
                time.sleep(0.05)
        elif SCENARIO.startswith("subrep-"):
            with open(os.path.join(WORK, "report_at_wrapper.txt"), "w",
                      encoding="utf-8") as handle:
                handle.write(str(os.path.exists(report)))
            with open(report, "w", encoding="utf-8", newline="") as handle:
                handle.write("## Report\n### Done\npartial" if
                             SCENARIO == "subrep-fail" else
                             "## Report\n### Done\nmerged the kid's result\n"
                             "### Not done / open questions\nnone\n")
            if SCENARIO == "subrep-fail":
                root_turn("t-wrap")
                fail("You've hit your usage limit.", "usageLimitExceeded")
            else:
                wrapper_turn("## Report\n### Not done / open questions\nnone")
        else:
            wrapper_turn()
        return
    if SCENARIO.startswith("subrep-"):
        with open(report, "w", encoding="utf-8", newline="") as handle:
            handle.write("## Report\n### Done\nfirst\n"
                         "### Not done / open questions\nnone\n")
    root_turn("t-main")
    if SCENARIO == "sub-agent-gap":
        # The record alone: the main turn completes before the child's
        # `turn/started` (rev-a: lines 52 and 57, 36 ms apart).
        spawn("th-fake", "th-kid", "/root/kid")
    elif SCENARIO == "sub-agent-mixed":
        spawn("th-fake", "th-a", "/root/a", "t-a")
        child_edit("th-a", "a.py")
        spawn("th-fake", "th-b", "/root/b", "t-b")
        child_edit("th-b", "b.py")
    elif SCENARIO == "sub-agent-stale":
        spawn("th-fake", "th-kid", "/root/kid", "t-kid1")
        child_turn("th-kid", "t-kid2")
        child_says("th-kid", "kid2 progress")
    else:
        spawn("th-fake", "th-kid", "/root/kid", "t-kid")
        child_edit("th-kid", "kid.py")
    if SCENARIO == "sub-agent-stuck":
        child_says("th-kid", "unfinished notes", phase="commentary")
        spawn("th-kid", "th-grand", "/root/kid/grand", "t-grand")
        child_edit("th-grand", "grand.py")
    if SCENARIO == "sub-agent-late-root":
        return  # the main turn never completes; see `on_interrupt`
    if SCENARIO == "sub-agent-fail":
        fail("You've hit your usage limit.", "usageLimitExceeded")
        return
    if SCENARIO.startswith("subrep-"):
        root_says("## Report\n### Not done / open questions\nnone")
    elif SCENARIO != "sub-agent-mute":
        root_says("## Findings\nwithout the kid")
    root_done("t-main")
    if SCENARIO == "sub-agent-stall":
        # The child asks for an approval, and the answer is never read.
        out({"jsonrpc": "2.0", "id": 9301, "method": "execCommandApproval",
             "params": {"callId": "c1"}})
        time.sleep(60)
        sys.exit(1)
    if SCENARIO in STUCK_SCENARIOS:
        return
    if SCENARIO != "sub-agent-live":
        time.sleep(0.2)
    if SCENARIO == "sub-agent-idle-grand":
        # The child spawns a grandchild while the main thread is idle, then
        # finishes; the grandchild finishes later still.
        spawn("th-kid", "th-grand", "/root/kid/grand", "t-grand")
        child_done("th-kid", "t-kid", "the kid's result")
        time.sleep(0.3)
        child_done("th-grand", "t-grand", "the grand's result")
    elif SCENARIO == "sub-agent-continue-fail":
        # A continuation the service drops, with the child still running.
        root_turn("t-main2")
        fail(DROP_MESSAGE, "other", reconnect=True)
    elif SCENARIO == "sub-agent-child-fail":
        child_says("th-kid", "half-done notes", phase="commentary")
        child_done("th-kid", "t-kid", status="failed",
                   error="child broke")
    elif SCENARIO == "sub-agent-gap":
        child_turn("th-kid", "t-kid")
        child_edit("th-kid", "kid.py")
        child_done("th-kid", "t-kid", "the kid's result")
    elif SCENARIO == "sub-agent-stale":
        # The OLDER turn's late completion, with words of its own.
        child_done("th-kid", "t-kid1", verdict_text="stale text")
    elif SCENARIO == "sub-agent-mixed":
        child_done("th-a", "t-a", "A's result")
    elif SCENARIO in ("sub-agent-continue", "sub-agent-long"):
        root_turn("t-main2")
        child_done("th-kid", "t-kid", LONG_ANSWER if SCENARIO == "sub-agent-long"
                   else "the kid's result")
        root_says("## Findings\ncontinued")
        root_done("t-main2")
    elif SCENARIO == "sub-agent-busy-continue":
        # A continuation that streams for 1.5 s with the child still open.
        root_turn("t-main2")
        for _ in range(60):
            note("thread/tokenUsage/updated", {"threadId": "th-fake", "tokenUsage": {
                "total": {"inputTokens": 10, "cachedInputTokens": 0,
                          "outputTokens": 1}}})
            time.sleep(0.025)
        root_says("## Findings\ncontinued")
        root_done("t-main2")
    else:
        child_done("th-kid", "t-kid", "the kid's result")


def delayed_work(turn_id, tokens):
    params = {"threadId": "th-fake", "turnId": turn_id}
    note("item/completed", {**params, "item": {
        "type": "commandExecution", "id": "cmd", "command": "git status"}})
    note("thread/tokenUsage/updated", {**params, "tokenUsage": {
        "total": {"inputTokens": tokens}}})


def replay_child_work():
    params = {"threadId": "th-a", "turnId": "t-a"}
    note("item/completed", {**params, "item": {
        "type": "fileChange", "id": "edit-a", "changes": [
            {"path": "a.py", "kind": {"type": "update"}}]}})
    note("thread/tokenUsage/updated", {**params, "tokenUsage": {
        "total": {"inputTokens": 100}}})


def writer_child_done(error=False, *, status=None):
    if status is None:
        status = "failed" if "-failed-" in SCENARIO else "completed"
    child_done("th-kid", "t-kid", "the kid's result", status=status,
               error="child failed" if error else None)
    if "-pair-" in SCENARIO:
        child_done("th-peer", "t-peer", "peer finished")


def held_child_turn():
    """The service drops the main turn while a child runs ("held-*"). The turns
    asked for are counted on disk, so a resend is told from the first turn
    whichever server it reaches; one a scenario says nothing about answers with
    what its prompt carried (`wrapper_turn`). No step waits by the clock: the
    client reads the lines in the order they are written here."""
    global PENDING_START
    attempt = turns_asked()
    turn_id = f"t-main{attempt}"
    if attempt == 1:
        root_turn(turn_id)
        if SCENARIO == "held-delayed":
            delayed_work(turn_id, 10)
        if SCENARIO in ("held-die", "held-die-failed", "held-ended-first"):
            spawn("th-fake", "th-a", "/root/a", "t-a")
            if SCENARIO == "held-die":
                replay_child_work()
            else:
                child_edit("th-a", "a.py")
            spawn("th-fake", "th-b", "/root/b", "t-b")
            child_edit("th-b", "b.py")
        else:
            spawn("th-fake", "th-kid", "/root/kid",
                  "" if "-unnamed-" in SCENARIO else "t-kid")
            child_edit("th-kid", "kid.py")
        if SCENARIO == "held-ended-first":
            child_done("th-a", "t-a", "A's result")
        if SCENARIO.startswith("held-writers-") or SCENARIO == "held-locked-rehold":
            if "-pair-" in SCENARIO:
                spawn("th-fake", "th-peer", "/root/peer", "t-peer")
            root_says("partial report")
            fail(DROP_MESSAGE, "other", reconnect=True)
            if "-overlap-" in SCENARIO:
                # Only the explicit double failure also rejects the child.
                writer_child_done(status="failed" if "-both-failed-" in SCENARIO else "completed")
                root_turn("t-a")
                says_in("t-a", "older answer")
                root_turn("t-b")
                says_in("t-b", "selected answer")
                if "-reverse-" in SCENARIO:
                    root_done("t-b")
                root_done("t-a")
                if "-unfinished-" in SCENARIO:
                    sys.exit(1)
                if "-failed-" in SCENARIO:
                    fail("automatic failed", "other", turn_id="t-b")
                elif "-success-" in SCENARIO:
                    root_done("t-b")
            elif "-double-" in SCENARIO:
                writer_child_done()
                for name in ("t-a", "t-b"):
                    root_turn(name)
                    if name == "t-b" and "-success-" in SCENARIO:
                        root_done(name)
                    else:
                        fail("automatic failed", "other", turn_id=name)
            elif "-known-" in SCENARIO:
                writer_child_done()
                root_turn("t-a")
                fail("automatic failed", "other", turn_id="t-a")
                root_turn("t-b")
                spawn("th-fake", "th-new", "/root/new", "t-new")
                if "-paused-" in SCENARIO:
                    child_done("th-new", "t-new", status="failed")
                else:
                    spawn("th-fake", "th-other", "/root/other", "t-other")
                root_done("t-b")
            elif "-pause-" in SCENARIO or "-inside-" in SCENARIO:
                root_turn("t-a")
                if "-inside-" in SCENARIO:
                    writer_child_done(True)
                    root_done("t-a")
                else:
                    fail("automatic failed", "other", turn_id="t-a")
                    writer_child_done()
            elif (SCENARIO.startswith("held-writers-")
                    and not set("kKhU").intersection(SCENARIO.split("-")[-1])):
                writer_child_done("-error-" in SCENARIO)
            return
        if (SCENARIO.startswith(("held-draft-", "held-self-overlap"))
                or SCENARIO in ("held-self-fail-file", "held-self-late-fail-file",
                                "held-self-failed-refused", "held-refuse-file", "held-refuse-file-child")):
            root_says("partial report")
        fail(DROP_MESSAGE, "other", reconnect=True)
        if SCENARIO.startswith("held-draft-"):
            if "-child-first-" in SCENARIO:
                child_done("th-kid", "t-kid", "the kid's result")
            if "-prior-" in SCENARIO:
                root_turn("t-prior")
                if "-tagged-" in SCENARIO:
                    says_in("t-prior", "successful message")
                else:
                    root_says("successful message")
                root_done("t-prior")
            root_turn("t-self")
            answer = "automatic answer" if SCENARIO.endswith("-success") else "discard me"
            if "-tagged-" in SCENARIO:
                says_in("t-self", answer)
            else:
                root_says(answer)
            if "-child-inside-" in SCENARIO:
                child_done("th-kid", "t-kid", "the kid's result")
            if SCENARIO.endswith("-success"):
                root_done("t-self")
                if "-then-fail-" in SCENARIO:
                    root_turn("t-next")
                    fail("automatic failed", "other", turn_id="t-next")
            elif not SCENARIO.endswith("-unfinished"):
                fail("automatic failed", "other", turn_id="t-self")
                if SCENARIO == "held-draft-failed-die":
                    sys.exit(1)
                if SCENARIO.endswith(("-silent", "-updated")):
                    root_turn("t-silent")
                    root_done("t-silent")
            if "-child-first-" not in SCENARIO and "-child-inside-" not in SCENARIO:
                child_done("th-kid", "t-kid", "the kid's result")
            if SCENARIO.endswith("-unfinished"):
                sys.exit(1)
            return
        if SCENARIO in ("held-die", "held-die-failed"):
            child_done("th-a", "t-a", "A's result",
                       status="failed" if SCENARIO.endswith("-failed") else "completed")
            sys.exit(1)
        if (SCENARIO in ("held-done", "held-twice", "held-new-child", "held-again")
                or SCENARIO.startswith("held-self-")):
            child_done("th-kid", "t-kid", "the kid's result")
        elif SCENARIO == "held-ended-first":
            child_done("th-b", "t-b", "B's result")
        elif SCENARIO == "held-check":
            wait_for("checking")
            child_done("th-kid", "t-kid", "the kid's result")
        elif SCENARIO == "held-delayed":
            # The dropped turn's own events once more, late.
            root_turn(turn_id)
            delayed_work(turn_id, 20)
            child_done("th-kid", "t-kid", "the kid's result")
        elif SCENARIO == "held-wakes":
            # The child's end wakes the main thread, which takes its time.
            child_done("th-kid", "t-kid", "the kid's result")
            root_turn("t-self")
            wait_for("checked")
            occupancy("t-self", 145000)
            root_says("noted")
            root_done("t-self")
        elif SCENARIO == "held-wakes-first":
            # The main thread wakes by itself, and the child ends inside that
            # turn, which then completes.
            root_turn("t-self")
            child_done("th-kid", "t-kid", "the kid's result")
            root_says("noted")
            root_done("t-self")
        elif SCENARIO == "held-wakes-stuck":
            root_turn("t-self")  # and never ends
        return
    if SCENARIO == "held-locked-rehold":
        root_turn(turn_id)
        if attempt == 2:
            fail(DROP_MESSAGE, "other", reconnect=True)
            root_turn("t-a")
            fail("automatic failed", "other", turn_id="t-a")
            child_done("th-kid", "t-kid", "the kid's result")
        else:
            root_done(turn_id)
        return
    if SCENARIO.startswith("held-writers-") and attempt > 2:
        root_turn(turn_id)
        root_done(turn_id)
        return
    if SCENARIO.startswith("held-writers-") and attempt == 2:
        # Lowercase starts a writer, uppercase ends it. r is our resend, s a successful sibling.
        request_id, PENDING_START = PENDING_START, None
        for event in SCENARIO.split("-")[-1]:
            name = turn_id if event.lower() == "r" else "t-" + event.lower()
            if event == "p":
                PENDING_START = request_id
                accept(turn_id)
            elif event == "D":
                fail(DROP_MESSAGE, "other", reconnect=True, turn_id=turn_id)
            elif event == "h":
                sys.exit(1)
            elif event in ("k", "K"):
                writer_child_done(event == "K")
            elif event == "T":
                child_turn("th-kid", "t-kid")
            elif event == "U":
                child_turn("th-kid", "")
                note("turn/started", {"turn": {
                    "id": "t-next", "rootTurnId": turn_id, "status": "inProgress"}})
            elif event == "Y":
                child_turn("th-kid", "t-next")
                child_done("th-kid", "t-next", status="failed")
            elif event == "X":
                spawn("th-fake", "th-new", "/root/new", "t-new")
            elif event == "Z":
                child_done("th-new", "t-new", status="failed")
                if "-known-" in SCENARIO:
                    child_done("th-other", "t-other")
            elif event.islower():
                root_turn(name)
            elif event in ("R", "S"):
                root_done(name)
            else:
                fail("automatic failed", "other", turn_id=name)
        return
    if SCENARIO.startswith("held-draft-"):
        early = attempt == 2 and "-early-" in SCENARIO
        if early:
            request_id, PENDING_START = PENDING_START, None
        root_turn(turn_id)
        if attempt == 2 and SCENARIO == "held-draft-network-failed":
            NETWORK_FIXTURE["params"].update(threadId="th-fake", turnId=turn_id)
            out(NETWORK_FIXTURE)
            return
        if attempt == 2 and "-redrop-" in SCENARIO:
            if "-rehold-" in SCENARIO:
                child_turn("th-kid", "t-kid2")
            fail(DROP_MESSAGE, "other", reconnect=True)
            if early:
                PENDING_START = request_id
                accept(turn_id)
            if "-rehold-" in SCENARIO:
                child_done("th-kid", "t-kid2", "child finished")
                sys.exit(1)
        else:
            if "-tagged-" in SCENARIO and SCENARIO.endswith("-replacement"):
                says_in(turn_id, "resend message")
            root_done(turn_id)
            if early:
                PENDING_START = request_id
                accept(turn_id)
        return
    if attempt == 2:
        if SCENARIO == "held-limit-early":
            request_id, PENDING_START = PENDING_START, None
            root_turn(turn_id)
            fail("You've hit your usage limit.", "usageLimitExceeded")
            PENDING_START = request_id
            accept(turn_id)
            return
        if SCENARIO.startswith("held-child-resend-"):
            request_id, PENDING_START = PENDING_START, None
            child_done("th-kid", "t-kid", "the kid's result")
            root_turn("t-self")
            if SCENARIO.endswith("late"):
                PENDING_START = request_id
                accept(turn_id)
            fail("automatic failed", "other", turn_id="t-self")
            if SCENARIO.endswith("pending"):
                PENDING_START = request_id
                accept(turn_id)
            root_turn(turn_id)
            root_done(turn_id)
            return
        if SCENARIO in ("held-always", "held-twice"):
            root_turn(turn_id)
            fail(DROP_MESSAGE, "other", reconnect=True)
            return
        if SCENARIO == "held-again":
            # The main thread gives the finished child another turn, and is
            # dropped again before it answers.
            root_turn(turn_id)
            child_turn("th-kid", "t-kid2")
            fail(DROP_MESSAGE, "other", reconnect=True)
            return
        if SCENARIO == "held-ends-in-dropped":
            root_turn(turn_id)
            child_done("th-kid", "t-kid", "the kid's result")
            fail(DROP_MESSAGE, "other", reconnect=True)
            return
        if SCENARIO == "held-ends-in-resend":
            root_turn(turn_id)
            child_done("th-kid", "t-kid", "the kid's result")
            root_says("## Findings\nwaited for the kid")
            root_done(turn_id)
            return
        if SCENARIO == "held-overdue":
            root_turn(turn_id)  # ends once its child was cut: `on_interrupt`
            return
        if SCENARIO == "held-new-child":
            root_turn(turn_id)
            spawn("th-fake", "th-new", "/root/new", "t-new")
            root_says("## Findings\nwithout the new one")
            root_done(turn_id)
            child_done("th-new", "t-new", "the new one's result")
            return
        if SCENARIO == "held-limit":
            root_turn(turn_id)
            fail("You've hit your usage limit.", "usageLimitExceeded")
            return
        if SCENARIO in ("held-self-between", "held-self-after", "held-self-restored"):
            # Ours ends before or after the reply that names it. The other
            # turn may still be running, or may already have failed.
            request_id, PENDING_START = PENDING_START, None
            if SCENARIO != "held-self-between":
                PENDING_START = request_id
                accept(turn_id)
            root_turn(turn_id)
            says_in(turn_id, "## Findings\nthe resend's own answer")
            root_turn("t-self")
            says_in("t-self", "noted")
            if SCENARIO == "held-self-after":
                note("error", {"threadId": "th-fake", "turnId": "t-self", "willRetry": False,
                               "error": {"message": "not the resend's"}})
                root_done(turn_id)
            elif SCENARIO == "held-self-restored":
                occupancy("t-self", 12000)
                fail("not the resend's", "other", turn_id="t-self")
                occupancy(turn_id, 180000)
                occupancy("t-self", 13000)
                root_done(turn_id)
            else:
                root_done(turn_id)
                PENDING_START = request_id
                accept(turn_id)
            if SCENARIO != "held-self-restored":
                occupancy("t-self", 14000)
                root_done("t-self")
            return
        if SCENARIO.startswith("held-self-"):
            # The main thread has run a turn of its own that the client could
            # not have seen when it asked: it began before the reply.
            request_id, PENDING_START = PENDING_START, None
            if SCENARIO.startswith("held-self-overlap"):
                if "-resend-first-" in SCENARIO:
                    root_turn(turn_id)
                root_turn("t-self")
                says_in("t-self", "noted")
                if "-early-" not in SCENARIO:
                    PENDING_START = request_id
                    accept(turn_id)
                if "-resend-first-" not in SCENARIO:
                    root_turn(turn_id)
                if "-reverse-" in SCENARIO:
                    root_done(turn_id)
                fail("automatic failed", "other", turn_id="t-self")
                if "-reverse-" not in SCENARIO:
                    root_done(turn_id)
                if "-early-" in SCENARIO:
                    PENDING_START = request_id
                    accept(turn_id)
                return
            if SCENARIO in ("held-self-refused", "held-self-silent", "held-self-exit"):
                # ... and ours never comes to be.
                root_turn("t-self")
                root_says("noted")
                root_done("t-self")
                if SCENARIO == "held-self-refused":
                    refuse_start(request_id)
                elif SCENARIO == "held-self-exit":
                    sys.exit(1)
                return
            root_turn("t-self")
            root_says("noted")
            if SCENARIO == "held-self-failed-refused":
                fail("automatic failed", "other", turn_id="t-self")
                refuse_start(request_id)
                return
            if SCENARIO == "held-self-unfinished-file":
                sys.exit(1)
            if SCENARIO == "held-self-done":
                root_done("t-self")
            elif SCENARIO in ("held-self-fail", "held-self-fail-file"):
                fail("You've hit your usage limit.", "usageLimitExceeded")
                root_turn(turn_id)  # ours is announced before the reply too
            PENDING_START = request_id
            accept(turn_id)
            if SCENARIO == "held-self-late":
                root_done("t-self")
            elif SCENARIO in ("held-self-late-fail", "held-self-late-fail-file"):
                fail("You've hit your usage limit.", "usageLimitExceeded", turn_id="t-self")
            root_turn(turn_id)
            if not SCENARIO.endswith("-file"):
                root_says("## Findings\nthe resend's own answer")
            root_done(turn_id)
            return
        if SCENARIO == "held-delayed":
            # Before the reply to `turn/start` and after it.
            old = {"threadId": "th-fake", "turn": {"id": "t-main1", "status": "failed"}}
            for send in (write, out):
                send({"jsonrpc": "2.0", "method": "turn/started", "params": old})
                send({"jsonrpc": "2.0", "method": "turn/completed", "params": old})
                if PENDING_START is not None:
                    accept(turn_id)
            root_turn(turn_id)
            write({"jsonrpc": "2.0", "method": "turn/started", "params": old})
            delayed_work(turn_id, 30)
            delayed_work("t-main1", 10)
            occupancy(turn_id, 180000)
            root_says("## Findings\nthe resend's own answer")
            root_done(turn_id)
            return
    elif SCENARIO in ("held-self-failed-refused", "held-refuse-file", "held-refuse-file-child"):
        root_turn(turn_id)
        root_done(turn_id)
        return
    elif SCENARIO == "held-always":
        root_turn(turn_id)
        fail(DROP_MESSAGE, "other", reconnect=True)
        return
    wrapper_turn()
    if SCENARIO == "held-open" and attempt == 2:
        child_done("th-kid", "t-kid", "the kid's result")
    if SCENARIO == "held-again" and attempt == 3:
        child_done("th-kid", "t-kid2", "a second result")


def held_start_refused(request_id):
    """Whether the resend's `turn/start` on the held server is not taken:
    "held-refuse" rejects it, "held-exit" dies, "held-silent" says nothing. The
    server is given up then, so the third one reaches a fresh process.
    "held-slow-start" takes it late: `on_interrupt`."""
    global PENDING_START
    if turns_asked() != 2:
        return False
    if SCENARIO == "held-exit":
        sys.exit(1)
    if SCENARIO in ("held-refuse", "held-refuse-file", "held-refuse-file-child"):
        if SCENARIO == "held-refuse-file-child":
            child_done("th-kid", "t-kid", "the kid's result")
        refuse_start(request_id)
        return True
    if SCENARIO == "held-slow-start":
        PENDING_START = request_id  # answered once the child is cut
    return SCENARIO in ("held-silent", "held-slow-start")


def on_interrupt(request_id, params):
    global PENDING_START
    late_start, PENDING_START = PENDING_START, None
    interrupt_child(request_id, params)
    if late_start is not None:
        PENDING_START = late_start
        root_turn("t-main2")
        root_says("## Findings\nwithout the kid")
        root_done("t-main2")


def interrupt_child(request_id, params):
    """As the app-server does (bespoke_event_handling.rs): the reply as the
    turn aborts, then its `turn/completed`. "-deaf" never stops; "-late-root"
    lets the never-finished main turn fail the way a service drop does first."""
    out({"jsonrpc": "2.0", "id": request_id, "result": {}})
    if SCENARIO == "sub-agent-deaf":
        return
    if SCENARIO == "sub-agent-late-root":
        fail(DROP_MESSAGE, "other", reconnect=True)
    if SCENARIO == "sub-agent-drain-done":
        # It had just finished on its own: the verdict says completed.
        child_done(params.get("threadId"), params.get("turnId"),
                   "finished just in time")
        return
    note("turn/completed", {"threadId": params.get("threadId"), "turn": {
        "id": params.get("turnId"), "status": "interrupted"}})
    if SCENARIO == "held-overdue":
        root_says("## Findings\nwithout the kid")
        root_done(main_turn_id)


# The main turn the "steer" scenarios keep open for `turn/steer`, "" once it
# has completed (the server's "no active turn").
STEER_TURN = ""


# How each "steer" scenario's first turn names itself: the id in the
# `turn/start` reply ("" = none, as an old server), the id its `turn/started`
# names (None = never sent), and the id the stand-in really runs. Different
# where a test pins which source the client trusts.
STEER_IDS = {
    "steer": ("t-steer", "t-steer", "t-steer"),
    "steer-refuse": ("t-steer", "t-steer", "t-steer"),
    "steer-complete-first": ("t-steer", "t-steer", "t-steer"),
    "steer-slow-reply": ("t-steer", "t-steer", "t-steer"),
    "steer-no-started": ("t-steer", None, "t-steer"),
    "steer-started-only": ("", "t-steer", "t-steer"),
    "steer-mismatch": ("t-steer", None, "t-other"),
}
STEERS_SEEN = 0


def start_steered_turn(request_id):
    """The first turn of a "steer" scenario: accepted and started, then left
    running — the stand-in goes back to reading, as the real server keeps
    reading while a turn runs — until a `turn/steer` ends it (`on_steer`).
    `turn_active` in WORK tells the test the turn is under way."""
    global STEER_TURN
    replied, announced, STEER_TURN = STEER_IDS[SCENARIO]
    out({"jsonrpc": "2.0", "id": request_id, "result": {"turn": {
        **({"id": replied} if replied else {}), "status": "inProgress"}}})
    if announced is not None:
        note("turn/started", {"threadId": "th-fake", "turn": {
            "id": announced, "status": "inProgress"}})
    if SCENARIO in ("steer-no-started", "steer-started-only"):
        occupancy(STEER_TURN, 180000)
    with open(os.path.join(WORK, "turn_active"), "w", encoding="utf-8") as handle:
        handle.write(STEER_TURN)


def end_steered_turn(text):
    global STEER_TURN
    root_says(text)
    root_done(STEER_TURN)
    STEER_TURN = ""


def on_steer(request_id, params):
    """`turn/steer` with the server's refusals (turn_processor.rs, rust-v0.172.0:
    an invalid request naming the reason). An accepted note becomes a
    `userMessage` item carrying its `clientUserMessageId` as `clientId`, and
    the turn's answer quotes it. Per scenario: "-refuse" refuses as a turn
    that ended just before the note, then ends; "-complete-first" ends the
    turn BEFORE replying, then goes silent; "-slow-reply" never answers the
    first note (and does not end), answering the second as usual."""
    global STEERS_SEEN, STEER_TURN
    STEERS_SEEN += 1

    def refuse(message):
        out({"jsonrpc": "2.0", "id": request_id,
             "error": {"code": -32600, "message": message}})

    if SCENARIO == "steer-refuse" or not STEER_TURN:
        refuse("no active turn to steer")
        if STEER_TURN:
            end_steered_turn("## Findings\nended before the note")
        return
    expected = params.get("expectedTurnId")
    if expected != STEER_TURN:
        refuse(f"expected active turn id `{expected}` but found `{STEER_TURN}`")
        # Under the id the client knows: it waits for no other turn's end.
        STEER_TURN = expected
        end_steered_turn("## Findings\nnot steered")
        return
    if SCENARIO == "steer-slow-reply" and STEERS_SEEN == 1:
        return
    text = " ".join(str(part.get("text") or "")
                    for part in params.get("input") or [])
    reply = {"jsonrpc": "2.0", "id": request_id, "result": {"turnId": STEER_TURN}}
    if SCENARIO != "steer-complete-first":
        out(reply)
    note("item/completed", {"threadId": "th-fake", "turnId": STEER_TURN, "item": {
        "type": "userMessage", "clientId": params.get("clientUserMessageId"),
        "content": [{"type": "text", "text": text}]}})
    end_steered_turn("heard: " + text)
    if SCENARIO == "steer-complete-first":
        out(reply)


def run_turn():
    if SCENARIO in ("message-replacement", "message-drop", "message-child",
                    "message-unphased") or SCENARIO.startswith("message-replay"):
        attempt = attempt_number()
        selected = f"t{attempt}"
        root_turn(selected)
        late_child = attempt == 1 and SCENARIO in (
            "message-child", "message-replay-child-limit", "message-replay-child-unphased-limit")
        if late_child:
            spawn("th-fake", "th-kid", "/root/kid", "t-kid")
        if attempt == 2 and SCENARIO == "message-replay-live-accepted":
            fail("turn limit", "usageLimitExceeded")
            return
        if SCENARIO == "message-replay-previous-limit" and attempt == 1:
            says_in(selected, "previous report\n### Not done / open questions\nnone")
        elif attempt == {"message-replay-unphased-limit": 2,
                         "message-replay-child-limit": 2,
                         "message-replay-child-unphased-limit": 2,
                         "message-replay-confirmed-limit": 2,
                         "message-replay-previous-limit": 3}.get(SCENARIO):
            fail("You've hit your usage limit.", "usageLimitExceeded")
            return
        elif SCENARIO in ("message-unphased", "message-replay-unphased-limit",
                          "message-replay-previous-limit", "message-replay-child-unphased-limit"):
            note("item/completed", {"threadId": "th-fake", "turnId": selected, "item": {
                "type": "agentMessage", "text": f"unphased {attempt}\n### Not done / open questions\nnone"}})
        elif SCENARIO == "message-replay-cli":
            if attempt <= 2:
                says_in(selected, f"## Report\n### Done\ncafé {attempt}\n### Not done / open questions\nnone")
        elif attempt == 1 or SCENARIO != "message-replay-silent":
            says_in(selected, "first" if attempt == 1 else "complete café")
        if attempt == 1 and SCENARIO in ("message-drop", "message-replay-drop-open"):
            fail(DROP_MESSAGE, "other", reconnect=True)
            return
        root_done(selected)
        if late_child:
            child_done("th-kid", "t-kid", "the kid's result")
        return
    if SCENARIO == "child-usage-collision":
        first = attempt_number() == 1
        selected = "t1" if first else "t2"
        accept(selected)
        root_turn(selected)
        edit = {"type": "fileChange", "id": "same", "changes": [{"path": "a.py"}]}
        if first:
            kid = {"id": "kid", "rootTurnId": selected}
            note("item/completed", {"turn": kid, "item": edit})
            note("turn/completed", {"turn": dict(kid, status="completed")})
            says_in(selected, "first part")
        else:
            def bill(thread, total):
                note("thread/tokenUsage/updated", {"threadId": thread, "turnId": "kid",
                     "tokenUsage": {"total": {"inputTokens": total}}})

            bill("a", 100)
            child_turn("b", "kid")
            bill("b", 40)
            bill("a", 10)
            bill("b", 7)
            note("item/completed", {"threadId": "a", "turnId": "kid", "item": edit})
            for _ in range(2):
                note("item/completed", {"threadId": "b", "turnId": "kid",
                     "item": dict(edit, changes=[{"path": "b.py"}])})
            child_done("b", "kid")
            says_in(selected, "selected answer")
        root_done(selected)
        return
    if SCENARIO in ("sibling-open", "sibling-expect", "child-open"):
        if SCENARIO == "sibling-expect" and attempt_number() == 1:
            root_turn("t1")
            says_in("t1", "first part")
            root_done("t1")
            return
        selected = "t2" if SCENARIO == "sibling-expect" else "t1"
        accept(selected)
        root_turn(selected)
        says_in(selected, "selected answer")
        if SCENARIO != "child-open":
            root_turn("t-self")
        else:
            spawn("th-fake", "th-kid", "/root/kid", "t-kid")
        root_done(selected)
        if SCENARIO == "child-open":
            child_says("th-kid", "unfinished")
            return
        spawn("th-fake", "th-kid", "/root/kid", "t-kid")
        says_in("t-self", "unfinished")
        return
    if SCENARIO == "split-finals":
        root_turn("t1")
        item({"type": "agentMessage", "text": "legacy draft"})
        root_says("## Coverage\nfirst")
        child_says("th-child", "child answer")
        note("item/completed", {"threadId": "th-fake", "turnId": "old", "item": {
            "type": "agentMessage", "phase": "final_answer", "text": "stale"}})
        root_says("## Findings\nsecond")
        root_says("## Coverage\nfirst")
        item({"type": "agentMessage", "text": "unphased tail"})
        item({"type": "agentMessage", "phase": "commentary", "text": "progress"})
        root_done("t1")
        return
    if SCENARIO in ("loop-turn", "id-clash"):
        # The loop's provider stream reads only notifications that name its
        # turn (`wire.codex_app_in_turn`), as the real server's all do.
        scoped = {"threadId": "th-fake", "turnId": "t1"}
        note("item/completed", {**scoped, "item": {
            "id": "m1", "type": "agentMessage", "text": "fake answer"}})
        note("turn/completed", {"threadId": "th-fake", "turn": {
            "id": "t1", "status": "completed"}})
        return
    if SCENARIO in LIVE_CHILD_SCENARIOS:
        live_child_turn()
        return
    if SCENARIO.startswith("held-"):
        held_child_turn()
        return
    if SCENARIO.startswith("report-"):
        attempt = attempt_number()
        report = os.environ["FAKE_REPORT_PATH"]
        message = "## Report\n### Not done / open questions\nnone"
        text = "## Report\n### Done\nEdited café.\n### Not done / open questions\nnone\n"
        write = True
        if SCENARIO == "report-empty":
            text = " \n"
        elif SCENARIO == "report-directory":
            os.makedirs(report, exist_ok=True)
            write = False
        elif SCENARIO == "report-same":
            text = message
        elif SCENARIO == "report-newline":
            text = message + "\n"
        elif SCENARIO == "report-absent":
            write = False
        elif SCENARIO == "report-stale":
            write = attempt == 1
        elif SCENARIO in ("report-partial", "report-fallback", "report-failed",
                          "report-silent", "report-file-only", "report-repeat",
                          "report-fallback-then-fail", "report-fallback-then-replace") and attempt == 1:
            text = "## Report\n### Done\nEdited café."
        elif SCENARIO == "report-repeat":
            write = False
            message = "## Report\n### Done\nEdited café."
        elif SCENARIO in ("report-silent", "report-file-only"):
            message = ""
            write = SCENARIO == "report-file-only"
            text = "## Report\n### Done\nEdited café."
        elif SCENARIO == "report-fallback-then-replace":
            write = attempt > 2
            if write:
                message = ""
                text = "## Report\n### Done\nReplaced.\n### Not done\nnone"
        elif SCENARIO in ("report-fallback", "report-failed",
                          "report-fallback-then-fail"):
            write = False
        elif SCENARIO == "report-gate-regress" and attempt == 2:
            # The gate follow-up replaces a complete report with one word.
            text = "fixed"
        elif SCENARIO == "report-missing" and attempt == 1:
            write = False
            message = "Finished editing."
        elif SCENARIO == "report-retry" and attempt > 1:
            write = False
        if write:
            encoding = {"report-utf8-bom": "utf-8-sig",
                        "report-utf16": "utf-16",
                        "report-cp1252": "cp1252"}.get(SCENARIO, "utf-8")
            with open(report, "w", encoding=encoding, newline="") as handle:
                handle.write(text)
        if SCENARIO == "report-retry" and attempt == 1:
            fail(DROP_MESSAGE, "other", reconnect=True)
            return
        if SCENARIO == "report-failed" and attempt > 1:
            fail("You've hit your usage limit.", "usageLimitExceeded")
            return
        if SCENARIO != "report-legacy-only":
            item({"type": "agentMessage", "text": message})
        # "-then-fail": the third (gate follow-up) turn says something and
        # then fails, so its partial message must not take the kept answer's
        # provenance with it.
        if SCENARIO == "report-terminal-failure" or (
                SCENARIO == "report-fallback-then-fail" and attempt > 2):
            fail("You've hit your usage limit.", "usageLimitExceeded")
            return
        note("turn/completed", {"turn": {"status": "completed"}})
        return
    if SCENARIO in ("sub-agent-follow-up", "sub-agent-retry"):
        # The split review's main answer is short of its Coverage, or the
        # service drops the main thread after the child is done; the next
        # attempt on the same thread runs no child, and the thread's own
        # cumulative total grows past the first attempt's 501 566.
        if attempt_number() == 1:
            sub_agent_turn("## Findings\n1. server half",
                           drop=SCENARIO == "sub-agent-retry")
            return
        root_turn("t-main2")
        note("thread/tokenUsage/updated", {
            "threadId": "th-fake", "turnId": "t-main2", "tokenUsage": {
                "total": {"inputTokens": 560000, "cachedInputTokens": 480000,
                          "outputTokens": 2500},
                "last": {"totalTokens": 81000}, "modelContextWindow": 258400}})
        note("item/completed", {"threadId": "th-fake", "item": {
            "type": "agentMessage", "text": "## Coverage\nall of them"}})
        note("turn/completed", {"threadId": "th-fake", "turn": {
            "id": "t-main2", "rootTurnId": "t-main2", "status": "completed"}})
        return
    if SCENARIO == "sub-agent":
        sub_agent_turn("## Findings\n1. server half\n## Coverage\nall of them")
        return
    if SCENARIO == "die":
        accept("t1")
        sys.exit(1)  # mid-turn death: the client must see EOF, not a stall
    if SCENARIO == "network-live-child":
        if attempt_number() > 1:
            wrapper_turn()
            return
        # A child runs when the main thread's network is lost for good.
        root_turn("t-main1")
        spawn("th-fake", "th-kid", "/root/kid", "t-kid")
        child_edit("th-kid", "kid.py")
        NETWORK_FIXTURE["params"]["threadId"] = "th-fake"
        out({**NETWORK_FIXTURE, "emittedAtMs": NETWORK_TIMES[0]})
        for elapsed in (367000, 467000):  # as in "network-stale"
            out({"method": "thread/tokenUsage/updated", "params": {},
                 "emittedAtMs": NETWORK_TIMES[0] + elapsed})
        return
    if SCENARIO.startswith("network-"):
        attempt = attempt_number()
        if SCENARIO in ("network-child-stale", "network-child-heartbeats"):
            if attempt == 1:
                origin = NETWORK_TIMES[0]
                out({"method": "item/started", "params": {"threadId": "th-fake"},
                     "emittedAtMs": origin})
                NETWORK_FIXTURE["params"]["threadId"] = "th-child"
                for elapsed in range(10, 8000, 60):
                    if elapsed == 10 or SCENARIO == "network-child-heartbeats":
                        out({**NETWORK_FIXTURE, "emittedAtMs": origin + elapsed * 1000})
                    out({"method": "item/started", "params": {"threadId": "th-fake"},
                         "emittedAtMs": origin + elapsed * 1000})
            root_says("main kept working")
            root_done("t1")
            return
        if SCENARIO == "network-rev-d":
            # rev-d emittedAtMs: 1792073187371, 1792073370156,
            # then first progress at 1792073447873 (2026-10-15).
            origin = NETWORK_TIMES[0]
            out({"method": "thread/tokenUsage/updated", "params": {},
                 "emittedAtMs": origin})
            for elapsed in (187371, 370156):
                NETWORK_FIXTURE["params"]["threadId"] = "th-fake"
                out({**NETWORK_FIXTURE, "emittedAtMs": origin + elapsed})
            out({"method": "item/started", "params": {"threadId": "th-fake"},
                 "emittedAtMs": origin + 447873})
            root_says("recovered without a resend")
            root_done("t1")
            return
        if SCENARIO == "network-complete-at-ceiling":
            NETWORK_FIXTURE["params"]["threadId"] = "th-fake"
            out(NETWORK_FIXTURE)
            # Final message and completion are delivered at the ceiling.
            out({"method": "item/completed", "emittedAtMs": NETWORK_TIMES[0] + 100000,
                 "params": {"threadId": "th-fake", "item": {
                     "type": "agentMessage", "text": "complete answer"}}})
            root_done("t1")
            return
        if attempt == 1 or SCENARIO == "network-ceiling-across-retries":
            event = NETWORK_FIXTURE
            event["params"]["threadId"] = (
                "th-child" if SCENARIO == "network-child-only" else "th-fake")
            if SCENARIO == "network-429":
                event["params"]["error"]["codexErrorInfo"] = "rateLimitExceeded"
            elif SCENARIO == "network-stream-drop":
                event["params"]["error"]["message"] = "Reconnecting... 5/5"
            for stamp in NETWORK_TIMES:
                event["emittedAtMs"] = stamp
                out(event)
                if SCENARIO == "network-child-only":
                    # Main-thread progress does not recover the child's stream.
                    note("item/started", {"threadId": "th-fake"})
                if SCENARIO in ("network-stale", "network-stale-opener", "network-ceiling-across-retries"):
                    # Staleness alone leaves work time; only the second tick
                    # exhausts the 100 s work budget plus credited silence.
                    out({"method": "thread/tokenUsage/updated", "params": {},
                         "emittedAtMs": stamp + 367000})
                    out({"method": "thread/tokenUsage/updated", "params": {},
                         "emittedAtMs": stamp + 467000})
                    return
            if SCENARIO == "network-child-only":
                note("turn/completed", {"threadId": "th-child",
                                        "turn": {"status": "completed"}})
        item({"type": "agentMessage", "text": "network recovered"})
        note("turn/completed", {"turn": {"status": "completed"}})
        return
    if SCENARIO in ("drop-once", "drop-always", "refuse", "drop-then-refuse"):
        attempt = attempt_number()
        root_turn(f"t{attempt}")
        if SCENARIO == "refuse" or (SCENARIO == "drop-then-refuse" and attempt > 1):
            fail("You've hit your usage limit.", "usageLimitExceeded")
            return
        if SCENARIO == "drop-always" or attempt == 1:
            # Work done before the stream died: the summary must keep it.
            item({"type": "commandExecution", "command": "git diff --stat",
                  "exitCode": 0})
            item({"type": "fileChange", "changes": [
                {"path": "half.py", "kind": {"type": "update"}}]})
            usage(400578, 354560, 2869, 60754)
            fail(DROP_MESSAGE, "other", reconnect=True)
            return
        item({"type": "agentMessage", "text": "picked up after the drop"})
        usage(467645, 415232, 3075, 67273)
        note("turn/completed", {"turn": {"status": "completed"}})
        return
    if SCENARIO in ("partial", "partial-twice", "partial-twice-then-refuse",
                    "partial-then-silent"):
        # A reviewer that answers one of the questions and stops; asked again
        # on the same thread it adds the rest without repeating itself — or,
        # "partial-twice", adds more findings and still no Coverage; the
        # "-then-refuse" form then fails the third (gate follow-up) turn;
        # "partial-then-silent" completes the follow-up with no message.
        attempt = attempt_number()
        if SCENARIO == "partial-then-silent" and attempt > 1:
            note("turn/completed", {"turn": {"status": "completed"}})
            return
        if SCENARIO == "partial-twice-then-refuse" and attempt > 2:
            fail("You've hit your usage limit.", "usageLimitExceeded")
            return
        if attempt == 1:
            item({"type": "commandExecution", "command": "git show a",
                  "exitCode": 0})
            item({"type": "agentMessage", "text": "## Findings\n1. one thing"})
        else:
            item({"type": "commandExecution", "command": "git show b",
                  "exitCode": 0})
            item({"type": "agentMessage", "text": "## Coverage\nall of them"
                  if SCENARIO == "partial" else "2. another thing"})
        note("turn/completed", {"turn": {"status": "completed"}})
        return
    if SCENARIO == "approvals":
        ask(9001, "item/permissions/requestApproval", {"itemId": "i1"})
        ask(9002, "item/commandExecution/requestApproval", {"itemId": "i2"})
        ask(9003, "execCommandApproval", {"callId": "c1"})
        ask(9004, "totally/unknown/request", {})
        ask(9005, "item/fileChange/requestApproval", {"itemId": "i9"})
        item({"type": "agentMessage", "text": "approvals handled"})
    elif SCENARIO == "file-approvals":
        # An edit that failed inside the sandbox, asked to be retried outside
        # it: the request names the item, its `item/started` names the files.
        def change(item_id, *paths, move=None):
            note("item/started", {"item": {
                "type": "fileChange", "id": item_id, "changes": [
                    {"path": path, "kind": {"type": "update", "move_path": move}}
                    for path in paths]}})

        def retry(request_id, item_id):
            ask(request_id, "item/fileChange/requestApproval",
                {"itemId": item_id, "threadId": "th-fake",
                 "reason": "command failed; retry without sandbox?"})

        inside = os.path.join(WORK, "src", "a.py")
        outside = os.path.join(os.path.dirname(WORK), "elsewhere.py")
        change("f1", inside)
        retry(9201, "f1")
        change("f2", inside, outside)
        retry(9202, "f2")
        item({"type": "fileChange", "id": "f2", "status": "declined",
              "changes": [{"path": outside, "kind": {"type": "update"}}]})
        change("f3", os.path.join(WORK, ".git", "config"))
        retry(9203, "f3")
        # Two files under the host's protected paths, named by the test
        # (`FAKE_PROTECTED_EDITS`, a JSON list of two relative paths).
        protected = json.loads(os.environ.get(
            "FAKE_PROTECTED_EDITS", '["vault/note.md", "vault/0001.md"]'))
        change("f4", os.path.join(WORK, *protected[0].split("/")))
        retry(9204, "f4")
        change("f5", os.path.join(WORK, *protected[1].split("/")))
        retry(9205, "f5")
        retry(9206, "never-started")
        change("f7", inside, move=outside)
        retry(9207, "f7")
        change("f8", os.path.join(os.environ["FAKE_SCRATCH"], "m.txt"))
        retry(9208, "f8")
        # A session-wide root, on a seen item and on one never started.
        change("f9", inside)
        ask(9209, "item/fileChange/requestApproval",
            {"itemId": "f9", "threadId": "th-fake", "grantRoot": WORK})
        ask(9210, "item/fileChange/requestApproval",
            {"itemId": "ghost", "threadId": "th-fake", "grantRoot": WORK})
        item({"type": "agentMessage", "text": "file approvals handled"})
    elif SCENARIO == "escalate":
        ask(9101, "item/commandExecution/requestApproval",
            {"itemId": "i3", "command": "npm test", "cwd": WORK})
        ask(9102, "item/commandExecution/requestApproval",
            {"itemId": "i4", "command": "rm -rf /", "cwd": WORK})
        ask(9103, "item/commandExecution/requestApproval",
            {"itemId": "i5", "command": "npm test",
             "cwd": os.path.dirname(WORK)})
        ask(9104, "item/commandExecution/requestApproval",
            {"itemId": "i6", "command": "npm test", "cwd": WORK,
             "kind": "writeStdin"})
        ask(9105, "item/commandExecution/requestApproval",
            {"itemId": "i7", "cwd": WORK, "command":
             '"C:\\\\WINDOWS\\\\System32\\\\WindowsPowerShell\\\\v1.0\\\\'
             'powershell.exe" -Command \'npm run typecheck\''})
        ask(9106, "item/commandExecution/requestApproval",
            {"itemId": "i8", "cwd": WORK, "command":
             '"C:\\\\WINDOWS\\\\System32\\\\WindowsPowerShell\\\\v1.0\\\\'
             'powershell.exe" -Command \'node -e "console.log(1)"\''})
        item({"type": "agentMessage", "text": "escalation handled"})
    elif SCENARIO == "commit":
        # A worker in a pool slot commits its own work through the commit
        # broker of the bridge's checkout (its path: FAKE_COMMIT_BROKER; this
        # file runs from a copy in the test's directory).
        slot = os.environ["FAKE_SLOT"]
        approval_store = json.loads(os.environ["CODEX_COMMIT_APPROVAL_STORE"])
        assert approval_store["workspace"] == slot
        assert os.path.isdir(approval_store["directory"])
        assert json.loads(os.environ["LLM_AGENTS_COMMIT_BROKER"])["git"]
        # The interpreter word the briefing names (`command_brokers.launch_word`).
        python = os.environ.get("FAKE_BROKER_PYTHON", "python")
        run = f"{python} -I {os.environ['FAKE_COMMIT_BROKER']}"
        message = os.path.join(os.environ["FAKE_SCRATCH"], "msg.txt")
        elsewhere = os.path.join(os.path.dirname(WORK), "elsewhere", "msg.txt")
        wrap = ('"C:\\\\WINDOWS\\\\System32\\\\WindowsPowerShell\\\\v1.0\\\\'
                'powershell.exe" -Command \'{}\'')
        for request_id, words in (
                (9301, f"{run} -F {message} src/a.ts"),
                (9302, f"{run} -F {message} ."),
                (9303, f"{run} -F {elsewhere} src/a.ts"),
                (9304, f"{run} --amend -F {message} src/a.ts")):
            ask(request_id, "item/commandExecution/requestApproval",
                {"itemId": f"c{request_id}", "cwd": slot,
                 "command": wrap.format(words)})
        item({"type": "agentMessage", "text": "commit handled"})
    elif SCENARIO == "rate-limits":
        # The account's weekly figure, the shape of `.codex-agents/fix-a`
        # line 31: repeated unchanged, then changed, then a report with only
        # a five-hour window (no weekly figure at all).
        for window, used in ((10080, 82.5), (10080, 82.5), (10080, 90), (300, 5)):
            note("account/rateLimits/updated", {"rateLimits": {
                "limitId": "codex", "primary": {
                    "usedPercent": used, "windowDurationMins": window,
                    "resetsAt": 1794568554}, "secondary": None}})
        item({"type": "agentMessage", "text": "fake answer"})
    elif SCENARIO == "silent":
        pass
    elif SCENARIO == "callback":
        seen = arrives(os.path.join(WORK, "thread_seen"))
        item({"type": "agentMessage",
              "text": "callback:" + ("yes" if seen else "no")})
    else:
        item({"type": "commandExecution", "command": "git status",
              "exitCode": 0})
        item({"type": "fileChange", "changes": [
            {"path": "a.py", "kind": {"type": "update"}},
            {"path": "b.py", "kind": {"type": "add"}}]})
        item({"type": "agentMessage", "text": "fake answer"})
        note("thread/tokenUsage/updated", {"tokenUsage": {"total": {
            "inputTokens": 120, "cachedInputTokens": 20, "outputTokens": 8}}})
    note("turn/completed", {"turn": {"status": "completed"}})


def main():
    global TURN_TEXT, PENDING_START
    while True:
        msg = read()
        if msg is None:
            return
        method = msg.get("method")
        request_id = msg.get("id")
        if method == "initialize":
            if SCENARIO == "mute-initialize":
                continue  # a CLI that starts and never answers
            out({"jsonrpc": "2.0", "id": request_id,
                 "result": {"userAgent": "fake-app-server"}})
        elif method in ("thread/start", "thread/resume"):
            if method == "thread/resume" and SCENARIO == "network-stale-opener":
                opener_overload()
            if SCENARIO.startswith("message-replay") and method == "thread/resume":
                if SCENARIO in ("message-replay-old-loose", "message-replay-old-limit",
                                "message-replay-old-unnamed", "message-replay-retired",
                                "message-replay-retired-limit"):
                    old_id = "" if SCENARIO == "message-replay-old-unnamed" else "t-old"
                    root_turn(old_id)
                    if SCENARIO.startswith("message-replay-retired"):
                        # A child finishing the same ID cannot end the main replay.
                        child_turn("th-child", old_id)
                        child_done("th-child", old_id)
                    note("error", {"threadId": "th-fake", "willRetry": False,
                                   "error": {"message": "old overload",
                                             "codexErrorInfo": "serverOverloaded"}})
                    note("turn/completed", {"threadId": "th-fake", "turn": {
                        "id": old_id, "status": "failed"}})
                elif SCENARIO in ("message-replay-failed", "message-replay-mixed"):
                    root_turn("t-old")
                    fail("old disconnect", "responseStreamDisconnected", turn_id="t-old")
                elif SCENARIO == "message-replay-unfinished":
                    root_turn("t-old")
                elif SCENARIO not in ("message-replay-live-only", "message-replay-start-drop",
                                      "message-replay-start-empty"):
                    root_turn("t1")
                    says_in("t1", "first")
                    root_done("t1")
                if SCENARIO.startswith("message-replay-retired"):
                    opener_overload()
                if SCENARIO in ("message-replay-limit", "message-replay-old-limit",
                                "message-replay-retired-limit"):
                    note("error", {"threadId": "th-fake", "willRetry": False,
                                   "error": {"message": "live limit",
                                             "codexErrorInfo": "usageLimitExceeded"}})
                    refuse_start(request_id)
                    continue
                if SCENARIO in ("message-replay-live-only", "message-replay-mixed",
                                "message-replay-unfinished", "message-replay-drop-open"):
                    opener_overload()
                if SCENARIO in ("message-replay-live-refused", "message-replay-live-accepted"):
                    opener_overload(disconnect=False)
                if SCENARIO in ("message-replay-resume-refused", "message-replay-failed",
                                "message-replay-old-loose", "message-replay-old-unnamed",
                                "message-replay-retired"):
                    refuse_start(request_id)
                    continue
            if SCENARIO == "held-die" and method == "thread/resume":
                # The request names the parent before either server confirmation.
                replay_child_work()
            if SCENARIO == "id-clash":
                # A request of the server's own, numbered by ITS counter,
                # that happens to carry the id the client awaits; asked
                # without waiting, as a client may leave it unanswered.
                out({"jsonrpc": "2.0", "id": request_id,
                     "method": "item/tool/requestUserInput", "params": {}})
            note("thread/started", {"thread": {"id": "th-fake"}})
            if method == "thread/start" and SCENARIO in (
                    "message-replay-start-drop", "message-replay-start-refused", "message-replay-name-closed"):
                opener_overload(disconnect=SCENARIO == "message-replay-start-drop")
            if ((method == "thread/start" and SCENARIO == "message-replay-start-empty") or
                    (method == "thread/resume" and SCENARIO == "message-replay-resume-empty")):
                if opener_overload(disconnect=False):
                    out({"jsonrpc": "2.0", "id": request_id, "result": {"thread": {}}})
                    continue
            out({"jsonrpc": "2.0", "id": request_id,
                 "result": {"thread": {"id": "th-fake"}}})
        elif method == "thread/name/set":
            if SCENARIO == "message-replay-name-closed":
                sys.exit(1)
            out({"jsonrpc": "2.0", "id": request_id, "result": {}})
            if SCENARIO == "deaf":
                time.sleep(60)  # alive, and reads nothing more
                sys.exit(1)
        elif method == "turn/start":
            if (SCENARIO == "message-replay-start-refused" or
                    SCENARIO in ("message-replay-refused", "message-replay-live-refused")
                    and turns_asked() == 2):
                refuse_start(request_id)
                continue
            # Whether each extra writable root exists AT THIS MOMENT — the
            # agent starts writing right after this reply, so a root created
            # later is one it could not use.
            if SCENARIO == "sub-agent-done-reject" and os.path.exists(
                    os.path.join(WORK, "attempts.txt")):
                # The turn about the children is refused outright (as an
                # input over Codex's size limit is).
                with open(os.path.join(WORK, "rejected.txt"), "w") as handle:
                    handle.write("1")
                out({"jsonrpc": "2.0", "id": request_id, "error": {
                    "code": -32600, "message": "input too large"}})
                continue
            policy = (msg.get("params") or {}).get("sandboxPolicy") or {}
            roots = policy.get("writableRoots") or []
            with open(os.path.join(WORK, "roots_at_turn_start.json"), "w",
                      encoding="utf-8") as handle:
                json.dump({root: os.path.isdir(root) for root in roots}, handle)
            TURN_TEXT = " ".join(str(part.get("text") or "") for part in
                                 (msg.get("params") or {}).get("input") or [])
            if SCENARIO.startswith("steer") and attempt_number() == 1:
                start_steered_turn(request_id)
                continue
            if SCENARIO in ("start-reply-withheld", "start-reply-lost"):
                # The turn runs and completes; its reply never comes, or the
                # server dies first.
                root_turn("t1")
                root_says("done before the reply")
                root_done("t1")
                if SCENARIO == "start-reply-lost":
                    sys.exit(1)
                continue
            if SCENARIO == "early-final":
                attempt = attempt_number()
                old, current = f"t{attempt - 1}", f"t{attempt}"
                note("item/completed", {"threadId": "th-fake", "turnId": old,
                     "item": {"type": "agentMessage", "phase": "final_answer",
                              "text": "## Coverage\nstale"}})
                root_done(old)
                stale_error = {"threadId": "th-fake", "turnId": old,
                               "willRetry": False, "error": {"message": "stale"}}
                note("error", stale_error)
                out({"jsonrpc": "2.0", "id": request_id,
                     "result": {"turn": {"id": current}}})
                note("error", stale_error)
                note("item/completed", {"threadId": "th-fake", "turnId": current,
                     "item": {"type": "agentMessage", "phase": "final_answer",
                              "text": f"answer {attempt}"}})
                root_done(current)
                continue
            if held_start_refused(request_id):
                continue
            PENDING_START = request_id
            run_turn()
            if PENDING_START is not None:
                accept("t1")
        elif method == "turn/interrupt":
            on_interrupt(request_id, msg.get("params") or {})
        elif method == "turn/steer":
            on_steer(request_id, msg.get("params") or {})
        elif request_id is not None:
            out({"jsonrpc": "2.0", "id": request_id, "result": {}})


main()
