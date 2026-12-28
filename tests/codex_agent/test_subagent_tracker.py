"""Sub-agent result transitions, answer rendering and accounting without a server."""

import dataclasses

import pytest

from llm_agents.codex import cli, subagent_report, subagents
from llm_agents.codex.turn import TurnOutcome


@pytest.mark.parametrize("started", ["old", "new", "other"])
def test_spawned_child_binds_tagged_answer_before_turn_start(started):
    tracker = subagents.SubAgentTracker()
    tracker.on_record({"type": "subAgentActivity", "kind": "started",
                       "agentThreadId": "one"})
    for tag in ("old", "new"):
        tracker.on_item("one", tag, {"type": "agentMessage", "phase": "final_answer",
                                     "text": tag + " answer"})
    tracker.on_turn_started("one", started)
    if started != "old":
        tracker.on_turn_completed("one", {"id": "old", "status": "failed"})
        assert tracker.open_threads() == {"one": started}
    tracker.on_turn_completed("one", {"id": started})
    assert tracker.fates()[0].answer == ("" if started == "other" else started + " answer")


@pytest.mark.parametrize("completed", [True, False])
def test_child_finals_are_local_to_one_thread_and_turn(completed):
    tracker = subagents.SubAgentTracker()
    final = {"type": "agentMessage", "phase": "final_answer", "text": "old"}
    tracker.on_turn_started("one", "old")
    tracker.on_item("one", "old", final)
    if completed:
        tracker.on_turn_completed("one", {"id": "old"})
    tracker.on_turn_started("one", "new")
    tracker.on_turn_started("two", "other")
    tracker.on_item("two", "other", dict(final, text="independent"))
    tracker.on_item("one", "old", final)
    tracker.on_item("one", "new", {"type": "agentMessage", "text": "draft"})
    tracker.on_turn_completed("one", {"id": "new", "items": [
        {"type": "agentMessage", "text": "replacement"},
        {"type": "agentMessage", "text": "  "}]})
    tracker.on_turn_completed("two", {"id": "other"})
    # A completed turn's result is owed on its own, whatever the next one says.
    assert [f.answer for f in tracker.fates()] == (
        ["old"] * completed + ["replacement", "independent"])


def _says(text):
    return {"items": [{"type": "agentMessage", "phase": "final_answer", "text": text}]}


def _ended(tracker, turn_id, text, status="completed"):
    tracker.on_turn_completed("kid", {"id": turn_id, "status": status, **_says(text)})


def _cut_kid():
    """A child written off with no verdict, its cut still owed."""
    tracker = subagents.SubAgentTracker()
    tracker.main_started()
    tracker.on_turn_started("kid", "t-1")
    tracker.main_completed()
    tracker.interrupt_open(10.0)
    tracker.write_off(10.0)
    return tracker


def _main_turn(tracker, answers=True):
    tracker.main_started()
    tracker.main_completed()
    if answers:
        tracker.main_answered()


def test_a_partial_text_after_the_write_off_survives_a_dropped_resend():
    """The verdict brought the findings while the resend that told of the cut
    ran; they were discarded because the cut was in that prompt, and then the
    resend was dropped."""
    tracker = _cut_kid()
    assert "(no message)" in tracker.retry_prompt("", "w", 0.0).text
    tracker.main_started()
    _ended(tracker, "t-1", "late findings", "interrupted")
    tracker.main_completed()
    prompt = tracker.retry_prompt("", "w", 0.0)
    assert prompt.cut == ["?"] and "late findings" in prompt.text
    assert "you were told of this" not in prompt.text  # by a dropped turn


@pytest.mark.parametrize("restarted", [False, True])
@pytest.mark.parametrize("tag", ["t-1", ""])
def test_a_message_after_the_write_off_is_quoted_without_a_verdict(restarted, tag):
    """A final message with no completion after it: the text was the one at the
    write-off. A prompt already sent is still taken for what it said."""
    tracker = _cut_kid()
    if restarted:
        tracker.on_turn_started("kid", "t-2")
        tag = "t-1"  # an untagged message would be the running turn's
    tracker.on_item("kid", tag, _says("first part")["items"][0])
    assert "first part" in tracker.retry_prompt("", "w", 0.0).text
    tracker.on_item("kid", tag, _says("second part")["items"][0])
    _main_turn(tracker)
    assert "second part" in tracker.turn_prompt("", "w").text
    assert tracker.fates()[0].answer == "first part\n\nsecond part"
    if restarted:
        _ended(tracker, "t-2", "its own")
        assert tracker.fates()[-1].answer == "its own"


@pytest.mark.parametrize("restarted", [False, True])
def test_a_child_that_completes_after_its_write_off_is_finished(restarted):
    """Its verdict came between the write-off and the prompt, which still said
    "interrupted" and asked for the work to be done again."""
    tracker = _cut_kid()
    if restarted:
        tracker.on_turn_started("kid", "t-2")
    _ended(tracker, "t-1", "done after all")
    prompt = tracker.retry_prompt("", "w", 0.0)
    assert (prompt.finished, prompt.cut) == (["?"], [])
    assert "### Finished: ?" in prompt.text and "done after all" in prompt.text
    assert "### Interrupted" not in prompt.text


@pytest.mark.parametrize("status, words, owed", [
    ("completed", "", True),
    ("completed", "its words", True),
    ("interrupted", "its words", True),
    ("interrupted", "", False),
])
def test_a_verdict_after_the_cut_was_told_is_owed_only_if_it_changes_it(
        status, words, owed):
    """The prompt in flight tells of the cut, with no message. What the child's
    verdict adds is owed: that it completed, or words the prompt did not have —
    those of an interrupted one without asking for its restart again. A bare
    confirmation of the cut adds nothing."""
    tracker = _cut_kid()
    assert tracker.retry_prompt("", "w", 0.0).cut == ["?"]
    tracker.main_started()
    tracker.main_completed()
    _ended(tracker, "t-1", words, status)
    tracker.main_answered()
    assert [(fate.told, fate.answer) for fate in tracker.fates()] == [
        (status == "interrupted", words)]
    if words and status == "interrupted":
        block = subagent_report.render_block(tracker.fates(), "", "w")
        assert "which the main thread was not sent:\n  > its words" in block
    prompt = tracker.turn_prompt("", "w")
    assert (prompt is not None) == owed
    if owed:
        assert prompt.kind == subagents.DONE_TURN and words in prompt.text
        assert ("you were told of this" in prompt.text) == (status == "interrupted")
        _main_turn(tracker)
        assert tracker.turn_prompt("", "w") is None
        assert [(fate.told, fate.answer) for fate in tracker.fates()] == [(True, "")]


def test_only_the_results_a_prompt_carried_are_told_when_it_is_answered():
    """The child got another turn and ended it while the prompt with its first
    result was being answered: the second result was marked as told too."""
    tracker = subagents.SubAgentTracker()
    tracker.on_turn_started("kid", "t-1")
    _ended(tracker, "t-1", "first result")
    assert "first result" in tracker.retry_prompt("", "w", 0.0).text
    tracker.main_started()
    tracker.on_turn_started("kid", "t-2")
    tracker.main_completed()
    _ended(tracker, "t-2", "second result")  # before the answer is judged
    tracker.main_answered()
    text = tracker.turn_prompt("", "w").text
    assert "second result" in text and "first result" not in text
    assert [(fate.told, fate.answer) for fate in tracker.fates()] == [
        (False, "second result")]


def test_a_result_is_owed_whatever_its_child_does_next():
    """Nobody was told of the first turn's result; the child is running again,
    which the prompt says, and then cut. The caller gets both."""
    tracker = subagents.SubAgentTracker()
    tracker.on_turn_started("kid", "t-1")
    _ended(tracker, "t-1", "first result")
    tracker.on_turn_started("kid", "t-2")
    text = tracker.retry_prompt("", "w", 0.0).text
    assert "### Finished: ? (it was given another turn since)" in text
    assert "first result" in text and "still running: ?" in text
    tracker.interrupt_open(10.0)
    tracker.write_off(10.0)
    assert [(fate.state, fate.told, fate.answer) for fate in tracker.fates()] == [
        ("finished", False, "first result"), ("cut", False, "")]


def test_a_prompt_quotes_the_children_in_the_order_they_ended():
    tracker = subagents.SubAgentTracker()
    tracker.main_started()
    for kid in ("first", "second"):
        tracker.on_turn_started(kid, f"t-{kid}")
    for kid in ("second", "first"):
        tracker.on_turn_completed(kid, {
            "id": f"t-{kid}", "status": "completed", **_says(f"from the {kid}")})
    tracker.main_completed()
    text = tracker.retry_prompt("", "w", 0.0).text
    assert 0 < text.index("from the second") < text.index("from the first")


@pytest.mark.parametrize("answers", [True, False])
@pytest.mark.parametrize("told", [True, False])
def test_a_cut_the_answered_main_turn_restarted_is_dealt_with(answers, told):
    """The child was cut inside the main turn, which gave it another turn,
    waited and answered: it was asked to restart it once more, and the caller
    was told of a cut. A main turn that was dropped settles nothing."""
    tracker = subagents.SubAgentTracker()
    tracker.main_started()
    tracker.on_turn_started("kid", "t-1")
    tracker.on_item("kid", "t-1", _says("half")["items"][0])
    tracker.interrupt_open(10.0)
    tracker.write_off(10.0)
    if told:
        tracker.main_completed()
        tracker.retry_prompt("", "w", 0.0)
        tracker.main_started()
    tracker.on_turn_started("kid", "t-2")
    _ended(tracker, "t-2", "whole")
    tracker.main_completed()
    if answers:
        tracker.main_answered()
        # Even a late word of the cut turn: its child went on from there.
        _ended(tracker, "t-1", "half and a bit", "interrupted")
        assert tracker.turn_prompt("", "w") is None
        assert [(fate.state, fate.restarted, fate.answer)
                for fate in tracker.fates()] == [("finished", True, "whole")]
    else:
        assert tracker.turn_prompt("", "w").kind == subagents.RESTART_TURN
        assert [fate.state for fate in tracker.fates()] == ["cut", "finished"]


@pytest.mark.parametrize("proof", ["direct", "linked", "named"])
@pytest.mark.parametrize("timeout", [False, True])
@pytest.mark.parametrize("inside", [False, True])
def test_nameless_restart_counts_when_it_started_not_when_identified(proof, timeout, inside):
    tracker = subagents.SubAgentTracker()
    tracker.main_started()
    tracker.on_turn_started("kid", "a")
    tracker.on_item("kid", "a", _says("half")["items"][0])
    tracker.interrupt_open(10.0)
    if inside:
        tracker.on_turn_started("kid", "")
    tracker.main_completed()
    tracker.main_answered()
    if not inside:
        tracker.on_turn_started("kid", "")
    if timeout:
        tracker.write_off(10.0)
        assert tracker.turn_prompt("", "w").kind == subagents.RESTART_TURN
    if proof == "linked":
        tracker.on_turn_completed(("b",), {"id": "b", **_says("whole")})
        tracker.on_record({"type": "subAgentActivity", "kind": "completed",
                           "agentThreadId": "kid", "id": "subagent-completed-b"})
    else:
        if proof == "named":
            tracker.on_turn_started("kid", "b")
        _ended(tracker, "b", "whole")

    prompt = tracker.turn_prompt("", "w")
    assert prompt.kind == (subagents.DONE_TURN if inside else subagents.RESTART_TURN)
    assert "whole" in prompt.text and ("half" in prompt.text) == (not inside)
    # Even a settled cut retains its fragment if a late verdict upgrades it.
    tracker.on_turn_completed("kid", {"id": "a", "status": "completed"})
    assert [f.answer for f in tracker.fates()] == ["half", "whole"]


@pytest.mark.parametrize("linked", [False, True])
@pytest.mark.parametrize("case", ["requested", "tagged", "draining", "retry", "verdict"])
def test_restart_window_across_main_turns(case, linked):
    tracker = subagents.SubAgentTracker()
    tracker.main_started()
    tracker.on_turn_started("kid", "a")
    tracker.main_completed()
    tracker.main_answered()
    tracker.open_window(100)
    assert tracker.interrupt_overdue(100, 110) == ["kid"]
    assert tracker.pending_interrupts() == {"kid": "a"}
    tracker.on_turn_started("kid", "")
    thread = "" if linked else "kid"
    if case == "tagged":
        tracker.on_child_message({"method": "item/completed", "params": {
            "threadId": thread, "turnId": "b", "item": _says("early")["items"][0]}})
    if case != "draining":
        tracker.write_off(110)
        if case == "retry":
            assert "restart it" in tracker.retry_prompt("", "w", 110).text
            tracker.begin_resend(held=True)
        else:
            assert tracker.turn_prompt("", "w").kind == subagents.RESTART_TURN
    tracker.main_started()
    tracker.on_child_message({
        "method": "turn/completed" if case == "verdict" else "turn/started",
        "params": {"threadId": thread, "turn": {"id": "b"}}})
    if linked:
        tracker.on_record({"type": "subAgentActivity", "kind": "completed",
                           "agentThreadId": "kid", "id": "subagent-completed-b"})
    if case == "verdict":
        tracker.main_completed()
        tracker.main_answered()
        fate, = tracker.fates()
        assert fate.late and fate.maybe_read
    elif case in ("requested", "retry"):
        assert tracker.next_due() is None
        assert tracker.interrupt_overdue(110, 120) == []
        _ended(tracker, "b", "whole")
        tracker.main_completed()
        tracker.main_answered()
        _ended(tracker, "a", "late partial", "interrupted")
        assert tracker.turn_prompt("", "w") is None
        assert [f.state for f in tracker.fates()] == ["finished"]
    else:
        assert tracker.next_due() == 100
        assert tracker.interrupt_overdue(110, 120) == ["kid"]
        assert tracker.pending_interrupts() == {"kid": "b"}
        assert tracker.next_due() == 110


def test_late_link_after_answer_keeps_timely_verdict():
    tracker = subagents.SubAgentTracker()
    tracker.main_started()
    tracker.on_turn_started("kid", "a")
    tracker.interrupt_open(10)
    tracker.on_turn_started("kid", "")
    tracker.write_off(10)
    tracker.on_turn_completed(("b",), {"id": "b", **_says("whole")})
    tracker.main_completed()
    tracker.main_answered()
    tracker.on_record({"type": "subAgentActivity", "kind": "completed",
                       "agentThreadId": "kid", "id": "subagent-completed-b"})
    fate, = tracker.fates()
    assert fate.maybe_read and not fate.late


def test_a_restarted_child_cut_again_is_owed_and_so_is_a_late_completion():
    """Only the cut BEFORE the restart is settled by it, and only as a cut."""
    tracker = _cut_kid()
    tracker.main_started()
    tracker.on_turn_started("kid", "t-2")
    tracker.interrupt_open(20.0)
    tracker.write_off(20.0)
    tracker.main_completed()
    tracker.main_answered()
    prompt = tracker.turn_prompt("", "w")
    assert prompt.kind == subagents.RESTART_TURN and prompt.cut == ["?"]
    _main_turn(tracker)
    assert tracker.turn_prompt("", "w") is None
    _ended(tracker, "t-1", "done after all")
    assert "done after all" in tracker.turn_prompt("", "w").text


def test_a_new_turn_of_a_child_being_cut_is_not_cut_for_the_old_one():
    """The old turn's end was never announced: the new one inherited its
    interrupt, was written off without one of its own, and the cut was lost."""
    tracker = subagents.SubAgentTracker()
    tracker.on_turn_started("kid", "t-1")
    tracker.on_item("kid", "t-1", _says("half")["items"][0])
    tracker.interrupt_open(10.0)
    tracker.on_turn_started("kid", "t-2")
    tracker.write_off(10.0)
    assert tracker.open_threads() == {"kid": "t-2"}
    prompt = tracker.retry_prompt("", "w", 0.0)
    assert prompt.cut == ["?"] and "half" in prompt.text


def test_a_repeated_start_of_a_written_off_turn_opens_nothing():
    tracker = _cut_kid()
    tracker.on_turn_started("kid", "t-1")
    assert tracker.open_threads() == {}
    assert [(fate.state, fate.restarted) for fate in tracker.fates()] == [("cut", False)]


def test_results_of_turns_without_ids_do_not_replace_each_other():
    tracker = subagents.SubAgentTracker()
    for text in ("first result", "second result"):
        tracker.on_turn_started("kid", "")
        tracker.on_turn_completed("kid", _says(text))
    assert [fate.answer for fate in tracker.fates()] == ["first result", "second result"]


@pytest.mark.parametrize("cut", [False, True])
def test_a_result_left_out_of_a_full_prompt_is_the_callers(cut):
    """The children ended inside a dropped main turn, so none was ever late;
    the resend had no room for the last ones, and the caller's account did not
    list them. Of a cut the news went without its message."""
    tracker = subagents.SubAgentTracker()
    tracker.main_started()
    count = subagents.PROMPT_CHARS // subagents.ANSWER_CHARS + 2
    for n in range(count):
        tracker.on_turn_started(f"th-{n}", f"t-{n}")
        said = _says(f"result {n} " + "x" * subagents.ANSWER_CHARS)
        if cut:
            tracker.on_item(f"th-{n}", f"t-{n}", said["items"][0])
        else:
            tracker.on_turn_completed(f"th-{n}", {"id": f"t-{n}", **said})
    if cut:
        tracker.interrupt_open(10.0)
        tracker.write_off(10.0)
    tracker.main_completed()
    prompt = tracker.retry_prompt("", "w", 0.0)
    omitted = prompt.text.count("(omitted: one prompt quotes at most")
    assert omitted >= 2
    _main_turn(tracker)
    unread = [fate for fate in tracker.fates() if fate.answer]
    assert [fate.thread_id for fate in unread] == [
        f"th-{n}" for n in range(count - omitted, count)]
    assert all((fate.told, fate.told_part, fate.late) == (cut, cut, False)
               for fate in unread)
    block = subagent_report.render_block(tracker.fates(), "", "w")
    assert block.count("  > result ") == omitted
    assert block.count("which the main thread was not sent:" if cut else
                       "ended inside an earlier main turn, UNREAD"
                       ) == omitted
    assert tracker.turn_prompt("", "w").kind == subagents.DONE_TURN


def test_a_child_written_off_before_its_first_turn_was_announced_is_not_cut_twice():
    tracker = subagents.SubAgentTracker()
    tracker.on_record({"type": "subAgentActivity", "kind": "started",
                       "agentThreadId": "kid", "agentPath": "/root/kid"})
    tracker.interrupt_open(10.0)
    tracker.write_off(10.0)
    assert tracker.retry_prompt("", "w", 0.0).cut == ["/root/kid"]
    tracker.on_turn_started("kid", "t-1")
    prompt = tracker.retry_prompt("", "w", 0.0)
    assert prompt.cut == [] and "still running: /root/kid" in prompt.text


@pytest.mark.parametrize("final", [False, True])
def test_cut_keys_precede_address_confirmation(final):
    tracker = subagents.SubAgentTracker()
    tracker.on_record({"type": "subAgentActivity", "kind": "started", "agentThreadId": "kid"})
    tracker.on_turn_started("alpha", "b")
    tracker.open_window(5)
    assert (tracker.interrupt_open(10) if final else tracker.interrupt_overdue(5, 10)) == [
        "kid", "alpha"]
    assert tracker.pending_interrupts() == {"alpha": "b"}
    tracker.mark_interrupted("alpha")
    tracker.write_off(9)
    tracker.on_turn_started("kid", "a")
    assert (tracker.interrupt_open(15) if final else tracker.interrupt_overdue(10, 15)) == []
    assert tracker.pending_interrupts() == {"kid": "a"}
    tracker.write_off(10)
    assert not tracker.open_threads()


def test_each_child_keeps_the_deadline_of_the_window_it_became_late_in():
    tracker = subagents.SubAgentTracker()
    tracker.main_started()
    tracker.on_turn_started("held", "t-held")
    tracker.main_completed()
    tracker.open_window(100.0)
    tracker.on_turn_started("grandchild", "t-grand")  # spawned in the pause
    tracker.begin_resend(held=True)
    tracker.main_started()
    tracker.on_turn_started("new", "t-new")
    assert tracker.next_due() == 100.0
    assert tracker.interrupt_overdue(99.0, 109.0) == []
    tracker.main_completed()
    tracker.open_window(700.0)
    assert [tracker.time_left(thread, 0.0) for thread in tracker.open_threads()] == [
        100.0, 100.0, 700.0]
    assert tracker.interrupt_overdue(100.0, 110.0) == ["held", "grandchild"]
    assert tracker.pending_interrupts() == {
        "held": "t-held", "grandchild": "t-grand"}
    tracker.on_turn_completed("held", {"id": "t-held", "status": "completed"})
    assert tracker.next_due() == 110.0
    tracker.write_off(110.0)
    assert [(fate.thread_id, fate.state) for fate in tracker.fates()] == [
        ("held", "finished"), ("grandchild", "cut")]
    assert tracker.open_threads() == {"new": "t-new"}


def test_a_child_late_after_the_windows_drain_gets_a_drain_of_its_own():
    """A later main turn left it running past the window: it inherited the end
    of the drain before it, and was written off before its interrupt was sent.
    What it spawns shares its drain, also when that has passed."""
    tracker = subagents.SubAgentTracker()
    tracker.main_started()
    tracker.on_turn_started("kid", "t-1")
    tracker.main_completed()
    tracker.open_window(100.0)
    assert tracker.interrupt_overdue(100.0, 110.0) == ["kid"]
    assert tracker.pending_interrupts() == {"kid": "t-1"}
    tracker.write_off(110.0)
    tracker.main_started()
    tracker.on_turn_started("new", "t-2")
    tracker.main_completed()
    assert tracker.interrupt_overdue(200.0, 210.0) == ["new"]
    assert tracker.pending_interrupts() == {"new": "t-2"}
    tracker.write_off(200.0)
    assert tracker.open_threads() == {"new": "t-2"} and tracker.next_due() == 210.0
    for now, name in ((205.0, "grand"), (212.0, "last")):
        tracker.on_turn_started(name, f"t-{name}")
        assert tracker.interrupt_overdue(now, now + 10.0) == [name]
        assert tracker.pending_interrupts()[name] == f"t-{name}"
        assert tracker.next_due() == 210.0
    tracker.write_off(212.0)
    assert tracker.open_threads() == {}


def test_a_long_child_answer_is_capped_in_the_turn_about_it():
    """Codex rejects a turn over 1 048 576 characters: each quoted message is
    capped, the rest pointed at in `logs`, and the total is bounded."""
    tracker = subagents.SubAgentTracker()
    for n in range(15):
        thread = f"th-{n}"
        tracker.on_record({"type": "subAgentActivity", "kind": "started",
                           "agentThreadId": thread, "agentPath": f"/root/c{n}"})
        tracker.on_turn_started(thread, f"t-{n}")
    tracker.main_completed()
    for n in range(15):
        tracker.on_turn_completed(f"th-{n}", {"id": f"t-{n}", "status": "completed",
                                              "items": [{"type": "agentMessage",
                                                         "text": "x" * 50_000}]})
    tracker.main_answered()
    delivered = []
    for quoted in (9, 6):
        prompt = tracker.turn_prompt("", "w")
        assert prompt.kind == subagents.DONE_TURN and prompt.cut == []
        assert len(prompt.finished) == quoted
        assert len(prompt.text) < subagents.PROMPT_CHARS + 20_000
        assert prompt.text.count("(omitted: one prompt quotes at most") == (
            15 - len(delivered) - quoted)
        assert (f"more characters: `python -m llm_agents.codex logs w --child "
                f"{prompt.finished[0]}` prints them") in prompt.text
        # A turn that carried only the command to print a result has not
        # delivered it: it is owed to the next one, and to the caller.
        delivered += prompt.finished
        tracker.main_started()
        tracker.main_completed()
        tracker.main_answered()
        fates = tracker.fates()
        assert [fate.path for fate in fates if fate.told] == delivered
        assert all(fate.told_part for fate in fates if fate.told)
        assert all(len(fate.answer) == 50_000 for fate in fates if not fate.told)
    assert tracker.turn_prompt("", "w") is None
    assert ("the first 20000 characters of its result were passed to the main "
            "thread (`python -m llm_agents.codex logs w --child /root/c0` prints "
            "it whole)") in subagent_report.render_block(fates, "", "w")


@pytest.mark.parametrize("state", ["finished", "cut"])
def test_fate_log_round_trip(state):
    fate = subagent_report.SubAgentFate(
        "/root/a", "th-a", state=state, files=["a.py"], told=True, told_part=True,
        late=False, status="failed", restarted=True)
    record = fate.to_log()
    assert subagent_report.SubAgentFate.from_log(state, record) == fate
    detailed = dataclasses.replace(fate, answer="text", error="reason", error_kind="kind")
    assert detailed.to_log() == record


def test_fate_from_early_log():
    record = {"path": "/root/a", "thread": "th-a"}
    fate = subagent_report.SubAgentFate.from_log("finished", record)
    assert fate == subagent_report.SubAgentFate("/root/a", "th-a")
    assert fate.late and not (fate.told or fate.told_part or fate.maybe_read or fate.restarted)


def test_a_caller_turn_s_sub_agent_account_folds_each_field_by_its_rule():
    """The attempts of one caller turn (a service resend, follow-ups) fold
    into one account: children concatenated, waits summed, the turn and the
    note of the last attempt that had one, the reply of the last attempt,
    and no block — it is rendered after the fold."""
    first = subagent_report.SubAgentFate(path="/root/a", thread_id="th-a")
    second = subagent_report.SubAgentFate(path="/root/b", thread_id="th-b",
                                             state="cut")
    folded = subagent_report.SubAgentAccount.fold([
        subagent_report.SubAgentAccount(late=[first], wait_s=2.0,
                                        turn=subagents.DONE_TURN,
                                        failure=subagent_report.TurnFailure("lost one"),
                                        block="stale", reply="first reply"),
        subagent_report.SubAgentAccount(late=[second], wait_s=3.5,
                                        turn=subagents.RESTART_TURN, reply="second"),
        subagent_report.SubAgentAccount(),
    ])
    assert folded.late == [first, second] and folded.cut == [second]
    assert folded.wait_s == 5.5
    assert folded.turn == subagents.RESTART_TURN
    assert folded.note == "lost one"
    assert folded.reply == "" and folded.block == ""
    assert subagent_report.SubAgentAccount.fold([]) == subagent_report.SubAgentAccount()


def test_a_sub_agent_account_field_without_a_fold_rule_fails_the_fold():
    """A field the fold has no rule for raises instead of reading as empty
    on the caller turn's outcome."""
    @dataclasses.dataclass
    class Wider(subagent_report.SubAgentAccount):
        extra: int = 0

    with pytest.raises(TypeError, match="extra"):
        Wider.fold([Wider(extra=1)])


@pytest.mark.parametrize("partial", [False, True])
def test_delivered_result_shows_restart_and_verdict_in_both_views(partial):
    fate = subagent_report.SubAgentFate(
        "child", "id", told=True, told_part=partial, restarted=True,
        status="failed", error="child broke")
    block = subagent_report.render_block([fate], "", "w")
    assert "restarted by the main thread after its cut" in block
    assert "(failed: child broke)" in block
    assert "It left no message" not in block
    line, = cli._sub_agents_lines({"phase": "end", "finished": [fate.to_log()]})
    assert "(restarted after a cut)" in line and "[failed]" in line
    assert ("the start of its result" in line) == partial


def test_limit_advice_for_unread_child(capsys):
    fate = subagent_report.SubAgentFate("child", "id", status="failed", error="Usage limit reached")
    account = subagent_report.SubAgentAccount(late=[fate])
    assert "consider pausing" not in account.under_answer("first", None)
    text = account.under_answer("first", "w")
    assert text.count("consider pausing") == 1
    failed = TurnOutcome(status="failed", text=text, sub_agents=account, error="Usage limit reached")
    assert cli.print_outcome("w", failed, quiet=True) == 1
    assert capsys.readouterr().out.count("consider pausing") == 1
    fate.told = True
    assert "consider pausing" not in account.under_answer("first", "w")


@pytest.mark.parametrize("maybe_read", [False, True])
@pytest.mark.parametrize("limited", [False, True])
@pytest.mark.parametrize("told_part", [False, True])
def test_only_undelivered_child_limit_prompts_advice_in_mixed_results(
        maybe_read, limited, told_part):
    delivered = subagent_report.SubAgentFate(
        "sent", "a", told=True, told_part=told_part, restarted=True,
        status="failed", error="Usage limit reached")
    pending = subagent_report.SubAgentFate(
        "pending", "b", maybe_read=maybe_read, status="failed",
        error="Usage limit reached" if limited else "transport stopped")
    account = subagent_report.SubAgentAccount(late=[delivered, pending])
    text = account.under_answer("answer", "w")
    assert "sent: restarted by the main thread" in text
    assert text.count("(failed: Usage limit reached)") == 1 + int(limited)
    assert text.count("consider pausing") == int(limited)
    assert account.shows_limit is limited


@pytest.mark.parametrize("state,told,status,advised", [
    ("finished", False, "failed", True),
    ("finished", True, "failed", False),
    ("cut", False, "failed", False),
    ("finished", False, "completed", False),
])
def test_limit_advice_tracks_undelivered_verdict(capsys, state, told, status, advised):
    child = subagent_report.SubAgentFate(
        "child", "id", state=state, told=told, status=status,
        error="Usage limit reached", answer="Usage limit reached")
    account = subagent_report.SubAgentAccount(late=[child])
    assert account.under_answer("", "w") == ""
    assert account.block.count("consider pausing") == int(advised)
    failed = TurnOutcome(status="failed", sub_agents=account, error="Usage limit reached")
    assert cli.print_outcome("w", failed, quiet=True) == 1
    assert capsys.readouterr().out.count("consider pausing") == 1
    # Neither the anonymous provider nor a fresh fold inherits CLI advice.
    assert not subagent_report.SubAgentAccount.fold([account]).shows_limit
    assert "consider pausing" not in account.under_answer("first", None)
    assert not account.shows_limit
    assert not account.block


def test_latest_untyped_failure_replaces_the_previous_limit():
    previous = subagent_report.TurnFailure("discarded turn", "usageLimitExceeded")
    current = subagent_report.TurnFailure("transport stopped")
    account = subagent_report.SubAgentAccount.fold([
        subagent_report.SubAgentAccount(failure=previous),
        subagent_report.SubAgentAccount(failure=current),
        subagent_report.SubAgentAccount(),
    ])
    assert account.failure == current
    assert "consider pausing" not in account.under_answer("first", "w")
