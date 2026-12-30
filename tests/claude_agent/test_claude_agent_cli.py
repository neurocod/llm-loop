"""Offline CLI/worker integration; never invoke a real Claude executable."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from llm_agents import agent_counter, host_policy, ownership_lock
from llm_agents.answer_contract import EXPECT_FOLLOWUP_PROMPT, coverage_expect

from llm_agents.claude import cli, follow_up, protocol, state, worker
from llm_agents.claude.state import Store
from llm_agents.claude.worker import launch as launch_worker

# A host of its own, so `main` has no empty-policy notice to print: the
# stderr these tests read is the CLI's own.
TEST_HOST = host_policy.HostPolicy(
    review=host_policy.ReviewProfile(settings="settings.json", gate="gate"))


class ActivityTailTests(unittest.TestCase):
    def test_scan_budget_and_exact_record_boundary(self):
        directory = Path("turn")
        follow_up = Path("turn-follow-up-1")
        event = b'{"type":"assistant","message":{"content":[{"type":"tool_use","name":"Read"}]}}\n'
        window = len(event)
        requested = {}

        class RecordingStream:
            def __init__(self, path):
                self._stream = io.BytesIO(b"{}\n" * window + event)
                self._path = path
                requested.setdefault(path, 0)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self._stream.close()

            def seek(self, offset, whence=0):
                return self._stream.seek(offset, whence)

            def read(self, size=-1):
                if size is None or size < 0:
                    raise AssertionError("unbounded event read")
                requested[self._path] += size
                return self._stream.read(size)

        def open_stream(path, mode):
            if path.parent not in (directory, follow_up):
                raise FileNotFoundError(path)
            return RecordingStream(path)

        with patch.object(cli.activity, "_SCAN_BYTES", window), patch.object(Path, "open", open_stream):
            self.assertEqual(cli.activity.tail(directory, 3), ["Tool request: Read"] * 2)
        self.assertEqual(set(requested), {directory / "events.jsonl", follow_up / "events.jsonl"})
        for path, total in requested.items():
            self.assertGreater(total, 0, path)
            self.assertLessEqual(total, window + 1, path)

    def test_full_follow_up_tail_skips_older_streams(self):
        directory = Path("turn")
        newest = directory.with_name(f"turn-follow-up-{cli.activity.MAX_EXPECT_FOLLOWUPS}")
        event = b'{"type":"user","message":{"content":[{"type":"tool_result"}]}}\n'
        with patch.object(Path, "open", autospec=True, side_effect=lambda *args: io.BytesIO(event)) as opened:
            self.assertEqual(cli.activity.tail(directory, 1), ["Tool results: 1"])
        opened.assert_called_once_with(newest / "events.jsonl", "rb")


class CliWorkerTests(unittest.TestCase):
    def enter(self, manager):
        """`TestCase.enterContext`, which exists only from 3.11: the package
        supports 3.9, and so do its tests."""
        result = manager.__enter__()
        self.addCleanup(manager.__exit__, None, None, None)
        return result

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.enter(patch.dict("os.environ", {agent_counter.DISABLE_ENV: "0"}))
        self.addCleanup(self.tmp.cleanup)
        # Resolved: the CLI prints resolved paths, and on macOS the temp
        # directory under /var is /private/var once resolved.
        self.cwd = Path(self.tmp.name).resolve()
        gate = self.cwd / TEST_HOST.review.gate
        (gate / "cpp").mkdir(parents=True)
        (gate / "hooks").mkdir()
        (gate / "hooks/ask_user_gate.py").touch()
        self.exe = gate / "hooks/ask_user_gate.exe"
        self.exe.touch()
        self.root = self.cwd / "state"
        self.store = Store(self.root)
        self.launch = self.enter(patch.object(cli, "launch"))
        self.worker_launch = self.enter(patch.object(worker, "launch"))
        self.run_turn = self.enter(patch.object(follow_up, "run_turn", side_effect=AssertionError("Unconfigured fake turn")))

    def invoke(self, *args, review_hint=None):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = cli.main(["--state-dir", str(self.root), *args],
                            policy=TEST_HOST, root=self.cwd, review_hint=review_hint)
        return code, stdout.getvalue(), stderr.getvalue()

    def spawn(self, name="review", command="spawn", message="private prompt"):
        return self.invoke(command, name, "--cwd", str(self.cwd), "--message", message, "--json")

    @staticmethod
    def answer(turn: int) -> str:
        # Complete under the review profile's default contract, so tests about
        # queues and locks see one provider call per turn, not a follow-up.
        return f"Final answer {turn}\n## Coverage\nnone"

    @classmethod
    def successful(cls, agent, turn, directory, cancelled, **kwargs):
        return {"status": "completed", "answer": cls.answer(turn["turn"]),
                "session_id": agent["session_id"]}

    def test_configured_denials_keep_sensitive_arguments_in_structured_result_only(self):
        rows = [{"tool_name": "Bash", "tool_input": {"command": "echo PRIVATE"},
                 "message": "Denied echo PRIVATE", "decision_reason_type": "hook"}]
        self.launch.side_effect = lambda store, name, **kw: worker.work(store, name)
        self.run_turn.side_effect = lambda *a, **kw: dict(self.successful(*a, **kw),
                                                         permission_denials=rows)
        for profile in ("configured", "review"):
            for flags in ((), ("--json",)):
                name = profile + ("-json" if flags else "-text")
                for action, options in (
                    ("spawn", ("--cwd", str(self.cwd), "--profile", profile, "--message", "run", "--wait", "0")),
                    ("send", ("--message", "again", "--wait", "0")),
                    ("result", ()),
                    ("wait", ()),
                ):
                    with self.subTest(profile=profile, action=action, flags=flags):
                        code, output, _ = self.invoke(action, name, *options, *flags)
                        self.assertEqual(code, 0)
                        if flags:
                            data = json.loads(output)
                            self.assertEqual(data["permission_denials"], rows)
                            self.assertNotIn("profile", data)
                        else:
                            self.assertIn("Tool requests denied: 1 (PreToolUse: 1)", output)
                            if profile == "review":
                                self.assertIn("Bash echo PRIVATE — Denied echo PRIVATE", output)
                            else:
                                self.assertNotIn("PRIVATE", output)
                                self.assertIn("no interactive prompt", output)

    def test_experiment_keeps_the_prompted_reviewer_role_and_the_profile(self):
        copy = self.cwd / "copy"
        copy.mkdir()
        role = "You are reviewing commit abc. Edit only this checkout."
        self.assertEqual(self.spawn()[0], 0)
        code, _, _ = self.invoke("spawn", "experiment", "--profile", "configured", "--cwd", str(copy),
                                 "--prompt", role, "--expect", "^## Coverage")
        self.assertEqual(code, 0)
        self.assertEqual(self.invoke("send", "experiment", "--prompt", "again")[0], 0)
        agent = self.store.get("experiment")
        self.assertEqual((agent["cwd"], agent["options"]["profile"]), (str(copy), "configured"))
        self.assertTrue(self.store.claim("experiment", "worker"))
        turn = self.store.next_turn("experiment", "worker")
        self.assertEqual((turn["prompt"], turn["expect"]), (role, "^## Coverage"))
        # The review it came from keeps its own profile and directory.
        review = self.store.get("review")
        self.assertEqual((review["cwd"], review["options"]["profile"]), (str(self.cwd), "review"))

    def test_missing_saved_profile_keeps_denial_details_private(self):
        self.store.create("old", self.cwd, {}, "run")
        self.run_turn.side_effect = lambda *a, **kw: dict(self.successful(*a, **kw),
                                                         permission_denials=[{"message": "PRIVATE"}])
        worker.work(self.store, "old")
        code, output, _ = self.invoke("result", "old")
        self.assertEqual(code, 0)
        self.assertIn("Tool requests denied: 1", output)
        self.assertNotIn("PRIVATE", output)
        self.assertNotIn("configured profile", output)

    def test_stale_gate_refuses_json_spawn_without_review_hint(self):
        os.utime(self.exe, (1, 1))
        code, output, error = self.spawn()
        self.assertEqual(code, 1)
        self.assertEqual(error, "")
        result = json.loads(output)
        self.assertEqual(result["status"], "error")
        self.assertIn("older than its source", result["error"])
        self.assertEqual(self.store.list(), [])
        self.launch.assert_not_called()

    def assert_stale_gate_refusal(self, action, *, during_read):
        def change_source():
            newer = self.exe.stat().st_mtime + 60
            os.utime(self.exe.with_suffix(".py"), (newer, newer))
            return "next"

        if action == "send":
            self.assertEqual(self.spawn()[0], 0)
            before = self.store.get("review")
            self.launch.reset_mock()
        if not during_read:
            change_source()
        hint = Mock(return_value=". Retry from the main checkout.")
        cwd = self.cwd if action == "spawn" else None
        options = ["--cwd", str(cwd)] if cwd else []
        with patch.object(sys, "stdin") as stdin:
            stdin.read.side_effect = change_source
            code, output, error = self.invoke(action, "review", *options, "--message", "-",
                                              review_hint=hint)
            self.assertEqual(stdin.read.call_count, 1 if during_read else 0)
        self.assertEqual(code, 1)
        self.assertEqual(output, "")
        self.assertIn("older than its source", error)
        hint.assert_called_once_with(self.root, cwd)
        self.assertIn(hint.return_value, error)
        if action == "spawn":
            self.assertEqual(self.store.list(), [])
        else:
            self.assertEqual(self.store.get("review"), before)
        self.launch.assert_not_called()

    def test_stale_gate_leaves_spawn_name_available(self):
        self.assert_stale_gate_refusal("spawn", during_read=False)

    def test_stale_gate_leaves_send_queue_unchanged(self):
        self.assert_stale_gate_refusal("send", during_read=False)

    def test_gate_becoming_stale_during_spawn_input_leaves_name_available(self):
        self.assert_stale_gate_refusal("spawn", during_read=True)

    def test_gate_becoming_stale_during_send_input_leaves_queue_unchanged(self):
        self.assert_stale_gate_refusal("send", during_read=True)

    def test_spawn_alias_launches_and_returns_before_provider_runs(self):
        code, output, _ = self.spawn(command="spawn_agent")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output)["turn"], 1)
        self.launch.assert_called_once()
        self.run_turn.assert_not_called()
        self.assertEqual(self.store.result("review")["status"], "queued")
        self.assertEqual(self.invoke("result", "review", "--json")[0], 2)

    @unittest.skipUnless(os.name == "nt", "Windows screen counter transport")
    def test_only_active_claude_turns_hold_one_counter_connection(self):
        connections = []
        sent = []
        flush = agent_counter.CLOSE_FLUSH_S
        allowance = max(flush + 10, flush * 2)
        self.enter(patch.object(agent_counter, "CLOSE_FLUSH_S", allowance))
        self.enter(patch.object(agent_counter, "HELLO_PERIOD_S", 3600))

        class Handle:
            def __init__(self):
                self.written = threading.Event()
                connections.append(self)

            def write(self, data):
                sent.append(json.loads(data))
                self.written.set()

            def close(self):
                connections.remove(self)

        self.spawn()
        self.store.enqueue("review", "queued followup")
        with patch.dict(os.environ, {agent_counter.DISABLE_ENV: "1", "CLAUDE_AGENTS_COUNTER": "1"}), \
                patch.object(agent_counter, "_open_or_start", side_effect=Handle):
            def running(agent, turn, directory, cancelled, **kwargs):
                self.assertEqual(len(connections), 1)
                # A duplicate worker cannot claim the OS lock or count again.
                worker.work(Store(self.root), "review")
                self.assertEqual(len(connections), 1)
                self.assertTrue(connections[0].written.wait(allowance), "missing active turn hello")
                return self.successful(agent, turn, directory, cancelled)

            self.run_turn.side_effect = running
            worker.work(self.store, "review")
            # The worker catches callback failures and records them in the result.
            for number in (1, 2):
                result = self.store.result("review", number)
                self.assertEqual(result["status"], "completed", result)
            self.assertEqual(connections, [])
            hello = {"op": "hello", "label": f"claude:review@{self.cwd.name}", "agent_type": "claude"}
            self.assertEqual(sent, [hello, hello])
            worker.work(self.store, "review")
            self.assertEqual(len(sent), 2)  # Idle sessions do not hold a badge.

    @unittest.skipUnless(os.name == "nt", "Windows screen counter transport")
    def test_missing_or_broken_counter_does_not_fail_claude_turn(self):
        self.spawn()
        self.run_turn.side_effect = self.successful
        with patch.dict(os.environ, {agent_counter.DISABLE_ENV: "1", "CLAUDE_AGENTS_COUNTER": "1"}), \
                patch.object(agent_counter, "_connect", return_value=None), \
                patch.object(agent_counter, "counter_exes", return_value=[]), \
                patch.object(agent_counter, "_spawn") as spawn_counter, \
                redirect_stderr(io.StringIO()):
            worker.work(self.store, "review")
            spawn_counter.assert_not_called()
        self.assertEqual(self.store.result("review")["status"], "completed")
        self.store.enqueue("review", "followup")
        with patch.dict(os.environ, {agent_counter.DISABLE_ENV: "1", "CLAUDE_AGENTS_COUNTER": "1"}), \
                patch.object(agent_counter, "_open_or_start", side_effect=OSError("broken pipe")), \
                redirect_stderr(io.StringIO()):
            worker.work(self.store, "review")
        self.assertEqual(self.store.result("review")["status"], "completed")

    @unittest.skipUnless(os.name == "nt", "Windows screen counter transport")
    def test_worker_failure_and_interruption_release_the_counter(self):
        for outcome in ("failed", "interrupted"):
            with self.subTest(outcome=outcome):
                name = f"review-{outcome}"
                self.spawn(name=name)
                handle = unittest.mock.Mock()

                def running(agent, turn, directory, cancelled, **kwargs):
                    handle.close.assert_not_called()
                    if outcome == "failed":
                        raise RuntimeError("fake transport failure")
                    self.store.interrupt(name)
                    return {"status": "interrupted", "error": "cancelled"}

                self.run_turn.side_effect = running
                with patch.dict(os.environ, {agent_counter.DISABLE_ENV: "1", "CLAUDE_AGENTS_COUNTER": "1"}), \
                        patch.object(agent_counter, "_open_or_start", return_value=handle), \
                        redirect_stderr(io.StringIO()):
                    worker.work(self.store, name)
                handle.close.assert_called_once()
                self.assertEqual(self.store.result(name)["status"], outcome)

    def test_claude_counter_can_be_disabled_independently(self):
        self.spawn()
        self.run_turn.side_effect = self.successful
        with patch.dict(os.environ, {agent_counter.DISABLE_ENV: "1", "CLAUDE_AGENTS_COUNTER": "0"}), \
                patch.object(agent_counter, "_open_or_start") as open_counter:
            worker.work(self.store, "review")
        open_counter.assert_not_called()
        self.assertEqual(self.store.result("review")["status"], "completed")

    @unittest.skipUnless(os.name == "nt", "Windows screen counter transport")
    def test_failed_counter_write_or_close_does_not_replace_turn_result(self):
        for broken_write in (False, True):
            with self.subTest(broken_write=broken_write):
                name = f"review-pipe-{broken_write}"
                self.spawn(name=name)
                self.run_turn.side_effect = self.successful
                handle = unittest.mock.Mock()
                handle.close.side_effect = OSError("counter disconnected")
                if broken_write:
                    handle.write.side_effect = BrokenPipeError("counter disconnected")
                with patch.dict(os.environ, {agent_counter.DISABLE_ENV: "1", "CLAUDE_AGENTS_COUNTER": "1"}), \
                        patch.object(agent_counter, "_open_or_start", return_value=handle), \
                        redirect_stderr(io.StringIO()):
                    worker.work(self.store, name)
                handle.close.assert_called_once()
                self.assertEqual(self.store.result(name)["status"], "completed")

    def test_empty_prompt_bad_cwd_and_duplicates_do_not_launch(self):
        for args in (
            ("spawn", "empty", "--message", "  "),
            ("spawn", "missing", "--message", "task", "--cwd", str(self.cwd / "absent")),
        ):
            with self.subTest(args=args):
                self.assertEqual(self.invoke(*args)[0], 1)
        self.assertEqual(self.store.list(), [])
        self.launch.assert_not_called()
        self.spawn()
        self.launch.reset_mock()
        self.assertEqual(self.spawn(name="REVIEW")[0], 1)
        self.assertEqual(self.store.result("review")["prompt"], "private prompt")
        self.launch.assert_not_called()

    def test_send_aliases_return_their_turn_even_if_another_sender_races(self):
        self.spawn()

        def race(store, name, **kw):
            with patch.object(state.time, "time", return_value=123):
                store.enqueue(name, "concurrent sender")

        self.launch.side_effect = race
        for alias, expected_turn in (("send_message", 2), ("followup_task", 4)):
            with patch.object(state.time, "time", return_value=456):
                code, output, _ = self.invoke(alias, "REVIEW", "--message", "followup", "--json")
            self.assertEqual(code, 0)
            data = json.loads(output)
            self.assertEqual((data["name"], data["turn"], data["updated"]), ("review", expected_turn, 456))
            self.assertEqual(self.store.get("review")["updated"], 123)
            self.assertEqual(self.store.result("review", expected_turn)["prompt"], "followup")

    def test_send_receipt_queued_while_previous_turn_runs(self):
        self.spawn()
        self.store.claim("review", "live")
        self.store.next_turn("review", "live")
        code, out, _ = self.invoke("send", "review", "--message", "next", "--json")
        self.assertEqual(code, 0)
        receipt = json.loads(out)
        self.assertEqual((receipt["turn"], receipt["status"]), (2, "queued"))
        self.assertEqual(self.store.get("review")["status"], "running")

    def test_send_receipt_precedes_immediate_completion(self):
        self.spawn()
        self.run_turn.side_effect = self.successful
        self.launch.side_effect = lambda store, name, **kw: worker.work(store, name)
        code, output, _ = self.invoke("send", "review", "--message", "second", "--json")
        self.assertEqual(code, 0)
        data = json.loads(output)
        self.assertEqual((data["turn"], data["status"], data["completed_turn"]), (2, "queued", 0))
        self.assertEqual(self.store.get("review")["completed_turn"], 2)

    def test_wait_expiry_preserves_pending_and_final_output_hides_prompt(self):
        self.spawn()
        code, output, _ = self.invoke("wait_agent", "review", "--timeout", "0", "--json")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output)["status"], "queued")
        self.assertEqual(json.loads(output)["answer"], "")
        self.assertEqual(json.loads(output)["error"], "")
        self.assertNotIn("private prompt", output)
        self.assertEqual(self.store.result("review")["status"], "queued")
        self.run_turn.side_effect = self.successful
        worker.work(self.store, "review")
        code, output, _ = self.invoke("wait", "review", "--timeout", "0")
        self.assertEqual(code, 0)
        self.assertIn("Final answer 1", output)
        self.assertNotIn("private prompt", output)

    def test_pending_text_suggests_one_wait_but_status_listing_stays_brief(self):
        code, output, _ = self.invoke("spawn", "review", "--cwd", str(self.cwd), "--message", "task")
        self.assertEqual(code, 0)
        self.assertIn("wait_agent --turn 1 --until-done -- review", output)
        self.assertIn(str(self.root.resolve()), output)
        self.assertIn(str(Path(cli.__file__).resolve().parent), output)
        code, output, _ = self.invoke("wait", "review", "--timeout", "0")
        self.assertEqual(code, 0)
        self.assertIn("resume that session instead of starting another wait", output)
        self.assertNotIn("Wait once:", self.invoke("status", "review")[1])

    def test_status_lists_old_errors_without_recommending_a_pause(self):
        for name, error in (("ordinary", "Claude exited 1"), ("limited", "Usage limit reached")):
            self.invoke("spawn", name, "--cwd", str(self.cwd), "--message", "review",
                        "--expect", "Too Many Requests")
            self.run_turn.side_effect = [{"status": "completed", "answer": "first"},
                                         {"status": "failed", "error": error}]
            worker.work(self.store, name)
            for action in ("wait", "result"):
                code, output, _ = self.invoke(action, name)
                self.assertEqual(code, 1)
                self.assertEqual(output.count("consider pausing the current task"), int(name == "limited"))
        code, output, _ = self.invoke("status")
        self.assertEqual(code, 0)
        self.assertIn("Too Many Requests", output)
        self.assertIn("Claude exited 1", output)
        self.assertIn("Usage limit reached", output)
        self.assertNotIn("consider pausing the current task", output)

    def test_until_done_waits_for_selected_turn_without_chasing_a_followup(self):
        self.spawn()
        self.run_turn.side_effect = self.successful

        def finish_then_enqueue(_delay):
            worker.work(self.store, "review")
            self.store.enqueue("review", "later followup")

        with patch.object(cli.time, "sleep", side_effect=finish_then_enqueue) as sleep:
            code, output, _ = self.invoke("wait_agent", "review", "--until-done")
        self.assertEqual(code, 0)
        sleep.assert_called_once()
        self.assertIn("Final answer 1", output)
        self.assertNotIn("Wait once:", output)
        self.assertEqual(self.store.result("review", 2)["status"], "queued")

    def test_wait_modes_are_exclusive_and_default_window_is_preserved(self):
        parser = cli.build_parser()
        self.assertEqual(parser.parse_args(["wait", "review"]).timeout, 90)
        self.assertIsNone(parser.parse_args(["wait", "review", "--until-done"]).timeout)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            parser.parse_args(["wait", "review", "--timeout", "0", "--until-done"])
        self.assertEqual(error.exception.code, 2)

    def test_abbreviated_options_are_refused(self):
        """`spawn r --turn 5` was read as `--turn-timeout 5`: `--turn` is a
        flag of wait/result/logs, not of spawn. Full spellings still parse."""
        parser = cli.build_parser()
        for argv in (["spawn", "r", "--message", "x", "--turn", "5"],
                     ["send", "r", "--message", "x", "--wa", "5"],
                     ["wait", "r", "--time", "5"]):
            stderr = io.StringIO()
            with redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
                parser.parse_args(argv)
            self.assertEqual(error.exception.code, 2)
            self.assertIn("unrecognized arguments", stderr.getvalue())
        args = parser.parse_args(["spawn", "r", "--prompt", "x",
                                  "--turn-timeout", "5", "--expect="])
        self.assertEqual((args.message, args.turn_timeout, args.expect),
                         ("x", 5.0, ""))

    def test_spawn_runs_on_opus_unless_a_model_is_named(self):
        parser = cli.build_parser()
        self.assertEqual(parser.parse_args(["spawn", "r", "--message", "x"]).model, "opus")
        self.assertEqual(parser.parse_args(
            ["spawn", "r", "--message", "x", "--model", "fable"]).model, "fable")

    def test_wait_poll_keeps_the_turn_on_busy_and_reports_hard_errors(self):
        self.spawn()
        pending = cli.turn_result(self.store, "review")
        result, target = pending
        done = (result | {"status": "completed", "answer": "Done"}, target)
        busy = sqlite3.OperationalError("database is locked")
        fatal = sqlite3.OperationalError("disk I/O error")
        with patch.object(cli.time, "sleep"), patch.object(
                cli, "turn_result", side_effect=[pending, busy, done, pending, fatal]):
            code, output, stderr = self.invoke("wait", "review", "--until-done", "--json")
            self.assertEqual(code, 0)
            self.assertIn("Registry busy", stderr)
            self.assertEqual(json.loads(output)["answer"], "Done")
            code, _, stderr = self.invoke("wait", "review", "--until-done")
            self.assertEqual(code, 1)
            self.assertIn("disk I/O error", stderr)

    def test_launch_error_reports_accepted_turn_and_wait_recovers_once(self):
        self.root = self.cwd / "agent's state"
        self.store = Store(self.root)
        self.run_turn.side_effect = self.successful
        for name, flags in (("Text", ()), ("Json", ("--json",))):
            for turn, command in ((1, ("spawn", name, "--cwd", str(self.cwd))),
                                  (2, ("send", name.lower(), "--wait", "0"))):
                with self.subTest(name=name, turn=turn), patch.object(
                        worker, "subprocess", wraps=worker.subprocess) as processes:
                    self.launch.side_effect = launch_worker
                    processes.Popen.side_effect = OSError("cannot start")
                    code, out, err = self.invoke(*command, "--message", "private prompt", *flags)
                    self.assertEqual(code, 1)
                    processes.Popen.assert_called_once()
                    self.assertEqual(Store(self.root).result(name, turn)["status"], "queued")
                    if flags:
                        self.assertEqual(err, "")
                        data = json.loads(out)
                        self.assertEqual(data["status"], "error")
                        self.assertIs(data["accepted"], True)
                        self.assertEqual((data["name"], data["turn"]), (name, turn))
                        message = data["error"]
                    else:
                        self.assertEqual(out, "")
                        message = err
                    self.assertIn(f"{name} turn {turn} accepted", message)
                    self.assertIn("cannot start", message)
                    self.assertIn("Do not resubmit", message)
                    self.assertNotIn("private prompt", message)
                    self.assertIn(f"--state-dir {protocol.shell_quote(str(self.root))} "
                                  f"wait_agent --turn {turn} --until-done -- {name}", message)
                    self.launch.side_effect = lambda store, name, **kw: worker.work(store, name)
                    # The fake worker finishes synchronously before the first poll.
                    with patch.object(cli.time, "sleep", side_effect=[None]):
                        code, out, _ = self.invoke("wait_agent", "--turn", str(turn),
                                                   "--until-done", "--json", "--", name)
                        self.assertEqual(code, 0)
                        self.assertEqual(json.loads(out)["answer"], self.answer(turn))
                    worker.work(self.store, name)
                    self.assertEqual(self.store.get(name)["turn"], turn)
        self.assertEqual([call.args[1]["turn"] for call in self.run_turn.call_args_list],
                         [1, 2, 1, 2])

    def test_send_launch_error_while_worker_drains_queue(self):
        self.spawn()
        self.launch.side_effect = OSError("cannot start")
        replies = []

        def answer(agent, turn, *args, **kwargs):
            if turn["turn"] == 1:
                replies.append(self.invoke("send", "review", "--message", "again"))
            return self.successful(agent, turn, *args, **kwargs)

        self.run_turn.side_effect = answer
        worker.work(self.store, "review")
        (code, _, err), = replies
        self.assertEqual(code, 1)
        self.assertIn("review turn 2 accepted", err)
        self.assertNotIn("queued", err.partition("Wait once:")[0].lower())
        self.assertEqual(self.store.result("review", 2)["answer"], self.answer(2))
        self.assertEqual(self.run_turn.call_count, 2)
        self.launch.reset_mock()
        code, out, err = self.invoke("wait_agent", "--turn", "2", "--until-done",
                                     "--json", "--", "review")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(json.loads(out)["answer"], self.answer(2))
        self.launch.assert_not_called()

    def test_wait_launch_error_with_live_owner_and_queued_followup(self):
        self.spawn("Review")
        self.launch.side_effect = OSError("cannot start")
        with ownership_lock.owned(worker.worker_lock_path(self.store, "Review")) as held:
            self.assertTrue(held)
            self.store.claim("Review", "owner")
            self.store.next_turn("Review", "owner")
            self.assertEqual(self.invoke("send", "review", "--message", "again")[0], 1)
            with patch.object(cli.time, "sleep", side_effect=AssertionError("expired")):
                code, out, err = self.invoke("wait", "review", "--turn", "1",
                                             "--timeout", "0", "--json")
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out)["status"], "running")
            self.assertIn("cannot start", err)

            def finish(delay):
                self.store.finish("Review", "owner", 1, {"answer": "first"})
                self.store.next_turn("Review", "owner")
                self.store.finish("Review", "owner", 2, {"answer": "second"})

            with patch.object(cli.time, "sleep", side_effect=finish):
                code, out, err = self.invoke("wait_agent", "review", "--turn", "2",
                                             "--until-done", "--json")
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out)["answer"], "second")
            self.assertIn("cannot start", err)

    def test_wait_launch_error_without_owner_does_not_hang(self):
        self.launch.side_effect = OSError("cannot start")
        self.assertEqual(self.spawn()[0], 1)
        with patch.object(cli.time, "sleep", side_effect=AssertionError("no worker")):
            code, out, err = self.invoke("wait_agent", "review", "--turn", "1",
                                         "--until-done", "--json")
        self.assertEqual((code, err), (1, ""))
        data = json.loads(out)
        self.assertEqual(data["status"], "error")
        self.assertIn("review turn 1", data["error"])
        self.assertIn("cannot start", data["error"])
        self.assertIn("Do not resubmit", data["error"])
        self.assertIn("wait_agent --turn 1 --until-done -- review", data["error"])
        self.assertEqual(self.store.result("review", 1)["status"], "queued")

    def test_wait_launch_error_busy_recheck_keeps_diagnostics(self):
        self.spawn()
        with closing(sqlite3.connect(self.store.path)) as writer:
            def fail(*args, **kwargs):
                writer.execute("BEGIN EXCLUSIVE")
                raise OSError("cannot start")

            self.launch.side_effect = fail
            code, out, err = self.invoke("wait", "review", "--timeout", "0", "--json")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["status"], "queued")
        self.assertIn("cannot start", json.loads(out)["recovery_error"])
        self.assertIn("owner unknown", json.loads(out)["recovery_error"])
        self.assertIn("owner unknown", err)
        self.assertIn("Do not resubmit", err)

    def test_wait_launch_error_claim_before_turn_snapshot(self):
        self.spawn()
        self.launch.side_effect = OSError("cannot start")
        snapshot = cli.turn_result

        def read(*args):
            if args[2] == 1:
                self.assertTrue(self.store.claim("review", "starting"))
            return snapshot(*args)

        # Pause the worker after claim but before next_turn. A separate
        # ownership read before this snapshot would still see no owner.
        with patch.object(cli, "turn_result", side_effect=read):
            code, out, _ = self.invoke("wait", "review", "--timeout", "0", "--json")
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["status"], "queued")
        self.assertIn("cannot start", data["recovery_error"])
        self.assertNotIn("owner", data)

    def test_wait_launch_error_busy_recheck_live_followup(self):
        self.spawn()
        self.store.claim("review", "live")
        self.store.next_turn("review", "live")
        self.store.enqueue("review", "next")
        self.launch.side_effect = OSError("cannot start")
        pending = cli.turn_result(self.store, "review")
        busy = sqlite3.OperationalError("database is locked")
        done = (pending[0] | {"status": "completed", "answer": "done"}, pending[1])
        with patch.object(cli, "turn_result", side_effect=[pending, busy, done]), \
                patch.object(cli.time, "sleep", side_effect=[None]):
            code, out, err = self.invoke("wait", "review", "--until-done", "--json")
        self.assertEqual(code, 0)
        self.assertIn("owner unknown", err)
        self.assertEqual(json.loads(out)["answer"], "done")
        self.assertNotIn("recovery_error", json.loads(out))

    def test_wait_launch_error_bounded_pending_keeps_diagnostic(self):
        self.spawn()
        self.store.claim("review", "dead")
        self.store.next_turn("review", "dead")
        self.launch.side_effect = OSError("cannot start")
        clock = [0]

        def advance(delay):
            clock[0] += delay

        with patch.object(cli.time, "monotonic", side_effect=lambda: clock[0]), \
                patch.object(cli.time, "sleep", side_effect=advance):
            code, out, _ = self.invoke("wait", "review", "--timeout", "1", "--json")
        self.assertEqual(code, 0)
        self.assertEqual(clock[0], 1)
        data = json.loads(out)
        self.assertEqual(data["status"], "running")
        self.assertIn("cannot start", data["recovery_error"])

    def test_wait_launch_error_busy_warning_expires_on_read(self):
        self.spawn()
        self.store.claim("review", "live")
        self.launch.side_effect = OSError("cannot start")
        pending = cli.turn_result(self.store, "review")
        busy = sqlite3.OperationalError("database is locked")
        clock = [0]

        def advance(delay):
            clock[0] = 1

        with patch.object(cli, "turn_result", side_effect=[pending, busy, pending]), \
                patch.object(cli.time, "monotonic", side_effect=lambda: clock[0]), \
                patch.object(cli.time, "sleep", side_effect=advance):
            code, out, _ = self.invoke("wait", "review", "--timeout", "1", "--json")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["recovery_error"], "cannot start")

    def test_wait_launch_error_progress_clears_pending_warning(self):
        self.spawn()
        self.store.claim("review", "live")
        self.launch.side_effect = OSError("cannot start")
        clock = [0]

        def advance(delay):
            self.store.next_turn("review", "live")
            clock[0] = 1

        with patch.object(cli.time, "monotonic", side_effect=lambda: clock[0]), \
                patch.object(cli.time, "sleep", side_effect=advance):
            code, out, _ = self.invoke("wait", "review", "--timeout", "1", "--json")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["status"], "running")
        self.assertNotIn("recovery_error", json.loads(out))

    def test_wait_launch_error_live_progress_survives_repeated_failures(self):
        for name in ("transition", "stream", "followup", "behind", "append", "small", "older"):
            self.launch.side_effect = None
            self.spawn(name)
            self.store.claim(name, "live")
            if name != "transition":
                self.store.next_turn(name, "live")
            if name == "behind":
                self.store.enqueue(name, "second")
            log = self.root / name / ("turn-0001-follow-up-1" if name in {"followup", "small", "older"}
                                      else "turn-0001") / "events.jsonl"
            log.parent.mkdir(parents=True)
            log.touch()
            before = log.stat().st_mtime_ns
            if name in {"small", "older"}:
                primary = self.root / name / "turn-0001" / "events.jsonl"
                primary.parent.mkdir()
                primary.write_bytes(b"{}\n" * 10)
                os.utime(primary, ns=(before, before + 2_000_000_000))
            self.launch.reset_mock()
            self.launch.side_effect = OSError("cannot start")
            clock = [0]

            def advance(delay):
                clock[0] += cli.WAIT_RECOVERY_SECONDS
                self.assertLessEqual(clock[0], 3 * cli.WAIT_RECOVERY_SECONDS)
                if clock[0] == 2 * cli.WAIT_RECOVERY_SECONDS:
                    if name == "transition":
                        self.store.next_turn(name, "live")
                    elif name in {"append", "small"}:
                        with log.open("ab") as stream:
                            stream.write(b"{}\n")
                        os.utime(log, ns=(before, before))
                        self.assertEqual(log.stat().st_mtime_ns, before)
                    else:
                        os.utime(log, ns=(before, before + 1_000_000_000))
                if clock[0] == 3 * cli.WAIT_RECOVERY_SECONDS:
                    self.store.finish(name, "live", 1, {"answer": "first"})
                    if name == "behind":
                        self.store.next_turn(name, "live")
                        self.store.finish(name, "live", 2, {"answer": "second"})

            with ownership_lock.owned(worker.worker_lock_path(self.store, name)) as held, \
                    patch.object(cli.time, "monotonic", side_effect=lambda: clock[0]), \
                    patch.object(cli.time, "sleep", side_effect=advance):
                self.assertTrue(held)
                code, out, _ = self.invoke("wait", name, "--until-done", "--json")
            self.assertEqual(code, 0, name)
            self.assertEqual(self.launch.call_count, 3)
            self.assertEqual(json.loads(out)["answer"], "second" if name == "behind" else "first")

    def test_reappearing_stream_does_not_reset_failures(self):
        self.spawn()
        self.store.claim("review", "live")
        self.store.next_turn("review", "live")
        result, target = cli.turn_result(self.store, "review")
        log = self.root / "review" / "turn-0001" / "events.jsonl"
        log.parent.mkdir(parents=True)
        log.write_bytes(b"{}\n")
        stamp = log.stat().st_mtime_ns
        recovery = cli._WaitRecovery()
        recovery.observe(self.store, result, target)
        recovery.failures = 2
        log.unlink()
        recovery.observe(self.store, result, target)
        log.write_bytes(b"{}\n")
        os.utime(log, ns=(stamp, stamp))
        recovery.observe(self.store, result, target)
        self.assertEqual(recovery.failures, 2)

    def test_wait_launch_error_consecutive_limit_and_periodic_unowned(self):
        for name, attempts in (("stale", 3), ("claimed", 3), ("reset", 6), ("unowned", 2)):
            self.spawn(name)
            if name != "unowned":
                self.store.claim(name, "dead")
                if name != "claimed":
                    self.store.next_turn(name, "dead")
            self.launch.reset_mock()
            clock = [0]

            def recover(*args, **kwargs):
                if (name, self.launch.call_count) in {("reset", 3), ("unowned", 1)}:
                    return
                raise OSError("cannot start")

            def advance(delay):
                self.assertLess(self.launch.call_count, attempts)
                clock[0] += cli.WAIT_RECOVERY_SECONDS
                self.assertLess(clock[0], attempts * cli.WAIT_RECOVERY_SECONDS)

            self.launch.side_effect = recover
            with patch.object(cli.time, "monotonic", side_effect=lambda: clock[0]), \
                    patch.object(cli.time, "sleep", side_effect=advance):
                code, out, _ = self.invoke("wait", name, "--until-done", "--json")
            self.assertEqual(code, 1)
            self.assertEqual(self.launch.call_count, attempts)
            data = json.loads(out)
            self.assertEqual(data["status"], "error")
            self.assertIs(data["accepted"], True)
            self.assertEqual((data["name"], data["turn"]), (name, 1))
            self.assertIn(f"{name} turn 1 accepted", data["error"])
            self.assertIn("cannot start", data["error"])
            self.assertIn("Do not resubmit", data["error"])
            self.assertIn(f"wait_agent --turn 1 --until-done -- {name}", data["error"])
            self.assertIn("No owner recorded" if name == "unowned" else "Worker state unknown",
                          data["error"])
            self.assertEqual(self.store.result(name)["status"],
                             "queued" if name in {"unowned", "claimed"} else "running")

    def test_wait_launch_error_ignores_finished_turn_activity(self):
        self.spawn("Review")
        self.store.claim("Review", "owner")
        self.store.next_turn("Review", "owner")
        self.store.finish("Review", "owner", 1, {"answer": "first"})
        self.store.enqueue("Review", "next")
        self.store.next_turn("Review", "owner")
        log = self.root / "Review" / "turn-0001" / "events.jsonl"
        log.parent.mkdir(parents=True)
        log.touch()
        clock = [0]
        self.launch.side_effect = OSError("cannot start")

        def advance(delay):
            clock[0] += cli.WAIT_RECOVERY_SECONDS
            self.assertLessEqual(clock[0], 2 * cli.WAIT_RECOVERY_SECONDS)
            stamp = log.stat().st_mtime_ns + 1_000_000_000
            os.utime(log, ns=(stamp, stamp))

        with patch.object(cli.time, "monotonic", side_effect=lambda: clock[0]), \
                patch.object(cli.time, "sleep", side_effect=advance):
            code, out, _ = self.invoke("wait", "review", "--until-done", "--json")
        self.assertEqual(code, 1)
        data = json.loads(out)
        self.assertEqual((data["name"], data["turn"]), ("Review", 2))
        self.assertIs(data["accepted"], True)

    def test_wait_launch_error_after_owner_dies(self):
        self.spawn()
        self.launch.reset_mock()

        def recover(store, name, **kwargs):
            if self.launch.call_count <= 2:
                raise OSError("cannot start")
            worker.work(store, name)

        self.launch.side_effect = recover
        with ExitStack() as locks:
            self.assertTrue(locks.enter_context(ownership_lock.owned(
                worker.worker_lock_path(self.store, "review"))))
            self.store.claim("review", "owner")
            self.store.next_turn("review", "owner")
            clock = [0]

            def advance(delay):
                locks.close()
                clock[0] += delay
                self.assertLessEqual(clock[0], 2 * cli.WAIT_RECOVERY_SECONDS + 1)

            with patch.object(cli.time, "monotonic", side_effect=lambda: clock[0]), \
                    patch.object(cli.time, "sleep", side_effect=advance):
                code, out, err = self.invoke("wait", "review", "--until-done", "--json")
        self.assertEqual(code, 1)
        self.assertEqual(self.launch.call_count, 3)
        self.assertEqual(err.count("cannot start"), 2)
        self.assertIn("waiting continues", err)
        self.assertIn("recorded worker may have exited", err)
        self.assertIn(f"Retrying in {cli.WAIT_RECOVERY_SECONDS}s", err)
        self.assertIn("Worker exited", json.loads(out)["error"])

    def test_send_busy_refresh_preserves_accepted_turn(self):
        self.spawn()
        self.run_turn.side_effect = lambda *a, **kw: {"status": "failed", "error": "old"}
        worker.work(self.store, "review")
        with patch.object(Store, "get", side_effect=[
                self.store.get("review"), sqlite3.OperationalError("database is locked")]) as get:
            code, out, _ = self.invoke("send", "review", "--message", "again", "--json")
        get.assert_called_once()
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["updated"], self.store.get("review")["updated"])
        self.assertEqual((data["turn"], data["status"], data["error"]), (2, "queued", None))
        self.assertEqual(self.store.result("review", 2)["prompt"], "again")

    def test_wait_launch_error_after_worker_finished(self):
        self.spawn()
        self.run_turn.side_effect = self.successful

        def race(store, name, **kwargs):
            worker.work(store, name)
            raise OSError("cannot start")

        self.launch.side_effect = race
        code, out, _ = self.invoke("wait", "review", "--until-done", "--json")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["answer"], self.answer(1))

    def test_wait_launch_error_does_not_block_starting_worker(self):
        self.spawn()
        self.run_turn.side_effect = self.successful
        snapshot = cli.turn_result
        starting = []

        def fail(*args, **kwargs):
            starting.append(lambda: worker.work(self.store, "review"))
            raise OSError("cannot start")

        def probe(path, **kwargs):
            # A worker arriving while the probe holds the lock exits immediately.
            with ownership_lock.owned(path):
                starting.pop()()
            return False

        def read(*args):
            if starting:
                starting.pop()()
            return snapshot(*args)

        self.launch.side_effect = fail
        with patch.object(ownership_lock, "is_held", side_effect=probe) as check, \
                patch.object(cli, "turn_result", side_effect=read):
            code, out, _ = self.invoke("wait", "review", "--timeout", "0", "--json")
        check.assert_not_called()
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["answer"], self.answer(1))
        self.run_turn.assert_called_once()

    def test_status_recovers_despite_missing_activity_log(self):
        self.spawn("first")
        self.spawn("second")
        self.launch.reset_mock()
        vanished = Mock()
        vanished.stat.side_effect = FileNotFoundError("gone")
        with patch.object(Path, "glob", return_value=[vanished]):
            code, out, _ = self.invoke("status", "--json")
        self.assertEqual(code, 0)
        self.assertEqual([row["last_activity_s"] for row in json.loads(out)], [None, None])
        self.assertEqual([call.args[1] for call in self.launch.call_args_list], ["first", "second"])

    def test_status_launch_error_keeps_listing_and_recovers_other_workers(self):
        self.spawn("bad")
        self.spawn("good")
        self.run_turn.side_effect = self.successful

        def recover(store, name, *, cwd):
            self.assertEqual(Path(cwd), self.cwd)
            if name == "bad":
                raise OSError("cannot start")
            worker.work(store, name)

        self.launch.side_effect = recover
        code, out, err = self.invoke("status", "--json")
        self.assertEqual((code, err), (1, ""))
        bad, good = json.loads(out)
        self.assertEqual((bad["name"], bad["status"]), ("bad", "queued"))
        self.assertIn("cannot start", bad["recovery_error"])
        self.assertFalse(bad["error"])
        self.assertEqual(good["name"], "good")
        self.assertNotIn("recovery_error", good)
        self.assertEqual(self.store.result("good")["status"], "completed")
        code, out, _ = self.invoke("status")
        self.assertEqual(code, 1)
        self.assertIn("[claude:bad] Worker recovery failed: cannot start", out)
        self.assertIn("[claude:good] completed", out)

    def test_zero_wait_keeps_only_a_known_turn_under_exclusive_lock(self):
        self.launch.side_effect = launch_worker
        self.run_turn.side_effect = self.successful
        with ThreadPoolExecutor(1) as pool, closing(sqlite3.connect(self.store.path)) as writer:
            workers = []

            def start(argv, **kwargs):
                # Run only the worker that actually reached Popen. It must
                # finish after release without a second CLI command to start it.
                workers.append(pool.submit(worker.work, self.store, argv[-1]))

            for action, method, number, budget in (
                    ("spawn", "create", 1, "0"), ("send", "enqueue_snapshot", 2, "0"),
                    ("send", "enqueue_snapshot", 3, "0.15"), ("wait", "turn_snapshot", 4, "0"),
                    ("wait", "turn_snapshot", 5, "0.15")):
                original = getattr(Store, method)

                def contested(*args, **kwargs):
                    result = original(*args, **kwargs)
                    writer.execute("BEGIN EXCLUSIVE")
                    return result

                if action == "wait":
                    self.store.enqueue("Review", "abandoned")
                    args = ("--timeout", budget)
                else:
                    args = ("--message", "task", "--wait", budget)
                name = "Review" if action == "spawn" else "review"
                if action == "spawn":
                    args += ("--cwd", str(self.cwd))
                with patch.object(Store, method, contested), patch.object(
                        worker, "subprocess", wraps=worker.subprocess) as processes:
                    popen = processes.Popen
                    popen.side_effect = start
                    code, output, _ = self.invoke(action, name, *args, "--json")
                    self.assertEqual(code, 0, output)
                    result = json.loads(output)
                    self.assertNotIn("_worker", result)
                    self.assertEqual((result["status"], result["turn"]), ("queued", number))
                    popen.assert_called_once()
                    self.assertEqual(popen.call_args.args[0][-2:], ["_worker", "Review"])
                    self.assertEqual(Path(popen.call_args.kwargs["cwd"]), self.cwd)
                    writer.rollback()
                workers[-1].result()
                self.assertEqual(self.store.result(name, number)["answer"], self.answer(number))
                self.assertEqual(self.run_turn.call_count, number)
            writer.execute("BEGIN EXCLUSIVE")
            code, output, _ = self.invoke("wait", "review", "--timeout", "0", "--json")
            self.assertEqual(code, 1)
            self.assertIn("database is locked", output)

    def test_busy_profile_read_keeps_answer_and_hides_tool_arguments(self):
        self.spawn()
        self.store.claim("review", "owner")
        self.store.next_turn("review", "owner")
        command = "busy-profile-denied-command-7f39"
        self.store.finish("review", "owner", 1, {"answer": "saved answer",
            "permission_denials": [{"tool_name": "Bash", "tool_input": {"command": command}}]})
        with closing(sqlite3.connect(self.store.path)) as writer:
            snapshot = cli.turn_result

            def contested(*args):
                result = snapshot(*args)
                writer.execute("BEGIN EXCLUSIVE")
                return result

            with patch.object(cli, "turn_result", side_effect=contested):
                code, output, _ = self.invoke("wait", "review", "--timeout", "0")
        self.assertEqual(code, 0)
        self.assertIn("saved answer", output)
        self.assertNotIn(command, output)

    def test_zero_wait_caps_every_registry_connection(self):
        self.spawn()
        with patch.object(sqlite3, "connect", wraps=sqlite3.connect) as connect:
            code, _, _ = self.invoke("wait", "review", "--timeout", "0")
        self.assertEqual(code, 0)
        self.assertTrue(connect.called)
        for call in connect.call_args_list:
            self.assertEqual(call.kwargs["timeout"], 0)

    def test_until_done_reminds_every_thirty_minutes_without_polluting_json(self):
        self.spawn()
        pending = cli.turn_result(self.store, "review")
        result, target = pending
        completed = (result | {"status": "completed", "answer": "Done"}, target)
        clock = [0.0]
        jumps = iter([1799, 1, 1800, 1800])

        def advance(_delay):
            clock[0] += next(jumps)

        with patch.object(cli.time, "monotonic", side_effect=lambda: clock[0]), \
                patch.object(cli.time, "sleep", side_effect=advance), \
                patch.object(cli, "turn_result", side_effect=[pending, pending, pending, pending, completed]):
            code, output, stderr = self.invoke("wait", "review", "--until-done", "--json")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output)["answer"], "Done")
        self.assertEqual(stderr.count("Progress reminder:"), 2)
        self.assertIn("after 30 minutes", stderr)
        self.assertIn("after 60 minutes", stderr)
        self.assertNotIn("after 90 minutes", stderr)
        self.assertIn("Read-only reviews may leave the tree unchanged", stderr)

    def test_numeric_wait_does_not_emit_until_done_reminders(self):
        self.spawn()
        clock = [0.0]

        def advance(_delay):
            clock[0] += 1800

        with patch.object(cli.time, "monotonic", side_effect=lambda: clock[0]), \
                patch.object(cli.time, "sleep", side_effect=advance):
            code, output, stderr = self.invoke("wait", "review", "--timeout", "3600", "--json")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output)["status"], "queued")
        self.assertEqual(stderr, "")

    def test_until_done_recovers_worker_that_dies_after_initial_launch(self):
        self.spawn()
        clock = [0.0]
        launches = []

        def launch_or_recover(store, name, **kw):
            launches.append(clock[0])
            if len(launches) == 1:
                store.claim(name, "crashing-owner")
                store.next_turn(name, "crashing-owner")
            else:
                worker.work(store, name)

        with ExitStack() as locks:
            self.assertTrue(locks.enter_context(ownership_lock.owned(worker.worker_lock_path(self.store, "review"))))

            def advance(delay):
                self.assertEqual(delay, 1)
                clock[0] += delay
                self.assertLessEqual(clock[0], 61, "Unlimited wait failed to recover the dead worker")
                if clock[0] == 10:
                    # A hard process exit releases the OS lock without updating SQLite.
                    locks.close()

            self.launch.side_effect = launch_or_recover
            with patch.object(cli.time, "monotonic", side_effect=lambda: clock[0]), \
                    patch.object(cli.time, "sleep", side_effect=advance):
                code, output, stderr = self.invoke("wait", "review", "--until-done", "--json")
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(output)["status"], "failed")
        self.assertEqual(launches, [0, 60])
        self.assertEqual(stderr, "")
        self.run_turn.assert_not_called()

    def test_until_done_recovery_cadence_does_not_duplicate_live_provider(self):
        self.spawn()
        self.store.claim("review", "live-owner")
        self.store.next_turn("review", "live-owner")
        clock = [0.0]
        launches = []

        def recover(store, name, **kw):
            launches.append(clock[0])
            worker.work(store, name)
            self.assertEqual(store.get(name)["owner"], "live-owner")

        def advance(delay):
            self.assertEqual(delay, 1)
            clock[0] += delay
            self.assertLessEqual(clock[0], 125)
            if clock[0] == 125:
                self.store.finish("review", "live-owner", 1,
                                  {"status": "completed", "answer": "Original provider finished"})

        self.launch.side_effect = recover
        with ownership_lock.owned(worker.worker_lock_path(self.store, "review")) as held:
            self.assertTrue(held)
            with patch.object(cli.time, "monotonic", side_effect=lambda: clock[0]), \
                    patch.object(cli.time, "sleep", side_effect=advance):
                code, output, stderr = self.invoke("wait", "review", "--until-done", "--json")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output)["answer"], "Original provider finished")
        self.assertEqual(launches, [0, 60, 120])
        self.assertEqual(stderr, "")
        self.run_turn.assert_not_called()

    def test_optional_recovery_failure_preserves_wait_and_retries(self):
        self.spawn()
        probe = self.enter(patch.object(ownership_lock, "is_held", side_effect=PermissionError("denied")))
        self.assertTrue(self.enter(ownership_lock.owned(worker.worker_lock_path(self.store, "review"))))
        self.store.claim("review", "live-owner")
        self.store.next_turn("review", "live-owner")
        self.launch.reset_mock()
        self.launch.side_effect = [None, OSError("temporary launch failure"), None]
        clock = [0.0]

        def advance(delay):
            clock[0] += delay
            self.assertLessEqual(clock[0], 125)
            if clock[0] == 125:
                self.store.finish("review", "live-owner", 1,
                                  {"status": "completed", "answer": "Original provider finished"})

        with patch.object(cli.time, "monotonic", side_effect=lambda: clock[0]), \
                patch.object(cli.time, "sleep", side_effect=advance):
            code, output, stderr = self.invoke("wait", "review", "--until-done", "--json")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output)["answer"], "Original provider finished")
        self.assertEqual(self.launch.call_count, 3)
        self.assertIn("temporary launch failure; waiting continues", stderr)
        probe.assert_not_called()

    def test_resume_uses_same_session_and_retrieves_earlier_turn(self):
        self.spawn()
        original_session = self.store.get("review")["session_id"]
        calls = []

        def record(agent, turn, directory, cancelled, **kwargs):
            calls.append((agent["session_id"], turn["resume"], turn["prompt"]))
            return self.successful(agent, turn, directory, cancelled)

        self.run_turn.side_effect = record
        worker.work(self.store, "review")
        self.invoke("send", "review", "--message", "second private prompt")
        worker.work(self.store, "review")
        self.assertEqual(calls, [(original_session, False, "private prompt"),
                                 (original_session, True, "second private prompt")])
        code, output, _ = self.invoke("result", "review", "--turn", "1", "--json")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output)["answer"], self.answer(1))
        self.assertNotIn("prompt", json.loads(output))
        code, output, _ = self.invoke("list_agents", "--json")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output)[0]["status"], "completed")

    def test_interrupt_active_turn_text_receipt(self):
        self.spawn()
        self.store.claim("review", "live")
        self.store.next_turn("review", "live")
        code, out, err = self.invoke("interrupt_agent", "review")
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertIn("[claude:review] interrupt_requested · turn 1", out)
        self.assertTrue(self.store.cancelled("review", "live"))

    def test_interrupt_active_turn_and_followup_relaunches_after_unlock(self):
        self.spawn()

        def interrupted(agent, turn, directory, cancelled, **kwargs):
            self.assertFalse(cancelled())
            code, out, _ = self.invoke("interrupt_agent", "review", "--json")
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out)["status"], "interrupt_requested")
            self.assertTrue(cancelled())
            self.invoke("followup_task", "review", "--message", "after interruption")
            outcome = self.successful(agent, turn, directory, cancelled)
            outcome["status"] = "interrupted"
            return outcome

        self.run_turn.side_effect = interrupted
        worker.work(self.store, "review")
        self.assertEqual(self.store.result("review", 1)["status"], "interrupted")
        self.assertEqual(self.store.result("review", 2)["status"], "queued")
        self.worker_launch.assert_called_once()
        self.run_turn.side_effect = self.successful
        worker.work(self.store, "review")
        self.assertEqual(self.store.result("review", 2)["status"], "completed")

    def test_live_os_lock_prevents_recovery_and_duplicate_provider(self):
        self.spawn()
        self.store.claim("review", "live-owner")
        self.store.next_turn("review", "live-owner")
        with ownership_lock.owned(worker.worker_lock_path(self.store, "review")) as held:
            self.assertTrue(held)
            worker.work(self.store, "review")
            self.assertEqual(self.store.get("review")["owner"], "live-owner")
            self.assertEqual(self.store.result("review", 1)["status"], "running")
        self.run_turn.assert_not_called()

    def test_released_crashed_worker_lock_recovers_then_runs_followup(self):
        self.spawn()
        self.store.claim("review", "dead-owner")
        self.store.next_turn("review", "dead-owner")
        self.store.enqueue("review", "after crash")
        self.run_turn.side_effect = self.successful
        worker.work(self.store, "review")
        self.assertEqual(self.store.result("review", 1)["status"], "failed")
        self.assertEqual(self.store.result("review", 2)["status"], "completed")
        self.assertFalse(self.run_turn.call_args.args[1]["resume"])

    def test_enqueue_after_empty_claim_relaunches_after_unlock(self):
        self.spawn()
        self.store.interrupt("review")
        original_claim = self.store.claim

        def raced_claim(name, owner):
            claimed = original_claim(name, owner)
            self.assertFalse(claimed)
            self.store.enqueue(name, "racing followup")
            # The sender's launched worker encounters the still-held lock.
            worker.work(Store(self.root), name)
            return claimed

        with patch.object(self.store, "claim", side_effect=raced_claim):
            worker.work(self.store, "review")
        self.worker_launch.assert_called_once_with(self.store, "review", cwd=str(self.cwd))

    def test_unexpected_worker_failure_relaunches_preserved_followup(self):
        self.spawn()
        self.store.enqueue("review", "second")
        self.run_turn.side_effect = RuntimeError("fake transport failure")
        try:
            worker.work(self.store, "review")
        except RuntimeError:
            pass
        self.assertEqual(self.store.result("review", 1)["status"], "failed")
        self.assertEqual(self.store.result("review", 2)["status"], "queued")
        self.worker_launch.assert_called_once()

    def test_logs_tail_only_emits_public_activity(self):
        self.spawn()
        self.store.claim("review", "live-owner")
        self.store.next_turn("review", "live-owner")
        directory = self.root / "review" / "turn-0001"
        directory.mkdir(parents=True, exist_ok=True)

        def record(kind, *blocks):
            return json.dumps({"type": kind, "message": {"content": blocks}}).encode() + b"\n"

        request = {"type": "tool_use", "name": "Bash", "input": {"command": "SECRET"}}
        reply = {"type": "tool_result", "content": "SECRET"}
        partial = record("assistant", request | {"name": "Edit"})
        stream = directory / "events.jsonl"
        stream.write_bytes(
            record("assistant", {"type": "thinking", "thinking": "SECRET"},
                   {"type": "text", "text": "SECRET"}, request,
                   request | {"name": "Bash\nSECRET"}, request | {"name": "SECRET"}) +
            b'\xff\n{bad SECRET\nnull\n{"message":{"content":42}}\n' +
            record("user", reply, request, reply) + b'{"type":"result","result":"SECRET"}\n' +
            partial.rstrip())
        metadata = {"name": "review", "turn": 1, "status": "running",
                    "log_dir": str(directory), "follow_up_log_dirs": []}
        args = ("logs", "review")
        self.assertEqual(json.loads(self.invoke(*args, "--json")[1]), metadata)
        header = f"[claude:review] running · turn 1\nLogs: {directory}\n"
        self.assertEqual(self.invoke(*args), (0, header, ""))
        expected = ["Tool request: Bash", "Tool request: other", "Tool request: other",
                    "Tool results: 2"]
        code, output, errors = self.invoke(*args, "--tail", "4", "--json")
        self.assertEqual((code, errors), (0, ""))
        self.assertEqual(json.loads(output), metadata | {"activity": expected})
        self.assertEqual(self.invoke(*args, "--tail", "2"),
                         (0, header + "Tool request: other\nTool results: 2\n", ""))
        with stream.open("ab") as file:
            file.write(b"\n")
        self.assertEqual(self.invoke(*args, "--tail", "1")[1], header + "Tool request: Edit\n")
        # A valid-looking suffix of a clipped record must not become an event.
        stream.write_bytes(b"prefix" + partial + record("user", reply))
        with patch.object(cli.activity, "_SCAN_BYTES", len(partial + record("user", reply))):
            self.assertEqual(self.invoke(*args, "--tail", "2")[1], header + "Tool results: 1\n")

    def test_logs_tail_selects_turn_and_includes_live_follow_up(self):
        self.spawn()
        self.store.enqueue("review", "next")
        for suffix, name in [("", "Read"), ("-follow-up-1", "Write")]:
            directory = self.root / "review" / ("turn-0001" + suffix)
            directory.mkdir(parents=True, exist_ok=True)
            event = {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": name}]}}
            (directory / "events.jsonl").write_text(json.dumps(event) + "\n", encoding="utf-8")
        args = ("logs", "review", "--json", "--tail", "100")
        latest = json.loads(self.invoke(*args)[1])
        self.assertEqual((latest["turn"], latest["activity"]), (2, []))
        first = json.loads(self.invoke(*args, "--turn", "1")[1])
        self.assertEqual(first["activity"], ["Tool request: Read", "Tool request: Write"])

    def test_logs_tail_bounds(self):
        for size in ("-1", "0", "101", "invalid"):
            with self.subTest(size=size), self.assertRaises(SystemExit) as error:
                self.invoke("logs", "review", "--tail", size)
            self.assertEqual(error.exception.code, 2)

    def test_fake_stream_process_preserves_logs_but_exposes_only_final_result(self):
        self.spawn(message="secret prompt")
        script = (
            "import json,sys; request=json.loads(sys.stdin.readline()); "
            "print(json.dumps({'type':'assistant','message':{'content':'intermediate chatter'}}),flush=True); "
            "base={'type':'result','subtype':'success','is_error':False,'session_id':request['session_id']}; "
            "print(json.dumps(dict(base,uuid='a',result='Reviewed successfully\\n## Coverage\\nnone',"
            "usage={'output_tokens':12},total_cost_usd=0.1))); "
            "print(json.dumps({'type':'keep_alive'})); "
            "print(json.dumps({'type':'keep_alive'})); "
            "print(json.dumps(dict(base,uuid='b',result='Background check passed',"
            "usage={'output_tokens':18},total_cost_usd=0.2)))"
        )
        self.run_turn.side_effect = protocol.run_turn
        # The subject is the stream, not the review hook: the fake CLI never
        # loads it, and a tree without the built ask_user_gate.exe (a slot) would
        # fail the turn before it starts. The hook check is
        # test_claude_agent_protocol's (`verify_review_gate`).
        with patch.object(protocol, "command", return_value=[sys.executable, "-u", "-c", script]), \
                patch.object(protocol, "verify_review_gate") as verify:
            worker.work(self.store, "review")
        verify.assert_called_once()  # the review turn still asks for its gate
        code, output, _ = self.invoke("result", "review", "--json")
        self.assertEqual(code, 0)
        result = json.loads(output)
        answer = "Reviewed successfully\n## Coverage\nnone\n\nBackground check passed"
        self.assertEqual(result["answer"], answer)
        self.assertTrue(result["expect_met"])
        self.assertEqual(result["follow_ups"], 0)
        self.assertEqual(result["usage"], {"output_tokens": 30})
        self.assertEqual(result["total_cost_usd"], 0.2)
        self.assertEqual(self.store.get("review")["answer"], answer)
        directory = self.root / "review" / "turn-0001"
        self.assertEqual((directory / "answer.md").read_text(encoding="utf-8"), answer)
        self.assertEqual(json.loads((directory / "result.json").read_text(encoding="utf-8"))["answer"], answer)
        self.assertNotIn("secret prompt", output)
        self.assertNotIn("intermediate chatter", output)
        self.assertIn("intermediate chatter", (self.root / "review" / "turn-0001" / "events.jsonl").read_text())
        code, output, _ = self.invoke("logs", "review", "--json")
        self.assertEqual(code, 0)
        self.assertEqual(Path(json.loads(output)["log_dir"]), self.root / "review" / "turn-0001")

    def test_database_error_preserves_json_contract(self):
        self.store.path.write_bytes(b"invalid sqlite database")
        code, output, stderr = self.invoke("status", "--json")
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(output)["status"], "error")
        self.assertIn("database", json.loads(output)["error"])
        self.assertEqual(stderr, "")

    def test_submit_and_wait_returns_the_submitted_turn(self):
        self.run_turn.side_effect = self.successful
        self.launch.side_effect = lambda store, name, **kw: worker.work(store, name)
        code, output, _ = self.invoke("spawn", "review", "--cwd", str(self.cwd),
                                      "--message", "one", "--wait", "0", "--json")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output)["answer"], self.answer(1))
        code, output, _ = self.invoke("send", "review", "--message", "two",
                                      "--wait", "0", "--json")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output)["turn"], 2)
        self.assertEqual(json.loads(output)["answer"], self.answer(2))

    def stored_expect(self, name, turn):
        with closing(sqlite3.connect(self.store.path)) as db:
            return db.execute("SELECT expect FROM turns WHERE name = ? AND turn = ?",
                              (name, turn)).fetchone()[0]

    def test_expect_defaults_to_the_review_contract_of_each_turns_message(self):
        """The review profile's default is `coverage_expect` of THAT turn's
        message, as `codex_agent --role reviewer` resolves it; `configured`
        has no answer contract; an explicit flag wins, empty included."""
        questions = "Review abc123.\n1. first\n2. second\n"
        self.assertEqual(self.spawn(message=questions)[0], 0)
        self.assertEqual(self.stored_expect("review", 1), coverage_expect(questions))
        self.invoke("send", "review", "--message", "continue")
        self.assertEqual(self.stored_expect("review", 2), "^## Coverage")
        self.invoke("send", "review", "--message", "1. again", "--expect=")
        self.assertEqual(self.stored_expect("review", 3), "")
        self.invoke("spawn", "edit", "--cwd", str(self.cwd), "--profile", "configured",
                    "--message", questions)
        self.assertEqual(self.stored_expect("edit", 1), "")
        self.invoke("send", "edit", "--message", "more", "--expect", "^## Verdict")
        self.assertEqual(self.stored_expect("edit", 2), "^## Verdict")
        self.launch.reset_mock()
        code, _, stderr = self.invoke("spawn", "broken", "--cwd", str(self.cwd),
                                      "--message", "task", "--expect", "(")
        self.assertEqual(code, 1)
        self.assertIn("Invalid --expect regex", stderr)
        self.assertNotIn("broken", [agent["name"] for agent in self.store.list()])
        self.launch.assert_not_called()

    def test_an_incomplete_review_is_followed_up_once_in_the_same_session(self):
        questions = "Review abc123.\n1. first\n2. second\n"
        self.spawn(message=questions)
        session = self.store.get("review")["session_id"]
        calls = []

        def provider(agent, turn, directory, cancelled, **kwargs):
            calls.append((agent["session_id"], turn, directory))
            answer = ("## Findings\nnone\n## Coverage\n2: answered" if len(calls) == 1
                      else "## Coverage\n1: nothing found\n2: answered")
            # Usage sums across results (protocol.add_usage), cost is cumulative.
            return {"status": "completed", "answer": answer, "session_id": agent["session_id"],
                    "duration_s": 2.0, "total_cost_usd": 0.25 * len(calls),
                    "usage": {"output_tokens": 100 // len(calls), "service_tier": "standard",
                              "output_tokens_details": {"thinking_tokens": 10},
                              "iterations": [{"n": len(calls)}]},
                    "log_dir": str(directory)}

        self.run_turn.side_effect = provider
        worker.work(self.store, "review")
        pattern = coverage_expect(questions)
        joined = ("## Findings\nnone\n## Coverage\n2: answered\n\n"
                  "## Coverage\n1: nothing found\n2: answered")
        self.assertEqual(len(calls), 2)
        self.assertEqual([call[0] for call in calls], [session, session])
        self.assertEqual(calls[1][1], {"turn": 1, "resume": True,
                                       "prompt": EXPECT_FOLLOWUP_PROMPT.format(pattern=pattern)})
        follow_up_dir = self.root / "review" / "turn-0001-follow-up-1"
        self.assertEqual(calls[1][2], follow_up_dir)
        result = self.store.result("review", 1)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["answer"], joined)
        self.assertEqual((result["follow_ups"], result["expect"], result["expect_met"]),
                         (1, pattern, True))
        self.assertEqual((result["duration_s"], result["total_cost_usd"]), (4.0, 0.5))
        self.assertEqual(result["usage"], {"output_tokens": 150, "service_tier": "standard",
                                           "output_tokens_details": {"thinking_tokens": 20},
                                           "iterations": [{"n": 1}, {"n": 2}]})
        turn_dir = self.root / "review" / "turn-0001"
        self.assertEqual(result["log_dir"], str(turn_dir))
        self.assertEqual(result["follow_up_log_dirs"], [str(follow_up_dir)])
        # The directory `Logs:` names holds the merged answer, not the first.
        self.assertEqual((turn_dir / "answer.md").read_text(encoding="utf-8"), joined)
        self.assertEqual(json.loads((turn_dir / "result.json").read_text(encoding="utf-8"))["answer"],
                         joined)
        code, output, _ = self.invoke("result", "review")
        self.assertEqual(code, 0)
        # Literal, not `followed_up_note(...)`: the oracle must not share the
        # wording it checks (the codex_agent twin pins the same line).
        self.assertIn(f"1 follow-up(s): the first answer lacked /{pattern}/", output)
        self.assertIn(f"Follow-up logs: {follow_up_dir}", output)
        self.assertNotIn("Incomplete", output)
        code, output, _ = self.invoke("logs", "review", "--json")
        self.assertEqual(json.loads(output)["follow_up_log_dirs"], [str(follow_up_dir)])

    def test_one_follow_up_only_and_a_failed_one_keeps_the_first_answer(self):
        for second in ("still incomplete", "failed"):
            with self.subTest(second=second):
                name = f"review-{second.split()[0]}"
                self.spawn(name=name, message="Review.\n1. only\n")
                calls = []

                def provider(agent, turn, directory, cancelled, **kwargs):
                    calls.append(turn)
                    if len(calls) == 2 and second == "failed":
                        # No result event: no usage, no cost, stderr only.
                        return {"status": "failed", "log_dir": str(directory),
                                "error": "Claude exited 1 without a result event; see stderr.log"}
                    return {"status": "completed", "answer": f"answer {len(calls)}",
                            "usage": {"output_tokens": 40}, "total_cost_usd": 0.5}

                self.run_turn.side_effect = provider
                worker.work(self.store, name)
                self.assertEqual(len(calls), 2)
                result = self.store.result(name, 1)
                follow_up_dir = self.root / name / "turn-0001-follow-up-1"
                code, output, _ = self.invoke("result", name)
                self.assertIn(f"Follow-up logs: {follow_up_dir}", output)
                if second == "failed":
                    self.assertEqual(result["status"], "failed")
                    self.assertEqual(result["answer"], "answer 1")
                    self.assertIn(f"see stderr.log (logs: {follow_up_dir}); the first answer is kept",
                                  result["error"])
                    self.assertNotIn("expect_met", result)
                    # A missing measurement stays missing, not one attempt's figure.
                    self.assertEqual((result["usage"], result["total_cost_usd"]), ({}, None))
                    self.assertEqual(code, 1)
                else:
                    self.assertEqual(result["status"], "completed")
                    self.assertEqual(result["answer"], "answer 1\n\nanswer 2")
                    self.assertIs(result["expect_met"], False)
                    self.assertEqual(code, 0)
                    self.assertIn("Incomplete: the answer still lacks /", output)
                    self.assertIn("after 1 follow-up(s)", output)

    def test_busy_finish_retries_only_the_rolled_back_answer(self):
        self.spawn()
        self.run_turn.side_effect = self.successful
        finish = self.store.finish
        with closing(sqlite3.connect(self.store.path)) as reader:
            def blocked(*args):
                if calls.call_count == 1:
                    reader.execute("BEGIN")
                    reader.execute("SELECT * FROM agents").fetchall()
                    try:
                        return finish(*args)
                    finally:
                        reader.rollback()
                        self.store.interrupt("review")
                return finish(*args)

            with patch.object(state, "_BUSY_TIMEOUT_S", 0), patch.object(
                    self.store, "finish", side_effect=blocked) as calls:
                worker.work(self.store, "review")
        self.assertEqual(calls.call_count, 2)
        self.run_turn.assert_called_once()
        result = self.store.result("review")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["answer"], self.answer(1))
        self.assertTrue(result["cancel_requested"])
        self.assertIsNone(self.store.get("review")["owner"])

    def test_finish_retry_is_bounded_and_requires_a_known_rollback(self):
        for name, error, attempts in (
                ("busy", state.FinishBusy("database is locked"), 2),
                ("unknown", sqlite3.OperationalError("database is locked"), 1),
                ("fatal", sqlite3.OperationalError("disk I/O error"), 1)):
            with self.subTest(name=name):
                self.spawn(name)
                self.store.enqueue(name, "next")
                self.run_turn.reset_mock()
                self.run_turn.side_effect = self.successful
                with patch.object(self.store, "finish", side_effect=error) as calls:
                    worker.work(self.store, name)
                self.assertEqual(calls.call_count, attempts)
                self.run_turn.assert_called_once()
                self.assertIsNone(self.store.get(name)["owner"])
                self.assertEqual(self.store.result(name, 1)["status"], "failed")
                self.assertEqual(self.store.result(name, 2)["status"], "queued")

    def test_busy_before_optional_follow_up_keeps_first_answer(self):
        for name, timeout in (("fraction", 1), ("unlimited", 0)):
            self.store.create(name, self.cwd, {"turn_timeout": timeout}, "task", "missing")
            self.store.claim(name, "owner")
            turn = self.store.next_turn(name, "owner")
            clock = [1.0]
            with closing(sqlite3.connect(self.store.path)) as writer:
                def complete(*args, **kwargs):
                    clock[0] = 1.9995  # SQLite truncates the remaining 0.5 ms to zero.
                    writer.execute("BEGIN EXCLUSIVE")
                    return {"status": "completed", "answer": "first"}

                self.run_turn.reset_mock()
                self.run_turn.side_effect = complete
                with patch.object(follow_up, "monotonic", lambda: clock[0]), \
                        patch.object(state.time, "monotonic", lambda: clock[0]), \
                        patch.object(state, "_BUSY_TIMEOUT_S", 20 if timeout else 0):
                    outcome = follow_up.answer_turn(self.store, name, "owner", turn, self.cwd / name)
            self.run_turn.assert_called_once()
            self.assertEqual(outcome["answer"], "first")
            self.assertFalse(outcome["expect_met"])
            self.assertEqual(outcome["follow_ups"], 0)

    def test_one_deadline_bounds_the_turn_and_its_follow_up(self):
        """`--turn-timeout` bounds the logical turn: the follow-up gets the
        first call's absolute deadline, and none at all once it is spent."""
        for timeout, first_takes, follows in ((100, 40, True), (100, 100, False), (0, 500, True)):
            with self.subTest(timeout=timeout, first_takes=first_takes):
                name = f"deadline-{timeout}-{first_takes}"
                self.invoke("spawn", name, "--cwd", str(self.cwd), "--message", "Review.\n1. only\n",
                            "--turn-timeout", str(timeout))
                clock = [1000.0]
                deadlines = []

                def provider(agent, turn, directory, cancelled, **kwargs):
                    deadlines.append(kwargs["deadline"])
                    clock[0] += first_takes
                    return {"status": "completed", "answer": f"answer {len(deadlines)}"}

                self.run_turn.side_effect = provider
                with patch.object(follow_up, "monotonic", lambda: clock[0]):
                    worker.work(self.store, name)
                expected = 1000.0 + timeout if timeout else None
                self.assertEqual(deadlines, [expected, expected] if follows else [expected])
                result = self.store.result(name, 1)
                self.assertEqual(result["follow_ups"], 1 if follows else 0)
                self.assertIs(result["expect_met"], False)

    def test_no_follow_up_after_a_cancel_request_or_under_configured(self):
        self.spawn(message="Review.\n1. only\n")
        self.invoke("spawn", "edit", "--cwd", str(self.cwd), "--profile", "configured",
                    "--message", "Edit.\n1. only\n")
        calls = []

        def cancelling(agent, turn, directory, cancelled, **kwargs):
            calls.append(agent["name"])
            if agent["name"] == "review":
                self.store.interrupt("review")
            return {"status": "completed", "answer": "no contract here"}

        self.run_turn.side_effect = cancelling
        worker.work(self.store, "review")
        worker.work(self.store, "edit")
        self.assertEqual(calls, ["review", "edit"])
        self.assertEqual(self.store.result("review", 1)["answer"], "no contract here")
        self.assertEqual(self.store.result("edit", 1)["status"], "completed")

    def test_status_recent_window_named_lookup_and_full_history(self):
        self.run_turn.side_effect = self.successful
        now = 2_000_000_000
        for name, days in [("old", 4), ("recent", 2)]:
            with patch.object(cli.time, "time", return_value=now - days * 86400):
                self.spawn(name)
                worker.work(self.store, name)
        with patch.object(cli.time, "time", return_value=now):
            with patch.object(cli, "brief", wraps=cli.brief) as brief:
                code, output, _ = self.invoke("list_agents")
                self.assertEqual(code, 0)
                self.assertIn("[claude:recent]", output)
                self.assertNotIn("[claude:old]", output)
                self.assertIn("status --all", output)
                brief.assert_called_once()
            for flags in [("--days", "0"), ("--days", "5"), ("--all", "--days", "1")]:
                self.assertIn("[claude:old]", self.invoke("status", *flags)[1])
            self.assertNotIn("[claude:recent]", self.invoke("status", "--days", "1")[1])
            self.assertIn("[claude:old]", self.invoke("status", "OLD", "--days", "1")[1])
            for flags in [(), ("--all",)]:
                rows = json.loads(self.invoke("list_agents", "--json", *flags)[1])
                self.assertEqual([row["name"] for row in rows], ["old", "recent"])
            rows = json.loads(self.invoke("status", "--json", "--days", "3")[1])
            self.assertEqual([row["name"] for row in rows], ["recent"])

    def test_status_samples_only_idle_agents(self):
        now = 2_000_000_000
        with patch.object(cli.time, "time", return_value=now - 4 * 86400):
            self.spawn("old")
            self.store.interrupt("old")
            self.spawn("stopping")
            self.store.claim("stopping", "owner")
            self.store.next_turn("stopping", "owner")
            self.store.interrupt("stopping")
        for updated, name in [(now - 1, "zulu"), (now - 2, "middle"), (now - 3, "alpha"), (0, "undated")]:
            with patch.object(cli.time, "time", return_value=updated):
                self.spawn(name)
                self.store.interrupt(name)
        self.launch.reset_mock()
        with patch.object(cli.time, "time", return_value=now), patch.object(cli, "STATUS_IDLE_LIMIT", 2):
            with patch.object(cli, "brief", wraps=cli.brief) as brief:
                output = self.invoke("list_agents")[1]
                self.assertEqual(brief.call_count, 3)
            self.assertEqual([call.args[1] for call in self.launch.call_args_list], ["stopping"])
            self.assertLess(output.index("[claude:stopping]"), output.index("[claude:zulu]"))
            self.assertLess(output.index("[claude:zulu]"), output.index("[claude:middle]"))
            self.assertIn("(2 more idle agent(s)", output)
            self.assertIn("(1 agent(s) idle for over", output)
            self.assertIn("status --days 3", output)
            self.assertIn("status --all", output)
            for flags, count in [(("--days", "3"), 5), (("--all",), 6), (("--running",), 1)]:
                self.assertEqual(self.invoke("status", *flags)[1].count("[claude:"), count)
            self.assertIn("[claude:alpha]", self.invoke("status", "alpha")[1])
            rows = json.loads(self.invoke("status", "--json")[1])
            self.assertEqual([r["name"] for r in rows],
                             ["alpha", "middle", "old", "stopping", "undated", "zulu"])

    def test_status_running_keeps_recovery_until_interrupt_releases_owner(self):
        with patch.object(cli.time, "time", return_value=100):
            for name in ["queued", "running", "stopping", "stopped"]:
                self.spawn(name)
            for name in ["running", "stopping"]:
                self.store.claim(name, "owner")
                self.store.next_turn(name, "owner")
            self.store.interrupt("stopping")
            self.store.interrupt("stopped")
        self.launch.reset_mock()
        code, output, _ = self.invoke("status", "--running", "--days", "1", "--json")
        self.assertEqual(code, 0)
        names = ["queued", "running", "stopping"]
        self.assertEqual([row["name"] for row in json.loads(output)], names)
        self.assertEqual([call.args[1] for call in self.launch.call_args_list], names)
        self.store.recover("stopping")
        output = self.invoke("list_agents", "--running")[1]
        self.assertIn("[claude:running]", output)
        self.assertIn("[claude:queued]", output)
        self.assertNotIn("[claude:stopp", output)
        self.assertIn("2 idle", output)
        self.assertIn("interrupted", self.invoke("status", "stopped")[1])

    def test_status_preserves_records_of_unknown_age(self):
        self.spawn("legacy")
        self.store.interrupt("legacy")
        with closing(sqlite3.connect(self.store.path)) as db, db:
            db.execute("UPDATE agents SET updated = 'unknown'")
        self.assertIn("[claude:legacy]", self.invoke("status")[1])
        self.assertEqual(json.loads(self.invoke("status", "--running", "--json")[1]), [])

    def test_status_reports_stream_liveness_without_content(self):
        self.spawn()
        directory = self.root / "review" / "turn-0001"
        directory.mkdir(parents=True)
        (directory / "events.jsonl").write_text("private stream", encoding="utf-8")
        code, output, _ = self.invoke("status", "review", "--json")
        self.assertEqual(code, 0)
        result = json.loads(output)[0]
        self.assertIsInstance(result["last_activity_s"], (int, float))
        self.assertIn("updated", result)
        self.assertNotIn("private stream", output)

    def test_interrupt_busy_after_commit_still_launches_and_reports_receipt(self):
        original = Store.request_interrupt
        for name, flags, recorded in (("Active", ("--json",), True), ("Idle", ("--json",), False),
                                      ("Text", (), True)):
            self.launch.side_effect = None
            self.spawn(name)
            if not recorded:
                self.store.interrupt(name)
            with closing(sqlite3.connect(self.store.path)) as writer:
                def contested(*args):
                    receipt = original(*args)
                    writer.execute("BEGIN EXCLUSIVE")
                    return receipt

                self.launch.side_effect = launch_worker
                with patch.object(Store, "request_interrupt", contested), \
                        patch.object(state, "_BUSY_TIMEOUT_S", 0), \
                        patch.object(worker.subprocess, "Popen") as popen:
                    code, out, err = self.invoke("interrupt", name.lower(), *flags)
                    popen.assert_called_once()
                    self.assertEqual(popen.call_args.args[0][-1], name)
                    self.assertEqual(popen.call_args.kwargs["cwd"], str(self.cwd))
            self.assertEqual(code, 1)
            if flags:
                data = json.loads(out)
                self.assertEqual((data["name"], data["status"]), (name, "error"))
                self.assertIs(data["interrupt_recorded"], recorded)
                message = data["error"]
            else:
                self.assertEqual(out, "")
                message = err
            self.assertIn("Interrupt request recorded" if recorded else "No queued or running turns", message)
            self.assertIn("Status refresh failed: database is locked", message)
            self.assertNotIn("Worker launch failed", message)
            self.assertIn(f"status -- {name}", message)
            self.assertEqual(self.store.result(name)["status"], "interrupted")

    def test_interrupt_launch_error_reports_commit_and_status_recovers(self):
        for name, flags in (("Text", ()), ("Json", ("--json",))):
            self.launch.side_effect = None
            self.spawn(name)
            self.store.claim(name, "dead")
            self.store.next_turn(name, "dead")
            self.store.enqueue(name, "queued")
            self.launch.side_effect = OSError("cannot start")
            code, out, err = self.invoke("interrupt", name.lower(), *flags)
            self.assertEqual(code, 1)
            if flags:
                self.assertEqual(err, "")
                data = json.loads(out)
                self.assertEqual((data["name"], data["status"]), (name, "error"))
                self.assertIs(data["interrupt_recorded"], True)
                message = data["error"]
            else:
                self.assertEqual(out, "")
                message = err
            self.assertIn("Interrupt request recorded", message)
            self.assertIn("Worker launch failed: cannot start", message)
            self.assertIn(f"--state-dir {protocol.shell_quote(str(self.root))} status -- {name}", message)
            self.assertTrue(self.store.cancelled(name, "dead"))
            self.assertEqual(self.store.result(name, 2)["status"], "interrupted")
            self.launch.side_effect = lambda store, name, **kw: worker.work(store, name)
            self.assertEqual(self.invoke("status", "--", name)[0], 0)
            self.assertIsNone(self.store.get(name)["owner"])
            self.assertEqual(self.store.result(name, 1)["status"], "interrupted")
            self.run_turn.assert_not_called()

    def test_interrupt_launch_error_without_pending_work(self):
        self.spawn()
        self.run_turn.side_effect = self.successful
        worker.work(self.store, "review")
        self.launch.side_effect = OSError("cannot start")
        code, out, _ = self.invoke("interrupt", "review", "--json")
        self.assertEqual(code, 1)
        data = json.loads(out)
        self.assertIs(data["interrupt_recorded"], False)
        self.assertIn("No queued or running turns", data["error"])
        self.assertEqual(self.store.get("review")["status"], "completed")

    def test_interrupt_completed_turn_before_owner_release(self):
        self.spawn()
        self.store.claim("review", "live")
        self.store.next_turn("review", "live")
        self.store.finish("review", "live", 1, {"answer": "done"})
        code, out, _ = self.invoke("interrupt", "review", "--json")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["status"], "completed")
        self.assertEqual(self.store.get("review")["owner"], "live")

    def test_interrupt_idle_completed_agent_preserves_status(self):
        self.spawn()
        self.run_turn.side_effect = self.successful
        worker.work(self.store, "review")
        code, output, _ = self.invoke("interrupt", "review", "--json")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output)["status"], "completed")

    def test_context_pressure_is_visible_on_result_status_and_send_receipt(self):
        self.spawn()
        context = {"model": "primary", "input_tokens": 450000,
                   "context_window": 1000000, "used_percent": 45.0, "warning": True}

        def report(agent, turn, directory, cancelled, **kwargs):
            kwargs["on_context"](context)
            return self.successful(agent, turn, directory, cancelled) | {"context": context}

        self.run_turn.side_effect = report
        worker.work(self.store, "review")
        for args in (("result", "review"), ("status", "review"),
                     ("send", "review", "--message", "same task followup")):
            code, output, _ = self.invoke(*args)
            self.assertEqual(code, 0)
            self.assertIn("45.0%", output)
            self.assertIn("Give new large tasks to a fresh spawn_agent", output)
        code, output, _ = self.invoke("status", "review", "--json")
        self.assertEqual(json.loads(output)[0]["context"], context)


if __name__ == "__main__":
    unittest.main()
