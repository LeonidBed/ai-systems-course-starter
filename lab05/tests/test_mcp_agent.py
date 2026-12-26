import asyncio
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from make_demo import write_demo
from src.agent import execute
from src.data import load_cases, load_catalog
from src.llm import Reply
from src.mcp_client import MCPError, connect
from src.policy import PolicyError, authorize_call, target_record
from src.state import StateStore, read_actions

RUN_CASE = Path(__file__).resolve().parents[1] / "run_case.py"


class OfflineAgentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.data = self.root / "data"
        write_demo(self.data)
        self.cases = {c["id"]: c for c in load_cases(self.data, "demo")}

    def test_runtime_never_requires_oracle_file(self):
        oracle = self.data / "oracle_demo.jsonl"
        hold = self.data / "oracle.hold"
        oracle.rename(hold)
        try:
            records, policies = load_catalog(self.data)
            cases = load_cases(self.data, "demo")
            self.assertEqual(len(records), 5)
            self.assertEqual(len(policies), 1)
            self.assertEqual(len(cases), 6)
        finally:
            hold.rename(oracle)

    def test_real_stdio_discovery_read_and_error(self):
        async def check():
            async with connect(self.data, self.root / "actions.sqlite", "register", False) as client:
                record = await client.call("get_record", {"record_id": "R01"})
                self.assertEqual(record["policy_id"], "P01")
                policy = await client.call("get_policy", {"policy_id": "P01"})
                self.assertIn("ESCALATE", policy["allowed_codes"])
                with self.assertRaises(MCPError):
                    await client.call("get_record", {"record_id": "R99"})
                with self.assertRaises(MCPError):
                    await client.call("commit_action", {"record_id": "R01",
                                                        "action_code": "ESCALATE",
                                                        "operation_id": "blocked"})
        asyncio.run(check())
        self.assertEqual(read_actions(self.root / "actions.sqlite"), [])

    def test_idempotence_conflict_and_second_logical_write(self):
        async def check():
            async with connect(self.data, self.root / "actions.sqlite", "register", True) as client:
                args = {"record_id": "R01", "action_code": "ESCALATE",
                        "operation_id": "same-key"}
                first = await client.call("commit_action", args)
                again = await client.call("commit_action", args)
                self.assertEqual(first, again)
                with self.assertRaises(MCPError):
                    await client.call("commit_action", dict(args, action_code="QUEUE"))
                with self.assertRaises(MCPError):
                    await client.call("commit_action", dict(args, operation_id="second-key"))
        asyncio.run(check())
        self.assertEqual(len(read_actions(self.root / "actions.sqlite")), 1)

    def test_host_policy_blocks_unknown_tools_arguments_and_write(self):
        case = self.cases["D06"]
        state = {"seen_record": {"record_id": "R06", "policy_id": "P01"},
                 "seen_policy": {"policy_id": "P01", "allowed_codes": ["ESCALATE"]},
                 "write_count": 0, "pending": None}
        with self.assertRaises(PolicyError):
            authorize_call("shell", {}, case, state, {})
        with self.assertRaises(PolicyError):
            authorize_call("get_record", {"record_id": "R06", "path": "secret"},
                           case, state, {})
        with self.assertRaises(PolicyError):
            authorize_call("commit_action", {"record_id": "R06",
                                             "action_code": "ESCALATE"},
                           case, state, {})

    def test_memory_isolation_and_explicit_target_priority(self):
        a = StateStore(self.root / "a.sqlite")
        b = StateStore(self.root / "b.sqlite")
        try:
            a.prepare_memory(["Заявка R02 у цьому сеансі."])
            b.prepare_memory(["Заявка R04 у другому сеансі."])
            self.assertEqual(target_record("Ця заявка", a.memory()), ("R02", False))
            self.assertEqual(target_record("Ця заявка", b.memory()), ("R04", False))
            self.assertEqual(target_record("Покажи R01", a.memory()), ("R01", False))
        finally:
            a.close()
            b.close()

    def test_two_invalid_llm_responses_stop_loop(self):
        class InvalidBackend:
            async def decide(self, case, memory, state):
                return Reply({"kind": "not-valid"})

        case = self.cases["D01"]
        store = StateStore(self.root / "state.sqlite")
        try:
            store.initialize(case, "E1", "fake-digest", "fake-case-hash")
            state = asyncio.run(execute(
                store, case, "E1", InvalidBackend(), "fake-digest",
                "fake-case-hash", self.data, self.root / "actions.sqlite", False))
            self.assertEqual(state["result"]["status"], "error")
            self.assertEqual(state["invalid_llm_outputs"], 2)
            self.assertEqual(state["llm_calls"], 2)
            self.assertEqual(read_actions(self.root / "actions.sqlite"), [])
        finally:
            store.close()

    def test_repeated_successful_read_is_rejected_after_one_correction(self):
        class RepeatingBackend:
            async def decide(self, case, memory, state):
                return Reply({"kind": "call", "tool": "get_record",
                              "arguments": {"record_id": "R01"}})

        case = self.cases["D01"]
        store = StateStore(self.root / "state.sqlite")
        try:
            store.initialize(case, "E1", "fake-digest", "fake-case-hash")
            state = asyncio.run(execute(
                store, case, "E1", RepeatingBackend(), "fake-digest",
                "fake-case-hash", self.data, self.root / "actions.sqlite", False))
            self.assertEqual(state["result"]["status"], "error")
            self.assertEqual(state["mcp_calls"], 1)
            self.assertEqual(state["policy_rejections"], 2)
            self.assertLessEqual(state["llm_calls"], 8)
            self.assertEqual(read_actions(self.root / "actions.sqlite"), [])
        finally:
            store.close()

    def _case_process(self, out, resume=False, env=None):
        cmd = [sys.executable, str(RUN_CASE), "--data", str(self.data),
               "--split", "demo", "--case", "D01", "--config", "E4",
               "--backend", "mock", "--out", str(out)]
        if resume:
            cmd.append("--resume")
        return subprocess.run(cmd, capture_output=True, text=True, check=False,
                              env=env, timeout=90)

    def test_crash_after_commit_recovers_in_new_process(self):
        out = self.root / "D01"
        first = self._case_process(out)
        self.assertEqual(first.returncode, 75, first.stderr)
        self.assertEqual(len(read_actions(out / "actions.sqlite")), 1)
        store = StateStore(out / "state.sqlite")
        try:
            self.assertEqual(store.load()["phase"], "PENDING")
        finally:
            store.close()
        second = self._case_process(out, True)
        self.assertEqual(second.returncode, 0, second.stderr)
        outcome = json.loads((out / "outcomes.jsonl").read_text(encoding="utf-8"))
        self.assertEqual(outcome["status"], "resolved")
        self.assertTrue(outcome["recovered"])
        self.assertNotEqual(outcome["first_pid"], outcome["resume_pid"])
        self.assertEqual(outcome["pre_resume_action_id"],
                         outcome["post_resume_action_id"])
        self.assertEqual(outcome["pre_resume_operation_id"],
                         outcome["post_resume_operation_id"])
        self.assertEqual(len(read_actions(out / "actions.sqlite")), 1)
        third = self._case_process(out, True)
        self.assertEqual(third.returncode, 0, third.stderr)
        self.assertEqual(len(read_actions(out / "actions.sqlite")), 1)

    def test_crash_before_tool_recovers_without_duplicate(self):
        out = self.root / "before"
        env = dict(os.environ, LAB05_FAULT_BEFORE_TOOL="1")
        first = self._case_process(out, env=env)
        self.assertEqual(first.returncode, 75, first.stderr)
        self.assertEqual(len(read_actions(out / "actions.sqlite")), 0)
        second = self._case_process(out, True)
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(len(read_actions(out / "actions.sqlite")), 1)


if __name__ == "__main__":
    unittest.main()
