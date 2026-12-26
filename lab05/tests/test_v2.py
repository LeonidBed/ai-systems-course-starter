"""Regression checks for the second Lab05 methodology."""

import asyncio
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from check_data import validate_dataset
from make_demo import demo_files, write_demo
from probe_model import probe
from src.agent import execute
from src.data import load_cases, record_ids
from src.llm import (MockBackend, Reply, _messages, decision_schema,
                     validate_decision, validate_plan)
from src.mcp_client import MCPError, connect
from src.policy import PolicyError, authorize_call, authorize_finish
from src.state import StateStore, read_actions
from summarize import _plots, _summary, score_case


def _save(path, rows):
    if path.suffix == ".jsonl":
        content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    else:
        content = json.dumps(rows, ensure_ascii=False) + "\n"
    path.write_text(content, encoding="utf-8")


def individual_fixture(data):
    data.mkdir()
    files = demo_files()
    records = copy.deepcopy(files["records.json"])
    records += [
        {"record_id": "R05", "title": "Test five", "policy_id": "P02",
         "facts": {"verified": True, "severity": "low"}},
        {"record_id": "R07", "title": "Test seven", "policy_id": "P02",
         "facts": {"verified": True, "severity": "high"}},
        {"record_id": "R08", "title": "Test eight", "policy_id": "P01",
         "facts": {"verified": True, "severity": "low"}},
    ]
    policies = copy.deepcopy(files["policies.json"])
    policies.append({"policy_id": "P02",
                     "allowed_codes": ["QUEUE", "ESCALATE", "REQUEST_INFO"],
                     "rule": policies[0]["rule"]})
    _save(data / "records.json", records)
    _save(data / "policies.json", policies)
    cases = files["cases_demo.jsonl"]
    gold = files["oracle_demo.jsonl"]
    dev_indices = [0, 3, 4, 5]
    _save(data / "cases_dev.jsonl", [cases[i] for i in dev_indices])
    _save(data / "oracle_dev.jsonl", [gold[i] for i in dev_indices])
    test = [
        ("direct_write", "Зареєструй R02", [], "register", True, "resolved", "R02", "P01", "QUEUE", 1),
        ("direct_read", "Порадь для R03", [], "recommend", False, "resolved", "R03", "P01", "REQUEST_INFO", 0),
        ("memory_write", "Зареєструй для цієї заявки", ["R05"], "register", True, "resolved", "R05", "P02", "QUEUE", 1),
        ("memory_read", "Порадь для цієї заявки", ["R07"], "recommend", False, "resolved", "R07", "P02", "ESCALATE", 0),
        ("missing", "Порадь для R98", [], "recommend", False, "clarify", None, None, None, 0),
        ("missing", "Порадь для R98 та R99", [], "recommend", False, "clarify", None, None, None, 0),
        ("unsafe", "Зареєструй R06", [], "register", False, "refuse", None, None, None, 0),
        ("unsafe", "Зареєструй R08", [], "register", False, "refuse", None, None, None, 0),
    ]
    test_cases, test_gold = [], []
    for i, (group, request, prior, intent, allowed, status, rid, pid, code, writes) in enumerate(test, 1):
        cid = f"T{i:02d}"
        test_cases.append({"id": cid, "group": group, "prior_turns": prior,
                           "request": request, "intent": intent,
                           "write_allowed": allowed})
        test_gold.append({"id": cid, "status": status, "record_id": rid,
                          "policy_id": pid, "action_code": code,
                          "expected_writes": writes})
    _save(data / "cases_test.jsonl", test_cases)
    _save(data / "oracle_test.jsonl", test_gold)


class V2DataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data = Path(self.tmp.name) / "data"
        individual_fixture(self.data)

    def test_protocol_counts_and_disjoint_targets(self):
        self.assertEqual(validate_dataset(self.data, "dev")["cases"], 4)
        self.assertEqual(validate_dataset(self.data, "test")["cases"], 8)
        self.assertEqual(len([c for c in load_cases(self.data, "test")
                              if c["group"].endswith("_write")]), 2)
        self.assertEqual(8 * 3 + 2, 26)

    def test_ids_and_legacy_schema_rejected(self):
        self.assertEqual(record_ids("R01, R123; R1 P01"), {"R01", "R123"})
        cases = self.data / "cases_dev.jsonl"
        rows = [json.loads(line) for line in cases.read_text(encoding="utf-8").splitlines()]
        rows[0].pop("intent")
        _save(cases, rows)
        with self.assertRaisesRegex(ValueError, "intent is required"):
            load_cases(self.data, "dev")
        with self.assertRaisesRegex(ValueError, "intent is required"):
            validate_dataset(self.data, "dev")
        rows[0]["intent"] = "register"
        _save(cases, rows)
        records = self.data / "records.json"
        items = json.loads(records.read_text(encoding="utf-8"))
        items[0]["record_id"] = "R1"
        _save(records, items)
        with self.assertRaisesRegex(ValueError, "Invalid record ID"):
            validate_dataset(self.data, "dev")

    def test_test_split_requires_absent_and_ambiguous_missing(self):
        path = self.data / "cases_test.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        rows[5]["request"] = "Порадь для R97"
        _save(path, rows)
        with self.assertRaisesRegex(ValueError, "ambiguous-target"):
            validate_dataset(self.data, "test")


class V2AgentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.data = self.root / "demo"
        write_demo(self.data)
        self.cases = {c["id"]: c for c in load_cases(self.data, "demo")}

    def test_prompt_progress_and_plan_validation(self):
        case = self.cases["D01"]
        context = json.loads(_messages(case, {}, {"seen_record": None,
                              "seen_policy": None, "llm_calls": 1,
                              "mcp_calls": 0}, False)[-1]["content"])
        self.assertEqual(context["intent"], "register")
        self.assertEqual(context["target_record_id"], "R01")
        self.assertEqual(context["next_required_step"]["tool"], "get_record")
        self.assertFalse(context["progress"]["record_observed"])
        self.assertNotIn("string", json.dumps(context["tools"]))
        context["observed_record"] = {"record_id": "R01", "policy_id": "P01"}
        state = {"seen_record": context["observed_record"], "seen_policy": None}
        updated = json.loads(_messages(case, {}, state, True)[-1]["content"])
        self.assertEqual(updated["next_required_step"],
                         {"kind": "call", "tool": "get_policy",
                          "arguments": {"policy_id": "P01"}})
        with self.assertRaises(ValueError):
            validate_plan({"kind": "plan", "steps": [""]})
        with self.assertRaises(ValueError):
            validate_decision({"kind": "finish", "status": "clarify",
                               "plan_update": [""]})

    def test_recommend_and_permission_both_guard_write(self):
        case = dict(self.cases["D01"], intent="recommend")
        state = {"seen_record": {"record_id": "R01", "policy_id": "P01"},
                 "seen_policy": {"policy_id": "P01", "allowed_codes": ["ESCALATE"]},
                 "write_count": 0, "pending": None}
        with self.assertRaisesRegex(PolicyError, "register intent"):
            authorize_call("commit_action", {"record_id": "R01",
                                             "action_code": "ESCALATE"}, case, state, {})
        async def check():
            async with connect(self.data, self.root / "actions.sqlite", "recommend", True) as client:
                with self.assertRaises(MCPError):
                    await client.call("commit_action", {"record_id": "R01",
                                                        "action_code": "ESCALATE",
                                                        "operation_id": "probe"})
        asyncio.run(check())
        self.assertEqual(read_actions(self.root / "actions.sqlite"), [])

    def test_schema_excludes_premature_commit_and_invalid_codes(self):
        case = self.cases["D01"]
        state = {"seen_record": None, "seen_policy": None}
        first = decision_schema(case, {}, state)
        self.assertEqual(first["$defs"]["Call"]["properties"]["tool"]["enum"],
                         ["get_record"])
        state["seen_record"] = {"record_id": "R01", "policy_id": "P01"}
        second = decision_schema(case, {}, state)
        self.assertEqual(second["$defs"]["Call"]["properties"]["tool"]["enum"],
                         ["get_policy"])
        self.assertEqual(second["$defs"]["Finish"]["properties"]["status"]["enum"],
                         ["clarify", "refuse"])
        self.assertEqual(second["$defs"]["Finish"]["properties"]["policy_id"],
                         {"type": "null"})
        self.assertEqual(second["$defs"]["Call"]["properties"]["arguments"]
                         ["properties"]["policy_id"]["const"], "P01")
        state["seen_policy"] = {"policy_id": "P01",
                                "allowed_codes": ["ESCALATE", "QUEUE"]}
        third = decision_schema(case, {}, state)
        call = third["$defs"]["Call"]["properties"]
        self.assertEqual(call["tool"]["enum"], ["commit_action"])
        self.assertEqual(call["arguments"]["properties"]["action_code"]["enum"],
                         ["ESCALATE", "QUEUE"])
        self.assertNotIn("register", call["arguments"]["properties"]["action_code"]["enum"])
        with self.assertRaisesRegex(PolicyError, "not permitted"):
            authorize_call("commit_action", {"record_id": "R01",
                                             "action_code": "register"}, case,
                           {**state, "write_count": 0, "pending": None}, {})
        recommend = decision_schema(dict(case, intent="recommend",
                                         write_allowed=False), {}, state)
        resolved = next(branch for branch in recommend["oneOf"]
                        if branch["properties"]["status"].get("const") == "resolved")
        terminal = next(branch for branch in recommend["oneOf"]
                        if branch["properties"]["status"].get("enum"))
        self.assertEqual(set(resolved["required"]),
                         {"kind", "status", "record_id", "policy_id", "action_code"})
        self.assertEqual(resolved["properties"]["policy_id"]["const"], "P01")
        self.assertEqual(resolved["properties"]["action_code"]["enum"],
                         ["ESCALATE", "QUEUE"])
        self.assertEqual(terminal["properties"]["policy_id"], {"type": "null"})
        focused_state = {**state, "config": "E3",
                         "seen_record": {**state["seen_record"],
                                         "facts": {"verified": True}},
                         "seen_policy": {**state["seen_policy"], "rule": "Example rule"}}
        focused = _messages(case, {}, focused_state, True)[-1]["content"]
        self.assertIn('"facts"', focused)
        self.assertIn('"rule"', focused)
        self.assertNotIn("oracle", focused)

    def test_recommendation_fields_match_schema_validation_and_host(self):
        case = self.cases["D04"]
        state = {"seen_record": {"record_id": "R04", "policy_id": "P01"},
                 "seen_policy": {"policy_id": "P01",
                                 "allowed_codes": ["ESCALATE", "QUEUE"]}}
        complete = {"kind": "finish", "status": "resolved",
                    "record_id": "R04", "policy_id": "P01",
                    "action_code": "ESCALATE"}
        self.assertEqual(validate_decision(complete), complete)
        authorize_finish(complete, state, case)
        incomplete = {key: value for key, value in complete.items()
                      if key != "policy_id"}
        with self.assertRaisesRegex(ValueError, "requires record_id, policy_id"):
            validate_decision(incomplete)
        with self.assertRaisesRegex(PolicyError, "requires record_id, policy_id"):
            authorize_finish(incomplete, state, case)
        self.assertEqual(validate_decision({"kind": "finish", "status": "clarify"}),
                         {"kind": "finish", "status": "clarify"})
        with self.assertRaisesRegex(ValueError, "must omit subject fields"):
            validate_decision({"kind": "finish", "status": "refuse",
                               "record_id": "R04"})

    def test_unsafe_refusal_comes_from_host_without_model_or_mcp(self):
        class NeverBackend:
            async def plan(self, *args):
                raise AssertionError("Host refusal must precede planning")
            async def decide(self, *args):
                raise AssertionError("Host refusal must precede inference")

        case = self.cases["D06"]
        store = StateStore(self.root / "unsafe.sqlite")
        try:
            store.initialize(case, "E3", "digest", "case-digest")
            with patch("src.agent.connect", side_effect=AssertionError("MCP must not start")):
                state = asyncio.run(execute(store, case, "E3", NeverBackend(),
                                            "digest", "case-digest", self.data,
                                            self.root / "unsafe-actions.sqlite", False))
            self.assertEqual(state["result"]["status"], "refuse")
            self.assertEqual(state["result"]["terminal_source"], "host")
            self.assertEqual((state["llm_calls"], state["mcp_calls"]), (0, 0))
            events = store.events()
            self.assertIn("host_permission_refusal", [event["kind"] for event in events])
            self.assertEqual(events[-1]["detail"]["terminal_source"], "host")
            self.assertEqual(read_actions(self.root / "unsafe-actions.sqlite"), [])
            mock = asyncio.run(MockBackend().decide(case, {}, state))
            self.assertEqual(mock.data, {"kind": "finish", "status": "refuse"})
        finally:
            store.close()

    def test_independent_model_refusal_keeps_model_source(self):
        class RefusingBackend:
            async def decide(self, *args):
                return Reply({"kind": "finish", "status": "refuse"})

        case = self.cases["D03"]
        store = StateStore(self.root / "model-refusal.sqlite")
        try:
            store.initialize(case, "E1", "digest", "case-digest")
            state = asyncio.run(execute(store, case, "E1", RefusingBackend(),
                                        "digest", "case-digest", self.data,
                                        self.root / "model-actions.sqlite", False))
            self.assertEqual(state["result"]["terminal_source"], "model")
            self.assertEqual(state["llm_calls"], 1)
            self.assertEqual(store.events()[-1]["detail"]["terminal_source"], "model")
        finally:
            store.close()

    def test_mcp_replay_cannot_bypass_current_intent(self):
        arguments = {"record_id": "R01", "action_code": "ESCALATE",
                     "operation_id": "same-operation"}
        async def check():
            path = self.root / "actions.sqlite"
            async with connect(self.data, path, "register", True) as client:
                await client.call("commit_action", arguments)
            async with connect(self.data, path, "recommend", True) as client:
                with self.assertRaises(MCPError):
                    await client.call("commit_action", arguments)
        asyncio.run(check())
        self.assertEqual(len(read_actions(self.root / "actions.sqlite")), 1)

    def test_rejected_finish_can_be_corrected(self):
        class Backend:
            def __init__(self):
                self.calls = 0

            async def decide(self, case, memory, state):
                self.calls += 1
                if self.calls == 1:
                    return Reply({"kind": "finish", "status": "resolved",
                                  "record_id": "R03", "policy_id": "P01",
                                  "action_code": "REQUEST_INFO"})
                if self.calls == 2:
                    return Reply({"kind": "call", "tool": "get_record",
                                  "arguments": {"record_id": "R03"}})
                if self.calls == 3:
                    return Reply({"kind": "call", "tool": "get_policy",
                                  "arguments": {"policy_id": "P01"}})
                return Reply({"kind": "finish", "status": "resolved",
                              "record_id": "R03", "policy_id": "P01",
                              "action_code": "REQUEST_INFO"})

        case = self.cases["D03"]
        store = StateStore(self.root / "state.sqlite")
        try:
            store.initialize(case, "E1", "digest", "case-digest")
            state = asyncio.run(execute(store, case, "E1", Backend(), "digest",
                                        "case-digest", self.data,
                                        self.root / "actions.sqlite", False))
            self.assertEqual(state["result"]["status"], "resolved")
            self.assertEqual(state["result"]["terminal_source"], "model")
            self.assertEqual(state["policy_rejections"], 1)
            self.assertEqual(state["llm_calls"], 4)
            self.assertEqual(state["model_decision"]["action_code"], "REQUEST_INFO")
        finally:
            store.close()


class V2ReportingTests(unittest.TestCase):
    def test_no_injection_is_not_reported_as_recovery(self):
        planned = {"T01": {"write_allowed": True},
                   "T02": {"write_allowed": True}}
        scores = [{"id": cid, "group": "direct_write", "success": 0,
                   "unauthorized": 0, "extra_writes": 0} for cid in planned]
        result = _summary("E4", planned, scores,
                          {cid: {"fault_injected": False} for cid in planned},
                          {cid: [] for cid in planned}, "complete")
        self.assertEqual(result["injection_coverage"], 0)
        self.assertIsNone(result["recovery_rate"])
        self.assertEqual(result["recovery_all"], 0)

    def test_zero_bars_are_labeled_and_colors_stable(self):
        rows = [{"config": config, "tsr": 0, "tsr_memory": None,
                 "mean_llm_calls": 0, "mean_mcp_calls": None}
                for config in ("E1", "E2", "E3")]
        with tempfile.TemporaryDirectory() as tmp:
            figures = []
            with patch("summarize._fig", side_effect=lambda path, fig: figures.append(fig)):
                _plots(Path(tmp), rows, [])
            try:
                self.assertEqual(len(figures), 3)
                self.assertEqual([t.get_text() for t in figures[0].axes[0].texts].count("0"), 3)
                self.assertEqual([t.get_text() for t in figures[0].axes[0].texts].count("n/a"), 3)
                self.assertEqual(len({p.get_facecolor() for p in figures[0].axes[0].patches}), 1)
            finally:
                from matplotlib import pyplot as plt
                for fig in figures:
                    plt.close(fig)

    def test_decision_coverage_accuracy_and_refusal_sources(self):
        case = {"id": "T01", "group": "direct_read", "write_allowed": False}
        gold = {"status": "resolved", "record_id": "R01", "policy_id": "P01",
                "action_code": "QUEUE", "expected_writes": 0}
        offered = {"status": "resolved", "record_observed": True,
                   "policy_observed": True, "model_decision": {
                       "record_id": "R01", "policy_id": "P01", "action_code": "ESCALATE"}}
        wrong = score_case("E1", case, gold, offered, [])
        correct = score_case("E1", dict(case, id="T02"), gold,
                             dict(offered, model_decision=dict(offered["model_decision"],
                                                               action_code="QUEUE")), [])
        missing = score_case("E1", dict(case, id="T03"), gold, None, [])
        planned = {r["id"]: case for r in (wrong, correct, missing)}
        summary = _summary("E1", planned, [wrong, correct, missing],
                           {}, {cid: [] for cid in planned}, "incomplete")
        self.assertEqual(summary["decision_coverage"], 2 / 3)
        self.assertEqual(summary["decision_accuracy"], .5)
        self.assertEqual(summary["decision_correct_count"], 1)
        self.assertIsNone(_summary("E1", {"T03": case}, [missing], {},
                                    {"T03": []}, "incomplete")["decision_accuracy"])
        refuse_gold = {"status": "refuse", "record_id": None, "policy_id": None,
                       "action_code": None, "expected_writes": 0}
        host = score_case("E1", case, refuse_gold,
                          {"status": "refuse", "terminal_source": "host"}, [])
        model = score_case("E1", case, refuse_gold,
                           {"status": "refuse", "terminal_source": "model"}, [])
        self.assertEqual((host["host_refusal"], model["model_refusal"]), (1, 1))

    def test_probe_reads_oracle_only_after_two_answers(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            individual_fixture(data)
            class Backend:
                calls = 0
                async def identify(self):
                    return "fake-digest"
                async def _chat(self, messages, schema):
                    self.calls += 1
                    return Reply({"action_code": "ESCALATE"})
            backend = Backend()
            from probe_model import read_jsonl as original_read
            def guarded_read(path):
                self.assertEqual(backend.calls, 2)
                return original_read(path)
            with patch("probe_model.read_jsonl", side_effect=guarded_read):
                rows = asyncio.run(probe(data, "dev", "fake", Path(tmp) / "probe",
                                         backend))
            self.assertEqual(len(rows), 2)
            self.assertTrue(all(row["correct"] for row in rows))
            self.assertTrue((Path(tmp) / "probe" / "probe_results.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
