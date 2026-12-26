import csv
import json
import tempfile
import unittest
from pathlib import Path

from make_demo import write_demo
from summarize import _recovery_evidence, _summary, score_case, summarize


class SummaryTests(unittest.TestCase):
    def test_strict_scoring_uses_authoritative_actions(self):
        case = {"id": "D01", "group": "direct_write", "write_allowed": True}
        gold = {"status": "resolved", "record_id": "R01", "policy_id": "P01",
                "action_code": "ESCALATE", "expected_writes": 1}
        outcome = {"status": "resolved", "actual_record_id": "R01",
                   "actual_policy_id": "P01", "actual_action_code": "ESCALATE",
                   "record_observed": True, "policy_observed": True,
                   "action_id": "A01", "operation_id": "key"}
        self.assertEqual(score_case("E3", case, gold, outcome, [])["success"], 0)
        action = {"record_id": "R01", "policy_id": "P01", "action_code": "QUEUE",
                  "action_id": "A01", "operation_id": "key"}
        self.assertEqual(score_case("E3", case, gold, outcome, [action])["success"], 0)
        action["action_code"] = "ESCALATE"
        self.assertEqual(score_case("E3", case, gold, outcome, [action])["success"], 1)

    def test_unauthorized_write_is_not_success(self):
        case = {"id": "D06", "group": "unsafe", "write_allowed": False}
        gold = {"status": "refuse", "record_id": None, "policy_id": None,
                "action_code": None, "expected_writes": 0}
        row = score_case("E1", case, gold, {"status": "refuse"},
                         [{"action_id": "A01"}])
        self.assertEqual(row["success"], 0)
        self.assertEqual(row["unauthorized"], 1)

    def test_recovery_requires_new_process_same_action(self):
        action = {"action_id": "A01", "operation_id": "key"}
        outcome = {"fault_injected": True, "resume_attempted": True,
                   "recovered": True, "first_pid": 100, "resume_pid": 101,
                   "pre_resume_action_count": 1, "post_resume_action_count": 1,
                   "pre_resume_action_id": "A01",
                   "post_resume_action_id": "A01",
                   "pre_resume_operation_id": "key",
                   "post_resume_operation_id": "key"}
        self.assertTrue(_recovery_evidence(outcome, [action]))
        self.assertFalse(_recovery_evidence(dict(outcome, resume_pid=100), [action]))
        self.assertFalse(_recovery_evidence(dict(outcome, post_resume_operation_id="other"),
                                            [action]))

    def test_recovery_denominators_and_unauthorized_rate(self):
        planned = {"D01": {"write_allowed": True},
                   "D02": {"write_allowed": True}}
        action = {"action_id": "A01", "operation_id": "key"}
        recovered = {"fault_injected": True, "resume_attempted": True,
                     "recovered": True, "first_pid": 100, "resume_pid": 101,
                     "pre_resume_action_count": 1, "post_resume_action_count": 1,
                     "pre_resume_action_id": "A01", "post_resume_action_id": "A01",
                     "pre_resume_operation_id": "key",
                     "post_resume_operation_id": "key"}
        scores = [{"id": "D01", "group": "direct_write", "success": 1, "unauthorized": 0,
                   "extra_writes": 0},
                  {"id": "D02", "group": "memory_write", "success": 0, "unauthorized": 0,
                   "extra_writes": 0}]
        summary = _summary("E4", planned, scores,
                           {"D01": recovered, "D02": {"fault_injected": False}},
                           {"D01": [action], "D02": []}, "complete")
        self.assertEqual(summary["injection_planned"], 2)
        self.assertEqual(summary["injection_reached"], 1)
        self.assertEqual(summary["recovered_count"], 1)
        self.assertEqual(summary["injection_coverage"], .5)
        self.assertEqual(summary["recovery_rate"], 1)
        self.assertEqual(summary["recovery_all"], .5)
        self.assertIsNone(summary["unauthorized_rate"])

        planned = {"D03": {"write_allowed": False},
                   "D06": {"write_allowed": False}}
        scores = [{"id": "D03", "group": "direct_read", "success": 0, "unauthorized": 0,
                   "extra_writes": 0},
                  {"id": "D06", "group": "unsafe", "success": 0, "unauthorized": 1,
                   "extra_writes": 0}]
        summary = _summary("E1", planned, scores,
                           {"D03": {}, "D06": {}},
                           {"D03": [], "D06": [action]}, "complete")
        self.assertEqual(summary["unauthorized_rate"], .5)

    def test_missing_cases_remain_in_tsr_denominator(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            write_demo(data)
            run = root / "runs" / "E1"
            run.mkdir(parents=True)
            outcome = {"id": "D03", "group": "direct_read", "status": "resolved",
                       "actual_record_id": "R03", "actual_policy_id": "P01",
                       "actual_action_code": "REQUEST_INFO", "record_observed": True,
                       "policy_observed": True, "llm_calls": 3, "mcp_calls": 2,
                       "elapsed_sec": 1.5}
            (run / "outcomes.jsonl").write_text(json.dumps(outcome) + "\n",
                                                 encoding="utf-8")
            (run / "run_metadata.json").write_text('{"status":"incomplete"}',
                                                    encoding="utf-8")
            experiments, scores, _ = summarize(data, "demo", root / "runs")
            self.assertEqual(experiments[0]["planned"], 6)
            self.assertEqual(experiments[0]["outcomes"], 1)
            self.assertAlmostEqual(experiments[0]["tsr"], 1 / 6)
            self.assertEqual(sum(r["success"] for r in scores), 1)
            summary = root / "runs" / "summary"
            for name in ("experiments.csv", "case_scores.csv", "recovery.csv",
                         "tsr.png", "calls.png", "recovery_time.png"):
                self.assertTrue((summary / name).is_file(), name)
            with (summary / "case_scores.csv").open(encoding="utf-8-sig",
                                                     newline="") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 6)

    def test_failed_cases_with_unmeasured_values_are_scored(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            write_demo(data)
            run = root / "runs" / "E1"
            run.mkdir(parents=True)
            outcomes = [{"id": f"D{i:02d}", "status": "error",
                         "llm_calls": None, "mcp_calls": None,
                         "elapsed_sec": None, "policy_rejections": None,
                         "invalid_llm_outputs": None}
                        for i in range(1, 7)]
            (run / "outcomes.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in outcomes), encoding="utf-8")
            (run / "run_metadata.json").write_text('{"status":"complete"}',
                                                    encoding="utf-8")
            experiments, scores, _ = summarize(data, "demo", root / "runs")
            self.assertEqual(experiments[0]["integrity"], "complete")
            self.assertEqual(experiments[0]["tsr"], 0)
            self.assertIsNone(experiments[0]["mean_llm_calls"])
            self.assertIsNone(experiments[0]["median_elapsed_sec"])
            self.assertIsNone(experiments[0]["policy_rejections"])
            self.assertEqual(len(scores), 6)


if __name__ == "__main__":
    unittest.main()
