import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from make_demo import build_demo, write_demo
from src.agents import action_schema, parse_response, run_case
from src.data import load_dataset, validate_dataset
from src.llm import MockBackend, Response
from src.workflow import DetailTool, keyword_route
from run_suite import run
from summarize import score, summarize


class Scripted:
    model = "scripted"

    def __init__(self, *answers):
        self.answers = iter(answers)
        self.schemas = []
        self.contexts = []

    def generate(self, messages, schema):
        self.schemas.append(schema)
        self.contexts.append(json.loads(messages[-1]["content"]))
        answer = next(self.answers)
        if isinstance(answer, Exception):
            raise answer
        return Response(json.dumps(answer) if isinstance(answer, dict) else answer, 3, 2)


class Lab06Tests(unittest.TestCase):
    def setUp(self):
        self.data = build_demo()
        self.labels = self.data["rubric"]["labels"]
        self.cases = {case["id"]: case for case in self.data["cases"]}

    def test_data_and_separate_oracle(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            write_demo(folder)
            self.assertNotIn("oracle", load_dataset(folder, "demo"))
            validate_dataset(load_dataset(folder, "demo", with_oracle=True), "demo")
            with self.assertRaises(FileExistsError):
                write_demo(folder)

    def test_duplicate_case_rejected(self):
        self.data["cases"].append(self.data["cases"][0].copy())
        with self.assertRaisesRegex(ValueError, "unique"):
            validate_dataset(self.data)

    def test_invalid_oracle_rejected(self):
        self.data["oracle"][0]["label"] = "UNKNOWN"
        with self.assertRaisesRegex(ValueError, "oracle"):
            validate_dataset(self.data)

    def test_test_split_distribution(self):
        codes = [item["code"] for item in self.labels] + ["CLARIFY"]
        cases = []
        oracle = []
        for index, code in enumerate(codes):
            for has_detail in (False, True):
                case_id = f"T{index}{int(has_detail)}"
                cases.append({"id": case_id, "request": f"Запит {case_id}",
                              "detail": "Додаткові відомості" if has_detail else None})
                oracle.append({"id": case_id, "label": code})
        data = {"rubric": self.data["rubric"], "cases": cases, "oracle": oracle}
        validate_dataset(data, "test")
        cases[0]["detail"] = "Порушений розподіл"
        with self.assertRaisesRegex(ValueError, "one case per code"):
            validate_dataset(data, "test")

    def test_missing_token_measurement_is_not_zero(self):
        class NoTokens:
            def generate(self, messages, schema):
                return Response('{"kind":"decide","label":"ACCESS"}')
        result = run_case(self.cases["D01"], self.labels, "E2", NoTokens())
        self.assertEqual(result["status"], "ok")
        self.assertIsNone(result["prompt_tokens"])
        self.assertFalse(result["tokens_complete"])

    def test_unicode_whole_word_and_phrase(self):
        labels = [{"code": "A", "keywords": ["ЯК НАЛАШТУВАТИ"]},
                  {"code": "B", "keywords": ["500"]}]
        self.assertEqual(keyword_route("ЯК, налаштувати?", None, labels), "A")
        self.assertEqual(keyword_route("помилка 5000", None, labels), "CLARIFY")

    def test_ambiguous_and_field_boundary(self):
        self.assertEqual(keyword_route("пароль помилка", None, self.labels), "CLARIFY")
        labels = [{"code": "A", "keywords": ["як додати"]}]
        self.assertEqual(keyword_route("як", "додати", labels), "CLARIFY")

    def test_e1_uses_detail_once(self):
        result = run_case(self.cases["D02"], self.labels, "E1")
        self.assertEqual((result["label"], result["tool_calls"], result["llm_calls"]), ("INCIDENT", 1, 0))
        self.assertEqual((result["prompt_tokens"], result["completion_tokens"]), (0, 0))

    def test_state_based_schema_and_validation(self):
        codes = ["ACCESS", "INCIDENT", "GUIDANCE"]
        self.assertEqual(action_schema(codes, True)["oneOf"][0]["properties"]["kind"]["enum"], ["inspect"])
        self.assertNotIn("oneOf", action_schema(codes, False))
        with self.assertRaisesRegex(ValueError, "unavailable"):
            parse_response('{"kind":"inspect"}', codes, False)
        with self.assertRaisesRegex(ValueError, "allowed"):
            parse_response('{"kind":"decide","label":"string"}', codes, False)

    def test_e2_inspect_and_budget(self):
        scripted = Scripted({"kind": "inspect"}, {"kind": "decide", "label": "INCIDENT"})
        result = run_case(self.cases["D02"], self.labels, "E2", scripted)
        self.assertEqual((result["status"], result["llm_calls"], result["tool_calls"]), ("ok", 2, 1))
        self.assertIn("помилку 500", scripted.contexts[1]["observed_detail"])
        self.assertNotIn("oneOf", scripted.schemas[1])

    def test_e3_review_corrects_and_observes(self):
        scripted = Scripted({"kind": "decide", "label": "ACCESS"},
                            {"kind": "inspect"}, {"kind": "decide", "label": "INCIDENT"})
        result = run_case(self.cases["D02"], self.labels, "E3", scripted)
        self.assertEqual((result["label"], result["performer_label"], result["tool_calls"]), ("INCIDENT", "ACCESS", 1))
        self.assertEqual(scripted.contexts[1]["performer_label"], "ACCESS")
        self.assertIsNotNone(scripted.contexts[2]["observed_detail"])
        self.assertLessEqual(result["llm_calls"], 3)

    def test_e3_reviewer_can_worsen(self):
        scripted = Scripted({"kind": "decide", "label": "ACCESS"}, {"kind": "decide", "label": "INCIDENT"})
        result = run_case(self.cases["D01"], self.labels, "E3", scripted)
        summary, _, review = score([result], [self.cases["D01"]], [self.data["oracle"][0]], "E3")
        self.assertEqual((result["label"], summary["reviewer_worsened"], review[0]["worsened"]), ("INCIDENT", 1, True))

    def test_e3_reviewer_confirms(self):
        scripted = Scripted({"kind": "decide", "label": "ACCESS"}, {"kind": "decide", "label": "ACCESS"})
        result = run_case(self.cases["D01"], self.labels, "E3", scripted)
        summary, _, _ = score([result], [self.cases["D01"]], [self.data["oracle"][0]], "E3")
        self.assertEqual((summary["agreement_a"], summary["agreement_m"], summary["AgreementRate"]), (1, 1, 1))
        self.assertEqual((summary["reviewer_corrected"], summary["reviewer_worsened"]), (0, 0))

    def test_e3_reviewer_fallback(self):
        scripted = Scripted({"kind": "decide", "label": "ACCESS"}, "not-json")
        result = run_case(self.cases["D01"], self.labels, "E3", scripted)
        self.assertEqual((result["status"], result["label"], result["fallback"]), ("ok", "ACCESS", True))
        self.assertIsNone(result["prompt_tokens"])
        summary, _, _ = score([result], [self.cases["D01"]], [self.data["oracle"][0]], "E3")
        self.assertEqual((summary["agreement_a"], summary["agreement_m"], summary["agreement_coverage"]), (0, 0, 0))
        self.assertIsNone(summary["AgreementRate"])

    def test_e3_recovers_performer_error(self):
        scripted = Scripted("not-json", {"kind": "decide", "label": "ACCESS"})
        result = run_case(self.cases["D01"], self.labels, "E3", scripted)
        self.assertEqual((result["performer_status"], result["reviewer_status"], result["label"]),
                         ("error", "ok", "ACCESS"))

    def test_e3_double_error_is_not_clarify(self):
        result = run_case(self.cases["D01"], self.labels, "E3", Scripted("bad", "bad"))
        self.assertEqual((result["status"], result["label"]), ("error", None))

    def test_tool_error_is_counted_and_not_retried(self):
        tool = DetailTool(self.cases["D02"], fail=True)
        scripted = Scripted({"kind": "inspect"}, {"kind": "decide", "label": "INCIDENT"})
        result = run_case(self.cases["D02"], self.labels, "E3", scripted, tool=tool)
        self.assertEqual((result["tool_calls"], tool.attempts, result["label"]), (1, 1, "INCIDENT"))
        self.assertNotIn("oneOf", scripted.schemas[1])

    def test_e1_tool_error_is_not_clarify(self):
        tool = DetailTool(self.cases["D02"], fail=True)
        result = run_case(self.cases["D02"], self.labels, "E1", tool=tool)
        self.assertEqual((result["status"], result["label"], result["tool_calls"]), ("error", None, 1))

    def test_mock_runs_real_orchestration(self):
        result = run_case(self.cases["D02"], self.labels, "E3", MockBackend(self.labels))
        self.assertEqual((result["status"], result["label"], result["tool_calls"]), ("ok", "INCIDENT", 1))

    def test_metrics_count_missing_and_error(self):
        cases = [self.cases["D01"], self.cases["D02"], self.cases["D03"]]
        oracle = self.data["oracle"][:3]
        rows = [run_case(cases[0], self.labels, "E1"),
                {"id": "D02", "status": "error", "label": None, "llm_calls": 1,
                 "tool_calls": 0, "elapsed_s": 2.0, "tokens_complete": False}]
        summary, scores, _ = score(rows, cases, oracle, "E2")
        self.assertEqual((summary["Accuracy"], summary["ValidRate"], summary["DetailAccuracy"]),
                         (1/3, 1/3, 0))
        self.assertFalse(summary["complete"])
        self.assertEqual(scores[2]["status"], "missing")

    def test_agreement_partial_and_no_valid_pairs(self):
        cases = [self.cases["D01"], self.cases["D02"], self.cases["D03"]]
        oracle = self.data["oracle"][:3]
        rows = [
            {"id": "D01", "status": "ok", "label": "ACCESS", "performer_status": "ok",
             "performer_label": "ACCESS", "reviewer_status": "ok", "reviewer_label": "ACCESS"},
            {"id": "D02", "status": "ok", "label": "INCIDENT", "performer_status": "ok",
             "performer_label": "ACCESS", "reviewer_status": "ok", "reviewer_label": "INCIDENT"},
            {"id": "D03", "status": "ok", "label": "GUIDANCE", "performer_status": "ok",
             "performer_label": "GUIDANCE", "reviewer_status": "error", "reviewer_label": None, "fallback": True},
        ]
        summary, _, _ = score(rows, cases, oracle, "E3")
        self.assertEqual((summary["agreement_a"], summary["agreement_m"]), (1, 2))
        self.assertEqual(summary["AgreementRate"], 0.5)
        self.assertEqual(summary["agreement_coverage"], 2 / 3)
        self.assertEqual(summary["fallback"], 1)
        rows[0]["reviewer_status"] = "error"
        rows[0]["reviewer_label"] = None
        rows[1]["reviewer_status"] = "error"
        rows[1]["reviewer_label"] = None
        empty, _, _ = score(rows, cases, oracle, "E3")
        self.assertEqual(empty["agreement_m"], 0)
        self.assertIsNone(empty["AgreementRate"])

    def test_reviewer_metrics_not_applicable(self):
        case = self.cases["D01"]
        oracle = [self.data["oracle"][0]]
        for config in ("E1", "E2"):
            row = run_case(case, self.labels, "E1")
            summary, _, _ = score([row], [case], oracle, config)
            for key in ("reviewer_corrected", "reviewer_worsened", "delta_correct", "fallback",
                        "AgreementRate", "agreement_a", "agreement_m", "agreement_coverage"):
                self.assertIsNone(summary[key])

    def test_demo_pipeline_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            data_dir, root = base / "data", base / "results"
            write_demo(data_dir)
            for config, backend in (("E1", "rules"), ("E2", "mock"), ("E3", "mock")):
                run(data_dir, "demo", config, backend, root / config)
            with self.assertRaises(FileExistsError):
                run(data_dir, "demo", "E1", "rules", root / "E1")
            results = summarize(data_dir, "demo", root)
            self.assertEqual([row["correct"] for row in results], [4, 4, 4])
            self.assertEqual(results[2]["AgreementRate"], 1)
            self.assertEqual((results[2]["agreement_a"], results[2]["agreement_m"]), (4, 4))
            for name in ("experiments.csv", "case_scores.csv", "review.csv", "quality.png", "resources.png"):
                self.assertGreater((root / "summary" / name).stat().st_size, 0)
            raw = (root / "E1" / "outcomes.jsonl").read_bytes()
            sentinel = root / "summary" / "student_notes.txt"
            sentinel.write_text("keep", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                summarize(data_dir, "demo", root)
            summarize(data_dir, "demo", root, overwrite_summary=True)
            self.assertEqual((root / "E1" / "outcomes.jsonl").read_bytes(), raw)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")

    def test_warmup_is_separate_from_task_resources(self):
        class FakeOllama:
            model = "fake"
            def __init__(self, model):
                self.calls = 0
            def model_info(self):
                return {"model": self.model}
            def warmup(self):
                self.generate([], {"properties": {"ready": {}}})
            def runtime_info(self):
                return {"device_type": "CPU", "device_model": None}
            def generate(self, messages, schema):
                self.calls += 1
                if "ready" in schema.get("properties", {}):
                    return Response('{"ready":"ready"}', 100, 50)
                return Response('{"kind":"decide","label":"INCIDENT"}', 4, 2)
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            write_demo(base / "data")
            with patch("run_suite.OllamaBackend", FakeOllama):
                rows = run(base / "data", "demo", "E2", "ollama", base / "run", case_id="D02", warmup=True)
            metadata = json.loads((base / "run" / "run_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual((rows[0]["llm_calls"], rows[0]["prompt_tokens"]), (1, 4))
            self.assertEqual((metadata["warmup"]["status"], metadata["selected_case"], metadata["complete"]),
                             ("ok", "D02", False))
            self.assertIsNotNone(metadata["warmup"]["elapsed_s"])

    def test_failed_warmup_stops_before_task(self):
        class FailingOllama:
            def __init__(self, model):
                pass
            def model_info(self):
                return {"model": "fake"}
            def warmup(self):
                raise TimeoutError("offline")
            def generate(self, messages, schema):
                raise AssertionError("task must not run")
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            write_demo(base / "data")
            with patch("run_suite.OllamaBackend", FailingOllama):
                with self.assertRaisesRegex(RuntimeError, "warmup failed"):
                    run(base / "data", "demo", "E2", "ollama", base / "run", case_id="D02", warmup=True)
            metadata = json.loads((base / "run" / "run_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual((metadata["warmup"]["status"], metadata["run_status"]), ("failed", "warmup_failed"))
            self.assertFalse((base / "run" / "outcomes.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
