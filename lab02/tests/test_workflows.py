"""Offline checks using simulated model responses; no model server is needed."""
import csv
import json
import os
import runpy
import shutil
import sys
import tempfile
import unittest
from contextlib import contextmanager, redirect_stdout
from io import StringIO
from pathlib import Path
from threading import Lock
from unittest.mock import patch

from src.client import InferenceResult
from src.workflows import WORKFLOWS, run_workflow
import run_workflows


ROOT = Path(__file__).resolve().parents[1]
ANSWER = {
    "category": "technical_bug", "priority": "high",
    "error_code": "ERR_SAVE", "affected_module": "Редактор",
    "summary": "Модуль Редактор не зберігає документи.",
}


class FakeClient:
    def __init__(self, config=None, *, fail_at=None, retry_at=None,
                 review_approve=True, failures=None):
        self.count = 0
        self.lock = Lock()
        self.fail_at = fail_at
        self.retry_at = retry_at
        self.review_approve = review_approve
        self.failures = failures or {}

    def call_structured(self, system, payload, schema, max_retries=1):
        with self.lock:
            self.count += 1
            number = self.count
        kind = self.failures.get(schema.__name__)
        if number == self.fail_at or kind == "api":
            return InferenceResult(None, False, 0.01, None, None,
                                   [{"attempt": 1, "api_error": "TimeoutError: API unavailable"}])
        if kind == "validation":
            return InferenceResult(None, False, 0.01, None, None,
                                   [{"attempt": 1, "validation_error": "Invalid JSON"},
                                    {"attempt": 2, "validation_error": "Invalid JSON"}])
        if schema.__name__ == "Review":
            values = {"approve": self.review_approve, "feedback": "Перевірено відповідь."}
        else:
            values = {name: ANSWER[name] for name in schema.model_fields}
        parsed = schema.model_validate_json(
            json.dumps(values, ensure_ascii=False)).model_dump(mode="json")
        attempts = [{"attempt": 1, "valid": False,
                     "validation_error": "Invalid JSON"}] if number == self.retry_at else []
        attempts.append({"attempt": len(attempts) + 1, "valid": True})
        return InferenceResult(parsed, len(attempts) == 1, 0.01,
                               10 * len(attempts), 5 * len(attempts), attempts)


@contextmanager
def scratch_run():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "data").mkdir()
        shutil.copy2(ROOT / "data/dev_dataset.json", root / "data/dev_dataset.json")
        rows = json.loads((ROOT / "data/test_dataset.json").read_text(encoding="utf-8"))
        final_rows = [r for r in rows if r["source"] == "base"][:10]
        final_rows += [r for r in rows if r["source"] == "student"][:2]
        (root / "data/test_dataset.json").write_text(
            json.dumps(final_rows, ensure_ascii=False), encoding="utf-8")
        shutil.copytree(ROOT / "src", root / "src",
                        ignore=shutil.ignore_patterns("__pycache__"))
        previous = Path.cwd()
        os.chdir(root)
        try:
            yield root
        finally:
            os.chdir(previous)


class WorkflowTests(unittest.TestCase):
    def test_five_workflows_and_structural_retry(self):
        for name, calls in zip(WORKFLOWS, (1, 2, 2, 2, 2)):
            with self.subTest(workflow=name):
                result = run_workflow(name, "Текст звернення", FakeClient())
                self.assertEqual(result["predicted"], ANSWER)
                self.assertEqual(result["calls"], calls)
                self.assertFalse(result["api_error"])
        revised = run_workflow("evaluator_optimizer", "Текст", FakeClient(review_approve=False))
        self.assertEqual(revised["calls"], 3)
        retried = run_workflow("direct", "Текст", FakeClient(retry_at=1))
        self.assertEqual(retried["calls"], 2)
        self.assertFalse(retried["valid_pass1"])
        self.assertFalse(retried["api_error"])

    def test_parallel_api_error_takes_precedence_over_validation_error(self):
        result = run_workflow("parallel", "Текст", FakeClient(
            failures={"Classes": "validation", "Details": "api"}))
        self.assertTrue(result["api_error"])
        self.assertEqual(len(result["events"]), 2)

    def test_final_outputs_plots_and_overwrite_protection(self):
        with scratch_run() as root, \
             patch.object(run_workflows, "UnifiedLLMClient", FakeClient), \
             patch.object(sys, "argv", ["run_workflows.py", "--split", "test"]), \
             patch.dict(os.environ, {"MODEL_A": "simulated", "MODEL_A_MODE": "prompt",
                                      "TEMPERATURE": "0", "MPLBACKEND": "Agg"}):
            with redirect_stdout(StringIO()):
                run_workflows.main()
            out = root / "results/test"
            metadata = json.loads((out / "run_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["status"], "complete")
            with (out / "experiments.csv").open(encoding="utf-8") as f:
                metrics = list(csv.DictReader(f))
            self.assertEqual([r["workflow"] for r in metrics], list(WORKFLOWS))
            self.assertTrue(all(int(r["n"]) == 12 for r in metrics))
            runpy.run_path(str(ROOT / "scripts/plot_workflows.py"), run_name="__main__")
            for name in ("quality.png", "latency.png"):
                self.assertTrue((out / name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            previous = (out / "run_metadata.json").read_bytes()
            with self.assertRaisesRegex(SystemExit, "Archive the existing results/test"):
                run_workflows.main()
            self.assertEqual((out / "run_metadata.json").read_bytes(), previous)

    def test_stage_api_failure_preserves_partial_results(self):
        with scratch_run() as root, \
             patch.object(run_workflows, "UnifiedLLMClient",
                          lambda config: FakeClient(config, fail_at=3)), \
             patch.object(sys, "argv", ["run_workflows.py", "--split", "demo"]), \
             patch.dict(os.environ, {"MODEL_A": "simulated", "MODEL_A_MODE": "prompt",
                                      "TEMPERATURE": "0"}):
            with redirect_stdout(StringIO()):
                with self.assertRaisesRegex(SystemExit, "Partial results and traces were saved"):
                    run_workflows.main()
            out = root / "results/demo"
            metadata = json.loads((out / "run_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["status"], "failed_api")
            self.assertEqual(metadata["failure"]["workflow"], "chaining")
            self.assertEqual(len((out / "predictions.jsonl").read_text(encoding="utf-8").splitlines()), 2)
            self.assertGreaterEqual(len((out / "traces.jsonl").read_text(encoding="utf-8").splitlines()), 3)
            with (out / "experiments.csv").open(encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 2)

    def test_warmup_api_failure_is_recorded(self):
        with scratch_run() as root, \
             patch.object(run_workflows, "UnifiedLLMClient",
                          lambda config: FakeClient(config, fail_at=1)), \
             patch.object(sys, "argv", ["run_workflows.py", "--split", "demo"]), \
             patch.dict(os.environ, {"MODEL_A": "simulated", "MODEL_A_MODE": "prompt",
                                      "TEMPERATURE": "0"}):
            with self.assertRaisesRegex(SystemExit, "Warm-up API error"):
                run_workflows.main()
            out = root / "results/demo"
            metadata = json.loads((out / "run_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["status"], "failed_api")
            self.assertEqual(metadata["failure"]["phase"], "warmup")
            self.assertIn("TimeoutError", (out / "traces.jsonl").read_text(encoding="utf-8"))
            self.assertEqual((out / "predictions.jsonl").read_text(encoding="utf-8"), "")


if __name__ == "__main__":
    unittest.main()
