"""Offline regression checks; no model weights or API calls are needed."""
import csv
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError

import numpy as np
from pydantic import ValidationError

import run_rag
import summarize
from scripts import plot_results
from src.answer import Answer, generate
from src.client import ModelConfig, UnifiedLLMClient
from src.rag import chunks_from, load_units, locate_evidence, retrieval_metrics

ROOT = Path(__file__).resolve().parents[1]


class FakeTokenizer:
    def __call__(self, *texts, truncation=False):
        return {"input_ids": list(range(sum(len(t.split()) for t in texts) + 2))}


class FakeEncoder:
    max_seq_length = 512
    tokenizer = FakeTokenizer()

    def __init__(self, *args, **kwargs):
        pass

    def encode(self, texts, **kwargs):
        vectors = []
        for text in texts:
            words = text.casefold().split()
            vectors.append([len(words) + 1, sum(len(w) for w in words) + 1,
                            sum(ord(c) for c in text) % 97 + 1])
        a = np.asarray(vectors, dtype=np.float32)
        return a / np.linalg.norm(a, axis=1, keepdims=True)


class FakeReranker:
    tokenizer = FakeTokenizer()

    def __init__(self, *args, **kwargs):
        pass

    def predict(self, pairs, **kwargs):
        return np.asarray([len(set(q.casefold().split()) &
                               set(p.casefold().split())) for q, p in pairs],
                          dtype=np.float32)


def config():
    return ModelConfig(label="A", model="fake", base_url="http://invalid",
                       api_key="fake")


def reply(answered=False, answer="", citations=None):
    return {"choices": [{"message": {"content": json.dumps({
        "answered": answered, "answer": answer,
        "citations": citations or []})}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1}}


class OfflineChecks(unittest.TestCase):
    def test_chunk_boundaries_and_overlap(self):
        units = [{"source": "a.txt", "unit": "body",
                  "text": " ".join(str(i) for i in range(10))},
                 {"source": "b.txt", "unit": "body", "text": "other words"}]
        chunks = chunks_from(units, 5)
        self.assertEqual([(c["source"], c["start"], c["end"]) for c in chunks],
                         [("a.txt", 0, 5), ("a.txt", 4, 9),
                          ("a.txt", 8, 10), ("b.txt", 0, 2)])
        self.assertEqual(len({c["id"] for c in chunks}), 4)

    def test_demo_formats_and_gold_localization(self):
        units = load_units(ROOT / "data/demo/corpus")
        self.assertEqual({u["source"] for u in units},
                         {"guide.pdf", "billing.docx", "troubleshooting.md", "roles.txt"})
        cases = run_rag.read_cases(ROOT / "data/demo/questions.json", 4)
        for case in cases:
            spans = locate_evidence(case, units)
            self.assertEqual(bool(spans), case["type"] != "unanswerable")
        broken = {**cases[0], "evidence": [{**cases[0]["evidence"][0],
                    "quote": "a quote that is absent"}]}
        with self.assertRaises(ValueError):
            locate_evidence(broken, units)

    def test_corpus_placeholder_is_not_a_document(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / ".gitkeep").touch()
            (root / "doc.txt").write_text("An actual document", encoding="utf-8")
            units = load_units(root)
            self.assertEqual([u["source"] for u in units], ["doc.txt"])

    def test_retrieval_metrics(self):
        gold = [("a", "body", 2, 4), ("b", "body", 0, 2)]
        chunks = [{"source": "x", "unit": "body", "start": 0, "end": 10},
                  {"source": "a", "unit": "body", "start": 0, "end": 5},
                  {"source": "b", "unit": "body", "start": 0, "end": 1}]
        self.assertEqual(retrieval_metrics(chunks, gold),
                         {"hit": 1, "recall": .5, "mrr": .5, "all_evidence": 0})
        self.assertTrue(all(v is None for v in retrieval_metrics(chunks, []).values()))

    def test_answer_validation_and_citation_protocol(self):
        with self.assertRaises(ValidationError):
            Answer(answered=False, answer="text", citations=[])
        with self.assertRaises(ValidationError):
            Answer(answered=True, answer="text", citations=["a", "a"])
        chunk = {"id": "a", "text": "source"}
        client = UnifiedLLMClient(config(), transport=lambda _: reply(True, "yes", ["wrong"]))
        self.assertEqual(generate(client, "q", [chunk], True)["error"],
                         "citation_protocol")
        client = UnifiedLLMClient(config(), transport=lambda _: reply(True, "yes", ["a"]))
        self.assertTrue(generate(client, "q", [chunk], True)["valid"])

    def test_json_retry_and_transport_failure(self):
        calls = []
        def transport(payload):
            calls.append(payload)
            return {"choices": [{"message": {"content": "not json"}}]} \
                if len(calls) == 1 else reply()
        result = generate(UnifiedLLMClient(config(), transport=transport),
                          "q", [], False)
        self.assertTrue(result["valid"])
        self.assertFalse(result["valid_pass1"])
        self.assertEqual(result["calls"], 2)
        def failing(_):
            raise URLError("secret endpoint")
        result = generate(UnifiedLLMClient(config(), transport=failing),
                          "q", [], False)
        self.assertEqual(result["error"], "api_error")
        self.assertEqual(result["calls"], 1)
        self.assertNotIn("secret endpoint", json.dumps(result))

    def test_csv_delimiters(self):
        fields = ["config", "id", "correct", "faithful",
                  "supported_citations", "citation_complete", "note"]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "review.csv"
            for delimiter in (",", ";"):
                with p.open("w", encoding="utf-8-sig", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=fields, delimiter=delimiter)
                    w.writeheader()
                    w.writerow({"config": "E1-base", "id": "d1",
                                "note": "quoted, value"})
                self.assertEqual(summarize.read_review(p)[0]["note"],
                                 "quoted, value")

    def workspace(self, path):
        shutil.copytree(ROOT / "data/demo", path / "data/demo")
        for name in ("run_rag.py", "summarize.py", "src/rag.py",
                     "src/answer.py", "src/client.py", "src/metadata.py"):
            target = path / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)

    def run_demo(self, path, fail=False):
        self.workspace(path)
        calls = []
        def transport(_):
            calls.append(1)
            if fail and len(calls) == 2:
                raise URLError("offline test failure")
            return reply()
        previous = Path.cwd()
        try:
            os.chdir(path)
            with patch.object(run_rag, "SentenceTransformer", FakeEncoder), \
                 patch.object(run_rag, "CrossEncoder", FakeReranker), \
                 patch.object(run_rag, "UnifiedLLMClient",
                              side_effect=lambda cfg: UnifiedLLMClient(cfg, transport)), \
                 patch.dict(os.environ, {"MODEL_A": "fake", "MODEL_A_MODE": "prompt",
                                      "TEMPERATURE": "0"}), \
                 patch.object(sys, "argv", ["run_rag.py", "--split", "demo"]):
                if fail:
                    with self.assertRaisesRegex(RuntimeError, "API failure"):
                        run_rag.main()
                else:
                    run_rag.main()
        finally:
            os.chdir(previous)

    def test_full_demo_pipeline_and_plot(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            self.run_demo(path)
            out = path / "results/demo"
            meta = json.loads((out / "run_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual((meta["status"], meta["written_rows"], meta["expected_rows"]),
                             ("complete", 20, 20))
            self.assertEqual(len((out / "predictions.jsonl").read_text(
                encoding="utf-8").splitlines()), 20)
            previous = Path.cwd()
            try:
                os.chdir(path)
                with patch.object(sys, "argv", ["summarize.py", "--split", "demo"]):
                    summarize.main()
                with patch.object(sys, "argv", ["plot_results.py", "--split", "demo"]):
                    plot_results.main()
                with (out / "experiments.csv").open(encoding="utf-8-sig") as f:
                    self.assertEqual(len(list(csv.DictReader(f))), 5)
                self.assertEqual({p.name for p in (out / "figures").glob("*.png")},
                                 {"e1_retrieval.png", "e1_answers_time.png"})
                with patch.object(sys, "argv", ["run_rag.py", "--split", "demo"]):
                    with self.assertRaises(SystemExit):
                        run_rag.main()
            finally:
                os.chdir(previous)

    def test_api_failure_preserves_partial_results(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            self.run_demo(path, fail=True)
            out = path / "results/demo"
            meta = json.loads((out / "run_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["status"], "failed")
            self.assertEqual(meta["written_rows"], 1)
            row = json.loads((out / "predictions.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(row["error"], "api_error")
            self.assertEqual(len(row["attempts"]), 1)


if __name__ == "__main__":
    unittest.main()
