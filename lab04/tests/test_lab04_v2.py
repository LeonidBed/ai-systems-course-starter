import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import prepare_model
from src.data import INVALID
from evaluate import generation_settings
from summarize import generation_key, predicted_distribution

COMMIT = "a" * 40

class PrepareModelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        cwd = Path.cwd()
        self.addCleanup(os.chdir, cwd)
        os.chdir(self.tmp.name)
        self.ref = Path("model_ref.json")

    def test_first_run_and_repeat(self):
        with patch("prepare_model.HfApi") as api, \
             patch("prepare_model.snapshot_download") as download:
            api.return_value.model_info.return_value.sha = COMMIT
            prepare_model.main([])
            saved = self.ref.read_bytes()
            self.assertEqual(json.loads(saved)["revision"], COMMIT)
            # Simulate a new environment: always request the recorded
            # revision, even if weights are absent in its local cache.
            prepare_model.main([])
            self.assertEqual(self.ref.read_bytes(), saved)
            api.return_value.model_info.assert_called_once_with(
                prepare_model.MODEL, revision="main")
            self.assertEqual(download.call_count, 2)
            for call in download.call_args_list:
                self.assertEqual(call.kwargs["revision"], COMMIT)
                self.assertEqual(call.kwargs["repo_id"], prepare_model.MODEL)

    def test_revision_conflict(self):
        self.ref.write_text(json.dumps(
            {"repo": prepare_model.MODEL, "revision": COMMIT}))
        old = self.ref.read_bytes()
        with patch("prepare_model.snapshot_download") as download:
            with self.assertRaises(ValueError):
                prepare_model.main(["--revision", "b" * 40])
            download.assert_not_called()
        self.assertEqual(self.ref.read_bytes(), old)

    def test_failed_download_does_not_create_reference(self):
        with patch("prepare_model.snapshot_download",
                   side_effect=OSError("download failed")):
            with self.assertRaises(OSError):
                prepare_model.main(["--revision", COMMIT])
        self.assertFalse(self.ref.exists())

class GenerationTests(unittest.TestCase):
    def test_greedy_settings_and_metadata(self):
        tok = SimpleNamespace(eos_token_id=12, pad_token_id=13,
                              bos_token_id=None)
        cfg = generation_settings(tok).to_dict()
        self.assertFalse(cfg["do_sample"])
        self.assertEqual(cfg["num_beams"], 1)
        self.assertEqual(cfg["repetition_penalty"], 1.0)
        self.assertEqual(cfg["max_new_tokens"], 8)
        self.assertEqual(cfg["temperature"], 1.0)
        self.assertEqual(cfg["top_p"], 1.0)
        meta = {"max_new_tokens": 8, "generation_config": cfg}
        self.assertEqual(generation_key(meta), cfg)
        bad = dict(cfg, repetition_penalty=1.1)
        with self.assertRaises(ValueError):
            generation_key(dict(meta, generation_config=bad))
        with self.assertRaises(ValueError):
            generation_key({"max_new_tokens": 8})

    def test_distribution_includes_zero_counts_and_invalid(self):
        rows = [{"prediction": "A"}, {"prediction": "A"},
                {"prediction": INVALID}]
        result = predicted_distribution(rows, ["A", "B"], "E2")
        self.assertEqual([x["count"] for x in result], [2, 0, 1])
        self.assertAlmostEqual(sum(x["share"] for x in result), 1.0)

if __name__ == "__main__":
    unittest.main()
