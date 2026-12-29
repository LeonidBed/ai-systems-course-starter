"""Offline API, cache, data and metric checks; no Ollama or network."""

import copy
import hashlib
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from make_demo import build_demo, write_demo
from run_benchmark import benchmark
from src.api import create_app
from src.cache import LRUCache, cache_key
from src.classifier import WARMUP_REQUEST, inference_hash, messages_for_request, parse_label
from src.data import load_dataset, read_jsonl, sha256, validate_dataset, write_json, write_jsonl
from src.llm import MockBackend, OllamaBackend, Response
from summarize import nearest_rank_95, score_run, summarize


class FakeBackend(MockBackend):
    def __init__(self, response=None, error=None):
        self.response, self.error, self.calls, self.messages = response, error, 0, []

    def propose(self, messages, schema):
        self.calls += 1
        self.messages.append(messages)
        if self.error:
            raise self.error
        return self.response or super().propose(messages, schema)


class FakeWarmupBackend(FakeBackend):
    def __init__(self, fail=False):
        super().__init__()
        self.fail, self.warmups = fail, 0

    def warmup(self, messages, schema):
        self.warmups += 1
        self.messages.append(messages)
        if self.fail:
            raise TimeoutError("synthetic warmup failure")
        return Response('{"label":"CLARIFY"}')

    def runtime_info(self):
        return {"device_type": "CPU", "device_model": "synthetic"}


class Lab08Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        write_demo(self.base / "data")
        self.data = load_dataset(self.base / "data", "demo", with_oracle=True)
        self.case = self.data["cases"][0]

    def app(self, mode="E2", backend=None, capacity=32, out_name=None):
        backend = backend or FakeBackend()
        app = create_app(self.base / "data", mode, "mock", self.base / (out_name or f"run_{mode}"),
                         backend=backend, cache_capacity=capacity)
        return app, backend

    def post(self, client, request_id="Q01", case=None):
        case = case or self.case
        return client.post("/route", json={"request": case["request"], "detail": case["detail"]},
                           headers={"X-Request-ID": request_id})

    def test_valid_http_and_fresh_id_on_cache_hit(self):
        app, backend = self.app()
        with TestClient(app) as client:
            first = self.post(client)
            second = self.post(client, "Q02")
        self.assertEqual((first.status_code, second.status_code), (200, 200))
        self.assertEqual((first.json()["source"], second.json()["source"]), ("mock", "cache"))
        self.assertEqual((first.json()["request_id"], second.json()["request_id"]), ("Q01", "Q02"))
        self.assertEqual(backend.calls, 1)
        self.assertEqual(app.state.monitor.snapshot()["cache_hits"], 1)
        events = read_jsonl(self.base / "run_E2/server_events.jsonl")
        self.assertEqual((events[1]["llm_calls"], events[1]["prompt_tokens"],
                          events[1]["completion_tokens"]), (0, 0, 0))

    def test_missing_extra_blank_long_and_invalid_json_are_422(self):
        app, backend = self.app()
        with TestClient(app) as client:
            bodies = [{"detail": None}, {"request": "x", "extra": "y"},
                      {"request": " "}, {"request": "x" * 601}, {"request": "x", "detail": " "}]
            responses = [client.post("/route", json=body, headers={"X-Request-ID": f"X{i}"})
                         for i, body in enumerate(bodies)]
            responses.append(client.post("/route", content=b"{bad", headers={"X-Request-ID": "X5"}))
            responses.append(client.post("/route", json={"request": "x"},
                                         headers={"X-Request-ID": "invalid id"}))
        self.assertEqual([reply.status_code for reply in responses], [422] * 7)
        self.assertEqual(backend.calls, 0)
        self.assertEqual(app.state.monitor.snapshot()["post_total"], 7)
        self.assertEqual(app.state.monitor.snapshot()["cache_size"], 0)

    def test_invalid_model_json_and_label_are_not_cached(self):
        for index, content in enumerate(("not json", '{"label":"WRONG"}', '{"label":"ACCESS","extra":1}')):
            with self.subTest(content=content):
                app, backend = self.app(backend=FakeBackend(Response(content)), out_name=f"invalid_{index}")
                with TestClient(app) as client:
                    self.assertEqual(self.post(client).status_code, 502)
                    self.assertEqual(self.post(client, "Q02").status_code, 502)
                self.assertEqual((backend.calls, app.state.monitor.snapshot()["cache_size"]), (2, 0))

    def test_timeout_and_unavailable_api_are_controlled_and_not_cached(self):
        for error, status in ((httpx.TimeoutException("slow"), 504),
                              (httpx.ConnectError("unavailable"), 503)):
            with self.subTest(status=status):
                app, backend = self.app(backend=FakeBackend(error=error), out_name=f"error_{status}")
                with TestClient(app) as client:
                    first, second = self.post(client), self.post(client, "Q02")
                self.assertEqual((first.status_code, second.status_code), (status, status))
                self.assertEqual((backend.calls, app.state.monitor.snapshot()["cache_size"]), (2, 0))
                self.assertNotIn("slow", json.dumps(first.json()))

    def test_failed_real_attempts_count_even_without_token_measurements(self):
        for error, status in ((httpx.TimeoutException("slow"), 504),
                              (httpx.ConnectError("unavailable"), 503)):
            with self.subTest(status=status):
                backend = FakeWarmupBackend()
                backend.error = error
                app = create_app(self.base / "data", "E2", "ollama", self.base / f"real_error_{status}",
                                 backend=backend)
                with TestClient(app) as client:
                    first, second = self.post(client), self.post(client, "Q02")
                    metrics = client.get("/metrics").json()
                self.assertEqual((first.status_code, second.status_code), (status, status))
                self.assertEqual((metrics["real_llm_calls"], metrics["missing_token_measurements"],
                                  metrics["cache_size"], metrics["cache_hits"], metrics["cache_misses"]),
                                 (2, 2, 0, 0, 2))
                events = read_jsonl(self.base / f"real_error_{status}/server_events.jsonl")
                self.assertEqual([row["llm_calls"] for row in events], [1, 1])
                self.assertTrue(all(row["prompt_tokens"] is None for row in events))
                data = dict(self.data, folder=str(self.base / "data"))
                scored, details = score_run(data, "demo", self.base / f"real_error_{status}", "E2")
                self.assertEqual((scored["real_llm_calls"], scored["missing_token_measurements"]), (2, 2))
                self.assertIsNone(scored["prompt_tokens_observed"])
                self.assertIsNone(details[0]["prompt_tokens"])

    def test_failed_attempt_regression_detects_omitted_counter(self):
        backend = FakeWarmupBackend()
        backend.error = httpx.ConnectError("unavailable")
        app = create_app(self.base / "data", "E2", "ollama", self.base / "mutated_attempt",
                         backend=backend)
        record = app.state.monitor.record
        def omit_failed_attempt(event):
            record({**event, "llm_calls": 0} if event["http_status"] == 503 else event)
        app.state.monitor.record = omit_failed_attempt  # Test-only mutation; production code is untouched.
        with TestClient(app) as client:
            self.assertEqual(self.post(client).status_code, 503)
            metrics = client.get("/metrics").json()
        with self.assertRaises(AssertionError):
            self.assertEqual(metrics["real_llm_calls"], 1)

    def test_unexpected_error_is_sanitized_500(self):
        app, backend = self.app(backend=FakeBackend(error=RuntimeError("secret prompt text")))
        with TestClient(app) as client:
            reply = self.post(client)
        self.assertEqual(reply.status_code, 500)
        self.assertEqual(reply.json()["error"]["code"], "internal_error")
        self.assertNotIn("secret prompt text", json.dumps(reply.json()))
        self.assertEqual(backend.calls, 1)

    def test_malformed_ollama_envelope_is_invalid_response(self):
        backend = OllamaBackend()
        backend.http.close()
        backend.http = httpx.Client(base_url="http://127.0.0.1:11434",
                                    transport=httpx.MockTransport(
                                        lambda request: httpx.Response(200, json={"message": {}})))
        with backend.http:
            with self.assertRaisesRegex(ValueError, "invalid Ollama response structure"):
                backend.propose([], {})

    def test_warmup_is_separate_and_failure_prevents_serving(self):
        good = FakeWarmupBackend()
        app = create_app(self.base / "data", "E2", "ollama", self.base / "warm_ok",
                         backend=good, warmup=True)
        self.assertEqual(good.warmups, 1)
        warmup_messages = good.messages[0]
        self.assertEqual(warmup_messages[0], messages_for_request(self.data["rubric"], WARMUP_REQUEST, None)[0])
        self.assertEqual(json.loads(warmup_messages[1]["content"])["request"], WARMUP_REQUEST)
        self.assertIn("Rubric:", warmup_messages[0]["content"])
        self.assertNotIn("D01", json.dumps(warmup_messages, ensure_ascii=False))
        with TestClient(app) as client:
            self.assertEqual(client.get("/metrics").json()["post_total"], 0)
            self.assertEqual(client.get("/metrics").json()["cache_size"], 0)
        meta = json.loads((self.base / "warm_ok/server_metadata.json").read_text(encoding="utf-8"))
        self.assertEqual((meta["warmup"]["status"], meta["device"]["device_type"]), ("ok", "CPU"))
        bad = FakeWarmupBackend(fail=True)
        with self.assertRaises(RuntimeError):
            create_app(self.base / "data", "E2", "ollama", self.base / "warm_fail",
                       backend=bad, warmup=True)
        failed = json.loads((self.base / "warm_fail/server_metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(failed["status"], "warmup_failed")
        self.assertFalse((self.base / "warm_fail/server_events.jsonl").exists())
        self.assertEqual(bad.calls, 0)

    def test_detail_and_inference_configuration_change_cache_key(self):
        app, backend = self.app()
        with TestClient(app) as client:
            self.post(client)
            different = {**self.case, "detail": "Інший зміст."}
            self.post(client, "Q02", different)
        self.assertEqual(backend.calls, 2)
        self.assertNotEqual(cache_key("text", None, "config-a"), cache_key("text", None, "config-b"))
        self.assertNotEqual(cache_key("text", None, "config-a"), cache_key("text", "x", "config-a"))
        info = backend.model_info()
        self.assertNotEqual(inference_hash("rubric", info),
                            inference_hash("rubric", {**info, "digest": "changed"}))
        self.assertNotEqual(inference_hash("rubric", info),
                            inference_hash("rubric", {**info, "options": {"temperature": 1}}))

    def test_lru_eviction_and_capacity(self):
        cache = LRUCache(2)
        cache.put("a", "ACCESS")
        cache.put("b", "INCIDENT")
        self.assertEqual(cache.get("a"), "ACCESS")
        cache.put("c", "GUIDANCE")
        self.assertIsNone(cache.get("b"))
        self.assertEqual(len(cache), 2)
        default_cache = LRUCache()
        for index in range(33):
            default_cache.put(str(index), "ACCESS")
        self.assertEqual(len(default_cache), 32)
        self.assertIsNone(default_cache.get("0"))
        with self.assertRaises(ValueError):
            LRUCache(0)

    def test_monitoring_and_get_endpoints_do_not_count(self):
        app, backend = self.app()
        with TestClient(app) as client:
            health, before = client.get("/health"), client.get("/metrics")
            self.assertEqual(before.json()["post_total"], 0)
            self.post(client)
            self.post(client, "Q02")
            client.post("/route", json={"detail": None}, headers={"X-Request-ID": "X01"})
            after = client.get("/metrics").json()
        self.assertEqual((after["post_total"], after["http_200"], after["http_422"],
                          after["mock_calls"], after["real_llm_calls"], after["cache_hits"],
                          after["cache_misses"]), (3, 2, 1, 1, 0, 1, 1))
        self.assertEqual(health.json()["mode"], "E2")
        events = read_jsonl(self.base / "run_E2/server_events.jsonl")
        self.assertEqual(len(events), 3)
        self.assertEqual({row["request_id"] for row in events}, {"Q01", "Q02", "X01"})
        self.assertNotIn(self.case["request"], (self.base / "run_E2/server_events.jsonl").read_text())

    def test_server_only_reads_rubric_and_prompt_has_no_oracle(self):
        for name in ("cases_demo.jsonl", "oracle_demo.jsonl", "workload_demo.jsonl"):
            (self.base / "data" / name).unlink()
        app, backend = self.app()
        with TestClient(app) as client:
            self.assertEqual(self.post(client).status_code, 200)
        prompt = json.dumps(backend.messages, ensure_ascii=False)
        self.assertNotIn("oracle", prompt)
        self.assertNotIn("D01", prompt)
        self.assertNotIn("Q01", prompt)

    def test_data_format_and_lf(self):
        validate_dataset(self.data, "demo")
        for name in ("rubric.json", "cases_demo.jsonl", "oracle_demo.jsonl", "workload_demo.jsonl"):
            raw = (self.base / "data" / name).read_bytes()
            self.assertNotIn(b"\r\n", raw)
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
        bad = copy.deepcopy(self.data)
        bad["workload"][-1]["case_id"] = "UNKNOWN"
        with self.assertRaises(ValueError):
            validate_dataset(bad, "demo")
        bad = copy.deepcopy(self.data)
        bad["workload"][0]["request_id"] = "X01"
        with self.assertRaisesRegex(ValueError, "invalid workload ID"):
            validate_dataset(bad, "demo")

    def test_existing_raw_output_is_rejected_clearly(self):
        server_folder = self.base / "existing"
        server_folder.mkdir()
        (server_folder / "client_results.jsonl").write_text("keep\n", encoding="utf-8")
        with self.assertRaisesRegex(FileExistsError, "client raw output already exists.*client_results.jsonl"):
            benchmark(self.base / "data", "demo", "http://127.0.0.1:8008", "E1", server_folder)
        self.assertEqual((server_folder / "client_results.jsonl").read_text(encoding="utf-8"), "keep\n")
        with self.assertRaisesRegex(FileExistsError, "server output already exists"):
            create_app(self.base / "data", "E1", "mock", server_folder)

    def test_clean_clone_keeps_data_sha256_with_autocrlf(self):
        if not shutil.which("git"):
            self.skipTest("Git required")
        src, dst = self.base / "source", self.base / "clone"
        src.mkdir()
        shutil.copyfile(Path(__file__).parents[1] / ".gitattributes", src / ".gitattributes")
        write_demo(src / "data/demo")
        results = src / "results/individual/E1"
        results.mkdir(parents=True)
        write_json(results / "server_metadata.json", {"service_id": "fixture", "mode": "E1"})
        write_jsonl(results / "server_events.jsonl", [{"request_id": "Q01", "status": 200}])
        summary = results / "summary"
        summary.mkdir()
        with (summary / "comparison.csv").open("w", encoding="utf-8", newline="\n") as stream:
            stream.write("mode,calls\nE1,1\n")
        (summary / "quality.png").write_bytes(b"\x89PNG\r\n\x1a\nfixture")
        def git(*args):
            return subprocess.run(["git", *map(str, args)], check=True, capture_output=True, text=True)
        git("init", src)
        git("-C", src, "-c", "core.autocrlf=true", "add", ".gitattributes", "data", "results")
        attributes = git("-C", src, "check-attr", "eol", "--", "results/individual/E1/server_events.jsonl")
        self.assertIn("eol: lf", attributes.stdout)
        git("-C", src, "-c", "user.name=Lab Test", "-c", "user.email=lab@example.invalid",
            "commit", "-m", "fixture")
        git("-c", "core.autocrlf=true", "clone", src, dst)
        paths = [Path("data/demo") / name for name in
                 ("rubric.json", "cases_demo.jsonl", "oracle_demo.jsonl", "workload_demo.jsonl")]
        paths += [Path("results/individual/E1") / name for name in
                  ("server_metadata.json", "server_events.jsonl", "summary/comparison.csv", "summary/quality.png")]
        for path in paths:
            self.assertEqual(sha256(src / path), sha256(dst / path))

    def make_scored_runs(self):
        for mode in ("E1", "E2"):
            app = create_app(self.base / "data", mode, "mock", self.base / mode)
            with TestClient(app) as client:
                before = client.get("/metrics").json()
                rows = []
                for i, item in enumerate(self.data["workload"]):
                    case = next(row for row in self.data["cases"] if row["id"] == item["case_id"])
                    reply = client.post("/route", json={"request": case["request"], "detail": case["detail"]},
                                        headers={"X-Request-ID": item["request_id"]})
                    body = reply.json()
                    rows.append({"request_id": item["request_id"], "case_id": item["case_id"],
                                 "http_status": reply.status_code, "response_request_id": body["request_id"],
                                 "response_header_request_id": reply.headers.get("X-Request-ID"),
                                 "label": body["label"], "source": body["source"], "latency_s": 0.01,
                                 "transport_error": None})
                for request_id, body in (("X01", {"detail": None}), ("X02", {"request": "x" * 601})):
                    reply = client.post("/route", json=body, headers={"X-Request-ID": request_id})
                    rows.append({"request_id": request_id, "case_id": None, "http_status": reply.status_code,
                                 "response_request_id": reply.json()["request_id"], "label": None,
                                 "response_header_request_id": reply.headers.get("X-Request-ID"),
                                 "source": None, "latency_s": 0.01, "transport_error": None})
                after = client.get("/metrics").json()
            folder = self.base / mode
            write_jsonl(folder / "client_results.jsonl", rows)
            write_json(folder / "metrics_before.json", before)
            write_json(folder / "metrics_after.json", after)
            write_json(folder / "client_metadata.json", {
                "service_id": app.state.metadata["service_id"], "mode": mode,
                "rubric_sha256": self.data["rubric_sha256"],
                "inference_sha256": app.state.metadata["inference_sha256"],
                "digest": app.state.metadata["digest"],
                "input_sha256": {name: sha256(self.base / "data" / name) for name in
                                 ("rubric.json", "cases_demo.jsonl", "workload_demo.jsonl")}})

    def test_summary_metrics_monitor_reconciliation_and_safe_overwrite(self):
        self.make_scored_runs()
        raw = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
               for mode in ("E1", "E2") for path in (self.base / mode).iterdir() if path.is_file()}
        rows = summarize(self.base / "data", "demo", self.base)
        self.assertTrue(all(row["complete"] for row in rows))
        self.assertEqual([row["mock_calls"] for row in rows], [6, 4])
        self.assertEqual([row["cache_hits"] for row in rows], ["N/A", 2])
        self.assertEqual([row["InvalidRejected"] for row in rows], [1, 1])
        self.assertEqual(rows[1]["CacheHitRate"], 2 / 6)
        self.assertEqual(rows[0]["UniqueAccuracy"], 1)
        self.assertEqual(rows[0]["CacheHitRate"], "N/A")
        self.assertAlmostEqual(rows[0]["total_latency_s"], 0.06)
        self.assertAlmostEqual(rows[0]["mean_latency_s"], 0.01)
        self.assertIsNone(rows[1]["call_savings_pct"])
        self.assertAlmostEqual(rows[1]["mock_call_savings_pct"], 100 / 3)
        self.assertEqual(nearest_rank_95(list(range(1, 13))), 12)
        self.assertTrue((self.base / "summary/resources.png").stat().st_size > 0)
        with (self.base / "summary/request_scores.csv").open(encoding="utf-8", newline="") as stream:
            import csv
            request_rows = list(csv.DictReader(stream))
        self.assertEqual(request_rows[0]["prompt_tokens"], "0")
        self.assertEqual(request_rows[-1]["prompt_tokens"], "0")
        with self.assertRaises(FileExistsError):
            summarize(self.base / "data", "demo", self.base)
        summarize(self.base / "data", "demo", self.base, overwrite_summary=True)
        self.assertEqual(raw, {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                               for mode in ("E1", "E2") for path in (self.base / mode).iterdir() if path.is_file()})

    def test_incomplete_and_error_metrics_keep_denominators(self):
        self.make_scored_runs()
        folder = self.base / "E1"
        rows = read_jsonl(folder / "client_results.jsonl")
        rows[0].update(http_status=503, label=None, source=None)
        write_jsonl(folder / "client_results.jsonl", rows)
        data = dict(self.data, folder=str(self.base / "data"))
        summary, details = score_run(data, "demo", folder, "E1")
        self.assertFalse(summary["complete"])
        self.assertEqual(summary["subject_planned"], 6)
        self.assertEqual(summary["subject_success"], 5)
        self.assertEqual(summary["technical_errors"], 1)
        self.assertEqual(summary["audit_matched"], 7)

    def test_total_mean_median_p95_and_time_savings_are_independent(self):
        self.make_scored_runs()
        for mode, values in (("E1", [1, 2, 3, 4, 5, 6]), ("E2", [1, 2, 3, 4, 5, 1])):
            path = self.base / mode / "client_results.jsonl"
            rows = read_jsonl(path)
            for row, value in zip(rows[:6], values):
                row["latency_s"] = value
            for row in rows[6:]:
                row["latency_s"] = 1000  # Control requests do not enter time metrics.
            write_jsonl(path, rows)
        first, second = summarize(self.base / "data", "demo", self.base)
        self.assertEqual((first["total_latency_s"], first["mean_latency_s"],
                          first["median_latency_s"], first["p95_latency_s"]), (21, 3.5, 3.5, 6))
        self.assertEqual((second["total_latency_s"], second["mean_latency_s"],
                          second["median_latency_s"], second["p95_latency_s"]), (16, 16 / 6, 2.5, 5))
        self.assertAlmostEqual(second["total_time_savings_pct"], 100 * 5 / 21)
        self.assertNotEqual(second["total_time_savings_pct"], second["median_time_savings_pct"])

    def test_missing_latency_prevents_relative_time_savings(self):
        self.make_scored_runs()
        path = self.base / "E2/client_results.jsonl"
        rows = read_jsonl(path)
        rows[0]["latency_s"] = None
        write_jsonl(path, rows)
        first, second = summarize(self.base / "data", "demo", self.base)
        self.assertTrue(first["complete"] and second["complete"])
        self.assertEqual(second["latency_observed"], 5)
        self.assertEqual(second["latency_coverage"], 5 / 6)
        self.assertFalse(second["time_comparable"])
        self.assertIsNone(second["total_time_savings_pct"])

    def test_missing_server_log_does_not_become_zero_resource_cost(self):
        self.make_scored_runs()
        (self.base / "E1/server_events.jsonl").unlink()
        data = dict(self.data, folder=str(self.base / "data"))
        summary, _ = score_run(data, "demo", self.base / "E1", "E1")
        self.assertFalse(summary["complete"])
        self.assertIsNone(summary["real_llm_calls"])
        self.assertIsNone(summary["prompt_tokens_observed"])
        self.assertIsNone(summary["missing_token_measurements"])
        self.assertIsNone(summary["token_coverage"])

    def test_duplicate_server_pair_is_not_used_for_comparison(self):
        self.make_scored_runs()
        path = self.base / "E2/server_events.jsonl"
        events = read_jsonl(path)
        events.append(dict(events[0]))
        write_jsonl(path, events)
        first, second = summarize(self.base / "data", "demo", self.base)
        self.assertEqual(second["duplicate_server_pairs"], 1)
        self.assertFalse(second["complete"])
        self.assertFalse(second["comparable"])
        self.assertIsNone(second["total_time_savings_pct"])
        details = read_jsonl(self.base / "E2/server_events.jsonl")
        self.assertEqual(sum(row["request_id"] == "Q01" for row in details), 2)
        with (self.base / "summary/request_scores.csv").open(encoding="utf-8", newline="") as stream:
            import csv
            scores = list(csv.DictReader(stream))
        ambiguous = next(row for row in scores if row["config"] == "E2" and row["request_id"] == "Q01")
        self.assertEqual((ambiguous["server_audit"], ambiguous["llm_calls"]), ("False", ""))

    def test_invalid_control_calls_do_not_enter_subject_resource_denominator(self):
        self.make_scored_runs()
        folder = self.base / "E1"
        events = read_jsonl(folder / "server_events.jsonl")
        next(row for row in events if row["request_id"] == "X01")["mock_calls"] = 1
        write_jsonl(folder / "server_events.jsonl", events)
        data = dict(self.data, folder=str(self.base / "data"))
        summary, _ = score_run(data, "demo", folder, "E1")
        self.assertEqual(summary["mock_calls"], 6)
        self.assertEqual(summary["invalid_rejected"], 1)
        self.assertFalse(summary["complete"])


if __name__ == "__main__":
    unittest.main()
