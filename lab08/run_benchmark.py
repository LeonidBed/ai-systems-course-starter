"""Send the ordered workload through the live localhost HTTP service."""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import httpx

from src.data import load_dataset, sha256, validate_dataset, write_json, write_jsonl


def benchmark(data_dir: Path, split: str, url: str, mode: str, out_dir: Path, *, timeout: float = 190) -> list[dict]:
    parsed = urlparse(url)
    if parsed.scheme != "http" or parsed.hostname != "127.0.0.1" or parsed.path not in {"", "/"}:
        raise ValueError("benchmark URL must be local http://127.0.0.1:<port>")
    if mode not in {"E1", "E2"}:
        raise ValueError("mode must be E1 or E2")
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    data = load_dataset(data_dir, split)
    validate_dataset(data, split)
    expected = {row["id"]: row for row in data["cases"]}
    names = ("client_results.jsonl", "client_metadata.json", "metrics_before.json", "metrics_after.json")
    if not out_dir.is_dir():
        raise FileNotFoundError(f"server output directory is missing: {out_dir}")
    existing = [name for name in names if (out_dir / name).exists()]
    if existing:
        raise FileExistsError(f"client raw output already exists in {out_dir}: {', '.join(existing)}")
    server_metadata = json.loads((out_dir / "server_metadata.json").read_text(encoding="utf-8"))
    with httpx.Client(base_url=url, timeout=timeout, trust_env=False) as client:
        health_reply = client.get("/health")
        health_reply.raise_for_status()
        health = health_reply.json()
        if (not health.get("ready") or health.get("mode") != mode
                or health.get("rubric_sha256") != data["rubric_sha256"]
                or health.get("service_id") != server_metadata.get("service_id")
                or health.get("inference_sha256") != server_metadata.get("inference_sha256")
                or health.get("digest") != server_metadata.get("digest")):
            raise ValueError("health response does not match requested server/data")
        before_reply = client.get("/metrics")
        before_reply.raise_for_status()
        before = before_reply.json()
        if (before.get("service_id") != health["service_id"] or before.get("post_total") != 0
                or before.get("cache_size") != 0 or before.get("cache_hits") != 0
                or before.get("cache_misses") != 0):
            raise ValueError("service counters/cache must be empty before benchmark")
        write_json(out_dir / "metrics_before.json", before)
        rows = []
        workload = [dict(item, invalid_control=False, repeat=index >= len(expected))
                    for index, item in enumerate(data["workload"])]
        workload += [{"request_id": "X01", "case_id": None, "invalid_control": True, "repeat": False},
                     {"request_id": "X02", "case_id": None, "invalid_control": True, "repeat": False}]
        for item in workload:
            request_id, case_id = item["request_id"], item["case_id"]
            body = ({"detail": None} if request_id == "X01" else
                    {"request": "x" * 601, "detail": None} if request_id == "X02" else
                    {"request": expected[case_id]["request"], "detail": expected[case_id]["detail"]})
            row = {"request_id": request_id, "case_id": case_id,
                   "invalid_control": item["invalid_control"], "repeat": item["repeat"],
                   "http_status": None, "response_request_id": None, "response_header_request_id": None,
                   "label": None, "source": None,
                   "error_code": None, "latency_s": None, "transport_error": None}
            started = time.perf_counter()
            try:
                reply = client.post("/route", json=body, headers={"X-Request-ID": request_id})
                row["http_status"] = reply.status_code
                row["response_header_request_id"] = reply.headers.get("X-Request-ID")
                try:
                    payload = reply.json()
                    if isinstance(payload, dict):
                        row["response_request_id"] = payload.get("request_id")
                        row["label"] = payload.get("label")
                        row["source"] = payload.get("source")
                        error = payload.get("error")
                        row["error_code"] = error.get("code") if isinstance(error, dict) else None
                except ValueError:
                    row["error_code"] = "invalid_http_json"
            except httpx.TimeoutException:
                row["transport_error"] = "transport_timeout"
            except httpx.RequestError:
                row["transport_error"] = "transport_error"
            finally:
                row["latency_s"] = time.perf_counter() - started
                rows.append(row)
        write_jsonl(out_dir / "client_results.jsonl", rows)
        after = None
        try:
            after_reply = client.get("/metrics")
            after_reply.raise_for_status()
            after = after_reply.json()
            write_json(out_dir / "metrics_after.json", after)
        except httpx.HTTPError:
            pass
    input_hashes = {name: sha256(data_dir / name) for name in
                    ("rubric.json", f"cases_{split}.jsonl", f"workload_{split}.jsonl")}
    write_json(out_dir / "client_metadata.json", {"service_id": health["service_id"], "mode": mode,
               "backend": health["backend"], "model": health["model"], "digest": health["digest"],
               "rubric_sha256": health["rubric_sha256"], "inference_sha256": health["inference_sha256"],
               "split": split, "url": url, "input_sha256": input_hashes,
               "planned_requests": len(workload), "observed_requests": len(rows),
               "metrics_after_available": after is not None,
               "created_utc": datetime.now(timezone.utc).isoformat()})
    print(f"{mode}: {len(rows)} HTTP attempts, {sum(row['http_status'] == 200 for row in rows)} HTTP 200")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=["demo", "test"], required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--mode", choices=["E1", "E2"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    benchmark(args.data, args.split, args.url, args.mode, args.out)
