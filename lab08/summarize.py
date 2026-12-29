"""Join HTTP client/server evidence and summarize quality and resource costs."""

import argparse
import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path

from src.data import load_dataset, read_jsonl, sha256, validate_dataset


def optional_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def optional_jsonl(path: Path):
    return read_jsonl(path) if path.exists() else None


def nearest_rank_95(values: list[float]) -> float | None:
    return sorted(values)[math.ceil(0.95 * len(values)) - 1] if values else None


def score_run(data: dict, split: str, folder: Path, mode: str) -> tuple[dict, list[dict]]:
    n = len(data["cases"])
    workload = data["workload"]
    planned = len(workload) + 2
    cases = {row["id"]: row for row in data["cases"]}
    oracle = {row["id"]: row["label"] for row in data["oracle"]}
    metadata = optional_json(folder / "server_metadata.json") or {}
    client_meta = optional_json(folder / "client_metadata.json") or {}
    before = optional_json(folder / "metrics_before.json")
    after = optional_json(folder / "metrics_after.json")
    client = optional_jsonl(folder / "client_results.jsonl") or []
    server = optional_jsonl(folder / "server_events.jsonl") or []
    client_counts = Counter(row.get("request_id") for row in client)
    server_counts = Counter(row.get("request_id") for row in server)
    server_pair_counts = Counter((row.get("service_id"), row.get("request_id")) for row in server)
    client_by_id = {row.get("request_id"): row for row in client}
    server_by_id = {row.get("request_id"): row for row in server}
    unique_client = all(count == 1 for count in client_counts.values())
    unique_server = all(count == 1 for count in server_counts.values())
    duplicate_client_ids = sum(count - 1 for count in client_counts.values())
    duplicate_server_pairs = sum(count - 1 for count in server_pair_counts.values())
    service_id = metadata.get("service_id")
    codes = {row["code"] for row in data["rubric"]["labels"]} | {"CLARIFY"}
    request_rows = []
    expected_order = [dict(row, repeat=i >= n, invalid_control=False) for i, row in enumerate(workload)]
    expected_order += [{"request_id": "X01", "case_id": None, "repeat": False, "invalid_control": True},
                       {"request_id": "X02", "case_id": None, "repeat": False, "invalid_control": True}]
    for item in expected_order:
        request_id, case_id = item["request_id"], item["case_id"]
        received = client_by_id.get(request_id, {}) if client_counts[request_id] == 1 else {}
        event = server_by_id.get(request_id, {}) if server_counts[request_id] == 1 else {}
        status = received.get("http_status")
        matching_event = bool(event and event.get("service_id") == service_id
                              and event.get("mode") == mode and event.get("http_status") == status
                              and (status != 200 or (event.get("label") == received.get("label")
                                                    and event.get("source") == received.get("source"))))
        valid_http = (status == 200 and received.get("response_request_id") == request_id
                      and received.get("response_header_request_id") == request_id
                      and received.get("label") in codes and received.get("source") in {"llm", "mock", "cache"})
        correct = bool(valid_http and case_id is not None and received["label"] == oracle[case_id])
        invalid_rejected = bool(item["invalid_control"] and status == 422
                                and received.get("response_request_id") == request_id
                                and received.get("response_header_request_id") == request_id
                                and matching_event and event.get("llm_calls") == 0
                                and event.get("mock_calls") == 0 and not event.get("cache_lookup"))
        latency = received.get("latency_s")
        if not isinstance(latency, (int, float)) or not math.isfinite(latency) or latency < 0:
            latency = None
        no_real_call = bool(event and event.get("llm_calls") == 0)
        tokens = 0 if no_real_call else event.get("prompt_tokens")
        completion = 0 if no_real_call else event.get("completion_tokens")
        request_rows.append({"config": mode, "request_id": request_id, "case_id": case_id,
                             "repeat": item["repeat"], "invalid_control": item["invalid_control"],
                             "expected": oracle.get(case_id), "http_status": status,
                             "response_request_id": received.get("response_request_id"),
                             "response_header_request_id": received.get("response_header_request_id"),
                             "label": received.get("label"), "source": received.get("source"),
                             "correct": correct if not item["invalid_control"] else None,
                             "valid_http": valid_http if not item["invalid_control"] else None,
                             "invalid_rejected": invalid_rejected if item["invalid_control"] else None,
                             "latency_s": latency, "transport_error": received.get("transport_error"),
                             "error_code": received.get("error_code"), "server_audit": matching_event,
                             "llm_calls": event.get("llm_calls"), "mock_calls": event.get("mock_calls"),
                             "cache_hit": event.get("cache_hit"), "cache_lookup": event.get("cache_lookup"),
                             "prompt_tokens": tokens, "completion_tokens": completion})
    subject = request_rows[:len(workload)]
    invalid = request_rows[len(workload):]
    latencies = [row["latency_s"] for row in subject if row["latency_s"] is not None]
    all_counts = {"real_llm_calls": sum(row.get("llm_calls", 0) for row in server),
              "mock_calls": sum(row.get("mock_calls", 0) for row in server),
              "cache_hits": sum(bool(row.get("cache_hit")) for row in server),
              "cache_misses": sum(bool(row.get("cache_lookup") and not row.get("cache_hit")) for row in server)}
    subject_ids = {row["request_id"] for row in workload}
    subject_events = [row for row in server if row.get("request_id") in subject_ids]
    counts = {"real_llm_calls": sum(row.get("llm_calls", 0) for row in subject_events),
              "mock_calls": sum(row.get("mock_calls", 0) for row in subject_events),
              "cache_hits": sum(bool(row.get("cache_hit")) for row in subject_events),
              "cache_misses": sum(bool(row.get("cache_lookup") and not row.get("cache_hit")) for row in subject_events)}
    counters_match = bool(before is not None and after is not None
                          and before.get("service_id") == service_id == after.get("service_id")
                          and all(after.get(key, -1) - before.get(key, -1) == value for key, value in
                                  {"post_total": len(server), **all_counts}.items())
                          and all(after.get(f"http_{status}", -1) - before.get(f"http_{status}", -1)
                                  == sum(row.get("http_status") == status for row in server)
                                  for status in (200, 422, 502, 503, 504, 500)))
    inputs_match = (client_meta.get("input_sha256") == {
        name: sha256(Path(data["folder"]) / name) for name in
        ("rubric.json", f"cases_{split}.jsonl", f"workload_{split}.jsonl")})
    identity_match = (metadata.get("mode") == client_meta.get("mode") == mode
                      and metadata.get("service_id") == client_meta.get("service_id") == service_id
                      and metadata.get("rubric_sha256") == client_meta.get("rubric_sha256") == data["rubric_sha256"]
                      and metadata.get("inference_sha256") == client_meta.get("inference_sha256")
                      and metadata.get("digest") == client_meta.get("digest"))
    complete = bool(len(client) == planned and len(server) == planned and unique_client and unique_server
                    and all(row["server_audit"] for row in request_rows) and counters_match
                    and identity_match and inputs_match)
    real_calls = counts["real_llm_calls"] if server else None
    mock_calls = counts["mock_calls"] if server else None
    llm_events = [row for row in subject_events if row.get("llm_calls", 0)]
    measured = [row for row in llm_events if row.get("prompt_tokens") is not None
                and row.get("completion_tokens") is not None]
    missing = (sum(row.get("llm_calls", 0) for row in llm_events) - len(measured)) if server else None
    backend = metadata.get("backend")
    prompt_sum = (sum(row["prompt_tokens"] for row in measured) if measured else
                  (0 if backend == "mock" and server else None))
    completion_sum = (sum(row["completion_tokens"] for row in measured) if measured else
                      (0 if backend == "mock" and server else None))
    hits = counts["cache_hits"] if mode == "E2" and server else None
    lookups = (counts["cache_hits"] + counts["cache_misses"]) if mode == "E2" and server else None
    correct = sum(row["correct"] for row in subject)
    valid = sum(row["valid_http"] for row in subject)
    unique_correct = sum(row["correct"] for row in subject[:n])
    rejected = sum(row["invalid_rejected"] for row in invalid)
    result = {"config": mode, "backend": backend, "service_id": service_id,
              "model": metadata.get("model"), "digest": metadata.get("digest"),
              "rubric_sha256": metadata.get("rubric_sha256"),
              "inference_sha256": metadata.get("inference_sha256"),
              "complete": complete, "client_observed": len(client), "server_observed": len(server),
              "duplicate_client_ids": duplicate_client_ids, "duplicate_server_pairs": duplicate_server_pairs,
              "planned_http": planned, "audit_matched": sum(row["server_audit"] for row in request_rows),
              "counters_match": counters_match, "subject_planned": len(workload),
              "subject_correct": correct, "Accuracy": correct / len(workload),
              "unique_planned": n, "unique_correct": unique_correct, "UniqueAccuracy": unique_correct / n,
              "subject_success": valid, "SuccessRate": valid / len(workload),
              "invalid_rejected": rejected, "invalid_planned": 2, "InvalidRejected": rejected / 2,
              "latency_observed": len(latencies), "latency_coverage": len(latencies) / len(workload),
              "total_latency_s": sum(latencies) if latencies else None,
              "mean_latency_s": statistics.mean(latencies) if latencies else None,
              "median_latency_s": statistics.median(latencies) if latencies else None,
              "p95_latency_s": nearest_rank_95(latencies),
              "real_llm_calls": real_calls, "mock_calls": mock_calls,
              "prompt_tokens_observed": prompt_sum, "completion_tokens_observed": completion_sum,
              "token_measurements": len(measured) if server else None, "missing_token_measurements": missing,
              "token_coverage": len(measured) / real_calls if real_calls else ("N/A" if real_calls == 0 else None),
              "cache_hits": hits if mode == "E2" else "N/A",
              "cache_misses": counts["cache_misses"] if mode == "E2" and server else ("N/A" if mode == "E1" else None),
              "cache_lookups": lookups if mode == "E2" else "N/A",
              "cache_coverage": lookups / len(workload) if lookups is not None else ("N/A" if mode == "E1" else None),
              "CacheHitRate": hits / lookups if lookups else ("N/A" if mode == "E1" else None),
              "repeat_cache_hits": (sum(row["cache_hit"] is True for row in subject[n:]) if server else None)
                                   if mode == "E2" else "N/A",
              "max_cache_size": (max(row.get("cache_size", 0) for row in server) if server else None)
                                if mode == "E2" else "N/A",
              "technical_errors": sum((row["http_status"] or 0) >= 500 or row["transport_error"] is not None
                                      for row in subject)}
    return result, request_rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(rows: list[dict], folder: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#3465a4", "#59a14f"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7))
    for axis, key in zip(axes, ("Accuracy", "UniqueAccuracy", "SuccessRate")):
        axis.set_xticks((0, 1), ("E1", "E2"))
        axis.set_ylim(0, 1.12)
        for i, row in enumerate(rows):
            value = row[key]
            axis.bar(i, value, color=colors[i])
            axis.annotate(f"{value:.2f}", (i, max(value, 0.025)), ha="center", va="bottom")
        axis.set_title(key)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.16, top=0.82, wspace=0.3)
    fig.savefig(folder / "quality.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    panels = axes.ravel()
    for i, row in enumerate(rows):
        axis = panels[0]
        real, mock = row["real_llm_calls"], row["mock_calls"]
        for offset, value, color in ((-0.16, real, colors[i]), (0.16, mock, "#d49542")):
            if value is not None:
                axis.bar(i + offset, value, width=0.28, color=color)
                axis.annotate(str(value), (i + offset, max(value, 0.05)), ha="center", va="bottom")
        for axis, key in zip(panels[1:], ("total_latency_s", "median_latency_s", "p95_latency_s")):
            value = row[key]
            if value is not None:
                axis.bar(i, value, color=colors[i])
                axis.annotate(f"{value:.3f}", (i, max(value, 0.001)), ha="center", va="bottom")
            else:
                axis.annotate("n/a", (i, 0.02), ha="center")
    for axis in panels:
        axis.set_xticks((0, 1), ("E1", "E2"))
        axis.margins(y=0.2)
    for axis, title in zip(panels, ("Real LLM (blue/green), mock (orange) calls",
                                    "Total client latency, s", "Median client latency, s", "P95 client latency, s")):
        axis.set_title(title)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.09, top=0.93, wspace=0.3, hspace=0.52)
    fig.savefig(folder / "resources.png", dpi=150)
    plt.close(fig)


def summarize(data_dir: Path, split: str, root: Path, *, overwrite_summary: bool = False) -> list[dict]:
    data = load_dataset(data_dir, split, with_oracle=True)
    validate_dataset(data, split)
    data["folder"] = str(data_dir)
    root = Path(root)
    scored = [score_run(data, split, root / mode, mode) for mode in ("E1", "E2")]
    comparison = [item[0] for item in scored]
    requests = [row for _, rows in scored for row in rows]
    first, second = comparison
    comparable = (first["complete"] and second["complete"]
                  and first["backend"] == second["backend"]
                  and first["model"] == second["model"]
                  and first["digest"] == second["digest"]
                  and first["rubric_sha256"] == second["rubric_sha256"]
                  and first["inference_sha256"] == second["inference_sha256"])
    call_savings = ((first["real_llm_calls"] - second["real_llm_calls"]) / first["real_llm_calls"] * 100
                    if comparable and first["real_llm_calls"] else None)
    mock_savings = ((first["mock_calls"] - second["mock_calls"]) / first["mock_calls"] * 100
                    if comparable and first["mock_calls"] else None)
    token_savings = (100 * (first["prompt_tokens_observed"] + first["completion_tokens_observed"]
                            - second["prompt_tokens_observed"] - second["completion_tokens_observed"])
                     / (first["prompt_tokens_observed"] + first["completion_tokens_observed"])
                     if comparable and first["backend"] == "ollama"
                     and first["missing_token_measurements"] == second["missing_token_measurements"] == 0
                     and first["prompt_tokens_observed"] is not None
                     and second["prompt_tokens_observed"] is not None
                     and first["prompt_tokens_observed"] + first["completion_tokens_observed"] > 0 else None)
    time_comparable = (comparable and first["latency_observed"] == first["subject_planned"]
                       and second["latency_observed"] == second["subject_planned"])
    time_savings = ((first["total_latency_s"] - second["total_latency_s"]) / first["total_latency_s"] * 100
                    if time_comparable and first["total_latency_s"] and second["total_latency_s"] is not None else None)
    median_savings = ((first["median_latency_s"] - second["median_latency_s"]) / first["median_latency_s"] * 100
                      if time_comparable and first["median_latency_s"] and second["median_latency_s"] is not None else None)
    for row in comparison:
        row.update(comparable=comparable, time_comparable=time_comparable, call_savings_pct=call_savings,
                   mock_call_savings_pct=mock_savings, token_savings_pct=token_savings,
                   total_time_savings_pct=time_savings, median_time_savings_pct=median_savings)
    folder = root / "summary"
    names = ("comparison.csv", "request_scores.csv", "quality.png", "resources.png")
    if folder.exists() and not overwrite_summary:
        raise FileExistsError(f"summary exists: {folder}; use --overwrite-summary")
    if folder.is_symlink() or any((folder / name).is_symlink() for name in names):
        raise ValueError("refusing symbolic summary output")
    folder.mkdir(parents=True, exist_ok=True)
    write_csv(folder / "comparison.csv", comparison)
    write_csv(folder / "request_scores.csv", requests)
    plot(comparison, folder)
    for row in comparison:
        print(f"{row['config']}: complete={row['complete']}, accuracy={row['subject_correct']}/"
              f"{row['subject_planned']}, HTTP 200={row['subject_success']}, "
              f"mock calls={row['mock_calls']}, cache hits={row['cache_hits']}")
    return comparison


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=["demo", "test"], required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--overwrite-summary", action="store_true")
    args = parser.parse_args()
    summarize(args.data, args.split, args.root, overwrite_summary=args.overwrite_summary)
