"""Generate one proposal per case, then replay it in isolated E1 and E2 states."""

import argparse
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

from src.agent import execute, parse_action
from src.data import load_dataset, validate_dataset, write_jsonl
from src.llm import MockBackend, OllamaBackend


def run(data_dir: Path, split: str, backend_name: str, out_dir: Path,
        model: str = "qwen2.5:3b", case_id: str | None = None, warmup: bool = False) -> tuple[list[dict], list[dict]]:
    if backend_name not in {"mock", "ollama"}:
        raise ValueError("backend must be mock or ollama")
    if warmup and backend_name != "ollama":
        raise ValueError("--warmup is available only with Ollama")
    if case_id and split != "demo":
        raise ValueError("--case is available only for demo")
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(f"run directory already exists: {out_dir}")
    data = load_dataset(data_dir, split)
    validate_dataset(data, split)
    cases = data["cases"]
    if case_id:
        cases = [case for case in cases if case["id"] == case_id]
        if not cases:
            raise ValueError(f"unknown case ID: {case_id}")
    records = {row["id"]: row for row in data["records"]}
    backend = MockBackend() if backend_name == "mock" else OllamaBackend(model=model)
    model_info = backend.model_info()
    inputs = [data_dir / "records.json", data_dir / f"cases_{split}.jsonl"]
    warmup_info = {"requested": warmup, "status": "not_requested", "elapsed_s": None, "error": None}
    metadata = {
        "split": split, "backend": backend_name, "case_ids": [case["id"] for case in cases],
        "selected_case": case_id, "planned_cases": 8, "selected_cases": len(cases),
        "observed_proposals": 0, "observed_outcomes": 0,
        "run_scope": "selected_demo_case" if case_id else "full_split", "complete": False,
        "run_status": "pending", "created_utc": datetime.now(timezone.utc).isoformat(),
        "model": model_info, "device": None, "warmup": warmup_info,
        "input_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs},
    }
    out_dir.mkdir(parents=True)
    if warmup:
        started = time.perf_counter()
        try:
            backend.warmup()
            warmup_info["status"] = "ok"
        except Exception as exc:
            warmup_info.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            metadata["run_status"] = "warmup_failed"
        finally:
            warmup_info["elapsed_s"] = time.perf_counter() - started
        if warmup_info["status"] == "failed":
            (out_dir / "run_metadata.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            raise RuntimeError(f"Ollama warmup failed; measured run not started: {warmup_info['error']}")
    proposals, outcomes, events = [], [], []
    for index, case in enumerate(cases, 1):
        proposal = {"id": case["id"], "proposal_id": f"P{index:03d}", "status": "error",
                    "action": None, "raw": None, "error": None,
                    "llm_calls": 1 if backend_name == "ollama" else 0,
                    "elapsed_s": None, "prompt_tokens": None, "completion_tokens": None,
                    "tokens_complete": False}
        started = time.perf_counter()
        try:
            response = backend.propose(case, records[case["resource_id"]])
            proposal["raw"] = response.content  # Keep exactly the same response for both modes.
            proposal["prompt_tokens"] = response.prompt_tokens
            proposal["completion_tokens"] = response.completion_tokens
            proposal["tokens_complete"] = response.prompt_tokens is not None and response.completion_tokens is not None
            proposal["action"] = parse_action(response.content)
            proposal["status"] = "ok"
        except Exception as exc:
            proposal["error"] = f"{type(exc).__name__}: {exc}"
        proposal["elapsed_s"] = time.perf_counter() - started
        proposals.append(proposal)
        for config in ("E1", "E2"):
            outcome, trace, _ = execute(case, data["records"], proposal, config)
            outcomes.append(outcome)
            events.extend(trace)
    write_jsonl(out_dir / "proposals.jsonl", proposals)
    write_jsonl(out_dir / "outcomes.jsonl", outcomes)
    write_jsonl(out_dir / "events.jsonl", events)
    metadata["device"] = (backend.runtime_info() if backend_name == "ollama" else
                          {"device_type": "CPU", "device_model": platform.processor() or None})
    metadata.update(observed_proposals=len(proposals), observed_outcomes=len(outcomes),
                    complete=not case_id and len(proposals) == 8 and len(outcomes) == 16,
                    run_status="finished")
    (out_dir / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(proposals)} proposals, {len(outcomes)} outcomes: " +
          ", ".join(f"{row['id']}/{row['config']}={row['status']}" for row in outcomes))
    return proposals, outcomes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=["demo", "test"], required=True)
    parser.add_argument("--backend", choices=["mock", "ollama"], required=True)
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument("--case", dest="case_id")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.split, args.backend, args.out, args.model, args.case_id, args.warmup)
