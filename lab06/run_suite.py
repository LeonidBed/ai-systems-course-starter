"""Run one architecture into a new directory; never load oracle answers."""

import argparse
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

from src.agents import run_case
from src.data import load_dataset, validate_dataset, write_jsonl
from src.llm import MockBackend, OllamaBackend


def run(data_dir: Path, split: str, config: str, backend_name: str, out_dir: Path,
        model: str = "qwen2.5:3b", case_id: str | None = None,
        warmup: bool = False) -> list[dict]:
    if (config == "E1") != (backend_name == "rules"):
        raise ValueError("E1 requires rules; E2/E3 require mock or ollama")
    if warmup and backend_name != "ollama":
        raise ValueError("--warmup is available only with the Ollama backend")
    if case_id and split != "demo":
        raise ValueError("--case is allowed only for demo")
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(f"run directory already exists: {out_dir}")
    dataset = load_dataset(data_dir, split)
    validate_dataset(dataset, split)
    cases = dataset["cases"]
    if case_id:
        cases = [case for case in cases if case["id"] == case_id]
        if not cases:
            raise ValueError(f"unknown case ID: {case_id}")
    backend = None if config == "E1" else (MockBackend(dataset["rubric"]["labels"])
                                           if backend_name == "mock" else OllamaBackend(model=model))
    model_info = backend.model_info() if backend else None
    out_dir.mkdir(parents=True)
    planned = 4 if split in {"demo", "dev"} else 8
    inputs = [data_dir / "rubric.json", data_dir / f"cases_{split}.jsonl"]
    warmup_info = {"requested": warmup, "status": "not_requested", "elapsed_s": None, "error": None}
    metadata = {
        "split": split, "config": config, "backend": backend_name,
        "case_ids": [case["id"] for case in cases], "selected_case": case_id,
        "planned_cases": planned, "selected_cases": len(cases), "observed_cases": 0,
        "successful_cases": 0, "run_scope": "selected_demo_case" if case_id else "full_split",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model": model_info, "device": None, "warmup": warmup_info,
        "input_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs},
        "complete": False, "run_status": "pending",
    }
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
    rows = [run_case(case, dataset["rubric"]["labels"], config, backend) for case in cases]
    events = [{"id": row["id"], **event} for row in rows for event in row.pop("events")]
    write_jsonl(out_dir / "outcomes.jsonl", rows)
    write_jsonl(out_dir / "events.jsonl", events)
    metadata["device"] = (backend.runtime_info() if backend_name == "ollama" else
                          {"device_type": "CPU", "device_model": platform.processor() or None})
    metadata.update(observed_cases=len(rows), successful_cases=sum(row["status"] == "ok" for row in rows),
                    complete=not case_id and len(rows) == planned, run_status="finished")
    (out_dir / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{config}: " + ", ".join(f"{row['id']}={row['label'] or row['status']}" for row in rows))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "data/demo")
    parser.add_argument("--split", choices=["demo", "dev", "test"], required=True)
    parser.add_argument("--config", choices=["E1", "E2", "E3"], required=True)
    parser.add_argument("--backend", choices=["rules", "mock", "ollama"], required=True)
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--warmup", action="store_true", help="warm up Ollama before timed tasks")
    parser.add_argument("--case", dest="case_id")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.split, args.config, args.backend, args.out, args.model, args.case_id, args.warmup)
