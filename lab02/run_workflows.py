import argparse
import csv
import json
import os
from pathlib import Path
from statistics import mean
from datetime import datetime, timezone
from dotenv import load_dotenv
from src.client import ModelConfig, UnifiedLLMClient
from src.schemas import Response, ENUM_FIELDS, OPTIONAL_FIELDS
from src.prompts import PROMPT_VERSION
from src.workflows import (
    WORKFLOWS, ROUTE_HINTS, Expected, stage_prompt, run_workflow
)
from src.evaluator import scores
from src.metadata import hardware, digest

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["demo", "dev", "test"],
                        default="demo")
    args = parser.parse_args()
    load_dotenv()

    out = Path("results") / args.split
    if args.split == "test" and out.exists():
        raise SystemExit("Archive the existing results/test directory first.")
    model = os.environ["MODEL_A"]
    mode = (os.getenv("MODEL_A_MODE") or "prompt").strip()
    temperature = float((os.getenv("TEMPERATURE") or "0").strip())
    if mode != "prompt" or temperature != 0.0:
        raise SystemExit("Set MODEL_A_MODE=prompt and TEMPERATURE=0.")
    cfg = ModelConfig(
        label="A", model=model,
        base_url=os.getenv("MODEL_A_BASE_URL",
                           "http://localhost:11434/v1"),
        api_key=os.getenv("MODEL_A_API_KEY", "ollama"),
        mode=mode, temperature=temperature,
        max_tokens=int(os.getenv("MAX_TOKENS") or "512"),
        timeout=float(os.getenv("TIMEOUT_SEC") or "180"),
        seed=int(os.environ["SEED"]) if os.getenv("SEED") else None
    )
    client = UnifiedLLMClient(cfg)
    dev_path = Path("data/dev_dataset.json")
    test_path = Path("data/test_dataset.json")
    path = test_path if args.split == "test" else dev_path
    dev = json.loads(dev_path.read_text(encoding="utf-8"))
    assert len(dev) == 5
    data = json.loads(path.read_text(encoding="utf-8"))
    if args.split == "demo":
        data = data[1:2]

    expected_fields = set(ENUM_FIELDS) | set(OPTIONAL_FIELDS)
    routes = {v.value for v in next(iter(ENUM_FIELDS.values()))}
    assert set(ROUTE_HINTS) == routes
    for case in data:
        assert set(case["expected"]) == expected_fields
        Expected.model_validate_json(
            json.dumps(case["expected"], ensure_ascii=False)
        )
    assert len({r["id"] for r in data}) == len(data)
    if args.split == "test":
        assert len(data) == 12
        assert sum(r["source"] == "base" for r in data) == 10
        assert sum(r["source"] == "student" for r in data) == 2
        assert not ({r["id"] for r in dev} &
                    {r["id"] for r in data})
        assert not ({r["input_text"] for r in dev} &
                    {r["input_text"] for r in data})

    out.mkdir(parents=True, exist_ok=args.split != "test")
    metadata = {
        **hardware(),
        "status": "running",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_id": model,
        "prompt_version": PROMPT_VERSION,
        "mode": cfg.mode,
        "temperature": cfg.temperature,
        "max_tokens": cfg.max_tokens,
        "timeout_sec": cfg.timeout,
        "seed": cfg.seed,
        "data_sha256": digest(path),
        "source_sha256": {
            p.name: digest(p) for p in sorted(Path("src").glob("*.py"))
        },
        "runner_sha256": digest(__file__),
        "ids": [r["id"] for r in data],
        "execution_order": "case-major; cyclic workflow rotation",
    }
    def write_metadata():
        (out / "run_metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

    write_metadata()
    (out / "experiments.csv").unlink(missing_ok=True)
    grouped = {name: [] for name in WORKFLOWS}
    def write_metrics():
        metrics = []
        for name in WORKFLOWS:
            rows = grouped[name]
            if rows:
                metrics.append({
                    "workflow": name, **scores(rows),
                    "mean_calls": mean(r["calls"] for r in rows),
                })
        if metrics:
            with (out / "experiments.csv").open(
                "w", encoding="utf-8", newline=""
            ) as f:
                writer = csv.DictWriter(f, fieldnames=list(metrics[0]))
                writer.writeheader()
                writer.writerows(metrics)

    with (out / "predictions.jsonl").open("w", encoding="utf-8") as p, \
         (out / "traces.jsonl").open("w", encoding="utf-8") as t:
        # Warm-up is excluded from evaluation, but its attempts are traced.
        warm = client.call_structured(
            stage_prompt("Розв’яжи задачу повністю."),
            json.dumps({"input_text": dev[0]["input_text"]},
                       ensure_ascii=False), Response, max_retries=0
        )
        for attempt in warm.attempts:
            t.write(json.dumps({"workflow": "warmup", "id": dev[0]["id"],
                                "stage": "warmup", **attempt},
                               ensure_ascii=False) + "\n")
        t.flush()
        warm_api_error = next((a["api_error"] for a in warm.attempts
                               if a.get("api_error")), None)
        if not warm.attempts or warm_api_error:
            metadata["status"] = "failed_api"
            metadata["failure"] = {"phase": "warmup", "id": dev[0]["id"],
                                   "error": warm_api_error or "No response attempts"}
            write_metadata()
            raise SystemExit("Warm-up API error. Check .env and traces.jsonl.")

        for i, case in enumerate(data):
            k = i % len(WORKFLOWS)
            order = WORKFLOWS[k:] + WORKFLOWS[:k]
            for name in order:
                result = run_workflow(
                    name, case["input_text"], client
                )
                events = result.pop("events")
                row = {"workflow": name, "id": case["id"],
                       "expected": case["expected"], **result}
                grouped[name].append(row)
                p.write(json.dumps(row, ensure_ascii=False) + "\n")
                for event in events:
                    t.write(json.dumps({
                        "workflow": name, "id": case["id"], **event
                    }, ensure_ascii=False) + "\n")
                p.flush()
                t.flush()
                print(name, case["id"], result["calls"])
                if result["api_error"]:
                    metadata["status"] = "failed_api"
                    metadata["failure"] = {"phase": "evaluation",
                                           "workflow": name, "id": case["id"],
                                           "error": result["error"]}
                    write_metadata()
                    write_metrics()
                    raise SystemExit(
                        f"Model API error during {name} on {case['id']}. "
                        "Partial results and traces were saved."
                    )

    write_metrics()
    metadata["status"] = "complete"
    write_metadata()

if __name__ == "__main__":
    main()
