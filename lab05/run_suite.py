"""Run the planned cases, including E4 recovery in a new process."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import httpx

from run_case import export as export_case
from src.data import load_cases, sha256
from src.state import StateStore, read_actions

RUN_CASE = Path(__file__).resolve().with_name("run_case.py")


def write_json(path: Path, payload: dict):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                               sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def invoke(args, case: dict, out: Path, resume: bool) -> subprocess.CompletedProcess:
    command = [
        sys.executable, str(RUN_CASE), "--data", str(args.data),
        "--split", args.split, "--case", case["id"],
        "--config", args.config, "--backend", args.backend,
        "--model", args.model, "--out", str(out),
    ]
    if resume:
        command.append("--resume")
    result = subprocess.run(command, capture_output=True, text=True,
                            encoding="utf-8", errors="replace", check=False)
    label = "resume" if resume else "first"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{label}_stdout.log").write_text(result.stdout, encoding="utf-8")
    (out / f"{label}_stderr.log").write_text(result.stderr, encoding="utf-8")
    print(f"{case['id']} {label}: exit={result.returncode} "
          f"{result.stdout.strip()}")
    return result


def snapshot(path: Path) -> dict:
    actions = read_actions(path / "actions.sqlite")
    state = StateStore(path / "state.sqlite")
    try:
        phase = (state.load() or {}).get("phase")
        starts = [e["detail"]["pid"] for e in state.events()
                  if e["kind"] == "process_start"]
    finally:
        state.close()
    action = actions[0] if len(actions) == 1 else {}
    return {
        "phase": phase, "action_count": len(actions),
        "action_id": action.get("action_id"),
        "operation_id": action.get("operation_id"),
        "first_pid": starts[0] if starts else None,
    }


def failed_outcome(args, case: dict, reason: str) -> dict:
    return {
        "id": case["id"], "case_id": case["id"], "group": case["group"],
        "config": args.config, "backend": args.backend, "model": args.model,
        "status": "error", "reason": reason, "terminal_source": "host",
        "model_decision": None, "record_id": None,
        "policy_id": None, "action_code": None, "actual_record_id": None,
        "actual_policy_id": None, "actual_action_code": None,
        "action_id": None, "operation_id": None, "writes": 0,
        "write_allowed": case["write_allowed"], "record_observed": False,
        "policy_observed": False, "llm_calls": None, "mcp_calls": None,
        "mcp_recovery_calls": None, "prompt_eval_count": None, "eval_count": None,
        "policy_rejections": None, "invalid_llm_outputs": None,
        "fault_injected": False, "resume_attempted": False,
        "recovered": False, "first_pid": None, "resume_pid": None,
        "pre_resume_action_count": None, "pre_resume_action_id": None,
        "pre_resume_operation_id": None, "post_resume_action_count": None,
        "post_resume_action_id": None, "post_resume_operation_id": None,
        "elapsed_sec": None,
    }


def warm_ollama(model: str) -> dict:
    """Warm the chosen local model before per-case timing begins."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Return JSON with ready=true."}],
        "stream": False,
        "format": {
            "type": "object",
            "properties": {"ready": {"type": "boolean"}},
            "required": ["ready"],
        },
        "options": {"temperature": 0, "seed": 42,
                    "num_ctx": 4096, "num_predict": 256},
    }
    started = time.perf_counter()
    try:
        with httpx.Client(timeout=httpx.Timeout(180, connect=5)) as client:
            response = client.post("http://127.0.0.1:11434/api/chat",
                                   json=payload)
            response.raise_for_status()
        return {"status": "complete",
                "elapsed_sec": time.perf_counter() - started}
    except Exception as error:
        return {"status": "error", "reason": str(error),
                "elapsed_sec": time.perf_counter() - started}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=["demo", "dev", "test"],
                        required=True)
    parser.add_argument("--config", choices=["E1", "E2", "E3", "E4"],
                        required=True)
    parser.add_argument("--backend", choices=["mock", "ollama"],
                        required=True)
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    args.data = args.data.resolve()
    args.out = args.out.resolve()
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError("Suite output directory is not empty")
    args.out.mkdir(parents=True, exist_ok=True)
    all_cases = load_cases(args.data, args.split)
    cases = ([case for case in all_cases if case["group"] in
              {"direct_write", "memory_write"}] if args.config == "E4"
             else all_cases)
    started_at = time.time()
    warmup = warm_ollama(args.model) if args.backend == "ollama" else None
    outcomes = []
    events = []
    for case in cases:
        case_out = args.out / "cases" / case["id"]
        first = invoke(args, case, case_out, False)
        before = None
        after = None
        resumed = None
        if args.config == "E4" and first.returncode == 75:
            before = snapshot(case_out)  # before starting the second process
            write_json(case_out / "suite_recovery_before.json", before)
            if before["phase"] == "PENDING":
                resumed = invoke(args, case, case_out, True)
                after = snapshot(case_out)
                write_json(case_out / "suite_recovery_after.json", after)
        outcome_path = case_out / "outcomes.jsonl"
        if not outcome_path.exists() and (case_out / "state.sqlite").exists():
            try:
                export_case(SimpleNamespace(**{**vars(args), "out": case_out}),
                            case)
            except Exception:
                pass
        if outcome_path.exists():
            try:
                outcome = json.loads(outcome_path.read_text(
                    encoding="utf-8").splitlines()[0])
            except Exception as error:
                outcome = failed_outcome(args, case,
                                         f"Cannot read outcome: {error}")
        else:
            outcome = failed_outcome(args, case,
                                     f"Case process exited {first.returncode}")
        if before is not None:
            outcome["pre_resume_action_count"] = before["action_count"]
            outcome["pre_resume_action_id"] = before["action_id"]
            outcome["pre_resume_operation_id"] = before["operation_id"]
            outcome["first_pid"] = before["first_pid"]
        if after is not None:
            outcome["post_resume_action_count"] = after["action_count"]
            outcome["post_resume_action_id"] = after["action_id"]
            outcome["post_resume_operation_id"] = after["operation_id"]
            outcome["resume_pid"] = next(
                (e["detail"]["pid"] for e in
                 _case_events(case_out) if e["kind"] == "process_start"
                 and e["detail"]["pid"] != before["first_pid"]), None)
            evidence = (
                first.returncode == 75 and resumed is not None
                and resumed.returncode == 0 and before["phase"] == "PENDING"
                and before["action_count"] == after["action_count"] == 1
                and before["action_id"] == after["action_id"]
                and before["operation_id"] == after["operation_id"]
                and outcome["first_pid"] != outcome["resume_pid"]
                and outcome["resume_pid"] is not None
                and bool(outcome.get("recovered")))
            outcome["recovered"] = bool(evidence)
            if not evidence:
                outcome["status"] = "error"
                outcome["reason"] = "Recovery evidence failed"
        if first.returncode not in {0, 75} or (
                resumed is not None and resumed.returncode != 0):
            if outcome["status"] not in {"error", "pending"}:
                outcome["status"] = "error"
                outcome["reason"] = "Case process failed"
        if outcome["status"] == "pending":
            outcome["status"] = "error"
            outcome["reason"] = "Pending case was not recovered"
        outcomes.append(outcome)
        for row in _case_events(case_out):
            events.append({"case_id": case["id"], **row})
    write_jsonl(args.out / "outcomes.jsonl", outcomes)
    write_jsonl(args.out / "events.jsonl", events)
    metadata = {
        "config": args.config, "backend": args.backend, "model": args.model,
        "model_digest": next(
            (x.get("model_digest") for x in outcomes if x.get("model_digest")),
            None),
        "split": args.split, "case_ids": [x["id"] for x in cases],
        "planned_count": len(cases), "written_count": len(outcomes),
        "status": "complete" if len(outcomes) == len(cases) else "incomplete",
        "started_at": started_at, "ended_at": time.time(),
        "warmup": warmup,
        "data_hashes": {
            name: sha256(args.data / name)
            for name in ("records.json", "policies.json",
                         f"cases_{args.split}.jsonl")},
        "budgets": {"llm_calls": 8, "mcp_calls": 6,
                    "logical_writes": 1, "recovery_replays": 1,
                    "mcp_timeout_sec": 15, "ollama_timeout_sec": 180},
    }
    write_json(args.out / "run_metadata.json", metadata)
    return 0 if metadata["status"] == "complete" else 1


def _case_events(path: Path) -> list[dict]:
    event_file = path / "events.jsonl"
    if not event_file.exists():
        return []
    return [json.loads(line) for line in
            event_file.read_text(encoding="utf-8").splitlines() if line]


if __name__ == "__main__":
    raise SystemExit(main())
