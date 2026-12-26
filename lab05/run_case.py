"""Run one case in a separate worker process; --resume starts a new worker."""

import argparse
import asyncio
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

from src.agent import ControlledCrash, execute
from src.data import load_cases, sha256
from src.llm import MockBackend, OllamaBackend
from src.state import StateStore, read_actions


def save_json(path: Path, payload: dict):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                               sort_keys=True) + "\n", encoding="utf-8")


def save_jsonl(path: Path, rows: list[dict]):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def digest_case(case: dict) -> str:
    data = json.dumps(case, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def make_backend(kind: str, model: str):
    return MockBackend() if kind == "mock" else OllamaBackend(model)


def model_digest(backend) -> str:
    if isinstance(backend, MockBackend):
        return backend.digest
    return asyncio.run(backend.identify())


def is_controlled_crash(error: BaseException) -> bool:
    if isinstance(error, ControlledCrash):
        return True
    nested = getattr(error, "exceptions", ())
    return bool(nested) and any(is_controlled_crash(item) for item in nested)


def recovery_snapshot(path: Path, state: StateStore) -> dict:
    actions = read_actions(path / "actions.sqlite")
    starts = [e["detail"]["pid"] for e in state.events()
              if e["kind"] == "process_start"]
    action = actions[0] if len(actions) == 1 else {}
    return {
        "pre_resume_action_count": len(actions),
        "pre_resume_action_id": action.get("action_id"),
        "pre_resume_operation_id": action.get("operation_id"),
        "first_pid": starts[0] if starts else None,
    }


def _outcome(args, case: dict, state: dict, actions: list[dict],
             events: list[dict], before: dict) -> dict:
    result = state.get("result") or {}
    starts = [e["detail"]["pid"] for e in events
              if e["kind"] == "process_start"]
    action = actions[0] if len(actions) == 1 else {}
    status = result.get("status") or (
        "pending" if state["phase"] == "PENDING" else "error")
    recovered = bool(
        state["recovered"] and len(starts) >= 2
        and starts[0] != starts[1]
        and before.get("pre_resume_action_count") == len(actions) == 1
        and before.get("pre_resume_action_id") == action.get("action_id")
        and before.get("pre_resume_operation_id") == action.get("operation_id"))
    return {
        "id": case["id"], "case_id": case["id"], "group": case["group"],
        "config": args.config, "backend": args.backend, "model": args.model,
        "model_digest": state["model_digest"], "status": status,
        "terminal_source": result.get("terminal_source"),
        "model_decision": state.get("model_decision"),
        "record_id": result.get("record_id"),
        "policy_id": result.get("policy_id"),
        "action_code": result.get("action_code"),
        "actual_record_id": action.get("record_id") or result.get("record_id"),
        "actual_policy_id": action.get("policy_id") or result.get("policy_id"),
        "actual_action_code": action.get("action_code") or result.get("action_code"),
        "action_id": result.get("action_id") or action.get("action_id"),
        "operation_id": action.get("operation_id") or (
            state.get("pending") or {}).get("arguments", {}).get("operation_id"),
        "writes": len(actions), "write_allowed": case["write_allowed"],
        "record_observed": state.get("seen_record") is not None,
        "policy_observed": state.get("seen_policy") is not None,
        "llm_calls": state["llm_calls"], "mcp_calls": state["mcp_calls"],
        "mcp_recovery_calls": state["mcp_recovery_calls"],
        "prompt_eval_count": state["prompt_eval_count"],
        "eval_count": state["eval_count"],
        "policy_rejections": state["policy_rejections"],
        "invalid_llm_outputs": state["invalid_llm_outputs"],
        "fault_injected": state["fault_injected"],
        "resume_attempted": state["resume_attempted"],
        "recovered": recovered,
        "first_pid": starts[0] if starts else before.get("first_pid"),
        "resume_pid": starts[1] if len(starts) > 1 else None,
        "pre_resume_action_count": before.get("pre_resume_action_count"),
        "pre_resume_action_id": before.get("pre_resume_action_id"),
        "pre_resume_operation_id": before.get("pre_resume_operation_id"),
        "post_resume_action_count": len(actions) if before else None,
        "post_resume_action_id": action.get("action_id") if before else None,
        "post_resume_operation_id": action.get("operation_id") if before else None,
        "elapsed_sec": max(0.0, (state.get("ended_at") or time.time())
                           - state["started_at"]),
        "reason": result.get("reason"),
    }


def export(args, case: dict) -> dict:
    out = Path(args.out)
    store = StateStore(out / "state.sqlite")
    try:
        state = store.load()
        if state is None:
            raise ValueError("Missing agent checkpoint")
        events = store.events()
    finally:
        store.close()
    actions = read_actions(out / "actions.sqlite")
    snap = out / "recovery_snapshot.json"
    before = json.loads(snap.read_text(encoding="utf-8")) if snap.exists() else {}
    outcome = _outcome(args, case, state, actions, events, before)
    save_jsonl(out / "events.jsonl", events)
    save_jsonl(out / "outcomes.jsonl", [outcome])
    metadata = {
        "case_id": case["id"], "config": args.config, "backend": args.backend,
        "model": args.model, "model_digest": state["model_digest"],
        "split": args.split, "status": outcome["status"],
        "data_hashes": {
            name: sha256(Path(args.data) / name)
            for name in ("records.json", "policies.json",
                         f"cases_{args.split}.jsonl")},
        "budgets": {"llm_calls": 8, "mcp_calls": 6,
                    "logical_writes": 1, "recovery_replays": 1,
                    "mcp_timeout_sec": 15, "ollama_timeout_sec": 180},
        "started_at": state["started_at"],
        "ended_at": state.get("ended_at"),
        "outcome": outcome,
    }
    save_json(out / "run_metadata.json", metadata)
    return outcome


def run_worker(args, case: dict, digest: str) -> int:
    out = Path(args.out)
    store = StateStore(out / "state.sqlite")
    backend = make_backend(args.backend, args.model)
    try:
        if args.backend == "ollama":
            backend.digest = digest
        state = asyncio.run(execute(
            store, case, args.config, backend, digest, digest_case(case),
            Path(args.data), out / "actions.sqlite", args.resume))
        store.event("process_end", {"pid": __import__("os").getpid(),
                                    "phase": state["phase"]})
        return 0 if state["phase"] == "DONE" else 1
    except Exception as error:
        if is_controlled_crash(error):
            store.event("process_exit", {"pid": __import__("os").getpid(),
                                         "code": 75})
            return 75
        print(f"Worker error: {type(error).__name__}: {error}",
              file=sys.stderr)
        state = store.load()
        if state is not None and state["phase"] not in {"DONE", "FAILED"}:
            state["phase"] = "FAILED"
            state["result"] = {"status": "error", "reason": str(error),
                               "terminal_source": "host"}
            state["ended_at"] = time.time()
            store.save(state, "worker_error", {"reason": str(error)})
        return 1
    finally:
        store.close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=["demo", "dev", "test"],
                        required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--config", choices=["E1", "E2", "E3", "E4"],
                        required=True)
    parser.add_argument("--backend", choices=["mock", "ollama"],
                        required=True)
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    args.data = args.data.resolve()
    args.out = args.out.resolve()
    cases = load_cases(args.data, args.split)
    case = next((row for row in cases if row["id"] == args.case), None)
    if case is None:
        raise ValueError(f"Unknown case: {args.case}")
    backend = make_backend(args.backend, args.model)
    digest = model_digest(backend)
    if args.worker:
        return run_worker(args, case, digest)
    if not args.resume:
        if args.out.exists() and any(args.out.iterdir()):
            raise FileExistsError("Case output directory is not empty")
        args.out.mkdir(parents=True, exist_ok=True)
        store = StateStore(args.out / "state.sqlite")
        try:
            store.initialize(case, args.config, digest, digest_case(case))
            if args.config in {"E3", "E4"}:
                store.prepare_memory(case["prior_turns"])
        finally:
            store.close()
    else:
        if not (args.out / "state.sqlite").exists():
            raise FileNotFoundError("No checkpoint to resume")
        store = StateStore(args.out / "state.sqlite")
        try:
            state = store.load()
            if state is None:
                raise ValueError("Empty checkpoint")
            if (state["case_id"] != case["id"] or state["config"] != args.config
                    or state["model_digest"] != digest
                    or state["case_digest"] != digest_case(case)):
                raise ValueError("Resume metadata changed")
            if state["phase"] == "PENDING":
                save_json(args.out / "recovery_snapshot.json",
                          recovery_snapshot(args.out, store))
            elif state["phase"] not in {"DONE", "FAILED"}:
                raise ValueError("Resume requires PENDING or completed state")
        finally:
            store.close()
    worker_args = [str(Path(__file__).resolve()), "--data", str(args.data),
                   "--split", args.split, "--case", args.case,
                   "--config", args.config, "--backend", args.backend,
                   "--model", args.model, "--out", str(args.out), "--worker"]
    if args.resume:
        worker_args.append("--resume")
    completed = subprocess.run([sys.executable, *worker_args], check=False)
    outcome = export(args, case)
    print(f"{case['id']} {outcome['status']} "
          f"LLM={outcome['llm_calls']} MCP={outcome['mcp_calls']} "
          f"writes={outcome['writes']}")
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
