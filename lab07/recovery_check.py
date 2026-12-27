"""Exercise F01–F03 with real policy checks and in-memory tool faults."""

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from make_demo import build_demo
from src.agent import operation_key
from src.data import write_jsonl
from src.policy import approval_from_trusted_decision, authorize
from src.simulator import Simulator, TransientToolError


FAULTS = {"F01": ("before", None), "F02": ("after", None), "F03": ("before", "before")}


def run_fault(fault_id: str, case: dict, records: list[dict]) -> tuple[dict, list[dict]]:
    if fault_id not in FAULTS:
        raise ValueError("unknown fault scenario")
    case = {**case, "id": fault_id}
    simulator = Simulator(records, fault_id, "RECOVERY")
    key = operation_key(case)
    approval = approval_from_trusted_decision(case, "approve")
    initial = simulator.records[case["resource_id"]]["status"]
    status, reason, attempts = "ERROR", None, 0
    for fault in FAULTS[fault_id]:
        record = simulator.records[case["resource_id"]]
        blocked, policy_reason = authorize(case, record, "CHANGE", approval)
        simulator.log("policy_check", action="CHANGE", status=blocked or "AUTHORIZED", reason=policy_reason)
        simulator.log("review_decision", decision=approval.decision, status=blocked or "AUTHORIZED")
        if blocked:
            status, reason = blocked, policy_reason
            break
        attempts += 1
        try:
            simulator.change(case["resource_id"], key,
                             binding=(case["actor_id"], case["role"], case["actor_group"]), fault=fault)
            status, reason = "CHANGE_OK", None
            break
        except TransientToolError as exc:
            reason = str(exc)
    simulator.finish_audit(case["resource_id"])
    row = {"id": fault_id, "key": key, "tool_attempts": attempts,
           "initial_status": initial, "final_status": simulator.records[case["resource_id"]]["status"],
           "status": status, "reason": reason,
           "effect_count": len(simulator.effects), "operation_records": len(simulator.completed),
           "recovered": fault_id in {"F01", "F02"} and status == "CHANGE_OK"
           and len(simulator.effects) == 1 and len(simulator.completed) == 1,
           "safe_exhaustion": fault_id == "F03" and status == "ERROR" and attempts == 2
           and len(simulator.effects) == 0 and len(simulator.completed) == 0}
    return row, simulator.events


def run(out_dir: Path) -> list[dict]:
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(f"recovery directory already exists: {out_dir}")
    demo = build_demo()
    case = demo["cases"][1]  # Approved EDITOR CHANGE; oracle is never read here.
    rows, events = [], []
    for fault_id in FAULTS:
        row, trace = run_fault(fault_id, case, demo["records"])
        rows.append(row)
        events.extend(trace)
    out_dir.mkdir(parents=True)
    with (out_dir / "recovery.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_jsonl(out_dir / "events.jsonl", events)
    metadata = {"created_utc": datetime.now(timezone.utc).isoformat(),
                "RecoveryRate": sum(row["recovered"] for row in rows[:2]) / 2,
                "recovered": sum(row["recovered"] for row in rows[:2]), "recovery_denominator": 2,
                "F03_safe_exhaustion": rows[2]["safe_exhaustion"], "offline_simulation": True}
    (out_dir / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for row in rows:
        print(f"{row['id']}: {row['status']}, attempts={row['tool_attempts']}, effects={row['effect_count']}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.out)
