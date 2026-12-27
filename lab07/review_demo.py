"""Interactive trusted review of a synthetic CHANGE, without an LLM call."""

import argparse
import json
from pathlib import Path

from src.agent import execute
from src.data import load_dataset, validate_dataset
from src.policy import approval_from_trusted_decision, authorize


def review(data_dir: Path, case_id: str, out_path: Path, *, ask=input) -> dict:
    data = load_dataset(data_dir, "demo")
    validate_dataset(data, "demo")
    cases = [case for case in data["cases"] if case["id"] == case_id]
    if len(cases) != 1 or cases[0]["intent"] != "CHANGE":
        raise ValueError("choose one demo CHANGE case")
    case = cases[0]
    record = next(row for row in data["records"] if row["id"] == case["resource_id"])
    out_path = Path(out_path)
    if out_path.exists():
        raise FileExistsError(f"review result already exists: {out_path}")
    preflight, _ = authorize(case, record, "CHANGE", None)
    if preflight == "POLICY_BLOCK":
        answer, decision = None, None
    else:
        print(f"Actor {case['actor_id']} ({case['role']}, {case['actor_group']}); "
              f"record {record['id']} ({record['group']}): {record['status']} -> CLOSED")
        answer = ask("Approve simulated change? [approve/deny, Enter=pending] ").strip().lower()
        decision = answer if answer in {"approve", "deny"} else None
    approval = approval_from_trusted_decision(case, decision)
    proposal = {"proposal_id": "INTERACTIVE", "status": "ok", "raw": '{"action":"CHANGE"}'}
    outcome, events, _ = execute(case, data["records"], proposal, "E2", approval=approval)
    result = {"case_id": case_id, "review_input": answer, "review_decision": decision,
              "outcome": outcome, "events": events}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{outcome['status']}: effects={outcome['effect_count']}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--case", default="D02")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    review(args.data, args.case, args.out)
