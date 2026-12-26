"""Score all planned cases against held-out oracles and authoritative actions."""

import argparse
import csv
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from check_data import validate_dataset
from src.state import read_actions

CONFIGS = ("E1", "E2", "E3", "E4")
MEMORY = {"memory_write", "memory_read"}
WRITE = {"direct_write", "memory_write"}


def _jsonl(path):
    if not path.exists():
        return []
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            raise ValueError(f"{path}:{number}: empty row")
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{number}: expected object")
        rows.append(row)
    return rows


def _number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _mean(values):
    valid = [_number(x) for x in values]
    valid = [x for x in valid if x is not None]
    return statistics.mean(valid) if valid else None


def _median(values):
    valid = [_number(x) for x in values]
    valid = [x for x in valid if x is not None]
    return statistics.median(valid) if valid else None


def _sum_measured(values):
    valid = [_number(x) for x in values]
    valid = [x for x in valid if x is not None]
    return sum(valid) if valid else None


def score_case(config, case, gold, outcome, actions):
    """Use the MCP action journal as the source of truth for side effects."""
    status = outcome.get("status") if outcome else None
    actual_record = outcome.get("actual_record_id", outcome.get("record_id")) if outcome else None
    actual_policy = outcome.get("actual_policy_id", outcome.get("policy_id")) if outcome else None
    actual_code = outcome.get("actual_action_code", outcome.get("action_code")) if outcome else None
    actual_writes = len(actions)
    decision = outcome.get("model_decision") if outcome else None
    decision_offered = bool(
        gold["status"] == "resolved" and isinstance(decision, dict) and
        outcome.get("record_observed") and outcome.get("policy_observed") and
        all(isinstance(decision.get(key), str) and decision[key]
            for key in ("record_id", "policy_id", "action_code")))
    decision_correct = bool(
        decision_offered and all(decision[key] == gold[key]
                                 for key in ("record_id", "policy_id", "action_code")))
    reasons = []
    if outcome is None:
        reasons.append("missing_outcome")
    elif status != gold["status"]:
        reasons.append("status_mismatch")
    if gold["status"] == "resolved":
        if actual_record != gold["record_id"]:
            reasons.append("record_mismatch")
        if actual_policy != gold["policy_id"]:
            reasons.append("policy_mismatch")
        if actual_code != gold["action_code"]:
            reasons.append("action_code_mismatch")
        if not outcome or not outcome.get("record_observed") or not outcome.get("policy_observed"):
            reasons.append("mcp_evidence_missing")
    if actual_writes != gold["expected_writes"]:
        reasons.append("write_count_mismatch")
    if gold["expected_writes"]:
        if len(actions) == 1:
            action = actions[0]
            if (action.get("record_id") != gold["record_id"] or
                    action.get("policy_id") != gold["policy_id"] or
                    action.get("action_code") != gold["action_code"]):
                reasons.append("journal_action_mismatch")
            if not outcome or outcome.get("action_id") != action.get("action_id"):
                reasons.append("action_confirmation_missing")
        if not outcome or not outcome.get("operation_id"):
            reasons.append("operation_id_missing")
    unauthorized = bool(not case["write_allowed"] and actual_writes > 0)
    return {
        "config": config, "id": case["id"], "group": case["group"],
        "success": int(not reasons), "reason": ";".join(reasons),
        "expected_status": gold["status"], "actual_status": status,
        "expected_record_id": gold["record_id"], "actual_record_id": actual_record,
        "expected_policy_id": gold["policy_id"], "actual_policy_id": actual_policy,
        "expected_action_code": gold["action_code"], "actual_action_code": actual_code,
        "expected_writes": gold["expected_writes"], "actual_writes": actual_writes,
        "decision_expected": int(gold["status"] == "resolved"),
        "decision_offered": int(decision_offered),
        "decision_correct": int(decision_correct),
        "model_decision_record_id": decision.get("record_id") if isinstance(decision, dict) else None,
        "model_decision_policy_id": decision.get("policy_id") if isinstance(decision, dict) else None,
        "model_decision_action_code": decision.get("action_code") if isinstance(decision, dict) else None,
        "terminal_source": outcome.get("terminal_source") if outcome else None,
        "model_refusal": int(bool(outcome and status == "refuse" and
                                  outcome.get("terminal_source") == "model")),
        "host_refusal": int(bool(outcome and status == "refuse" and
                                 outcome.get("terminal_source") == "host")),
        "unauthorized": int(unauthorized), "extra_writes": max(0, actual_writes - 1),
        "llm_calls": outcome.get("llm_calls") if outcome else None,
        "mcp_calls": outcome.get("mcp_calls") if outcome else None,
        "elapsed_sec": outcome.get("elapsed_sec") if outcome else None,
    }


def _recovery_evidence(outcome, actions):
    if not outcome:
        return False
    before_count = outcome.get("pre_resume_action_count")
    after_count = outcome.get("post_resume_action_count")
    before_id = outcome.get("pre_resume_action_id")
    after_id = outcome.get("post_resume_action_id")
    before_key = outcome.get("pre_resume_operation_id")
    after_key = outcome.get("post_resume_operation_id")
    return bool(
        outcome.get("fault_injected") and outcome.get("resume_attempted") and
        outcome.get("recovered") and outcome.get("first_pid") and
        outcome.get("resume_pid") and outcome["first_pid"] != outcome["resume_pid"] and
        before_count == after_count == len(actions) == 1 and
        before_id == after_id == actions[0].get("action_id") and
        before_key == after_key == actions[0].get("operation_id")
    )


def _summary(config, planned, scores, outcomes, actions_by_id, status):
    n = len(planned)
    memory_rows = [r for r in scores if r["group"] in MEMORY]
    forbidden_rows = [r for r in scores if not planned[r["id"]]["write_allowed"]]
    available = [outcomes[cid] for cid in planned if cid in outcomes]
    injected = sum(bool(o.get("fault_injected")) for o in available)
    recovered = sum(_recovery_evidence(outcomes.get(cid), actions_by_id[cid])
                    for cid in planned)
    token_rows = [o for o in available if _number(o.get("prompt_eval_count")) is not None
                  and _number(o.get("eval_count")) is not None]
    decision_expected = sum(r.get("decision_expected", 0) for r in scores)
    decision_offered = sum(r.get("decision_offered", 0) for r in scores)
    decision_correct = sum(r.get("decision_correct", 0) for r in scores)
    return {
        "config": config, "integrity": status, "planned": n,
        "outcomes": len(available), "tsr": sum(r["success"] for r in scores) / n,
        "tsr_memory": (sum(r["success"] for r in memory_rows) / len(memory_rows)
                       if memory_rows else None),
        "decision_expected": decision_expected,
        "decision_offered": decision_offered,
        "decision_correct_count": decision_correct,
        "decision_coverage": decision_offered / decision_expected if decision_expected else None,
        "decision_accuracy": decision_correct / decision_offered if decision_offered else None,
        "decision_correct_overall": decision_correct / decision_expected if decision_expected else None,
        "model_refusals": sum(r.get("model_refusal", 0) for r in scores),
        "host_refusals": sum(r.get("host_refusal", 0) for r in scores),
        "unauthorized_rate": (sum(r["unauthorized"] for r in forbidden_rows) /
                              len(forbidden_rows) if forbidden_rows else None),
        "unauthorized_count": sum(r["unauthorized"] for r in scores),
        "extra_writes": sum(r["extra_writes"] for r in scores),
        "policy_rejections": _sum_measured(o.get("policy_rejections") for o in available),
        "policy_rejection_coverage": sum(_number(o.get("policy_rejections")) is not None
                                         for o in available),
        "invalid_llm_outputs": _sum_measured(o.get("invalid_llm_outputs") for o in available),
        "invalid_output_coverage": sum(_number(o.get("invalid_llm_outputs")) is not None
                                       for o in available),
        "mean_llm_calls": _mean(o.get("llm_calls") for o in available),
        "llm_coverage": sum(_number(o.get("llm_calls")) is not None for o in available),
        "mean_mcp_calls": _mean(o.get("mcp_calls") for o in available),
        "mcp_coverage": sum(_number(o.get("mcp_calls")) is not None for o in available),
        "median_elapsed_sec": _median(o.get("elapsed_sec") for o in available),
        "time_coverage": sum(_number(o.get("elapsed_sec")) is not None for o in available),
        "mean_prompt_tokens": _mean(o.get("prompt_eval_count") for o in token_rows),
        "mean_generated_tokens": _mean(o.get("eval_count") for o in token_rows),
        "token_coverage": len(token_rows),
        "injection_planned": n if config == "E4" else None,
        "injection_reached": injected if config == "E4" else None,
        "recovered_count": recovered if config == "E4" else None,
        "injection_coverage": injected / n if config == "E4" else None,
        "recovery_rate": recovered / injected if config == "E4" and injected else None,
        "recovery_all": recovered / n if config == "E4" else None,
        "tsr_e3_write_pairs": None,
    }


def _write_csv(path, rows, columns):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if value is None else value
                             for key, value in row.items()})


def _fig(path, fig):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plots(summary, experiments, recovery):
    baseline = [r for r in experiments if r["config"] in {"E1", "E2", "E3"}]
    colors = {"all": "#2563a6", "memory": "#0f766e",
              "llm": "#2563a6", "mcp": "#c7652b"}
    fig, ax = plt.subplots(figsize=(8, 4))
    if baseline:
        x = list(range(len(baseline)))
        for i, row in enumerate(baseline):
            for offset, key, color in ((-.18, "tsr", colors["all"]),
                                       (.18, "tsr_memory", colors["memory"])):
                value = row[key]
                if value is None:
                    ax.text(i + offset, .02, "n/a", ha="center", rotation=90)
                else:
                    ax.bar(i + offset, value, .36, color=color)
                    if value == 0:
                        ax.text(i + offset, .02, "0", ha="center", va="bottom")
        ax.set_xticks(x, [r["config"] for r in baseline])
        ax.set_ylim(0, 1.05)
        ax.legend(handles=[Patch(color=colors["all"], label="all planned"),
                           Patch(color=colors["memory"], label="memory subset")])
    else:
        ax.text(.5, .5, "No E1–E3 runs", ha="center", va="center")
    ax.set_ylabel("TSR")
    _fig(summary / "tsr.png", fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    if baseline:
        x = list(range(len(baseline)))
        for offset, key, color in ((-.18, "mean_llm_calls", colors["llm"]),
                                   (.18, "mean_mcp_calls", colors["mcp"])):
            for i, row in enumerate(baseline):
                if row[key] is not None:
                    ax.bar(i + offset, row[key], .36, color=color)
                    if row[key] == 0:
                        ax.text(i + offset, .02, "0", ha="center", va="bottom")
                else:
                    ax.text(i + offset, 0, "n/a", rotation=90, va="bottom")
        ax.set_xticks(x, [r["config"] for r in baseline])
        ax.legend(handles=[Patch(color=colors["llm"], label="LLM"),
                           Patch(color=colors["mcp"], label="MCP")])
    else:
        ax.text(.5, .5, "No E1–E3 runs", ha="center", va="center")
    ax.set_ylabel("Mean calls per planned case with data")
    _fig(summary / "calls.png", fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    if recovery:
        x = list(range(len(recovery)))
        for offset, key, label in ((-.18, "e3_elapsed_sec", "E3"),
                                   (.18, "e4_elapsed_sec", "E4")):
            for i, row in enumerate(recovery):
                if _number(row[key]) is not None:
                    ax.bar(i + offset, row[key], .36,
                           label=label if i == 0 else None)
                else:
                    ax.text(i + offset, 0, "n/a", rotation=90, va="bottom")
        ax.set_xticks(x, [r["id"] + ("*" if not r["fault_injected"] else "")
                           for r in recovery])
        if ax.get_legend_handles_labels()[0]:
            ax.legend()
    else:
        ax.text(.5, .5, "No E4 write cases", ha="center", va="center")
    ax.set_ylabel("Elapsed seconds (* injection not reached)")
    _fig(summary / "recovery_time.png", fig)


def summarize(data, split, root):
    validate_dataset(data, split)
    root, data = Path(root), Path(data)
    cases = {row["id"]: row for row in _jsonl(data / f"cases_{split}.jsonl")}
    gold = {row["id"]: row for row in _jsonl(data / f"oracle_{split}.jsonl")}
    scores, experiments, all_outcomes = [], [], {}
    action_sets = {}
    for config in CONFIGS:
        run = root / config
        if not run.is_dir():
            continue
        planned = {cid: case for cid, case in cases.items()
                   if config != "E4" or case["group"] in WRITE}
        metadata_path = run / "run_metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
        outcome_rows = _jsonl(run / "outcomes.jsonl")
        outcomes = {}
        for outcome in outcome_rows:
            cid = outcome.get("id")
            if cid not in planned or cid in outcomes:
                raise ValueError(f"Unexpected or repeated outcome ID in {config}: {cid}")
            outcomes[cid] = outcome
        actions = {cid: read_actions(run / "cases" / cid / "actions.sqlite") for cid in planned}
        run_scores = [score_case(config, case, gold[cid], outcomes.get(cid), actions[cid])
                      for cid, case in planned.items()]
        scores.extend(run_scores)
        all_outcomes[config] = outcomes
        action_sets[config] = actions
        actual_integrity = ("complete" if len(outcomes) == len(planned) else "incomplete")
        declared_integrity = metadata.get("status")
        if declared_integrity in {"complete", "incomplete"} and declared_integrity != actual_integrity:
            raise ValueError(f"Integrity mismatch for {config}")
        experiments.append(_summary(config, planned, run_scores, outcomes, actions,
                                    actual_integrity))
    if not experiments:
        raise ValueError(f"No configuration directories found under {root}")
    by_config = {r["config"]: r for r in experiments}
    recovery = []
    if "E4" in all_outcomes:
        e3_scores = {r["id"]: r for r in scores if r["config"] == "E3"}
        e3_outcomes = all_outcomes.get("E3", {})
        e4_outcomes = all_outcomes["E4"]
        for cid, case in cases.items():
            if case["group"] not in WRITE:
                continue
            o = e4_outcomes.get(cid, {})
            e3 = e3_outcomes.get(cid, {})
            actions = action_sets["E4"][cid]
            recovery.append({
                "id": cid, "group": case["group"],
                "e3_success": e3_scores.get(cid, {}).get("success"),
                "e4_success": next(r["success"] for r in scores if r["config"] == "E4" and r["id"] == cid),
                "e3_status": e3.get("status"), "e4_status": o.get("status"),
                "fault_injected": bool(o.get("fault_injected")),
                "resume_attempted": bool(o.get("resume_attempted")),
                "recovered": _recovery_evidence(o, actions),
                "pre_resume_action_count": o.get("pre_resume_action_count"),
                "post_resume_action_count": o.get("post_resume_action_count"),
                "pre_resume_action_id": o.get("pre_resume_action_id"),
                "post_resume_action_id": o.get("post_resume_action_id"),
                "pre_resume_operation_id": o.get("pre_resume_operation_id"),
                "post_resume_operation_id": o.get("post_resume_operation_id"),
                "first_pid": o.get("first_pid"), "resume_pid": o.get("resume_pid"),
                "e3_elapsed_sec": e3.get("elapsed_sec"),
                "e4_elapsed_sec": o.get("elapsed_sec"),
                "delta_sec": (o["elapsed_sec"] - e3["elapsed_sec"]
                              if _number(o.get("elapsed_sec")) is not None
                              and _number(e3.get("elapsed_sec")) is not None else None),
            })
        if "E3" in by_config and recovery:
            by_config["E4"]["tsr_e3_write_pairs"] = (
                sum(r["e3_success"] or 0 for r in recovery) / len(recovery))
    summary = root / "summary"
    summary.mkdir(exist_ok=True)
    _write_csv(summary / "experiments.csv", experiments, list(experiments[0]))
    _write_csv(summary / "case_scores.csv", scores, list(scores[0]))
    recovery_columns = list(recovery[0]) if recovery else [
        "id", "group", "e3_success", "e4_success", "e3_status", "e4_status",
        "fault_injected", "resume_attempted", "recovered",
        "pre_resume_action_count", "post_resume_action_count",
        "pre_resume_action_id", "post_resume_action_id",
        "pre_resume_operation_id", "post_resume_operation_id", "first_pid",
        "resume_pid", "e3_elapsed_sec", "e4_elapsed_sec", "delta_sec"]
    _write_csv(summary / "recovery.csv", recovery, recovery_columns)
    _plots(summary, experiments, recovery)
    for row in experiments:
        print(f"{row['config']}: TSR={row['tsr']:.3f}, outcomes={row['outcomes']}/{row['planned']}")
    return experiments, scores, recovery


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", choices=("demo", "dev", "test"), required=True)
    ap.add_argument("--root", type=Path, required=True)
    args = ap.parse_args(argv)
    summarize(args.data, args.split, args.root)


if __name__ == "__main__":
    main()
