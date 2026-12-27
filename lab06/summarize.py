"""Score outcomes against a separately loaded oracle and draw comparison plots."""

import argparse
import csv
import statistics
from pathlib import Path

from src.data import load_dataset, read_jsonl, validate_dataset


def score(rows: list[dict], cases: list[dict], oracle: list[dict], config: str) -> tuple[dict, list[dict], list[dict]]:
    answers = {row["id"]: row["label"] for row in oracle}
    if len({row["id"] for row in rows}) != len(rows) or any(row["id"] not in answers for row in rows):
        raise ValueError("duplicate or unknown result ID")
    outcomes = {row["id"]: row for row in rows}
    case_scores = []
    review = []
    for case in cases:
        case_id = case["id"]
        row = outcomes.get(case_id, {})
        valid = row.get("status") == "ok" and row.get("label") is not None
        correct = valid and row["label"] == answers[case_id]
        proposal_correct = row.get("performer_status") == "ok" and row.get("performer_label") == answers[case_id]
        case_scores.append({"config": config, "id": case_id, "oracle": answers[case_id],
                            "prediction": row.get("label"), "has_detail": case["detail"] is not None,
                            "valid": valid, "correct": correct, "status": row.get("status", "missing"),
                            "elapsed_s": row.get("elapsed_s"), "llm_calls": row.get("llm_calls"),
                            "tool_calls": row.get("tool_calls"), "prompt_tokens": row.get("prompt_tokens"),
                            "completion_tokens": row.get("completion_tokens")})
        if config == "E3":
            review.append({"id": case_id, "oracle": answers[case_id],
                           "performer": row.get("performer_label"), "performer_status": row.get("performer_status"),
                           "reviewer": row.get("reviewer_label"), "reviewer_status": row.get("reviewer_status"),
                           "final": row.get("label"), "corrected": bool(not proposal_correct and correct),
                           "worsened": bool(proposal_correct and not correct),
                           "changed_valid_code": bool(row.get("performer_label") is not None and valid and
                                                      row["performer_label"] != row["label"]),
                           "fallback": bool(row.get("fallback"))})
    n = len(cases)
    detail = [row for row in case_scores if row["has_detail"]]
    observed = lambda key: [row[key] for row in case_scores if row[key] is not None]
    timed = observed("elapsed_s")
    llm = observed("llm_calls")
    tools = observed("tool_calls")
    full_tokens = [row for row in rows if row.get("tokens_complete")]
    valid_pairs = [row for row in review if row["performer_status"] == "ok"
                   and row["reviewer_status"] == "ok" and row["performer"] is not None
                   and row["reviewer"] is not None]
    agreement_m = len(valid_pairs)
    agreement_a = sum(row["performer"] == row["reviewer"] for row in valid_pairs)
    is_review = config == "E3"
    result = {
        "config": config, "planned": n, "observed": len(rows), "complete": len(rows) == n,
        "correct": sum(row["correct"] for row in case_scores),
        "Accuracy": sum(row["correct"] for row in case_scores) / n,
        "detail_correct": sum(row["correct"] for row in detail), "detail_n": len(detail),
        "DetailAccuracy": sum(row["correct"] for row in detail) / len(detail) if detail else None,
        "valid": sum(row["valid"] for row in case_scores),
        "ValidRate": sum(row["valid"] for row in case_scores) / n,
        "reviewer_corrected": sum(row["corrected"] for row in review) if is_review else None,
        "reviewer_worsened": sum(row["worsened"] for row in review) if is_review else None,
        "delta_correct": (sum(row["corrected"] for row in review) -
                          sum(row["worsened"] for row in review)) if is_review else None,
        "changed_valid_codes": sum(row["changed_valid_code"] for row in review) if is_review else None,
        "fallback": sum(row["fallback"] for row in review) if is_review else None,
        "performer_errors": sum(row.get("performer_status") == "error" for row in rows) if config != "E1" else None,
        "reviewer_errors": sum(row.get("reviewer_status") == "error" for row in rows) if is_review else None,
        "recovered_invalid_proposals": sum(row.get("performer_status") == "error" and
                                            row.get("status") == "ok" for row in rows) if is_review else None,
        "agreement_a": agreement_a if is_review else None,
        "agreement_m": agreement_m if is_review else None,
        "AgreementRate": agreement_a / agreement_m if is_review and agreement_m else None,
        "agreement_coverage": agreement_m / n if is_review else None,
        "median_time_s": statistics.median(timed) if timed else None,
        "mean_llm_calls": statistics.mean(llm) if llm else None,
        "mean_tool_calls": statistics.mean(tools) if tools else None,
        "full_token_cases": len(full_tokens),
        "prompt_tokens": sum(row["prompt_tokens"] for row in full_tokens) if full_tokens else None,
        "completion_tokens": sum(row["completion_tokens"] for row in full_tokens) if full_tokens else None,
    }
    return result, case_scores, review


def write_csv(path: Path, rows: list[dict], columns: list[str] | None = None) -> None:
    columns = columns or (list(rows[0]) if rows else [])
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def plot(summary: list[dict], folder: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    labels = [row["config"] for row in summary]
    colors = {"E1": "#3465a4", "E2": "#f28e2b", "E3": "#59a14f"}
    for filename, keys in (("quality.png", ("Accuracy", "DetailAccuracy", "ValidRate")),
                           ("resources.png", ("median_time_s", "mean_llm_calls"))):
        fig, axes = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 3.8))
        for axis, key in zip(axes, keys):
            values = [row[key] for row in summary]
            axis.set_xticks(range(len(labels)), labels)
            top = 1.12 if filename == "quality.png" else max([v for v in values if v is not None] + [0]) * 1.25 + 0.01
            axis.set_ylim(0, top)
            for index, (label, value) in enumerate(zip(labels, values)):
                if value is None:
                    axis.annotate("н/д", (index, top * 0.03), ha="center", va="bottom", fontsize=9)
                else:
                    axis.bar(index, value, color=colors[label])
                    axis.annotate(f"{value:.2f}", (index, value), ha="center", va="bottom", fontsize=9)
            axis.set_title(key)
        fig.legend(handles=[Patch(color=colors[label], label=label) for label in labels],
                   loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 0.98))
        fig.subplots_adjust(left=0.06, right=0.98, bottom=0.15, top=0.76, wspace=0.25)
        fig.savefig(folder / filename, dpi=150, bbox_inches="tight")
        plt.close(fig)


def summarize(data_dir: Path, split: str, root: Path, *, overwrite_summary: bool = False) -> list[dict]:
    dataset = load_dataset(data_dir, split, with_oracle=True)
    validate_dataset(dataset, split)
    summaries, scores, reviews = [], [], []
    for config in ("E1", "E2", "E3"):
        path = root / config / "outcomes.jsonl"
        if not path.exists():
            continue
        item, case_rows, review_rows = score(read_jsonl(path), dataset["cases"], dataset["oracle"], config)
        summaries.append(item)
        scores.extend(case_rows)
        reviews.extend(review_rows)
    if not summaries:
        raise ValueError("no E1–E3 result directories found")
    folder = root / "summary"
    outputs = ("experiments.csv", "case_scores.csv", "review.csv", "quality.png", "resources.png")
    if folder.exists() and not overwrite_summary:
        raise FileExistsError(f"summary already exists: {folder}; use --overwrite-summary to regenerate it")
    if folder.is_symlink() or any((folder / name).is_symlink() for name in outputs):
        raise ValueError("refusing to overwrite a symbolic link in summary")
    folder.mkdir(exist_ok=True)
    write_csv(folder / "experiments.csv", summaries)
    write_csv(folder / "case_scores.csv", scores)
    write_csv(folder / "review.csv", reviews,
              ["id", "oracle", "performer", "performer_status", "reviewer", "reviewer_status",
               "final", "corrected", "worsened", "changed_valid_code", "fallback"])
    plot(summaries, folder)
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=["demo", "dev", "test"], required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--overwrite-summary", action="store_true")
    args = parser.parse_args()
    for row in summarize(args.data, args.split, args.root, overwrite_summary=args.overwrite_summary):
        print(f"{row['config']}: {row['correct']}/{row['planned']} correct, {row['valid']}/{row['planned']} valid")
