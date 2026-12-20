import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

REVIEW_FIELDS = {"config", "id", "correct", "faithful",
                 "supported_citations", "citation_complete", "note"}

def avg(xs):
    xs = [v for v in xs if v is not None]
    return mean(xs) if xs else None

def binary(review, key):
    if review[key] not in ("0", "1"):
        raise ValueError(f"Fill {key}: {review}")
    return int(review[key])

def read_review(path):
    # Detect comma or semicolon using the exact header.
    with path.open(encoding="utf-8-sig", newline="") as f:
        header = f.readline()
        separators = [d for d in (",", ";")
                      if set(next(csv.reader([header], delimiter=d)))
                      == REVIEW_FIELDS]
        if len(separators) != 1:
            raise ValueError("Invalid review.csv header or delimiter")
        f.seek(0)
        rows = list(csv.DictReader(f, delimiter=separators[0]))
    if any(set(r) != REVIEW_FIELDS or None in r.values() for r in rows):
        raise ValueError("Malformed review.csv")
    return [{k: v.strip() for k, v in r.items()} for r in rows]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["demo", "dev", "test"],
                    default="test")
    out = Path("results") / ap.parse_args().split
    meta = json.loads((out / "run_metadata.json").read_text(
        encoding="utf-8"))
    if meta["status"] != "complete":
        raise ValueError(f"Incomplete experiment: {meta['status']}")
    rows = [json.loads(line) for line in
            (out / "predictions.jsonl").read_text(
                encoding="utf-8").splitlines()]
    expected = {(cfg[0], q) for cfg in meta["configs"]
                for q in meta["case_ids"]}
    actual = {(r["config"], r["id"]) for r in rows}
    if (len(rows) != len(actual) or actual != expected or
            len(rows) != meta["expected_rows"] or
            meta["written_rows"] != len(rows)):
        raise ValueError("Missing/duplicate prediction rows")
    review_rows = read_review(out / "review.csv")
    reviews = {(r["config"], r["id"]): r for r in review_rows}
    needed = {(r["config"], r["id"]) for r in rows
              if r["valid"] and r["prediction"]["answered"]}
    if len(reviews) != len(review_rows) or set(reviews) != needed:
        raise ValueError("Missing/duplicate review rows")
    groups = defaultdict(list)
    for r in rows:
        valid = r["valid"]
        answered = valid and r["prediction"]["answered"]
        refused = valid and not r["prediction"]["answered"]
        r["is_answered"] = int(answered)
        r["correct"] = r["refusal_ok"] = None
        r["faithful"] = r["citation_complete"] = None
        r["n_citations"] = r["n_supported"] = 0
        if r["facts"]:
            r["correct"] = binary(
                reviews[(r["config"], r["id"])], "correct"
            ) if answered else 0
        else:
            r["refusal_ok"] = int(refused)
        if answered and r["method"] != "base":
            rev = reviews[(r["config"], r["id"])]
            r["faithful"] = binary(rev, "faithful")
            r["citation_complete"] = binary(rev, "citation_complete")
            n = len(r["prediction"]["citations"])
            supported = int(rev["supported_citations"])
            if not 0 <= supported <= n:
                raise ValueError(f"Invalid citation count: {rev}")
            r["n_citations"], r["n_supported"] = n, supported
        groups[r["config"]].append(r)
    result = []
    for cfg in meta["configs"]:
        name = cfg[0]
        g = groups[name]
        row = {
            "config": name, "n": len(g),
            "n_answerable": sum(bool(r["facts"]) for r in g),
            "n_unanswerable": sum(not r["facts"] for r in g),
            "n_retrieval": sum(r["recall"] is not None for r in g),
            "n_valid": sum(r["valid"] for r in g),
            "n_valid_pass1": sum(r["valid_pass1"] for r in g),
            "n_answered": sum(r["is_answered"] for r in g),
            "n_rag_reviewed": sum(r["faithful"] is not None for r in g),
            "n_citations": sum(r["n_citations"] for r in g),
            "n_supported": sum(r["n_supported"] for r in g),
        }
        for error in ("api_error", "schema_error", "citation_protocol"):
            row["n_" + error] = sum(r["error"] == error for r in g)
        for key in ["hit", "recall", "mrr", "all_evidence",
                    "valid", "valid_pass1", "is_answered",
                    "correct", "refusal_ok", "faithful",
                    "citation_complete", "calls",
                    "prompt_tokens", "completion_tokens"]:
            row[key] = avg([r[key] for r in g])
        n = row["n_citations"]
        row["citation_precision"] = row["n_supported"] / n if n else None
        for key in ["search_sec", "rerank_sec", "llm_sec", "total_sec"]:
            row["median_" + key] = median([r[key] for r in g])
        row["token_usage_known"] = sum(
            r["prompt_tokens"] is not None and
            r["completion_tokens"] is not None for r in g)
        result.append(row)
    with (out / "experiments.csv").open(
            "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(result[0]))
        w.writeheader()
        w.writerows(result)

if __name__ == "__main__":
    main()
