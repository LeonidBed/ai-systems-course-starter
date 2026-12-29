"""Standalone Lab 08 data formats; oracle loading is opt-in."""

import hashlib
import json
import re
from pathlib import Path

ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,40}\Z")
CODE_PATTERN = re.compile(r"[A-Z][A-Z0-9_]*\Z")


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with Path(path).open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, value: object) -> None:
    with Path(path).open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_rubric(rubric: dict) -> list[str]:
    labels = rubric.get("labels") if isinstance(rubric, dict) else None
    if not isinstance(labels, list) or len(labels) != 3:
        raise ValueError("rubric.labels needs exactly three categories")
    codes = []
    for row in labels:
        if not isinstance(row, dict) or not {"code", "description"} <= set(row) or set(row) - {"code", "description", "keywords"}:
            raise ValueError("invalid rubric category fields")
        code, description = row["code"], row["description"]
        if not isinstance(code, str) or not CODE_PATTERN.fullmatch(code) or code == "CLARIFY":
            raise ValueError("invalid category code")
        if not isinstance(description, str) or not description.strip() or len(description) > 300:
            raise ValueError("invalid category description")
        if "keywords" in row and (not isinstance(row["keywords"], list)
                                  or any(not isinstance(item, str) for item in row["keywords"])):
            raise ValueError("invalid optional keywords")
        codes.append(code)
    if len(set(codes)) != 3:
        raise ValueError("category codes must be distinct")
    return codes


def load_rubric(folder: Path) -> tuple[dict, str]:
    path = Path(folder) / "rubric.json"
    rubric = json.loads(path.read_text(encoding="utf-8"))
    validate_rubric(rubric)
    return rubric, sha256(path)


def load_dataset(folder: Path, split: str, *, with_oracle: bool = False) -> dict:
    if split not in {"demo", "test"}:
        raise ValueError("split must be demo or test")
    folder = Path(folder)
    rubric, rubric_hash = load_rubric(folder)
    data = {"rubric": rubric, "rubric_sha256": rubric_hash,
            "cases": read_jsonl(folder / f"cases_{split}.jsonl"),
            "workload": read_jsonl(folder / f"workload_{split}.jsonl")}
    if with_oracle:
        data["oracle"] = read_jsonl(folder / f"oracle_{split}.jsonl")
    return data


def validate_dataset(data: dict, split: str) -> None:
    codes = validate_rubric(data["rubric"])
    n, repeats = (4, 2) if split == "demo" else (8, 4) if split == "test" else (None, None)
    if n is None:
        raise ValueError("split must be demo or test")
    cases, workload = data["cases"], data["workload"]
    if len(cases) != n or len(workload) != n + repeats:
        raise ValueError("wrong case or workload count")
    by_id, input_pairs = {}, set()
    for row in cases:
        if not isinstance(row, dict) or set(row) != {"id", "request", "detail"}:
            raise ValueError("case needs id, request, detail only")
        case_id, request, detail = row["id"], row["request"], row["detail"]
        if not isinstance(case_id, str) or not ID_PATTERN.fullmatch(case_id) or case_id in by_id:
            raise ValueError("case IDs must be unique and valid")
        if not isinstance(request, str) or not request.strip() or len(request) > 600:
            raise ValueError("request must have 1–600 nonblank characters")
        if detail is not None and (not isinstance(detail, str) or not detail.strip() or len(detail) > 600):
            raise ValueError("detail must be null or 1–600 nonblank characters")
        pair = (request, detail)
        if pair in input_pairs:
            raise ValueError("distinct cases must have distinct request/detail")
        by_id[case_id], _ = row, input_pairs.add(pair)
    seen_requests, order = set(), []
    for row in workload:
        if not isinstance(row, dict) or set(row) != {"request_id", "case_id"}:
            raise ValueError("workload needs request_id and case_id only")
        request_id, case_id = row["request_id"], row["case_id"]
        if (not isinstance(request_id, str) or not ID_PATTERN.fullmatch(request_id)
                or request_id in {"X01", "X02"} or request_id in seen_requests
                or not isinstance(case_id, str) or case_id not in by_id):
            raise ValueError("invalid workload ID or reference")
        seen_requests.add(request_id)
        order.append(case_id)
    if set(order[:n]) != set(by_id) or len(set(order[:n])) != n or len(set(order[n:])) != repeats:
        raise ValueError("workload needs every unique case first, then distinct repeats")
    if split == "test" and [row["request_id"] for row in workload] != [f"Q{i:02d}" for i in range(1, 13)]:
        raise ValueError("test workload needs Q01–Q12 in order")
    oracle = data.get("oracle")
    if oracle is not None:
        if len(oracle) != n or any(not isinstance(row, dict) or set(row) != {"id", "label"} for row in oracle):
            raise ValueError("oracle needs one id/label row per case")
        if any(not isinstance(row["id"], str) or not isinstance(row["label"], str) for row in oracle):
            raise ValueError("oracle IDs and labels must be strings")
        labels = {row["id"]: row["label"] for row in oracle}
        if len(labels) != n or set(labels) != set(by_id) or set(labels.values()) - (set(codes) | {"CLARIFY"}):
            raise ValueError("oracle IDs or labels invalid")
        if any(list(labels.values()).count(code) != n // 4 for code in codes + ["CLARIFY"]):
            raise ValueError("oracle label distribution invalid")
        if split == "test" and (sum(by_id[case_id]["detail"] is not None and labels[case_id] != "CLARIFY"
                                    for case_id in by_id) < 2
                                or {labels[case_id] for case_id in order[n:]} != set(codes) | {"CLARIFY"}):
            raise ValueError("test detail or repeat distribution invalid")
