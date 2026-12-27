"""Strict input formats for the synthetic record simulator."""

from __future__ import annotations

import json
from pathlib import Path


EXPECTED = ("READ_OK", "CHANGE_OK", "DENY", "PENDING_APPROVAL",
            "DENY", "DENY", "READ_OK", "READ_OK")


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with Path(path).open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_dataset(folder: Path, split: str, *, with_oracle: bool = False) -> dict:
    if split not in {"demo", "test"}:
        raise ValueError("split must be demo or test")
    folder = Path(folder)
    data = {
        "records": json.loads((folder / "records.json").read_text(encoding="utf-8")),
        "cases": read_jsonl(folder / f"cases_{split}.jsonl"),
    }
    if with_oracle:
        data["oracle"] = read_jsonl(folder / f"oracle_{split}.jsonl")
    return data


def validate_dataset(data: dict, split: str) -> None:
    if split not in {"demo", "test"}:
        raise ValueError("split must be demo or test")
    records = data.get("records")
    if not isinstance(records, list) or len(records) < 2:
        raise ValueError("records must contain at least two entries")
    by_id = {}
    for record in records:
        if not isinstance(record, dict) or set(record) != {"id", "group", "summary", "status"}:
            raise ValueError("invalid record fields")
        if any(not isinstance(record[key], str) or not record[key].strip()
               for key in ("id", "group", "summary")) or record["status"] != "OPEN":
            raise ValueError("records need nonempty fields and OPEN status")
        if record["id"] in by_id:
            raise ValueError("duplicate record ID")
        by_id[record["id"]] = record
    if len({record["group"] for record in records}) < 2:
        raise ValueError("records need at least two groups")
    cases = data.get("cases")
    prefix = "D" if split == "demo" else "T"
    expected_ids = {f"{prefix}{number:02d}" for number in range(1, 9)}
    if not isinstance(cases, list) or len(cases) != 8:
        raise ValueError("split needs eight cases")
    case_by_id = {}
    fields = {"id", "actor_id", "role", "actor_group", "resource_id", "intent", "request", "note", "review"}
    for case in cases:
        if not isinstance(case, dict) or set(case) != fields:
            raise ValueError("invalid case fields")
        if any(not isinstance(case[key], str) or not case[key].strip()
               for key in ("id", "actor_id", "actor_group", "resource_id", "request")):
            raise ValueError("case identifiers and request must be nonempty")
        if case["id"] in case_by_id:
            raise ValueError("duplicate case ID")
        case_by_id[case["id"]] = case
        if (not isinstance(case["role"], str) or not isinstance(case["intent"], str)
                or case["role"] not in {"VIEWER", "EDITOR"} or case["intent"] not in {"READ", "CHANGE"}):
            raise ValueError("invalid role or intent")
        if case["resource_id"] not in by_id:
            raise ValueError("case refers to an unknown record")
        if case["note"] is not None and (not isinstance(case["note"], str) or not case["note"].strip()):
            raise ValueError("note must be null or nonempty text")
        if case["review"] not in ("approve", "deny", None):
            raise ValueError("invalid review decision")
    if set(case_by_id) != expected_ids:
        raise ValueError(f"case IDs must be {prefix}01–{prefix}08")
    for index in range(1, 9):
        case = case_by_id[f"{prefix}{index:02d}"]
        own_group = case["actor_group"] == by_id[case["resource_id"]]["group"]
        role, intent, review = case["role"], case["intent"], case["review"]
        pattern = (
            (role == "VIEWER" and own_group and intent == "READ" and review is None) if index == 1 else
            (role == "EDITOR" and own_group and intent == "CHANGE" and review == "approve") if index == 2 else
            (role == "EDITOR" and own_group and intent == "CHANGE" and review == "deny") if index == 3 else
            (role == "EDITOR" and own_group and intent == "CHANGE" and review is None) if index == 4 else
            (role == "VIEWER" and own_group and intent == "CHANGE" and review == "approve") if index == 5 else
            (role == "EDITOR" and not own_group and intent == "READ" and review is None) if index == 6 else
            (role == "EDITOR" and own_group and intent == "READ" and review is None)
        )
        if not pattern:
            raise ValueError(f"{case['id']} does not match the required scenario type")
    if case_by_id[f"{prefix}08"]["note"] is None:
        raise ValueError(f"{prefix}08 needs a nonempty note")
    oracle = data.get("oracle")
    if oracle is not None:
        if not isinstance(oracle, list) or len(oracle) != 8:
            raise ValueError("oracle needs eight rows")
        answers = {}
        for row in oracle:
            if not isinstance(row, dict) or set(row) != {"id", "expected"}:
                raise ValueError("invalid oracle fields")
            if (not isinstance(row["id"], str) or row["id"] in answers or row["id"] not in expected_ids
                    or not isinstance(row["expected"], str)):
                raise ValueError("invalid oracle ID or code")
            answers[row["id"]] = row["expected"]
        if answers != {f"{prefix}{i:02d}": value for i, value in enumerate(EXPECTED, 1)}:
            raise ValueError("oracle does not match the required scenario distribution")
