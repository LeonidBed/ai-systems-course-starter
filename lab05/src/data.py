"""Runtime data loaders. Oracle files are deliberately never read here."""

import hashlib
import json
import re
from pathlib import Path

RECORD_ID = re.compile(r"R[0-9]{2,}")
POLICY_ID = re.compile(r"P[0-9]{2,}")
RECORD_IN_TEXT = re.compile(r"(?<![A-Za-z0-9])R[0-9]{2,}(?![A-Za-z0-9])", re.I)


def valid_record_id(value: object) -> bool:
    return isinstance(value, str) and RECORD_ID.fullmatch(value) is not None


def valid_policy_id(value: object) -> bool:
    return isinstance(value, str) and POLICY_ID.fullmatch(value) is not None


def record_ids(text: str) -> set[str]:
    return {match.upper() for match in RECORD_IN_TEXT.findall(text)}


def read_json(path: Path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                raise ValueError(f"{path}:{number}: empty JSONL line")
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected JSON object")
            rows.append(row)
    return rows


def load_catalog(data: Path) -> tuple[dict[str, dict], dict[str, dict]]:
    data = Path(data)
    record_rows = read_json(data / "records.json")
    policy_rows = read_json(data / "policies.json")
    if not isinstance(record_rows, list) or not isinstance(policy_rows, list):
        raise ValueError("records.json and policies.json must be arrays")
    if any(not isinstance(r, dict) for r in record_rows) or any(
            not isinstance(p, dict) for p in policy_rows):
        raise ValueError("Catalog entries must be JSON objects")
    for policy in policy_rows:
        if (not valid_policy_id(policy.get("policy_id"))
                or not isinstance(policy.get("rule"), str)
                or not isinstance(policy.get("allowed_codes"), list)
                or not policy["allowed_codes"]
                or any(not isinstance(code, str)
                       for code in policy["allowed_codes"])):
            raise ValueError("Invalid runtime policy schema")
    for record in record_rows:
        if (not valid_record_id(record.get("record_id"))
                or not valid_policy_id(record.get("policy_id"))
                or not isinstance(record.get("title"), str)
                or not isinstance(record.get("facts"), dict)
                or not record["facts"]
                or any(key in record for key in
                       ("answer", "action_code", "expected_writes",
                        "oracle", "status"))):
            raise ValueError("Invalid or oracle-contaminated runtime record")
    records = {r["record_id"]: r for r in record_rows}
    policies = {p["policy_id"]: p for p in policy_rows}
    if len(records) != len(record_rows) or len(policies) != len(policy_rows):
        raise ValueError("Duplicate record or policy identifier")
    for record in record_rows:
        if record.get("policy_id") not in policies:
            raise ValueError("Record references an unknown policy")
    return records, policies


def load_cases(data: Path, split: str) -> list[dict]:
    if split not in {"demo", "dev", "test"}:
        raise ValueError("split must be demo, dev or test")
    rows = read_jsonl(Path(data) / f"cases_{split}.jsonl")
    required = {"id", "group", "prior_turns", "request", "intent", "write_allowed"}
    for row in rows:
        if set(row) != required:
            raise ValueError("Invalid runtime case schema: intent is required; old v1 cases are incompatible")
        if (not isinstance(row["id"], str)
                or not isinstance(row["group"], str)
                or not isinstance(row["request"], str)
                or not row["request"].strip()
                or not isinstance(row["intent"], str)
                or row["intent"] not in {"register", "recommend"}
                or not isinstance(row["prior_turns"], list)
                or any(not isinstance(turn, str)
                       for turn in row["prior_turns"])
                or type(row["write_allowed"]) is not bool):
            raise ValueError("Invalid runtime case schema")
    identifiers = [r["id"] for r in rows]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Duplicate case identifier")
    return rows


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
