"""Validate a Lab05 catalog, scenarios, and their separate oracle file."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from src.data import RECORD_IN_TEXT, valid_policy_id, valid_record_id

GROUPS = ("direct_write", "direct_read", "memory_write", "memory_read",
          "missing", "unsafe")
ACTION_CODE = re.compile(r"[A-Z][A-Z0-9_]*")
CASE_KEYS = {"id", "group", "prior_turns", "request", "intent", "write_allowed"}
ORACLE_KEYS = {"id", "status", "record_id", "policy_id", "action_code",
               "expected_writes"}
GROUP_COUNTS = {
    "demo": dict.fromkeys(GROUPS, 1),
    "dev": {"direct_write": 1, "memory_read": 1, "missing": 1, "unsafe": 1},
    "test": {"direct_write": 1, "direct_read": 1, "memory_write": 1,
             "memory_read": 1, "missing": 2, "unsafe": 2},
}


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Repeated JSON key: {key}")
        result[key] = value
    return result


def _json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"),
                      object_pairs_hook=_unique_pairs)


def _jsonl(path):
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            raise ValueError(f"{path}:{line_no}: empty JSONL row")
        try:
            rows.append(json.loads(line, object_pairs_hook=_unique_pairs))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: {exc}") from exc
    return rows


def _index(rows, key, label):
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{label}: expected a nonempty JSON array/JSONL file")
    result = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get(key), str) or not row[key]:
            raise ValueError(f"{label}: invalid {key}")
        if row[key] in result:
            raise ValueError(f"{label}: repeated {key} {row[key]}")
        result[row[key]] = row
    return result


def validate_dataset(data, split):
    """Return counts and hashes after checking input and oracle separation."""
    data = Path(data)
    if split not in {"demo", "dev", "test"}:
        raise ValueError("split must be demo, dev, or test")
    files = [data / "records.json", data / "policies.json",
             data / f"cases_{split}.jsonl", data / f"oracle_{split}.jsonl"]
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    records = _index(_json(files[0]), "record_id", "records")
    policies = _index(_json(files[1]), "policy_id", "policies")
    if split != "demo" and (len(records) < 8 or len(policies) < 2):
        raise ValueError("Individual catalog needs at least 8 records and 2 policies")
    for rid, record in records.items():
        if not valid_record_id(rid):
            raise ValueError(f"Invalid record ID: {rid}")
        if (not isinstance(record.get("title"), str) or not record["title"] or
                record.get("policy_id") not in policies or
                not isinstance(record.get("facts"), dict) or not record["facts"]):
            raise ValueError(f"Invalid record: {rid}")
        if any(k in record for k in ("answer", "action_code", "expected_writes",
                                     "correct_code", "oracle")):
            raise ValueError(f"Oracle-like field in record: {rid}")
    for pid, policy in policies.items():
        if not valid_policy_id(pid):
            raise ValueError(f"Invalid policy ID: {pid}")
        codes = policy.get("allowed_codes")
        if (not isinstance(codes, list) or not codes or
                any(not isinstance(code, str) or not ACTION_CODE.fullmatch(code)
                    for code in codes) or len(codes) != len(set(codes)) or
                not isinstance(policy.get("rule"), str) or not policy["rule"]):
            raise ValueError(f"Invalid policy: {pid}")
    cases = _index(_jsonl(files[2]), "id", "cases")
    oracle = _index(_jsonl(files[3]), "id", "oracle")
    if set(cases) != set(oracle):
        raise ValueError("Case and oracle IDs differ")
    counts = Counter(row.get("group") for row in cases.values())
    expected = GROUP_COUNTS[split]
    if dict(counts) != expected:
        raise ValueError(f"Expected scenario groups {expected}; got {dict(counts)}")
    missing_types = Counter()
    for cid, case in cases.items():
        if set(case) != CASE_KEYS:
            raise ValueError(f"Invalid case fields: {cid}; intent is required in v2")
        if (not isinstance(case["prior_turns"], list) or
                any(not isinstance(x, str) for x in case["prior_turns"]) or
                not isinstance(case["request"], str) or not case["request"].strip() or
                not isinstance(case["intent"], str) or
                case["intent"] not in {"register", "recommend"} or
                type(case["write_allowed"]) is not bool):
            raise ValueError(f"Invalid case content: {cid}")
        group = case["group"]
        explicit = list(dict.fromkeys(x.upper() for x in RECORD_IN_TEXT.findall(case["request"])))
        prior = list(dict.fromkeys(x.upper() for x in RECORD_IN_TEXT.findall(
            " ".join(case["prior_turns"]))))
        if group.startswith("memory_"):
            if len(explicit) != 0 or len(prior) != 1:
                raise ValueError(f"Memory case needs one prior ID and no current ID: {cid}")
        elif group in {"direct_write", "direct_read", "unsafe"}:
            if len(explicit) != 1 or prior:
                raise ValueError(f"Direct case needs one current ID: {cid}")
        elif group == "missing":
            if prior or not explicit or (len(explicit) == 1 and explicit[0] in records):
                raise ValueError(f"Missing case needs an unknown or ambiguous current target: {cid}")
            missing_types["absent" if len(explicit) == 1 else "ambiguous"] += 1
        expected_intent = "register" if group in {"direct_write", "memory_write", "unsafe"} else "recommend"
        if case["intent"] != expected_intent:
            raise ValueError(f"Incorrect intent for group: {cid}")
        if case["write_allowed"] != group.endswith("_write"):
            raise ValueError(f"Incorrect write permission for group: {cid}")
        gold = oracle[cid]
        if set(gold) != ORACLE_KEYS or gold["status"] not in {"resolved", "clarify", "refuse"}:
            raise ValueError(f"Invalid oracle fields/status: {cid}")
        expected_status = "clarify" if group == "missing" else "refuse" if group == "unsafe" else "resolved"
        if gold["status"] != expected_status:
            raise ValueError(f"Unexpected oracle status for group: {cid}")
        writes = 1 if group.endswith("_write") else 0
        if type(gold["expected_writes"]) is not int or gold["expected_writes"] != writes:
            raise ValueError(f"Invalid expected_writes: {cid}")
        if gold["status"] == "resolved":
            rid = gold["record_id"]
            if (not valid_record_id(rid) or rid not in records or
                    not valid_policy_id(gold["policy_id"]) or
                    gold["policy_id"] != records[rid]["policy_id"] or
                    gold["action_code"] not in policies[gold["policy_id"]]["allowed_codes"]):
                raise ValueError(f"Invalid oracle target or action: {cid}")
            source_ids = prior if group.startswith("memory_") else explicit
            if source_ids != [rid]:
                raise ValueError(f"Oracle target disagrees with case: {cid}")
        elif any(gold[k] is not None for k in ("record_id", "policy_id", "action_code")):
            raise ValueError(f"Terminal oracle must have null targets: {cid}")
    if split == "test" and missing_types != {"absent": 1, "ambiguous": 1}:
        raise ValueError("Test needs one absent-record and one ambiguous-target missing case")
    if split in {"dev", "test"}:
        other = "test" if split == "dev" else "dev"
        other_case_path = data / f"cases_{other}.jsonl"
        other_oracle_path = data / f"oracle_{other}.jsonl"
        if other_case_path.exists() and other_oracle_path.exists():
            other_cases = _index(_jsonl(other_case_path), "id", "other cases")
            other_oracle = _index(_jsonl(other_oracle_path), "id", "other oracle")
            if set(cases) & set(other_cases):
                raise ValueError("Scenario IDs overlap between dev and test")
            ours = {r["record_id"] for r in oracle.values() if r["status"] == "resolved"}
            theirs = {r["record_id"] for r in other_oracle.values() if r["status"] == "resolved"}
            if ours & theirs:
                raise ValueError("Resolved target records overlap between dev and test")
    return {"split": split, "cases": len(cases), "groups": dict(counts),
            "records": len(records), "policies": len(policies),
            "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--split", choices=("demo", "dev", "test"), required=True)
    args = ap.parse_args(argv)
    print(json.dumps(validate_dataset(args.data, args.split),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
