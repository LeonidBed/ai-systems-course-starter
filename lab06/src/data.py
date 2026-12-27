"""Input formats and checks for Lab 06. Oracle loading is explicitly opt-in."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path


def words(value: str) -> list[str]:
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", value).casefold(), re.UNICODE)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_dataset(folder: Path, split: str, *, with_oracle: bool = False) -> dict:
    if split not in {"demo", "dev", "test"}:
        raise ValueError("split must be demo, dev, or test")
    folder = Path(folder)
    data = {
        "rubric": json.loads((folder / "rubric.json").read_text(encoding="utf-8")),
        "cases": read_jsonl(folder / f"cases_{split}.jsonl"),
    }
    if with_oracle:
        data["oracle"] = read_jsonl(folder / f"oracle_{split}.jsonl")
    return data


def validate_dataset(data: dict, split: str | None = None) -> None:
    rubric = data.get("rubric")
    labels = rubric.get("labels") if isinstance(rubric, dict) else None
    if not isinstance(labels, list) or len(labels) != 3:
        raise ValueError("rubric.labels must contain exactly three categories")
    codes = []
    for label in labels:
        if not isinstance(label, dict) or not isinstance(label.get("code"), str) or not label["code"]:
            raise ValueError("category code must be nonempty")
        codes.append(label["code"])
        if not isinstance(label.get("description"), str) or not label["description"].strip():
            raise ValueError("category description must be nonempty")
        keywords = label.get("keywords")
        if not isinstance(keywords, list) or not 2 <= len(keywords) <= 5 or any(
            not isinstance(keyword, str) or not words(keyword) for keyword in keywords
        ):
            raise ValueError("each category needs 2–5 nonempty keywords")
        if len({tuple(words(keyword)) for keyword in keywords}) != len(keywords):
            raise ValueError("keywords in one category must be distinct")
    if len(set(codes)) != 3 or "CLARIFY" in codes:
        raise ValueError("category codes must be distinct and exclude CLARIFY")
    cases = data.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("cases must be a nonempty JSONL list")
    case_by_id = {}
    for case in cases:
        if not isinstance(case, dict) or set(case) != {"id", "request", "detail"}:
            raise ValueError("each case needs id, request, detail only")
        case_id = case["id"]
        if not isinstance(case_id, str) or not case_id or case_id in case_by_id:
            raise ValueError("case IDs must be unique and nonempty")
        case_by_id[case_id] = case
        if not isinstance(case["request"], str) or not case["request"].strip():
            raise ValueError("request must be nonempty")
        if case["detail"] is not None and (not isinstance(case["detail"], str) or not case["detail"].strip()):
            raise ValueError("detail must be null or nonempty text")
    oracle = data.get("oracle")
    if oracle is not None:
        if not isinstance(oracle, list) or len(oracle) != len(cases):
            raise ValueError("oracle must have one row per case")
        seen = set()
        for row in oracle:
            if not isinstance(row, dict) or set(row) != {"id", "label"}:
                raise ValueError("oracle rows need id and label only")
            if (not isinstance(row["id"], str) or not isinstance(row["label"], str)
                    or row["id"] in seen or row["id"] not in case_by_id
                    or row["label"] not in set(codes) | {"CLARIFY"}):
                raise ValueError("oracle IDs or labels are invalid")
            seen.add(row["id"])
        if seen != set(case_by_id):
            raise ValueError("oracle must match all case IDs")
    if split == "demo":
        if set(case_by_id) != {"D01", "D02", "D03", "D04"}:
            raise ValueError("demo needs D01–D04")
        if oracle is not None:
            answers = {row["id"]: row["label"] for row in oracle}
            if answers != dict(zip(("D01", "D02", "D03", "D04"), codes + ["CLARIFY"])):
                raise ValueError("demo labels must follow category order and CLARIFY")
        if case_by_id["D02"]["detail"] is None or case_by_id["D04"]["detail"] is None:
            raise ValueError("D02 and D04 must have detail")
        if case_by_id["D01"]["detail"] is not None or case_by_id["D03"]["detail"] is not None:
            raise ValueError("D01 and D03 must not have detail")
    if split in {"dev", "test"}:
        expected = 4 if split == "dev" else 8
        if len(cases) != expected:
            raise ValueError(f"{split} needs {expected} cases")
    if split in {"dev", "test"} and oracle is not None:
        count_by_code = {code: 0 for code in codes + ["CLARIFY"]}
        count_by_code_detail = {(code, state): 0 for code in count_by_code for state in (False, True)}
        for row in oracle:
            count_by_code[row["label"]] += 1
            count_by_code_detail[(row["label"], case_by_id[row["id"]]["detail"] is not None)] += 1
        if any(count != (1 if split == "dev" else 2) for count in count_by_code.values()):
            raise ValueError("each code needs one dev or two test cases")
        if split == "dev" and sum(case["detail"] is not None for case in cases) != 2:
            raise ValueError("dev needs two detail cases")
        if split == "test" and any(count != 1 for count in count_by_code_detail.values()):
            raise ValueError("test needs one case per code with and without detail")


def validate_cross_split(folder: Path) -> None:
    dev = load_dataset(folder, "dev")
    test = load_dataset(folder, "test")
    if {case["id"] for case in dev["cases"]} & {case["id"] for case in test["cases"]}:
        raise ValueError("dev and test IDs must be distinct")
