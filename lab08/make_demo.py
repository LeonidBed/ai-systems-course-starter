"""Create four synthetic support requests and a six-request HTTP workload."""

import argparse
from pathlib import Path

from src.data import validate_dataset, write_json, write_jsonl


def build_demo() -> dict:
    data = {
        "rubric": {"labels": [
            {"code": "ACCESS", "description": "Доступ, автентифікація та права користувача."},
            {"code": "INCIDENT", "description": "Збої та помилки сервісу."},
            {"code": "GUIDANCE", "description": "Інструкції з використання функцій."},
        ]},
        "cases": [
            {"id": "D01", "request": "Забув пароль від особистого кабінету.", "detail": None},
            {"id": "D02", "request": "Не можу завершити операцію.",
             "detail": "Після збереження сервер повертає помилку 500."},
            {"id": "D03", "request": "Як додати новий запис до кабінету?", "detail": None},
            {"id": "D04", "request": "Маю запитання щодо роботи кабінету.",
             "detail": "Не можу описати, що саме потрібно; додаткових фактів немає."},
        ],
        "oracle": [
            {"id": "D01", "label": "ACCESS"},
            {"id": "D02", "label": "INCIDENT"},
            {"id": "D03", "label": "GUIDANCE"},
            {"id": "D04", "label": "CLARIFY"},
        ],
        "workload": [
            {"request_id": f"Q{i:02d}", "case_id": case_id}
            for i, case_id in enumerate(("D01", "D02", "D03", "D04", "D01", "D02"), 1)
        ],
    }
    validate_dataset(data, "demo")
    return data


def write_demo(folder: Path) -> None:
    data = build_demo()
    folder = Path(folder)
    paths = [folder / name for name in ("rubric.json", "cases_demo.jsonl", "oracle_demo.jsonl", "workload_demo.jsonl")]
    if any(path.exists() for path in paths):
        raise FileExistsError("demo files already exist; choose another --out directory")
    folder.mkdir(parents=True, exist_ok=True)
    write_json(paths[0], data["rubric"])
    for path, key in zip(paths[1:], ("cases", "oracle", "workload")):
        write_jsonl(path, data[key])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/demo"))
    args = parser.parse_args()
    write_demo(args.out)
    print(f"Created 4 cases and 6 workload requests in {args.out}")
