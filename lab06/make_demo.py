"""Write four synthetic support-routing cases without overwriting existing files."""

import argparse
import json
from pathlib import Path

from src.data import validate_dataset, write_jsonl


def build_demo() -> dict:
    data = {
        "rubric": {"labels": [
            {"code": "ACCESS", "description": "Доступ, автентифікація, права користувача.",
             "keywords": ["пароль", "доступ", "автентифікація"]},
            {"code": "INCIDENT", "description": "Збої та помилки під час роботи сервісу.",
             "keywords": ["помилка", "збій", "500"]},
            {"code": "GUIDANCE", "description": "Інструкції з використання функцій.",
             "keywords": ["як додати", "як налаштувати", "інструкція"]},
        ]},
        "cases": [
            {"id": "D01", "request": "Забув пароль від особистого кабінету.", "detail": None},
            {"id": "D02", "request": "Не можу завершити операцію.",
             "detail": "Після збереження сервер повертає помилку 500."},
            {"id": "D03", "request": "Потрібна інструкція: як додати новий запис?", "detail": None},
            {"id": "D04", "request": "Маю запитання щодо роботи кабінету.",
             "detail": "Не можу описати, що саме потрібно; додаткових фактів немає."},
        ],
        "oracle": [
            {"id": "D01", "label": "ACCESS"},
            {"id": "D02", "label": "INCIDENT"},
            {"id": "D03", "label": "GUIDANCE"},
            {"id": "D04", "label": "CLARIFY"},
        ],
    }
    validate_dataset(data, "demo")
    return data


def write_demo(folder: Path) -> None:
    data = build_demo()
    folder.mkdir(parents=True, exist_ok=True)
    targets = [folder / name for name in ("rubric.json", "cases_demo.jsonl", "oracle_demo.jsonl")]
    if any(target.exists() for target in targets):
        raise FileExistsError("demo files already exist; remove or choose a different --out directory")
    targets[0].write_text(json.dumps(data["rubric"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_jsonl(targets[1], data["cases"])
    write_jsonl(targets[2], data["oracle"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "data/demo")
    args = parser.parse_args()
    write_demo(args.out)
    print(f"Created four demo scenarios in {args.out}")
