"""Validate rubric, JSONL cases and oracle, including split distribution."""

import argparse
from pathlib import Path

from src.data import load_dataset, validate_cross_split, validate_dataset


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "data/demo")
    parser.add_argument("--split", choices=["demo", "dev", "test"], default="demo")
    args = parser.parse_args()
    dataset = load_dataset(args.data, args.split, with_oracle=True)
    validate_dataset(dataset, args.split)
    if args.split in {"dev", "test"} and (args.data / f"cases_{'test' if args.split == 'dev' else 'dev'}.jsonl").exists():
        validate_cross_split(args.data)
    print(f"Valid {args.split}: {len(dataset['cases'])} cases")
