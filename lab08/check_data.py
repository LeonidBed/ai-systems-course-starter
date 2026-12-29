"""Validate rubric, cases, oracle and ordered HTTP workload."""

import argparse
from pathlib import Path

from src.data import load_dataset, validate_dataset


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=["demo", "test"], required=True)
    args = parser.parse_args()
    data = load_dataset(args.data, args.split, with_oracle=True)
    validate_dataset(data, args.split)
    print(f"Valid {args.split}: {len(data['cases'])} cases, {len(data['workload'])} workload requests")
