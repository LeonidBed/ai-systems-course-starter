"""Check records, cases, oracle and required scenario distribution."""

import argparse
from pathlib import Path

from src.data import load_dataset, validate_dataset


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "data/demo")
    parser.add_argument("--split", choices=["demo", "test"], required=True)
    args = parser.parse_args()
    data = load_dataset(args.data, args.split, with_oracle=True)
    validate_dataset(data, args.split)
    print(f"Valid {args.split}: {len(data['records'])} records, {len(data['cases'])} cases")
