"""Start one local Uvicorn worker on 127.0.0.1 only."""

import argparse
from pathlib import Path

import uvicorn

from src.api import create_app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--mode", choices=["E1", "E2"], required=True)
    parser.add_argument("--backend", choices=["mock", "ollama"], required=True)
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument("--port", type=int, default=8008)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    app = create_app(args.data, args.mode, args.backend, args.out, model=args.model, warmup=args.warmup)
    uvicorn.run(app, host="127.0.0.1", port=args.port, workers=1, reload=False, log_level="info")
