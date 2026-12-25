import argparse
import re
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
from src.data import read_json, save_json

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"]

def is_commit(value):
    return isinstance(value, str) and bool(re.fullmatch(r"[0-9a-f]{40}", value))

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--revision")
    args = ap.parse_args(argv)
    ref = Path("model_ref.json")
    exists = ref.exists()
    if exists:
        saved = read_json(ref)
        revision = saved.get("revision")
        if saved.get("repo") != MODEL or not is_commit(revision):
            raise ValueError("Invalid model_ref.json")
        if args.revision is not None and args.revision != revision:
            raise ValueError("Revision differs from model_ref.json; "
                             "use a separate experiment for a new revision")
    else:
        requested = args.revision or "main"
        revision = (requested if is_commit(requested) else
                    HfApi().model_info(MODEL, revision=requested).sha)
        if not is_commit(revision):
            raise RuntimeError("Cannot resolve exact model commit")
    snapshot_download(repo_id=MODEL, revision=revision,
                      allow_patterns=PATTERNS)
    # Keep an existing manifest byte-for-byte unchanged.
    # For a new experiment, record only after successful download.
    if not exists:
        save_json(ref, {"repo": MODEL, "revision": revision})
    print(MODEL, revision)

if __name__ == "__main__":
    main()
