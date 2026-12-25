import argparse
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
from src.data import save_json

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--revision", default="main")
    args = ap.parse_args()
    ref = Path("model_ref.json")
    if ref.exists():
        raise FileExistsError("model_ref.json already exists")
    revision = HfApi().model_info(MODEL, revision=args.revision).sha
    if not revision:
        raise RuntimeError("Cannot resolve model revision")
    snapshot_download(repo_id=MODEL, revision=revision,
                      allow_patterns=["*.json", "*.safetensors", "*.txt",
                                      "*.model", "*.jinja"])
    save_json(ref, {"repo": MODEL, "revision": revision})
    print(MODEL, revision)

if __name__ == "__main__":
    main()
