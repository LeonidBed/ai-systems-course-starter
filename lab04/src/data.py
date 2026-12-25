import hashlib
import json
import re
import unicodedata
from pathlib import Path

SPLITS = ("train", "dev", "test")
INVALID = "__INVALID__"

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    tmp.replace(path)

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def norm(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(text.split())

def load_data(root):
    root = Path(root)
    raw = read_json(root / "labels.json")
    labels = dict(sorted(raw.items()))
    if (not 4 <= len(labels) <= 6 or
            list(labels) != list("ABCDEF"[:len(labels)]) or
            any(not isinstance(v, str) or not v.strip()
                for v in labels.values())):
        raise ValueError("Use 4-6 labels A, B, ..., with definitions")
    seen_ids, seen_texts = set(), set()
    sets = {}
    for split in SPLITS:
        path = root / f"{split}.jsonl"
        rows = [json.loads(line) for line in
                path.read_text(encoding="utf-8").splitlines()]
        for x in rows:
            if set(x) != {"id", "text", "label"}:
                raise ValueError(f"Invalid keys in {path}")
            if (not isinstance(x["id"], str) or
                    not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", x["id"])):
                raise ValueError(f"Invalid id in {path}")
            if not isinstance(x["text"], str):
                raise ValueError(f"Non-string text: {x['id']}")
            key = norm(x["text"])
            if (not key or x["id"] in seen_ids or key in seen_texts):
                raise ValueError(f"Empty or duplicate: {x['id']}")
            if x["label"] not in labels:
                raise ValueError(f"Unknown label: {x['id']}")
            # Avoid injecting literal Qwen control tokens into examples.
            if "<|im_start|>" in x["text"] or "<|im_end|>" in x["text"]:
                raise ValueError(f"Reserved token: {x['id']}")
            seen_ids.add(x["id"])
            seen_texts.add(key)
        if set(x["label"] for x in rows) != set(labels):
            raise ValueError(f"Missing class in {path}")
        sets[split] = rows
    hashes = {f: sha(root / f) for f in
              ["labels.json", *(f"{s}.jsonl" for s in SPLITS)]}
    return labels, sets, hashes

def examples(labels, train):
    # A fixed training example per class, independent of test data.
    return [min((x for x in train if x["label"] == c),
                key=lambda x: x["id"]) for c in labels]

def messages(labels, text, few=()):
    description = "\n".join(f"{k}: {v}" for k, v in labels.items())
    system = ("Classify the request using the definitions below.\n"
              + description +
              "\nReturn exactly one allowed letter, nothing else.")
    result = [{"role": "system", "content": system}]
    for row in few:
        result.extend([
            {"role": "user", "content": row["text"]},
            {"role": "assistant", "content": row["label"]},
        ])
    result.append({"role": "user", "content": text})
    return result

def parse_label(text, labels):
    clean = text.strip()
    return clean if clean in labels else INVALID

def main():
    import argparse
    from collections import Counter
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    args = ap.parse_args()
    labels, sets, _ = load_data(args.data)
    for split, rows in sets.items():
        print(split, len(rows), dict(Counter(x["label"] for x in rows)))
    print("Few-shot ids:", [x["id"] for x in examples(labels, sets["train"])])

if __name__ == "__main__":
    main()
