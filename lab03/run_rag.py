import argparse
import csv
import hashlib
import json
import os
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, CrossEncoder
from src.client import ModelConfig, UnifiedLLMClient
from src.metadata import hardware
from src.rag import (
    Search, load_units, locate_evidence, retrieval_metrics, preflight,
    EMBED_MODEL, RERANK_MODEL, METHODS, RERANK_MAX_LENGTH)
from src.answer import generate

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    temp.replace(path)

def question_set(rows):
    return {c["question"].strip().casefold() for c in rows}

def read_cases(path, n):
    cases = json.loads(path.read_text(encoding="utf-8"))
    if (len(cases) != n or len({c["id"] for c in cases}) != n
            or len(question_set(cases)) != n or "" in question_set(cases)):
        raise ValueError(f"Invalid count or duplicate/empty questions: {path}")
    for c in cases:
        kind = c["type"]
        if kind not in ("fact", "paraphrase", "multi", "unanswerable"):
            raise ValueError(f'Invalid type: {c["id"]}')
        has_answer = kind != "unanswerable"
        if (bool(c["facts"]) != has_answer or
                bool(c["evidence"]) != has_answer):
            raise ValueError(f'Facts/evidence disagree: {c["id"]}')
        if kind == "multi" and len(
                {e["source"] for e in c["evidence"]}) < 2:
            raise ValueError(f'Multiple sources required: {c["id"]}')
    return cases

def run(split, out, meta, save_meta):
    root = Path("data")
    if split == "demo":
        corpus = root / "demo" / "corpus"
        questions = root / "demo" / "questions.json"
        cases = read_cases(questions, 4)
    else:
        corpus = root / "corpus"
        questions = root / f"{split}.json"
        # The dev run never requires test.json.
        cases = read_cases(questions, 5 if split == "dev" else 12)
        if split == "test":
            dev_path = root / "dev.json"
            dev = read_cases(dev_path, 5)
            if (question_set(dev) & question_set(cases) or
                    {c["id"] for c in dev} & {c["id"] for c in cases}):
                raise ValueError("Dev/test overlap")
            meta["dev_sha256"] = sha(dev_path)

    configs = [("E1-base", "base", 0, 0)] + [
        (f"E1-{m}", m, 100, 4) for m in METHODS]
    if split != "demo":
        configs += [("E2-60", "rerank", 60, 4),
                    ("E2-140", "rerank", 140, 4),
                    ("E3-2", "rerank", 100, 2),
                    ("E3-6", "rerank", 100, 6)]
    sizes = sorted({s for _, _, s, _ in configs if s})
    meta.update({
        "question_sha256": sha(questions),
        "case_ids": [c["id"] for c in cases], "configs": configs,
        "expected_rows": len(cases) * len(configs),
        "order_policy": "cyclic_left_rotation_by_question",
    })
    meta["phase"] = "extract"
    save_meta()
    t = perf_counter()
    units = load_units(corpus)
    meta["extract_sec"] = perf_counter() - t
    # Preserve extracted text even if a subsequent gold check fails.
    save_json(out / "units.json", units)
    sources = sorted({u["source"] for u in units})
    print("Indexed sources:", *sources, sep="\n")
    meta["source_sha256"] = {s: sha(corpus / s) for s in sources}
    meta["phase"] = "gold_validation"
    save_meta()
    gold = {c["id"]: locate_evidence(c, units) for c in cases}

    load_dotenv()
    if (os.getenv("MODEL_A_MODE", "prompt") != "prompt" or
            float(os.getenv("TEMPERATURE", "0")) != 0):
        raise ValueError("Set MODEL_A_MODE=prompt, TEMPERATURE=0")
    cfg = ModelConfig(
        label="A", model=os.environ["MODEL_A"],
        base_url=os.getenv("MODEL_A_BASE_URL",
                           "http://localhost:11434/v1"),
        api_key=os.getenv("MODEL_A_API_KEY", "ollama"),
        mode="prompt", temperature=0,
        max_tokens=int(os.getenv("MAX_TOKENS", "512")),
        timeout=float(os.getenv("TIMEOUT_SEC", "180")),
        seed=int(os.environ["SEED"]) if os.getenv("SEED") else None)
    meta.update({
        **hardware(), "model": cfg.model, "mode": cfg.mode,
        "temperature": cfg.temperature, "max_tokens": cfg.max_tokens,
        "seed": cfg.seed, "timeout": cfg.timeout,
        "embed_model": EMBED_MODEL, "rerank_model": RERANK_MODEL,
        "code_sha256": {f: sha(Path(f)) for f in [
            "run_rag.py", "src/rag.py", "src/answer.py",
            "src/client.py", "src/metadata.py", "summarize.py"]},
        "versions": {p: version(p) for p in [
            "numpy", "faiss-cpu", "sentence-transformers", "torch",
            "transformers", "rank-bm25", "pymupdf", "python-docx",
            "python-dotenv", "pydantic"]},
        "indexes": {},
    })
    meta["phase"] = "preflight"
    save_meta()
    encoder = SentenceTransformer(EMBED_MODEL, device="cpu")
    reranker = CrossEncoder(RERANK_MODEL, device="cpu",
                          max_length=RERANK_MAX_LENGTH)
    t = perf_counter()
    meta["preflight"] = preflight(
        units, cases, sizes, encoder, reranker)
    meta["preflight_sec"] = perf_counter() - t
    encoder.encode(["query: warm up"], show_progress_bar=False)
    reranker.predict([("warm up", "warm up")], show_progress_bar=False)

    meta["phase"] = "indexing"
    save_meta()
    indexes = {}
    for size in sizes:
        idx = Search(units, size, encoder, reranker,
                     Path("cache") / split / str(size))
        indexes[size] = idx
        meta["indexes"][str(size)] = {
            "chunks": len(idx.chunks), "build_sec": idx.build_sec}
        save_meta()

    # API warm-up is separate from experiments and not timed in metrics.
    meta["phase"] = "warmup"
    save_meta()
    client = UnifiedLLMClient(cfg)
    w = generate(client, "What is 2 + 2?", [], False)
    meta["warmup"] = {"valid": w["valid"], "error": w["error"],
                     "valid_pass1": w["valid_pass1"]}
    save_meta()
    if w["api_error"]:
        raise RuntimeError("LLM warm-up API error: " + w["api_error"])
    if not w["valid"]:
        print("Warning: invalid warm-up JSON or citation protocol;"
              " continuing with measured requests.")

    meta["phase"] = "experiment"
    save_meta()
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as f, \
         (out / "review.csv").open("w", encoding="utf-8-sig",
                                   newline="") as rf:
        fields = ["config", "id", "correct", "faithful",
                  "supported_citations", "citation_complete", "note"]
        writer = csv.DictWriter(rf, fieldnames=fields)
        writer.writeheader()
        rf.flush()
        for qi, case in enumerate(cases):
            # Rotate execution order to reduce systematic warm-cache bias.
            shift = qi % len(configs)
            rotated = configs[shift:] + configs[:shift]
            for pos, (name, method, size, k) in enumerate(rotated, 1):
                t = perf_counter()
                rag = method != "base"
                if rag:
                    chunks, candidates, search_s, rerank_s = (
                        indexes[size].retrieve(case["question"], method, k))
                else:
                    chunks, candidates, search_s, rerank_s = [], [], 0, 0
                ans = generate(client, case["question"], chunks, rag)
                row = {
                    "config": name, "method": method, "size": size,
                    "k": k, "id": case["id"], "type": case["type"],
                    "execution_order": pos,
                    "question": case["question"], "facts": case["facts"],
                    "gold": gold[case["id"]], "context": chunks,
                    "candidates_before_rerank": candidates,
                    "search_sec": search_s, "rerank_sec": rerank_s,
                    "total_sec": perf_counter() - t,
                    **ans,
                    **retrieval_metrics(chunks,
                        gold[case["id"]] if rag else []),
                }
                # Preserve the failed request, then stop on API errors.
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                if ans["valid"] and ans["prediction"]["answered"]:
                    writer.writerow({"config": name, "id": case["id"]})
                    rf.flush()
                meta["written_rows"] += 1
                save_meta()
                print(meta["written_rows"], "/", meta["expected_rows"],
                      case["id"], name, ans["error"] or "OK")
                if ans["api_error"]:
                    raise RuntimeError("API failure: " + ans["api_error"])
    if meta["written_rows"] != meta["expected_rows"]:
        raise RuntimeError("Unexpected number of result rows")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["demo", "dev", "test"],
                    default="demo")
    split = ap.parse_args().split
    out = Path("results") / split
    if out.exists():
        raise SystemExit(f"Archive {out} before running again")
    out.mkdir(parents=True)
    meta = {"status": "running", "phase": "input_validation",
            "split": split, "written_rows": 0,
            "utc": datetime.now(timezone.utc).isoformat()}
    def save_meta():
        save_json(out / "run_metadata.json", meta)
    save_meta()
    try:
        run(split, out, meta, save_meta)
    except (Exception, KeyboardInterrupt) as exc:
        meta["status"] = ("interrupted" if isinstance(exc, KeyboardInterrupt)
                          else "failed")
        meta["failure"] = {"type": type(exc).__name__, "message": str(exc)}
        save_meta()
        raise
    else:
        meta["status"] = "complete"
        meta["phase"] = "finished"
        save_meta()

if __name__ == "__main__":
    main()
