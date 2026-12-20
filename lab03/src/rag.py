import json
import re
from pathlib import Path
from time import perf_counter

import faiss
import numpy as np
import pymupdf
from docx import Document
from rank_bm25 import BM25Okapi

EMBED_MODEL = "intfloat/multilingual-e5-small"
RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
METHODS = ("bm25", "dense", "hybrid", "rerank")
CANDIDATES = 12
RRF_K = 60
RERANK_MAX_LENGTH = 512

def load_units(root):
    units = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if p.name == ".gitkeep":
            continue
        ext = p.suffix.lower()
        source = p.relative_to(root).as_posix()
        if ext == ".pdf":
            with pymupdf.open(p) as doc:
                parts = [(f"page:{i+1}", page.get_text(sort=True))
                         for i, page in enumerate(doc)]
        elif ext == ".docx":
            # Paragraph-only DOCX; tables and images are excluded.
            parts = [("body", "\n".join(
                p.text for p in Document(p).paragraphs))]
        elif ext in (".txt", ".md"):
            parts = [("body", p.read_text(encoding="utf-8-sig"))]
        else:
            raise ValueError(f"Unsupported corpus file: {source}")
        count = 0
        for unit, text in parts:
            words = text.split()
            if words:
                units.append({"source": source, "unit": unit,
                              "text": " ".join(words)})
                count += 1
        if not count:
            raise ValueError(f"No extractable text: {source}")
    if not units:
        raise ValueError("Empty corpus")
    return units

def chunks_from(units, size):
    if size < 2:
        raise ValueError("size must be >= 2")
    overlap = size // 5
    chunks = []
    for u in units:
        words = u["text"].split()
        for start in range(0, len(words), size - overlap):
            end = min(start + size, len(words))
            cid = f'{u["source"]}::{u["unit"]}::{start}-{end}'
            chunks.append({**u, "id": cid, "start": start,
                           "end": end,
                           "text": " ".join(words[start:end])})
            if end == len(words):
                break
    return chunks

def tokenize(text):
    return re.findall(r"\w+", text.casefold(), flags=re.UNICODE)

def check_length(tokenizer, limit, label, *texts):
    n = len(tokenizer(*texts, truncation=False)["input_ids"])
    if n > limit:
        raise ValueError(f"{label}: {n} tokens, limit={limit}")
    return n

def embed_limit(model):
    return min(512, model.max_seq_length or 512)

def preflight(units, cases, sizes, encoder, reranker):
    # Mechanical token checks only; no gold labels used.
    stats = {}
    for case in cases:
        check_length(encoder.tokenizer, embed_limit(encoder),
                     f'query {case["id"]}', "query: " + case["question"])
    for size in sizes:
        chunks = chunks_from(units, size)
        max_passage = max_pair = 0
        for c in chunks:
            n = check_length(
                encoder.tokenizer, embed_limit(encoder),
                f'size={size}, chunk={c["id"]}', "passage: " + c["text"])
            max_passage = max(max_passage, n)
            for case in cases:
                label = f'size={size}, {case["id"]}, {c["id"]}'
                n = check_length(
                    reranker.tokenizer, RERANK_MAX_LENGTH, label,
                    case["question"], c["text"])
                max_pair = max(max_pair, n)
        stats[str(size)] = {
            "chunks": len(chunks), "max_passage_tokens": max_passage,
            "max_pair_tokens": max_pair}
    return stats

def embeddings(model, texts):
    for text in texts:
        check_length(model.tokenizer, embed_limit(model),
                     "Embedding input", text)
    return np.ascontiguousarray(
        model.encode(texts, normalize_embeddings=True,
                     show_progress_bar=False), dtype=np.float32
    )

def ordered(scores):
    return sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))

def rrf(rankings):
    scores = {}
    for ranking in rankings:
        for rank, i in enumerate(ranking, 1):
            scores[i] = scores.get(i, 0.0) + 1 / (RRF_K + rank)
    return sorted(scores, key=lambda i: (-scores[i], i))

class Search:
    def __init__(self, units, size, encoder, reranker, cache):
        started = perf_counter()
        self.encoder, self.reranker = encoder, reranker
        self.chunks = chunks_from(units, size)
        tokens = [tokenize(c["text"]) for c in self.chunks]
        if not any(tokens):
            raise ValueError("No lexical tokens")
        self.bm25 = BM25Okapi(tokens)
        vectors = embeddings(encoder, [
            "passage: " + c["text"] for c in self.chunks])
        m = faiss.IndexFlatIP(vectors.shape[1])
        m.add(vectors)
        cache.mkdir(parents=True, exist_ok=True)
        (cache / "chunks.json").write_text(
            json.dumps(self.chunks, ensure_ascii=False, indent=2),
            encoding="utf-8")
        index_path = cache / "dense.faiss"
        index_path.write_bytes(faiss.serialize_index(m).tobytes())
        data = np.frombuffer(index_path.read_bytes(), dtype=np.uint8)
        self.index = faiss.deserialize_index(data.copy())
        assert self.index.ntotal == len(self.chunks)
        self.build_sec = perf_counter() - started

    def retrieve(self, q, method, k):
        if method not in METHODS or not 1 <= k <= CANDIDATES:
            raise ValueError("Invalid method or k")
        start = perf_counter()
        m = min(CANDIDATES, len(self.chunks))
        if method in ("bm25", "hybrid", "rerank"):
            lex = ordered(self.bm25.get_scores(tokenize(q)))[:m]
        if method in ("dense", "hybrid", "rerank"):
            v = embeddings(self.encoder, ["query: " + q])
            # Exact search; request all scores for stable tie order.
            scores, ids = self.index.search(v, self.index.ntotal)
            dense = [int(i) for s, i in sorted(
                zip(scores[0], ids[0]),
                key=lambda pair: (-float(pair[0]), int(pair[1])))][:m]
        if method == "bm25":
            ranking = lex
        elif method == "dense":
            ranking = dense
        else:
            ranking = rrf([lex, dense])[:m]
        search_sec = perf_counter() - start
        before = [self.chunks[i]["id"] for i in ranking]
        rerank_sec = 0.0
        if method == "rerank":
            start = perf_counter()
            pairs = [(q, self.chunks[i]["text"]) for i in ranking]
            for a, b in pairs:
                check_length(self.reranker.tokenizer, RERANK_MAX_LENGTH,
                             "Reranker input", a, b)
            scores = self.reranker.predict(
                pairs, show_progress_bar=False)
            ranking = [ranking[j] for j in ordered(scores)]
            rerank_sec = perf_counter() - start
        return ([self.chunks[i] for i in ranking[:k]],
                before, search_sec, rerank_sec)

def locate_evidence(case, units):
    # Gold is independent of the chosen chunk size.
    lookup = {(u["source"], u["unit"]): u["text"].split()
              for u in units}
    if bool(case["facts"]) != bool(case["evidence"]):
        raise ValueError("Facts and evidence disagree")
    spans = []
    for e in case["evidence"]:
        words = lookup[(e["source"], e["unit"])]
        quote = e["quote"].split()
        if not quote:
            raise ValueError("Empty evidence quote")
        starts = [i for i in range(len(words) - len(quote) + 1)
                  if words[i:i+len(quote)] == quote]
        if len(starts) != 1:
            raise ValueError(f'Ambiguous/missing quote: {e}')
        spans.append((e["source"], e["unit"], starts[0],
                      starts[0] + len(quote)))
    if len(spans) != len(set(spans)):
        raise ValueError("Duplicate evidence")
    return spans

def retrieval_metrics(chunks, gold):
    if not gold:
        return {"hit": None, "recall": None, "mrr": None,
                "all_evidence": None}
    found = set()
    first = None
    for rank, c in enumerate(chunks, 1):
        hits = {j for j, (s, u, a, b) in enumerate(gold)
                if c["source"] == s and c["unit"] == u
                and c["start"] <= a and b <= c["end"]}
        if hits and first is None:
            first = rank
        found |= hits
    return {"hit": int(bool(found)),
            "recall": len(found) / len(gold),
            "mrr": 0 if first is None else 1 / first,
            "all_evidence": int(len(found) == len(gold))}
