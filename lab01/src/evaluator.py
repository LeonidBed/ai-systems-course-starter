"""Shared deterministic metrics. TODO: adapt normalize() to your variant."""
from statistics import median
from src.schemas import ENUM_FIELDS, OPTIONAL_FIELDS

def normalize(field, value):
    # None, bool and int retain their types; strings may be normalized per field.
    if isinstance(value, str):
        return " ".join(value.strip().split())
    return value

def optional_equal(field, pred, gold):
    a, b = normalize(field, pred), normalize(field, gold)
    return type(a) is type(b) and a == b

def structured_key(pred):
    if pred is None:
        return None
    return tuple(pred[f] for f in ENUM_FIELDS) + tuple(
        normalize(f, pred[f]) for f in OPTIONAL_FIELDS)

def scores(rows):
    """A row contains expected, predicted (dict or None), valid_pass1, latency_sec."""
    n = len(rows)
    if not n:
        raise ValueError("Empty evaluation set")
    acc, f1 = {}, {}
    for field, values in ENUM_FIELDS.items():
        labels = [getattr(v, "value", v) for v in values]
        y = [r["expected"][field] for r in rows]
        p = [r["predicted"][field] if r["predicted"] is not None else None for r in rows]
        acc[field] = sum(a == b for a,b in zip(y,p))/n
        fs = []
        for c in labels:
            tp = sum(a == c and b == c for a,b in zip(y,p))
            fp = sum(a != c and b == c for a,b in zip(y,p))
            fn = sum(a == c and b != c for a,b in zip(y,p))
            fs.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)
        f1[field] = sum(fs)/len(fs)
    opt_matches = null_total = hallucinated = 0
    for r in rows:
        p, g = r["predicted"], r["expected"]
        for field in OPTIONAL_FIELDS:
            if p is not None:
                opt_matches += optional_equal(field,p[field],g[field])
                if g[field] is None:
                    null_total += 1
                    hallucinated += p[field] is not None
    def token_avg(key):
        values = [r[key] for r in rows if r.get(key) is not None]
        return sum(values)/len(values) if values else None
    return {
        "n": n, "svr_pass1": sum(r["valid_pass1"] for r in rows)/n,
        "svr_final": sum(r["predicted"] is not None for r in rows)/n,
        "accuracy": sum(acc.values())/len(acc), "macro_f1": sum(f1.values())/len(f1),
        "acc_field1": list(acc.values())[0], "acc_field2": list(acc.values())[1],
        "f1_field1": list(f1.values())[0], "f1_field2": list(f1.values())[1],
        "joint_exact_match": sum(r["predicted"] is not None and all(
            r["predicted"][f] == r["expected"][f] for f in ENUM_FIELDS) for r in rows)/n,
        "optional_field_accuracy": opt_matches/(n*len(OPTIONAL_FIELDS)),
        "hallucination_rate": hallucinated/null_total if null_total else None,
        "hallucination_denominator": null_total,
        "median_latency_sec": median(r["latency_sec"] for r in rows),
        "avg_prompt_tokens": token_avg("prompt_tokens"),
        "avg_completion_tokens": token_avg("completion_tokens"),
        "token_usage_known": sum(r.get("prompt_tokens") is not None and
                                 r.get("completion_tokens") is not None for r in rows),
    }

def unanimity(groups):
    """Every group contains three independent predictions, all must be valid."""
    if not groups:
        return None
    return sum(len(g)==3 and all(p is not None for p in g) and
               len({structured_key(p) for p in g})==1 for g in groups)/len(groups)
