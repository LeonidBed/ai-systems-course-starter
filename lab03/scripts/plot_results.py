import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["demo", "dev", "test"],
                    default="test")
    out = Path("results") / ap.parse_args().split
    with (out / "experiments.csv").open(
            encoding="utf-8-sig", newline="") as f:
        rows = {r["config"]: r for r in csv.DictReader(f)}
    meta = json.loads((out / "run_metadata.json").read_text(
        encoding="utf-8"))
    dest = out / "figures"
    dest.mkdir(exist_ok=True)

    def values(names, key):
        return [float(rows[n][key]) if rows[n][key] else float("nan")
                for n in names]

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(dest / name, dpi=160)
        plt.close(fig)

    rag = ["E1-bm25", "E1-dense", "E1-hybrid", "E1-rerank"]
    labels = ["BM25", "Dense", "Hybrid", "Rerank"]
    metrics = ["hit", "recall", "mrr", "all_evidence"]
    fig, ax = plt.subplots(figsize=(8, 4))
    for j, key in enumerate(metrics):
        x = [i + (j - 1.5) * .18 for i in range(len(rag))]
        ax.bar(x, values(rag, key), width=.18, label=key)
    ax.set_xticks(range(len(rag)), labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Retrieval score")
    ax.legend()
    save(fig, "e1_retrieval.png")

    names = ["E1-base", *rag]
    ticks = ["Base", *labels]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, label in zip(
            axes, ["correct", "median_total_sec"],
            ["Answer correctness", "Median time (s)"]):
        ax.bar(range(len(names)), values(names, key))
        ax.set_xticks(range(len(names)), ticks, rotation=20)
        ax.set_ylabel(label)
    axes[0].set_ylim(0, 1.05)
    save(fig, "e1_answers_time.png")

    if any(n.startswith("E2-") for n in rows):
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        configs = meta["configs"]
        e2 = sorted((c for c in configs if c[0].startswith("E2-")
                     or c[0] == "E1-rerank"), key=lambda c: c[2])
        e3 = sorted((c for c in configs if c[0].startswith("E3-")
                     or c[0] == "E1-rerank"), key=lambda c: c[3])
        series = [
            ([c[0] for c in e2], [c[2] for c in e2], "Chunk size (words)"),
            ([c[0] for c in e3], [c[3] for c in e3], "Top-K"),
        ]
        for ax, (names, x, label) in zip(axes, series):
            for key in ("recall", "correct"):
                ax.plot(x, values(names, key), marker="o", label=key)
            ax.set_xticks(x)
            ax.set_ylim(0, 1.05)
            ax.set_xlabel(label)
            ax.set_ylabel("Score")
            ax.legend()
        save(fig, "e2_e3_parameters.png")

if __name__ == "__main__":
    main()
