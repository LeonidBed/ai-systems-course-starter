import csv
from pathlib import Path
import matplotlib.pyplot as plt

root = Path("results/test")
with (root / "experiments.csv").open(encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
names = [r["workflow"] for r in rows]

for key, label, filename in [
    ("macro_f1", "Macro-F1", "quality.png"),
    ("median_latency_sec", "Median latency (s)", "latency.png")
]:
    values = [
        (float(r[key]) if r.get(key) not in (None, "", "None")
         else None)
        for r in rows
    ]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, value in enumerate(values):
        if value is not None:
            ax.bar(i, value, color="C0")
        else:
            ax.text(i, 0, "N/A", ha="center", va="bottom")
    ax.set_xticks(range(len(names)), names)
    if key == "macro_f1":
        ax.set_ylim(0, 1)
    ax.set_ylabel(label)
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(root / filename, dpi=150)
    plt.close(fig)
