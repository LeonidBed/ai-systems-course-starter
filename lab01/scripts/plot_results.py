"""Run from repository root: python scripts/plot_results.py --split test."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--split",choices=["dev","test"],default="test")
    a=p.parse_args()
    root=Path("results")/a.split
    with (root/"experiments.csv").open(encoding="utf-8") as f: rows=list(csv.DictReader(f))
    target=root/"plots";target.mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(8,4.5))
    for r in rows:
        ax.scatter(float(r["median_latency_sec"]),float(r["macro_f1"]),s=70,label=r["model"])
    ax.set(xlabel="Median client latency (s)",ylabel="Macro-F1",ylim=(-.05,1.05),
           title="Model comparison")
    ax.legend();fig.tight_layout();fig.savefig(target/"quality_latency.png",dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.5))
    fields=["svr_pass1","svr_final","accuracy","macro_f1","optional_field_accuracy"]
    for i,r in enumerate(rows):
        width=.8/len(rows)
        ax.bar([j-.4+width/2+i*width for j in range(len(fields))],
               [float(r[k]) for k in fields],width=width,label=r["model"])
    ax.set_xticks(range(len(fields)),["Valid 1st","Valid final","Accuracy","Macro-F1","Optional acc."])
    ax.set(ylim=(0,1.05),ylabel="Score",title="Quality metrics")
    ax.legend();fig.tight_layout();fig.savefig(target/"metrics.png",dpi=150);plt.close(fig)
if __name__=="__main__": main()
