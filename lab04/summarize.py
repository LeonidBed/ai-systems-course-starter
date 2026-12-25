import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from src.data import INVALID, examples, load_data, read_json

CONFIGS = ["E1", "E2", "E3", "E4"]

def read_predictions(path, truth, labels):
    rows = [json.loads(line) for line in path.read_text(
        encoding="utf-8").splitlines()]
    if len(rows) != len(truth) or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Missing or duplicate predictions: {path}")
    if {r["id"] for r in rows} != set(truth):
        raise ValueError(f"Unexpected ids: {path}")
    for r in rows:
        if r["gold"] != truth[r["id"]] or r["prediction"] not in [
                *labels, INVALID]:
            raise ValueError(f"Invalid prediction: {r['id']}")
        if r["prediction"] != (r["raw"].strip() if
                              r["raw"].strip() in labels else INVALID):
            raise ValueError(f"Prediction/raw mismatch: {r['id']}")
    return rows

def scores(rows, labels):
    y = [r["gold"] for r in rows]
    p = [r["prediction"] for r in rows]
    times = [r["generate_sec"] for r in rows]
    return {"n": len(rows),
            "accuracy": accuracy_score(y, p),
            "macro_f1": f1_score(y, p, labels=list(labels),
                                 average="macro", zero_division=0),
            "valid_rate": mean(x != INVALID for x in p),
            "invalid_count": sum(x == INVALID for x in p),
            "median_sec": median(times),
            "p95_sec": float(np.quantile(times, 0.95)),
            "mean_prompt_tokens": mean(r["prompt_tokens"] for r in rows),
            "mean_generated_tokens": mean(r["generated_tokens"] for r in rows)}

def generation_key(meta):
    cfg = meta.get("generation_config")
    expected = {"do_sample": False, "num_beams": 1,
                "repetition_penalty": 1.0,
                "max_new_tokens": meta["max_new_tokens"],
                "use_cache": True, "return_dict_in_generate": False}
    if not isinstance(cfg, dict) or any(cfg.get(k) != v
                                       for k, v in expected.items()):
        raise ValueError("Missing or incompatible generation configuration")
    if any(not isinstance(cfg.get(k), int) for k in
           ["bos_token_id", "eos_token_id", "pad_token_id"]):
        raise ValueError("Missing special token ids")
    return cfg

def predicted_distribution(rows, labels, config):
    counts = {c: 0 for c in [*labels, INVALID]}
    for row in rows:
        counts[row["prediction"]] += 1
    return [{"config": config, "prediction": c, "count": n,
             "share": n / len(rows)} for c, n in counts.items()]

def hardware_key(env):
    return {k: env[k] for k in ["device", "gpu", "gpu_total_mib",
                                "processor", "cpu_logical", "cpu_threads",
                                "ram_mib", "torch_cuda", "dtype",
                                "versions"]}

def save_fig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    args = ap.parse_args()
    labels, sets, hashes = load_data(args.data)
    truth = {x["id"]: x["label"] for x in sets[args.split]}
    root = Path(args.run)
    summary = root / f"summary_{args.split}"
    summary.mkdir(exist_ok=True)
    table, class_table, distribution = [], [], []
    all_rows, train_meta = {}, {}
    reference = None
    for config in CONFIGS:
        d = root / f"eval_{args.split}" / config
        meta = read_json(d / "metadata.json")
        expected_few = ([x["id"] for x in examples(labels, sets["train"])]
                        if config == "E2" else [])
        if (meta["status"] != "complete" or meta["data_sha256"] != hashes or
                meta["config"] != config or meta["split"] != args.split or
                meta["expected_rows"] != len(truth) or
                meta["written_rows"] != len(truth) or
                meta["fewshot_ids"] != expected_few):
            raise ValueError(f"Incomplete/mismatched evaluation: {config}")
        key = (meta["model"], hardware_key(meta["environment"]),
               meta["base_parameters"], meta["max_input"],
               meta["max_new_tokens"], generation_key(meta),
               meta["environment"]["code_sha256"])
        if reference is None:
            reference = key
        elif key != reference:
            raise ValueError("Inference settings or hardware differ")
        rows = read_predictions(d / "predictions.jsonl", truth, labels)
        all_rows[config] = rows
        distribution.extend(predicted_distribution(rows, labels, config))
        precision, recall, f1, support = precision_recall_fscore_support(
            [r["gold"] for r in rows], [r["prediction"] for r in rows],
            labels=list(labels), zero_division=0)
        class_table.extend(
            {"config": config, "label": c, "precision": float(p),
             "recall": float(r), "f1": float(f), "support": int(n)}
            for c, p, r, f, n in zip(labels, precision, recall, f1, support))
        record = {"config": config, **scores(rows, labels),
                  "base_parameters": meta["base_parameters"],
                  "inference_parameters": meta["inference_parameters"],
                  "load_sec": meta["load_sec"],
                  "eval_peak_rss_mib": meta["peak_rss_mib"],
                  "eval_peak_cuda_allocated_mib": meta["peak_cuda_allocated_mib"],
                  "eval_peak_cuda_reserved_mib": meta["peak_cuda_reserved_mib"],
                  "adapter_parameters": 0, "trainable_pct_of_total": None,
                  "optimizer_steps": None, "train_sec": None, "dev_sec": None,
                  "train_peak_rss_mib": None,
                  "train_peak_cuda_allocated_mib": None,
                  "train_peak_cuda_reserved_mib": None,
                  "adapter_weights_bytes": 0}
        if config in ("E3", "E4"):
            t = read_json(root / "train" / config / "metadata.json")
            if (t["status"] != "complete" or t["data_sha256"] != hashes or
                    t["model"] != meta["model"] or t["config"] != config or
                    t["adapter_sha256"] != meta["adapter_sha256"] or
                    t["rank"] != (4 if config == "E3" else 8) or
                    t["base_parameters"] != meta["base_parameters"]):
                raise ValueError(f"Training metadata mismatch: {config}")
            train_meta[config] = t
            record.update(
                adapter_parameters=t["trainable_parameters"],
                trainable_pct_of_total=100 * t["trainable_parameters"] /
                t["all_parameters"],
                optimizer_steps=t["optimizer_steps"], train_sec=t["train_sec"],
                dev_sec=t["dev_sec"], train_peak_rss_mib=t["peak_rss_mib"],
                train_peak_cuda_allocated_mib=t["peak_cuda_allocated_mib"],
                train_peak_cuda_reserved_mib=t["peak_cuda_reserved_mib"],
                adapter_weights_bytes=t["adapter_weights_bytes"])
        elif meta["adapter_sha256"] is not None:
            raise ValueError("Unexpected adapter for base model")
        table.append(record)
    a, b = train_meta["E3"], train_meta["E4"]
    for k in ["epochs", "batch", "lr", "dropout", "targets", "bias",
              "max_input", "optimizer_steps"]:
        if a[k] != b[k]:
            raise ValueError(f"Training differs in {k}")
    if (hardware_key(a["environment"]) != hardware_key(b["environment"]) or
            a["environment"]["code_sha256"] != b["environment"]["code_sha256"] or
            a["alpha"] != 2*a["rank"] or b["alpha"] != 2*b["rank"]):
        raise ValueError("Incomparable training runs")
    with (summary / "experiments.csv").open(
            "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    with (summary / "per_class.csv").open(
            "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(class_table[0]))
        w.writeheader()
        w.writerows(class_table)
    with (summary / "prediction_distribution.csv").open(
            "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(distribution[0]))
        w.writeheader()
        w.writerows(distribution)
    # Quality and latency on the entire evaluation split.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    pos = np.arange(4)
    for j, metric in enumerate(["accuracy", "macro_f1", "valid_rate"]):
        axes[0].bar(pos + (j-1)*0.25, [r[metric] for r in table],
                    width=0.24, label=metric)
    axes[0].set_xticks(pos, CONFIGS)
    axes[0].set_ylim(0, 1.05)
    axes[0].legend()
    axes[1].bar(CONFIGS, [r["median_sec"] for r in table])
    axes[1].set_ylabel("Median generation time (s)")
    save_fig(fig, summary / "quality_time.png")
    # Rectangular confusion matrices: invalid is a prediction, not gold.
    codes = list(labels)
    cols = codes + [INVALID]
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, config in zip(axes.flat, CONFIGS):
        mat = np.zeros((len(codes), len(cols)), dtype=int)
        for r in all_rows[config]:
            mat[codes.index(r["gold"]), cols.index(r["prediction"])] += 1
        ax.imshow(mat, cmap="Blues", vmin=0)
        ax.set_xticks(range(len(cols)), codes + ["Invalid"])
        ax.set_yticks(range(len(codes)), codes)
        ax.set_xlabel("Prediction")
        ax.set_ylabel("Gold")
        ax.set_title(config)
        for i in range(len(codes)):
            for j in range(len(cols)):
                ax.text(j, i, str(mat[i, j]), ha="center", va="center",
                        color="white" if mat[i,j] > mat.max()/2 else "black")
    save_fig(fig, summary / "confusion.png")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, config in zip(axes, ["E3", "E4"]):
        with (root / "train" / config / "loss.csv").open(
                encoding="utf-8", newline="") as f:
            loss = list(csv.DictReader(f))
        if len(loss) != train_meta[config]["epochs"]:
            raise ValueError("Incomplete loss log")
        for key in ["train_loss", "dev_loss"]:
            ax.plot([int(r["epoch"]) for r in loss],
                    [float(r[key]) for r in loss], marker="o", label=key)
        ax.set_title(config)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Target-token loss")
        ax.legend()
    save_fig(fig, summary / "loss.png")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    adapters = table[2:]
    axes[0].bar(["E3", "E4"], [r["adapter_parameters"] for r in adapters])
    axes[0].set_ylabel("Trainable parameters")
    axes[1].bar(["E3", "E4"], [r["train_sec"] for r in adapters])
    axes[1].set_ylabel("Training time (s)")
    save_fig(fig, summary / "training_resources.png")
    for r in table:
        print(r["config"], f'F1={r["macro_f1"]:.3f}',
              f'valid={r["valid_rate"]:.3f}')

if __name__ == "__main__":
    main()
