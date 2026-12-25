import argparse
import csv
import time
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader

from src.data import load_data, messages, save_json, sha
from src.runtime import (CONFIGS, MAX_INPUT, SEED, Resources, encode_chat,
                         environment, load_base, model_ref,
                         parameter_counts, seed_all, select_device, sync)

def encode_example(tok, labels, row):
    chat = messages(labels, row["text"])
    prefix = encode_chat(tok, chat, True)
    full = encode_chat(tok, chat + [
        {"role": "assistant", "content": row["label"]}], False)
    start = len(prefix)
    if full[:start] != prefix:
        raise ValueError(f"Chat template mismatch: {row['id']}")
    try:
        end = full.index(tok.eos_token_id, start)
    except ValueError as exc:
        raise ValueError(f"Missing assistant EOS: {row['id']}") from exc
    if tok.decode(full[start:end], skip_special_tokens=True).strip() != row["label"]:
        raise ValueError(f"Unexpected target tokens: {row['id']}")
    ids = full[:end + 1]  # omit template whitespace after assistant EOS
    if len(ids) > MAX_INPUT:
        raise ValueError(f"Training input too long: {row['id']}")
    return {"input_ids": ids, "labels": [-100] * start + ids[start:]}

def collate(rows, pad_id):
    size = max(len(x["input_ids"]) for x in rows)
    ids, mask, labels = [], [], []
    for row in rows:
        n = size - len(row["input_ids"])
        ids.append(row["input_ids"] + [pad_id] * n)
        mask.append([1] * len(row["input_ids"]) + [0] * n)
        labels.append(row["labels"] + [-100] * n)
    return {"input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long)}

def epoch_loop(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    numerator = denominator = 0
    sync(device)
    t0 = time.perf_counter()
    with torch.set_grad_enabled(training):
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            if training:
                optimizer.zero_grad(set_to_none=True)
            loss = model(**batch, use_cache=False).loss
            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite loss")
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    (p for p in model.parameters() if p.requires_grad), 1.0)
                optimizer.step()
            count = int((batch["labels"][:, 1:] != -100).sum().item())
            numerator += loss.item() * count
            denominator += count
    sync(device)
    return numerator / denominator, time.perf_counter() - t0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--config", choices=["E3", "E4"], required=True)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=2)
    args = ap.parse_args()
    if args.epochs < 1 or args.batch < 1:
        raise ValueError("Positive epochs and batch required")
    labels, sets, hashes = load_data(args.data)
    ref = model_ref()
    device = select_device(args.device)
    rank = CONFIGS[args.config]
    seed_all()
    out = Path(args.run) / "train" / args.config
    out.mkdir(parents=True, exist_ok=False)
    meta = {"status": "running", "config": args.config, "model": ref,
            "data_sha256": hashes, "environment": environment(device),
            "rank": rank, "alpha": 2 * rank, "dropout": 0.05,
            "targets": ["q_proj", "v_proj"], "bias": "none",
            "epochs": args.epochs, "batch": args.batch, "lr": 2e-4,
            "max_input": MAX_INPUT, "n_train": len(sets["train"]),
            "n_dev": len(sets["dev"])}
    save_json(out / "metadata.json", meta)
    try:
        with Resources(device) as res:
            t0 = time.perf_counter()
            tok, base = load_base(ref, device)
            sync(device)
            meta["load_sec"] = time.perf_counter() - t0
            meta["base_parameters"] = parameter_counts(base)["all_parameters"]
            peft_cfg = LoraConfig(task_type=TaskType.CAUSAL_LM,
                                  r=rank, lora_alpha=2 * rank,
                                  lora_dropout=0.05, bias="none",
                                  target_modules=["q_proj", "v_proj"])
            model = get_peft_model(base, peft_cfg)
            meta.update(parameter_counts(model))
            if not 0 < meta["trainable_parameters"] < meta["base_parameters"]:
                raise RuntimeError("Unexpected trainable parameter count")
            train = [encode_example(tok, labels, x) for x in sets["train"]]
            dev = [encode_example(tok, labels, x) for x in sets["dev"]]
            pad = lambda rows: collate(rows, tok.pad_token_id)
            train_loader = DataLoader(train, batch_size=args.batch,
                                      shuffle=True, collate_fn=pad,
                                      generator=torch.Generator().manual_seed(SEED))
            dev_loader = DataLoader(dev, batch_size=args.batch,
                                    shuffle=False, collate_fn=pad)
            optimizer = torch.optim.AdamW(
                [p for p in model.parameters() if p.requires_grad],
                lr=meta["lr"])
            meta["steps_per_epoch"] = len(train_loader)
            train_s = dev_s = 0.0
            with (out / "loss.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["epoch", "train_loss", "dev_loss",
                            "train_sec", "dev_sec"])
                for e in range(1, args.epochs + 1):
                    tr, ts = epoch_loop(model, train_loader, device, optimizer)
                    va, vs = epoch_loop(model, dev_loader, device)
                    train_s += ts
                    dev_s += vs
                    w.writerow([e, tr, va, ts, vs])
                    f.flush()
                    print(f"Epoch {e}: train={tr:.4f}, dev={va:.4f}, "
                          f"train time={ts:.1f}s")
            # The last epoch is retained for both ranks.
            model.save_pretrained(out / "adapter", safe_serialization=True)
            weights = out / "adapter" / "adapter_model.safetensors"
            meta.update(train_sec=train_s, dev_sec=dev_s,
                        adapter_weights_bytes=weights.stat().st_size,
                        adapter_sha256=sha(weights),
                        adapter_config_sha256=sha(out / "adapter" /
                                                  "adapter_config.json"),
                        optimizer_steps=args.epochs * len(train_loader))
        meta.update(res.metrics())
        meta["status"] = "complete"
    except BaseException as exc:
        meta.update(status="failed", error=str(exc))
        raise
    finally:
        save_json(out / "metadata.json", meta)

if __name__ == "__main__":
    main()
