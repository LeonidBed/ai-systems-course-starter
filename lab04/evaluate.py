import argparse
import json
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import GenerationConfig

from src.data import (examples, load_data, messages, parse_label,
                      read_json, save_json, sha)
from src.runtime import (CONFIGS, MAX_INPUT, MAX_NEW, Resources, encode_chat,
                         environment, load_base, model_ref, parameter_counts,
                         seed_all, select_device, sync)

def prompt_ids(tok, labels, row, few):
    ids = encode_chat(tok, messages(labels, row["text"], few), True)
    if len(ids) + MAX_NEW > MAX_INPUT:
        raise ValueError(f"Evaluation input too long: {row['id']}")
    return ids

def generation_settings(tok):
    # Fresh configuration: do not inherit sampling or penalties
    # from the model's generation_config.json.
    eos = tok.eos_token_id
    pad = tok.pad_token_id
    bos = tok.bos_token_id
    if eos is None or pad is None:
        raise ValueError("Tokenizer must define EOS and padding")
    return GenerationConfig(
        do_sample=False, num_beams=1, max_new_tokens=MAX_NEW,
        repetition_penalty=1.0, eos_token_id=eos,
        pad_token_id=pad, bos_token_id=eos if bos is None else bos,
        use_cache=True, return_dict_in_generate=False)

@torch.inference_mode()
def predict(model, tok, ids, device, generation):
    x = torch.tensor([ids], dtype=torch.long, device=device)
    mask = torch.ones_like(x)
    sync(device)
    t0 = time.perf_counter()
    generated = model.generate(
        input_ids=x, attention_mask=mask,
        generation_config=generation)
    sync(device)
    sec = time.perf_counter() - t0
    new = generated[0, len(ids):].cpu().tolist()
    text = tok.decode(new, skip_special_tokens=True)
    return text, sec, len(new)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--config", choices=list(CONFIGS), required=True)
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = ap.parse_args()
    labels, sets, hashes = load_data(args.data)
    ref = model_ref()
    device = select_device(args.device)
    seed_all()
    root = Path(args.run)
    config = args.config
    adapter_sha = None
    if CONFIGS[config]:
        train_dir = root / "train" / config
        train_meta = read_json(train_dir / "metadata.json")
        adapter = train_dir / "adapter"
        adapter_sha = sha(adapter / "adapter_model.safetensors")
        if (train_meta["status"] != "complete" or
                train_meta["model"] != ref or train_meta["data_sha256"] != hashes or
                train_meta["config"] != config or
                train_meta["rank"] != CONFIGS[config] or
                train_meta["adapter_sha256"] != adapter_sha or
                train_meta["adapter_config_sha256"] !=
                sha(adapter / "adapter_config.json")):
            raise ValueError("Adapter does not match this experiment")
    few = examples(labels, sets["train"]) if config == "E2" else []
    rows = sets[args.split]
    out = root / f"eval_{args.split}" / config
    out.mkdir(parents=True, exist_ok=False)
    meta = {"status": "running", "config": config, "split": args.split,
            "model": ref, "data_sha256": hashes,
            "environment": environment(device), "adapter_sha256": adapter_sha,
            "max_input": MAX_INPUT, "max_new_tokens": MAX_NEW,
            "fewshot_ids": [r["id"] for r in few],
            "expected_rows": len(rows), "written_rows": 0}
    save_json(out / "metadata.json", meta)
    try:
        with Resources(device) as res:
            t0 = time.perf_counter()
            tok, model = load_base(ref, device)
            meta["base_parameters"] = parameter_counts(model)["all_parameters"]
            if CONFIGS[config]:
                model = PeftModel.from_pretrained(model, adapter,
                                                  is_trainable=False)
            model.requires_grad_(False)
            model.eval()
            sync(device)
            meta["load_sec"] = time.perf_counter() - t0
            meta["inference_parameters"] = parameter_counts(model)["all_parameters"]
            generation = generation_settings(tok)
            meta["generation_config"] = generation.to_dict()
            # Preflight all inputs before measured generation.
            inputs = [prompt_ids(tok, labels, row, few) for row in rows]
            warm = prompt_ids(tok, labels, sets["train"][0], few)
            predict(model, tok, warm, device, generation)  # excluded from timing
            with (out / "predictions.jsonl").open("w", encoding="utf-8") as f:
                for row, ids in zip(rows, inputs):
                    raw, sec, n_new = predict(model, tok, ids, device, generation)
                    prediction = parse_label(raw, labels)
                    record = {"id": row["id"], "gold": row["label"],
                              "prediction": prediction, "raw": raw,
                              "prompt_tokens": len(ids),
                              "generated_tokens": n_new, "generate_sec": sec}
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    f.flush()
                    meta["written_rows"] += 1
                    print(config, meta["written_rows"], "/", len(rows))
        meta.update(res.metrics())
        if meta["written_rows"] != meta["expected_rows"]:
            raise RuntimeError("Incomplete evaluation")
        meta["status"] = "complete"
    except BaseException as exc:
        meta.update(status="failed", error=str(exc))
        raise
    finally:
        save_json(out / "metadata.json", meta)

if __name__ == "__main__":
    main()
