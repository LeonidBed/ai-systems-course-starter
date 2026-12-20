"""Run from the repository root. Final results and dev results are separate."""
import argparse
import csv
import json
import os
from pathlib import Path
from datetime import datetime, timezone
import time
import uuid
from urllib.parse import urlsplit
from dotenv import load_dotenv
from pydantic import ValidationError
from src.schemas import Response, ENUM_FIELDS, OPTIONAL_FIELDS
from src.prompts import SYSTEM_PROMPT, PROMPT_VERSION, user_prompt
from src.baseline import predict
from src.client import ModelConfig, UnifiedLLMClient
from src.evaluator import scores, unanimity
from src.metadata import hardware, digest

def read_dataset(path):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(rows,list) or not rows:
        raise ValueError(f"Expected non-empty array in {path}")
    ids = set()
    for r in rows:
        if not isinstance(r["id"],str) or r["id"] in ids or not r["input_text"].strip():
            raise ValueError(f"Invalid/duplicate id or empty input: {r.get('id')}")
        ids.add(r["id"])
        if set(r["expected"]) != set(ENUM_FIELDS)|set(OPTIONAL_FIELDS):
            raise ValueError(f"Wrong expected fields: {r['id']}")
        Response.model_validate_json(json.dumps({**r["expected"],
            "summary":"Службовий текст для перевірки схеми."},ensure_ascii=False))
    return rows

def config(label):
    prefix = "MODEL_"+label
    model = os.getenv(prefix)
    url = os.getenv(prefix+"_BASE_URL","http://localhost:11434/v1")
    if not model:
        raise ValueError("Set "+prefix+" in .env")
    return ModelConfig(label,model,url,os.getenv(prefix+"_API_KEY","ollama"),
        os.getenv(prefix+"_MODE","prompt"),float(os.getenv("TEMPERATURE","0")),
        int(os.getenv("MAX_TOKENS","512")),float(os.getenv("TIMEOUT_SEC","180")),
        int(os.environ["SEED"]) if os.getenv("SEED") else None)

def write_json(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

def select_stability_cases(rows, final=False):
    cases=[r for r in rows if r.get("source")=="student" and
           r.get("difficulty")=="edge_case"]
    if final and len(cases)!=5:
        raise SystemExit(
            f"Final stability protocol requires exactly 5 student edge_case cases; found {len(cases)}.")
    return cases

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--split",choices=["dev","test"],default="dev")
    ap.add_argument("--baseline-only",action="store_true")
    ap.add_argument("--allow-incomplete",action="store_true",
                    help="For debugging only: run incomplete test dataset.")
    args=ap.parse_args()
    load_dotenv()
    dev_path=Path("data/dev_dataset.json")
    test_path=Path("data/test_dataset.json")
    path=dev_path if args.split=="dev" else test_path
    data=read_dataset(path)
    dev=read_dataset(dev_path)
    if args.split=="test" and not args.allow_incomplete:
        if len(data)!=20 or len(dev)!=5 or len([r for r in data if r.get("source")=="student"])!=5:
            raise SystemExit("Final test requires 5 dev and 20 test cases (including exactly 5 student cases).")
        if set(r["id"] for r in data)&set(r["id"] for r in dev) or set(r["input_text"] for r in data)&set(r["input_text"] for r in dev):
            raise SystemExit("dev/test IDs and exact texts must not overlap")
    edge=select_stability_cases(data,final=not args.allow_incomplete) if args.split=="test" else []
    if args.split=="test":
        print("Stability case IDs: " + (", ".join(r["id"] for r in edge) or "none"),flush=True)
    out=Path("results")/args.split
    out.mkdir(parents=True,exist_ok=True)
    run_id=uuid.uuid4().hex[:12]
    cfgs=[] if args.baseline_only else [config("A"),config("B")]
    if cfgs and (cfgs[0].model,cfgs[0].base_url)==(cfgs[1].model,cfgs[1].base_url):
        raise SystemExit("Choose two different models.")
    if cfgs and args.split=="test" and any(c.temperature!=0 for c in cfgs):
        raise SystemExit("Final stability protocol requires TEMPERATURE=0.")
    metadata={"status":"running","run_id":run_id,"timestamp":datetime.now(timezone.utc).isoformat(),
        "split":args.split,"incomplete_debug":args.allow_incomplete,"prompt_version":PROMPT_VERSION,
        "enum_fields":list(ENUM_FIELDS),"optional_fields":list(OPTIONAL_FIELDS),
        "stability_ids":[r["id"] for r in edge],"dataset_sha256":digest(path),
        "source_sha256":{p.name:digest(p) for p in sorted(Path("src").glob("*.py"))},
        "models":[{"label":c.label,"model_id":c.model,"endpoint_host":urlsplit(c.base_url).hostname,
            "mode":c.mode,"temperature":c.temperature,
            "max_tokens":c.max_tokens,"timeout_sec":c.timeout,"seed":c.seed} for c in cfgs],
        **hardware()}
    if args.split=="test" and not args.allow_incomplete:
        metadata["stability_source"]="student"
    write_json(out/"run_metadata.json",metadata)
    for old in (out/"experiments.csv",out/"plots/metrics.png",out/"plots/quality_latency.png"):
        old.unlink(missing_ok=True)
    all_scores=[]
    with (out/"traces.jsonl").open("w",encoding="utf-8") as log, \
         (out/"predictions.jsonl").open("w",encoding="utf-8") as predictions:
        def emit(file,row):
            file.write(json.dumps(row,ensure_ascii=False)+"\n")
            file.flush()
        def llm_call(c,client,case,phase,repeat=0):
            res=client.call_structured(SYSTEM_PROMPT,user_prompt(case["input_text"]),Response)
            for a in res.attempts:
                emit(log,{"run_id":run_id,"model":c.label,"model_id":c.model,"phase":phase,
                          "id":case["id"],"repeat":repeat,**a})
            row={"run_id":run_id,"model":c.label,"id":case["id"],"phase":phase,"repeat":repeat,
                  "expected":case["expected"],"predicted":res.parsed,"valid_pass1":res.valid_pass1,
                  "latency_sec":res.latency_sec,"api_error":res.attempts[-1].get("api_error"),"prompt_tokens":res.prompt_tokens,
                  "completion_tokens":res.completion_tokens}
            emit(predictions,row)
            return row
        baseline=[]
        for case in data:
            start=time.perf_counter()
            try:
                parsed=Response.model_validate_json(json.dumps(predict(case["input_text"]),
                       ensure_ascii=False)).model_dump(mode="json")
            except (ValidationError,TypeError,ValueError) as exc:
                parsed=None
                emit(log,{"run_id":run_id,"model":"baseline","phase":"evaluation",
                          "id":case["id"],"validation_error":str(exc)})
            row={"run_id":run_id,"model":"baseline","phase":"evaluation","id":case["id"],
                 "expected":case["expected"],"predicted":parsed,"valid_pass1":parsed is not None,
                 "latency_sec":time.perf_counter()-start,"prompt_tokens":None,"completion_tokens":None}
            baseline.append(row);emit(predictions,row)
        all_scores.append({"model":"baseline","model_id":"rules","mode":"rules",**scores(baseline),
                           "stability":None})
        for c in cfgs:
            print(f"Warm-up {c.label}: {c.model}",flush=True)
            client=UnifiedLLMClient(c)
            warm=llm_call(c,client,dev[0],"warmup")
            if warm["api_error"]:
                metadata["status"]="failed_warmup"
                write_json(out/"run_metadata.json",metadata)
                raise SystemExit(f"Model {c.label} API unavailable or incompatible. Check .env and traces.jsonl.")
            if warm["predicted"] is None:
                print("Warning: warm-up invalid; see traces.jsonl. Continuing evaluation.",flush=True)
            rows=[]
            for i,case in enumerate(data,1):
                print(f"{c.label}: {i}/{len(data)}",flush=True)
                rows.append(llm_call(c,client,case,"evaluation"))
            groups=[]
            for case in edge:
                groups.append([llm_call(c,client,case,"stability",j)["predicted"] for j in range(1,4)])
            all_scores.append({"model":c.label,"model_id":c.model,"mode":c.mode,**scores(rows),
                               "stability":unanimity(groups)})
    with (out/"experiments.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(all_scores[0]))
        writer.writeheader();writer.writerows(all_scores)
    metadata["status"]="complete"
    write_json(out/"run_metadata.json",metadata)
    print(f"Results: {out}")
if __name__=="__main__":
    main()
