"""FastAPI service with strict input validation, bounded cache and safe logs."""

import json
import platform
import re
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictStr, ValidationError, field_validator

from .cache import LRUCache, cache_key
from .classifier import (PROMPT_SHA256, SCHEMA_VERSION, WARMUP_REQUEST, inference_hash,
                         messages_for_request, parse_label, response_schema)
from .data import load_rubric, write_json
from .llm import MockBackend, OllamaBackend
from .monitoring import Monitor

REQUEST_ID = re.compile(r"[A-Za-z0-9_-]{1,40}\Z")


class RouteInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request: StrictStr = Field(min_length=1, max_length=600)
    detail: StrictStr | None = Field(default=None, max_length=600)

    @field_validator("request", "detail")
    @classmethod
    def nonblank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("blank text is not allowed")
        return value


def create_app(data_dir: Path, mode: str, backend_name: str, out_dir: Path, *, model: str = "qwen2.5:3b",
               warmup: bool = False, backend=None, cache_capacity: int = 32) -> FastAPI:
    if mode not in {"E1", "E2"} or backend_name not in {"mock", "ollama"}:
        raise ValueError("mode must be E1/E2 and backend must be mock/ollama")
    if warmup and backend_name != "ollama":
        raise ValueError("--warmup applies only to Ollama")
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(f"server output already exists: {out_dir}")
    rubric, rubric_hash = load_rubric(data_dir)  # The server never reads cases, oracle or workload.
    backend = backend or (MockBackend() if backend_name == "mock" else OllamaBackend(model))
    model_info = backend.model_info()
    digest = model_info["digest"]
    if backend_name == "ollama" and not digest:
        raise ValueError("Ollama model digest is required")
    config_hash = inference_hash(rubric_hash, model_info)
    service_id = uuid.uuid4().hex
    out_dir.mkdir(parents=True)
    warmup_info = {"requested": warmup, "status": "not_requested", "elapsed_s": None, "error": None}
    metadata = {"service_id": service_id, "mode": mode, "backend": backend_name,
                "model": model_info["name"], "digest": digest, "options": model_info["options"],
                "rubric_sha256": rubric_hash, "inference_sha256": config_hash,
                "prompt_sha256": PROMPT_SHA256, "schema_version": SCHEMA_VERSION,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "python": sys.version.split()[0], "platform": platform.platform(),
                "device": backend.runtime_info() if backend_name == "ollama" else
                          {"device_type": None, "device_model": None}, "warmup": warmup_info,
                "status": "initializing"}
    if warmup:
        started = time.perf_counter()
        try:
            codes = [row["code"] for row in rubric["labels"]]
            response = backend.warmup(messages_for_request(rubric, WARMUP_REQUEST, None), response_schema(codes))
            parse_label(response.content, codes)
            warmup_info["status"] = "ok"
        except Exception as exc:
            warmup_info.update(status="failed", error=type(exc).__name__)
            metadata["status"] = "warmup_failed"
            raise RuntimeError("Ollama warmup failed; measured service not started") from exc
        finally:
            warmup_info["elapsed_s"] = time.perf_counter() - started
            if warmup_info["status"] == "ok":
                metadata["device"] = backend.runtime_info()
            write_json(out_dir / "server_metadata.json", metadata)
    metadata["status"] = "ready"
    write_json(out_dir / "server_metadata.json", metadata)
    (out_dir / "server_events.jsonl").touch(exist_ok=False)
    cache = LRUCache(cache_capacity) if mode == "E2" else None
    monitor = Monitor(out_dir / "server_events.jsonl", service_id, mode, cache)
    app = FastAPI(title="Lab08 local routing service", docs_url=None, redoc_url=None)
    app.state.monitor = monitor
    app.state.metadata = metadata
    app.state.cache = cache

    @app.get("/health")
    def health():
        return {"ready": True, "status": "ready", "service_id": service_id, "mode": mode,
                "backend": backend_name, "model": model_info["name"], "digest": digest,
                "rubric_sha256": rubric_hash, "inference_sha256": config_hash}

    @app.get("/metrics")
    def metrics():
        return monitor.snapshot()

    @app.post("/route")
    async def route(request: Request):
        started = time.perf_counter()
        supplied_id = request.headers.get("X-Request-ID")
        request_id = supplied_id if supplied_id is not None else uuid.uuid4().hex
        event = {"request_id": request_id if REQUEST_ID.fullmatch(request_id) else None,
                 "http_status": 500, "latency_s": None, "source": None, "label": None,
                 "error_code": None, "llm_calls": 0, "mock_calls": 0,
                 "prompt_tokens": None, "completion_tokens": None,
                 "cache_lookup": False, "cache_hit": False}
        status, payload = 500, {"request_id": event["request_id"], "error": {"code": "internal_error"}}
        try:
            if event["request_id"] is None:
                status, payload = 422, {"request_id": None, "error": {"code": "invalid_request"}}
                event["error_code"] = "invalid_request"
            else:
                try:
                    body = await request.json()
                    values = RouteInput.model_validate(body)
                except (ValueError, ValidationError, json.JSONDecodeError):
                    status, payload = 422, {"request_id": request_id, "error": {"code": "invalid_request"}}
                    event["error_code"] = "invalid_request"
                else:
                    key = cache_key(values.request, values.detail, config_hash)
                    label = None
                    if cache is not None:
                        event["cache_lookup"] = True
                        label = cache.get(key)
                    if label is not None:
                        event["cache_hit"] = True
                        event["source"] = "cache"
                        event["prompt_tokens"] = 0
                        event["completion_tokens"] = 0
                    else:
                        event["llm_calls" if backend_name == "ollama" else "mock_calls"] = 1
                        response = backend.propose(messages_for_request(rubric, values.request, values.detail),
                                                   response_schema([row["code"] for row in rubric["labels"]]))
                        event["prompt_tokens"], event["completion_tokens"] = response.prompt_tokens, response.completion_tokens
                        label = parse_label(response.content, [row["code"] for row in rubric["labels"]])
                        if cache is not None:
                            cache.put(key, label)
                        event["source"] = "llm" if backend_name == "ollama" else "mock"
                    event["label"] = label
                    status, payload = 200, {"request_id": request_id, "label": label, "source": event["source"]}
        except (httpx.TimeoutException, TimeoutError):
            status, event["error_code"] = 504, "model_timeout"
        except (httpx.RequestError, httpx.HTTPStatusError, ConnectionError):
            status, event["error_code"] = 503, "model_unavailable"
        except ValueError:
            status, event["error_code"] = 502, "invalid_model_response"
        except Exception:
            status, event["error_code"] = 500, "internal_error"
        if status != 200 and status != 422:
            payload = {"request_id": event["request_id"], "error": {"code": event["error_code"]}}
        event["http_status"] = status
        event["latency_s"] = time.perf_counter() - started
        monitor.record(event)
        return JSONResponse(status_code=status, content=payload,
                            headers={"X-Request-ID": event["request_id"] or ""})

    return app
