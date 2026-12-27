"""Ollama JSON responses and a deterministic offline backend."""

from __future__ import annotations

import json
import platform
from dataclasses import dataclass

from .workflow import keyword_route


@dataclass
class Response:
    content: object
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class OllamaBackend:
    def __init__(self, model: str = "qwen2.5:3b", url: str = "http://127.0.0.1:11434", timeout: float = 180):
        import httpx

        self.http = httpx.Client(base_url=url, timeout=timeout)
        self.model = model
        self.options = {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 80}

    def generate(self, messages: list[dict], schema: dict) -> Response:
        reply = self.http.post("/api/chat", json={
            "model": self.model, "messages": messages, "format": schema,
            "stream": False, "options": self.options,
        })
        reply.raise_for_status()
        body = reply.json()
        return Response(
            body["message"]["content"],
            body.get("prompt_eval_count"), body.get("eval_count"),
        )

    def model_info(self) -> dict:
        tags = self.http.get("/api/tags")
        tags.raise_for_status()
        version = self.http.get("/api/version")
        version.raise_for_status()
        matching = [item for item in tags.json().get("models", []) if item.get("name") == self.model]
        return {"model": self.model, "digest": matching[0].get("digest") if matching else None,
                "ollama_version": version.json().get("version"), "options": self.options}

    def warmup(self) -> None:
        """One neutral request with the same model/options, outside measured tasks."""
        schema = {"type": "object", "properties": {
            "ready": {"type": "string", "enum": ["ready"]}},
            "required": ["ready"], "additionalProperties": False}
        answer = self.generate([
            {"role": "system", "content": "Return the requested JSON readiness signal only."},
            {"role": "user", "content": "Return ready."},
        ], schema)
        try:
            if json.loads(answer.content) != {"ready": "ready"}:
                raise ValueError("unexpected readiness response")
        except (TypeError, ValueError) as exc:
            raise ValueError("invalid Ollama warmup response") from exc

    def runtime_info(self) -> dict:
        """Report device only when Ollama exposes enough information to infer it."""
        try:
            reply = self.http.get("/api/ps")
            reply.raise_for_status()
            models = [item for item in reply.json().get("models", []) if item.get("name") == self.model]
            if models:
                item = models[0]
                size = item.get("size")
                vram = item.get("size_vram")
                if isinstance(vram, int) and isinstance(size, int) and size > 0:
                    kind = "CPU" if vram == 0 else ("GPU" if vram >= size else "CPU+GPU")
                    return {"device_type": kind,
                            "device_model": (platform.processor() or None) if kind == "CPU" else None}
        except Exception:
            pass
        return {"device_type": None, "device_model": None}


class MockBackend:
    """Responds to prompts, without reading oracle rows or replacing orchestration."""

    model = "mock"
    options = {"temperature": 0, "seed": 42}

    def __init__(self, categories: list[dict]):
        self.categories = categories

    def generate(self, messages: list[dict], schema: dict) -> Response:
        context = json.loads(messages[-1]["content"])
        categories = self.categories
        can_inspect = "oneOf" in schema
        detail = context.get("observed_detail")
        if can_inspect and context["detail_available"] and keyword_route(context["request"], None, categories) == "CLARIFY":
            obj = {"kind": "inspect"}
        else:
            label = keyword_route(context["request"], detail, categories)
            if context.get("role") == "reviewer" and label == "CLARIFY" and not detail and context.get("performer_label"):
                label = context["performer_label"]
            obj = {"kind": "decide", "label": label}
        return Response(json.dumps(obj, ensure_ascii=False), 12, 5)

    def model_info(self) -> dict:
        return {"model": "mock", "digest": None, "ollama_version": None, "options": self.options}
