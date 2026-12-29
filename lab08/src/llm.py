"""A single structured proposal from local Ollama or deterministic offline mock."""

import json
import platform
from dataclasses import dataclass

import httpx


@dataclass
class Response:
    content: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class OllamaBackend:
    def __init__(self, model: str = "qwen2.5:3b", url: str = "http://127.0.0.1:11434", timeout: float = 180):
        self.http = httpx.Client(base_url=url, timeout=timeout)
        self.model = model
        self.options = {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 80}

    def _chat(self, messages: list[dict], schema: dict) -> Response:
        reply = self.http.post("/api/chat", json={"model": self.model, "messages": messages,
                                                   "format": schema, "stream": False, "options": self.options})
        reply.raise_for_status()
        try:
            body = reply.json()
            content = body["message"]["content"]
            if not isinstance(content, str):
                raise ValueError("missing model content")
        except (TypeError, KeyError, ValueError) as exc:
            raise ValueError("invalid Ollama response structure") from exc
        prompt, completion = body.get("prompt_eval_count"), body.get("eval_count")
        prompt = prompt if isinstance(prompt, int) and prompt >= 0 else None
        completion = completion if isinstance(completion, int) and completion >= 0 else None
        return Response(content, prompt, completion)

    def propose(self, messages: list[dict], schema: dict) -> Response:
        return self._chat(messages, schema)

    def warmup(self) -> None:
        schema = {"type": "object", "properties": {"ready": {"type": "string", "enum": ["ready"]}},
                  "required": ["ready"], "additionalProperties": False}
        response = self._chat([{"role": "system", "content": "Return only the requested readiness JSON."},
                               {"role": "user", "content": "Return ready."}], schema)
        if json.loads(response.content) != {"ready": "ready"}:
            raise ValueError("unexpected warmup response")

    def model_info(self) -> dict:
        tags = self.http.get("/api/tags")
        tags.raise_for_status()
        version = self.http.get("/api/version")
        version.raise_for_status()
        matches = [item for item in tags.json().get("models", []) if item.get("name") == self.model]
        if not matches or not matches[0].get("digest"):
            raise ValueError(f"model is unavailable or has no digest: {self.model}")
        return {"name": self.model, "digest": matches[0]["digest"],
                "ollama_version": version.json().get("version"), "options": self.options}

    def runtime_info(self) -> dict:
        try:
            response = self.http.get("/api/ps")
            response.raise_for_status()
            matches = [item for item in response.json().get("models", []) if item.get("name") == self.model]
            if matches:
                size, vram = matches[0].get("size"), matches[0].get("size_vram")
                if isinstance(size, int) and isinstance(vram, int) and size > 0:
                    kind = "CPU" if vram == 0 else ("GPU" if vram >= size else "CPU+GPU")
                    return {"device_type": kind, "device_model": platform.processor() if kind == "CPU" else None}
        except (httpx.HTTPError, ValueError, KeyError):
            pass
        return {"device_type": None, "device_model": None}


class MockBackend:
    model = "mock"
    options = {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 80}

    def propose(self, messages: list[dict], schema: dict) -> Response:
        context = json.loads(messages[-1]["content"])
        text = (context["request"] + " " + (context["detail"] or "")).casefold()
        if "помилк" in text or "збій" in text or "сервер" in text:
            label = "INCIDENT"
        elif "парол" in text or "доступ" in text or "автенти" in text:
            label = "ACCESS"
        elif "як " in text or "інструкц" in text:
            label = "GUIDANCE"
        else:
            label = "CLARIFY"
        return Response(json.dumps({"label": label}))

    def model_info(self) -> dict:
        return {"name": self.model, "digest": "mock-v1", "ollama_version": None, "options": self.options}
