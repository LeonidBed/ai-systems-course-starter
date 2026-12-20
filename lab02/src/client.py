"""Minimal OpenAI-compatible HTTP client; no vendor SDK or hidden retries."""
from dataclasses import dataclass
import json
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
from pydantic import ValidationError

@dataclass
class ModelConfig:
    label: str
    model: str
    base_url: str
    api_key: str
    mode: str = "prompt"
    temperature: float = 0.0
    max_tokens: int = 512
    timeout: float = 180
    seed: int | None = None

@dataclass
class InferenceResult:
    parsed: dict | None
    valid_pass1: bool
    latency_sec: float
    prompt_tokens: int | None
    completion_tokens: int | None
    attempts: list

class UnifiedLLMClient:
    def __init__(self, config: ModelConfig, transport=None):
        if config.mode not in ("prompt", "json_schema"):
            raise ValueError("MODE must be prompt or json_schema")
        self.config = config
        self.transport = transport or self._request

    def _request(self, payload):
        c = self.config
        req = Request(c.base_url.rstrip("/")+"/chat/completions",
                      data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                      headers={"Content-Type":"application/json",
                               "Authorization":"Bearer "+c.api_key},
                      method="POST")
        with urlopen(req, timeout=c.timeout) as response:
            return json.load(response)

    def call_structured(self, system_prompt, user_prompt, response_schema, max_retries=1):
        c = self.config
        schema = response_schema.model_json_schema()
        msgs = [{"role":"system","content":system_prompt+"\nJSON schema:\n"+
                 json.dumps(schema, ensure_ascii=False)},
                {"role":"user","content":user_prompt}]
        rows, parsed, valid_first = [], None, False
        for i in range(1, max_retries+2):
            payload = {"model":c.model,"messages":list(msgs),"temperature":c.temperature,
                       "max_tokens":c.max_tokens,"stream":False}
            if c.seed is not None:
                payload["seed"] = c.seed
            if c.mode == "json_schema":
                payload["response_format"] = {"type":"json_schema","json_schema":{
                    "name":"response","schema":schema,"strict":True}}
            start = time.perf_counter()
            raw, error, usage, kind, finish = None, None, {}, None, None
            try:
                reply = self.transport(payload)
                elapsed = time.perf_counter()-start
                usage = reply.get("usage") or {}
                if not isinstance(usage,dict):
                    usage = {}
                choice = reply["choices"][0]
                finish = choice.get("finish_reason")
                raw = choice["message"]["content"]
                if not isinstance(raw,str):
                    raise ValueError("Expected textual content")
                try:
                    parsed = response_schema.model_validate_json(raw).model_dump(mode="json")
                except ValidationError as exc:
                    error = str(exc)
                    kind = "validation"
            except (HTTPError, URLError, TimeoutError, OSError, ValueError,
                    KeyError, IndexError, TypeError, AttributeError) as exc:
                elapsed = time.perf_counter()-start
                # Avoid dumping credentials, headers or full URLs to public traces.
                error = f"{type(exc).__name__}: " + (
                    f"HTTP {exc.code}" if isinstance(exc,HTTPError) else
                    "API/transport or response-envelope error")
                kind = "api"
            rows.append({"attempt":i,"raw_response":raw,"validation_error":error if kind=="validation" else None,
                         "api_error":error if kind=="api" else None,"valid":parsed is not None,
                         "finish_reason":finish,"latency_sec":elapsed,
                         "prompt_tokens":usage.get("prompt_tokens"),
                         "completion_tokens":usage.get("completion_tokens")})
            if parsed is not None:
                valid_first = i == 1
                break
            if kind != "validation" or i > max_retries:
                break
            msgs += [{"role":"assistant","content":raw},
                     {"role":"user","content":"Виправ лише JSON за схемою. Помилка валідації:\n"+error}]
        def total(key):
            values = [x[key] for x in rows]
            return sum(values) if all(isinstance(v,int) for v in values) else None
        return InferenceResult(parsed, valid_first, sum(r["latency_sec"] for r in rows),
                               total("prompt_tokens"),total("completion_tokens"),rows)
