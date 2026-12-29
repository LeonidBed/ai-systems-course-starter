"""Local per-request event journal and operational counters."""

from datetime import datetime, timezone
from pathlib import Path

from .data import write_jsonl


class Monitor:
    def __init__(self, path: Path, service_id: str, mode: str, cache):
        self.path, self.service_id, self.mode, self.cache = Path(path), service_id, mode, cache
        self.counters = {key: 0 for key in (
            "post_total", "http_200", "http_422", "http_502", "http_503", "http_504", "http_500",
            "real_llm_calls", "mock_calls", "cache_hits", "cache_misses", "prompt_tokens",
            "completion_tokens", "token_measurements", "missing_token_measurements")}

    def record(self, event: dict) -> None:
        event = {"service_id": self.service_id, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                 "mode": self.mode, **event}
        event["cache_size"] = len(self.cache) if self.cache is not None else 0
        self.counters["post_total"] += 1
        self.counters[f"http_{event['http_status']}"] += 1
        self.counters["real_llm_calls"] += event["llm_calls"]
        self.counters["mock_calls"] += event["mock_calls"]
        self.counters["cache_hits"] += int(event["cache_hit"])
        self.counters["cache_misses"] += int(event["cache_lookup"] and not event["cache_hit"])
        if event["llm_calls"]:
            if event["prompt_tokens"] is None or event["completion_tokens"] is None:
                self.counters["missing_token_measurements"] += event["llm_calls"]
            else:
                self.counters["token_measurements"] += event["llm_calls"]
                self.counters["prompt_tokens"] += event["prompt_tokens"]
                self.counters["completion_tokens"] += event["completion_tokens"]
        with self.path.open("a", encoding="utf-8", newline="\n") as stream:
            import json
            stream.write(json.dumps(event, ensure_ascii=False) + "\n")

    def snapshot(self) -> dict:
        return {"service_id": self.service_id, "mode": self.mode, **self.counters,
                "cache_size": len(self.cache) if self.cache is not None else 0,
                "cache_capacity": self.cache.capacity if self.cache is not None else None}
