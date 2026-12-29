"""Exact bounded in-memory LRU cache of validated subject labels."""

import hashlib
import json
from collections import OrderedDict


def stable_hash(value: object) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def cache_key(request: str, detail: str | None, inference_hash: str) -> str:
    return stable_hash({"request": request, "detail": detail, "inference_sha256": inference_hash})


class LRUCache:
    def __init__(self, capacity: int = 32):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._items: OrderedDict[str, str] = OrderedDict()

    def get(self, key: str) -> str | None:
        if key not in self._items:
            return None
        self._items.move_to_end(key)
        return self._items[key]

    def put(self, key: str, label: str) -> None:
        self._items[key] = label
        self._items.move_to_end(key)
        if len(self._items) > self.capacity:
            self._items.popitem(last=False)

    def __len__(self) -> int:
        return len(self._items)
