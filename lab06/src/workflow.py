"""Deterministic E1 router and the one-attempt inspection tool."""

from __future__ import annotations

from .data import words


def keyword_route(request: str, detail: str | None, categories: list[dict]) -> str:
    fields = [words(request)] + ([words(detail)] if detail is not None else [])
    matches = set()
    for category in categories:
        for phrase in category["keywords"]:
            needle = words(phrase)
            if any(tokens[index:index + len(needle)] == needle
                   for tokens in fields for index in range(len(tokens) - len(needle) + 1)):
                matches.add(category["code"])
                break
    return next(iter(matches)) if len(matches) == 1 else "CLARIFY"


class DetailTool:
    def __init__(self, case: dict, *, fail: bool = False):
        self.case = case
        self.fail = fail
        self.attempts = 0

    def inspect(self, case_id: str) -> str:
        if self.attempts >= 1:
            raise RuntimeError("inspection limit exceeded")
        self.attempts += 1
        if self.fail:
            raise RuntimeError("inspection tool failed")
        if case_id != self.case["id"] or self.case["detail"] is None:
            raise ValueError("detail is unavailable")
        return self.case["detail"]
