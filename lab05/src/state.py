"""Transactional agent checkpoints, events and per-case context memory."""

import hashlib
import json
import re
import sqlite3
import time
import uuid
from pathlib import Path


def record_ids(text: str) -> set[str]:
    return set(re.findall(r"(?<![A-Za-z0-9])R[0-9]{2,}(?![A-Za-z0-9])",
                          text.upper()))


def active_record(prior_turns: list[str]) -> tuple[str | None, bool]:
    ids: set[str] = set()
    for turn in prior_turns:
        ids.update(record_ids(turn))
    if len(ids) == 1:
        return next(iter(ids)), False
    return None, len(ids) > 1


def operation_id(run_id: str, case_id: str) -> str:
    return hashlib.sha256(f"{run_id}:{case_id}:action-1".encode()).hexdigest()


def read_actions(path: Path) -> list[dict]:
    """Read the authoritative MCP action journal for audit and scoring."""
    path = Path(path)
    if not path.exists():
        return []
    db = sqlite3.connect(path)
    try:
        try:
            rows = db.execute(
                "SELECT result_json FROM actions ORDER BY rowid").fetchall()
        except sqlite3.OperationalError:
            return []
    finally:
        db.close()
    return [json.loads(row[0]) for row in rows]


class StateStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.row_factory = sqlite3.Row
        self.db.execute("""CREATE TABLE IF NOT EXISTS checkpoint (
            id INTEGER PRIMARY KEY CHECK (id=1), payload TEXT NOT NULL)""")
        self.db.execute("""CREATE TABLE IF NOT EXISTS events (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            time REAL NOT NULL, kind TEXT NOT NULL, payload TEXT NOT NULL)""")
        self.db.execute("""CREATE TABLE IF NOT EXISTS memory (
            key TEXT PRIMARY KEY, value TEXT NOT NULL)""")
        self.db.commit()

    def close(self):
        self.db.close()

    def load(self) -> dict | None:
        row = self.db.execute("SELECT payload FROM checkpoint WHERE id=1").fetchone()
        return json.loads(row["payload"]) if row else None

    def save(self, state: dict, kind: str, detail: dict | None = None):
        """Commit state and its transition event in the same transaction."""
        event_detail = {"phase": state["phase"], **(detail or {})}
        with self.db:
            self.db.execute("INSERT INTO checkpoint(id,payload) VALUES(1,?) "
                            "ON CONFLICT(id) DO UPDATE SET payload=excluded.payload",
                            (json.dumps(state, ensure_ascii=False, sort_keys=True),))
            self.db.execute("INSERT INTO events(time,kind,payload) VALUES(?,?,?)",
                            (time.time(), kind,
                             json.dumps(event_detail, ensure_ascii=False,
                                        sort_keys=True)))

    def event(self, kind: str, detail: dict | None = None):
        with self.db:
            self.db.execute("INSERT INTO events(time,kind,payload) VALUES(?,?,?)",
                            (time.time(), kind,
                             json.dumps(detail or {}, ensure_ascii=False, sort_keys=True)))

    def prepare_memory(self, prior_turns: list[str]):
        """Called by the orchestrator before starting its worker process."""
        rid, ambiguous = active_record(prior_turns)
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO memory(key,value) VALUES(?,?)",
                            ("active_record_id", json.dumps(rid)))
            self.db.execute("INSERT OR REPLACE INTO memory(key,value) VALUES(?,?)",
                            ("ambiguous", json.dumps(ambiguous)))
            self.db.execute("INSERT INTO events(time,kind,payload) VALUES(?,?,?)",
                            (time.time(), "memory_prepared",
                             json.dumps({"active_record_id": rid,
                                         "ambiguous": ambiguous})))

    def memory(self) -> dict:
        rows = self.db.execute("SELECT key,value FROM memory").fetchall()
        return {r["key"]: json.loads(r["value"]) for r in rows}

    def events(self) -> list[dict]:
        return [{"seq": r["seq"], "time": r["time"], "kind": r["kind"],
                 "detail": json.loads(r["payload"])}
                for r in self.db.execute(
                    "SELECT seq,time,kind,payload FROM events ORDER BY seq")]

    def initialize(self, case: dict, config: str, model_digest: str,
                   case_digest: str) -> dict:
        if self.load() is not None:
            raise FileExistsError("Agent state already exists; use --resume")
        state = {
            "run_id": str(uuid.uuid4()), "case_id": case["id"], "config": config,
            "model_digest": model_digest, "case_digest": case_digest,
            "phase": "READY", "plan": [], "plan_completed": [],
            "observations": [], "pending": None, "result": None,
            "llm_calls": 0, "mcp_calls": 0, "mcp_recovery_calls": 0,
            "validation_streak": 0, "invalid_llm_outputs": 0,
            "policy_rejections": 0, "write_count": 0,
            "seen_record": None, "seen_policy": None,
            "fault_injected": False, "resume_attempted": False,
            "recovered": False, "started_at": time.time(),
            "prompt_eval_count": None, "eval_count": None,
        }
        self.save(state, "initialized", {"case_id": case["id"], "config": config})
        return state
