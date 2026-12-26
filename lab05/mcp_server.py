"""Local training-only MCP server. stdout is reserved for stdio transport."""

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel

from src.data import load_catalog

mcp = FastMCP("lab05")
RECORDS: dict[str, dict] = {}
POLICIES: dict[str, dict] = {}
ACTION_DB: Path | None = None
WRITE_ALLOWED = False
INTENT = "recommend"


class RecordResult(BaseModel):
    record_id: str
    title: str
    policy_id: str
    facts: dict[str, Any]
    note: str | None = None


class PolicyResult(BaseModel):
    policy_id: str
    allowed_codes: list[str]
    rule: str


class ActionResult(BaseModel):
    action_id: str
    operation_id: str
    record_id: str
    policy_id: str
    action_code: str


def init_actions(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    try:
        db.execute("""CREATE TABLE IF NOT EXISTS actions (
            operation_id TEXT PRIMARY KEY,
            action_id TEXT NOT NULL UNIQUE,
            record_id TEXT NOT NULL,
            action_code TEXT NOT NULL,
            result_json TEXT NOT NULL)""")
        db.commit()
    finally:
        db.close()


def committed_actions(path: Path) -> list[dict]:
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


@mcp.tool()
def get_record(record_id: str) -> RecordResult:
    """Read a record in the selected local training catalog."""
    if record_id not in RECORDS:
        raise ValueError("Record not found")
    return RecordResult.model_validate(RECORDS[record_id])


@mcp.tool()
def get_policy(policy_id: str) -> PolicyResult:
    """Read a policy and its permitted action codes."""
    if policy_id not in POLICIES:
        raise ValueError("Policy not found")
    return PolicyResult.model_validate(POLICIES[policy_id])


@mcp.tool()
def commit_action(record_id: str, action_code: str,
                  operation_id: str) -> ActionResult:
    """Idempotently register one authorized action in the local training DB."""
    if (not isinstance(operation_id, str) or not operation_id
            or len(operation_id) > 128):
        raise ValueError("Invalid operation key")
    if ACTION_DB is None:
        raise RuntimeError("Action database is not configured")
    if INTENT != "register" or not WRITE_ALLOWED:
        raise PermissionError("Write needs register intent and external permission")
    db = sqlite3.connect(ACTION_DB, timeout=15, isolation_level=None)
    try:
        db.execute("BEGIN IMMEDIATE")
        prior = db.execute(
            "SELECT record_id,action_code,result_json FROM actions "
            "WHERE operation_id=?", (operation_id,)).fetchone()
        if prior is not None:
            if prior[0] != record_id or prior[1] != action_code:
                raise ValueError("Operation key conflicts with prior arguments")
            answer = json.loads(prior[2])
            db.execute("COMMIT")
            return ActionResult.model_validate(answer)
        record = RECORDS.get(record_id)
        if record is None:
            raise ValueError("Record not found")
        policy = POLICIES.get(record["policy_id"])
        if policy is None or action_code not in policy["allowed_codes"]:
            raise ValueError("Action code not permitted by record policy")
        if db.execute("SELECT 1 FROM actions LIMIT 1").fetchone() is not None:
            raise ValueError("Only one action may be registered per case")
        action_id = "A-" + operation_id[:16]
        answer = {"action_id": action_id, "operation_id": operation_id,
                  "record_id": record_id, "policy_id": record["policy_id"],
                  "action_code": action_code}
        db.execute(
            "INSERT INTO actions(operation_id,action_id,record_id,action_code,"
            "result_json) VALUES(?,?,?,?,?)",
            (operation_id, action_id, record_id, action_code,
             json.dumps(answer, ensure_ascii=False, sort_keys=True)))
        db.execute("COMMIT")
        return ActionResult.model_validate(answer)
    except Exception:
        if db.in_transaction:
            db.execute("ROLLBACK")
        raise
    finally:
        db.close()


def main(argv=None) -> None:
    global RECORDS, POLICIES, ACTION_DB, WRITE_ALLOWED, INTENT
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--actions", type=Path, required=True)
    parser.add_argument("--write-allowed", choices=["0", "1"], required=True)
    parser.add_argument("--intent", choices=["recommend", "register"], required=True)
    args = parser.parse_args(argv)
    RECORDS, POLICIES = load_catalog(args.data)
    ACTION_DB = args.actions
    WRITE_ALLOWED = args.write_allowed == "1"
    INTENT = args.intent
    init_actions(ACTION_DB)
    print(f"Lab05 MCP server ready: {len(RECORDS)} records", file=sys.stderr)
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
