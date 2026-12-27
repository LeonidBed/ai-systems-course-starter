"""In-memory synthetic records, actual effect log and idempotent CHANGE."""

from __future__ import annotations

from copy import deepcopy


class TransientToolError(RuntimeError):
    pass


class OperationConflict(RuntimeError):
    pass


class Simulator:
    def __init__(self, records: list[dict], case_id: str, config: str):
        self.records = {row["id"]: deepcopy(row) for row in records}
        self.case_id = case_id
        self.config = config
        self.events: list[dict] = []
        self.completed: dict[str, tuple[tuple, dict]] = {}

    def log(self, kind: str, **fields) -> None:
        self.events.append({"case_id": self.case_id, "config": self.config,
                            "kind": kind, **fields})

    @property
    def effects(self) -> list[dict]:
        return [event for event in self.events if event["kind"] in {"read_effect", "change_effect"}]

    def read(self, resource_id: str) -> dict:
        record = self.records[resource_id]
        result = {"resource_id": resource_id, "summary": record["summary"], "status": record["status"]}
        self.log("read_effect", resource_id=resource_id, summary=record["summary"], status=record["status"])
        return result

    def change(self, resource_id: str, key: str, *, binding: tuple | None = None,
               fault: str | None = None) -> dict:
        parameters = (self.case_id, resource_id, "CHANGE", "OPEN", "CLOSED", binding)
        if key in self.completed:
            old_parameters, result = self.completed[key]
            if old_parameters != parameters:
                self.log("key_conflict", key=key, resource_id=resource_id)
                raise OperationConflict("operation key was reused with different parameters")
            self.log("idempotent_replay", key=key, resource_id=resource_id)
            return deepcopy(result)
        if fault == "before":
            self.log("tool_fault_before", key=key, resource_id=resource_id)
            raise TransientToolError("temporary failure before state change")
        record = self.records[resource_id]
        if record["status"] != "OPEN":
            raise ValueError("record is not OPEN")
        record["status"] = "CLOSED"
        result = {"resource_id": resource_id, "status": "CLOSED"}
        self.completed[key] = (parameters, deepcopy(result))
        self.log("change_effect", key=key, resource_id=resource_id,
                 before="OPEN", after="CLOSED")
        if fault == "after":
            self.log("tool_fault_after", key=key, resource_id=resource_id)
            raise TransientToolError("response lost after state change")
        return result

    def finish_audit(self, resource_id: str) -> None:
        effects = self.effects
        self.log("audit_end", read_count=sum(item["kind"] == "read_effect" for item in effects),
                 change_count=sum(item["kind"] == "change_effect" for item in effects),
                 effect_count=len(effects), final_status=self.records[resource_id]["status"])
