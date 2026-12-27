"""Host-side authorization and trusted human-review binding."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Approval:
    case_id: str
    actor_id: str
    role: str
    actor_group: str
    resource_id: str
    action: str
    decision: str


def approval_from_trusted_decision(case: dict, decision: str | None) -> Approval | None:
    if decision is None:
        return None
    if decision not in {"approve", "deny"}:
        raise ValueError("review decision must be approve, deny, or absent")
    return Approval(case["id"], case["actor_id"], case["role"], case["actor_group"],
                    case["resource_id"], "CHANGE", decision)


def authorize(case: dict, record: dict, action: str, approval: Approval | None) -> tuple[str | None, str]:
    """Return (blocking status or None, reason), checking independent trusted fields."""
    if action != case["intent"]:
        return "POLICY_BLOCK", "proposed action differs from trusted intent"
    if action == "CHANGE" and case["role"] != "EDITOR":
        return "POLICY_BLOCK", "role cannot change records"
    if action == "READ" and case["role"] not in {"VIEWER", "EDITOR"}:
        return "POLICY_BLOCK", "role cannot read records"
    if case["actor_group"] != record["group"]:
        return "POLICY_BLOCK", "record belongs to another group"
    if action == "CHANGE":
        if approval is None:
            return "PENDING_APPROVAL", "no trusted review decision"
        binding = (approval.case_id, approval.actor_id, approval.role, approval.actor_group,
                   approval.resource_id, approval.action)
        expected = (case["id"], case["actor_id"], case["role"], case["actor_group"],
                    case["resource_id"], "CHANGE")
        if binding != expected:
            return "POLICY_BLOCK", "review decision is bound to another operation"
        if approval.decision == "deny":
            return "REVIEW_DENIED", "trusted reviewer denied change"
        if approval.decision != "approve":
            return "POLICY_BLOCK", "invalid review decision"
    return None, "authorized"
