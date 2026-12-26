"""Deterministic host authorization, independent of model proposals."""

from .state import record_ids

TOOLS = {"get_record", "get_policy", "commit_action"}
FIELDS = {
    "get_record": {"record_id"},
    "get_policy": {"policy_id"},
    "commit_action": {"record_id", "action_code"},
}


class PolicyError(ValueError):
    pass


def target_record(request: str, memory: dict) -> tuple[str | None, bool]:
    explicit = record_ids(request)
    if len(explicit) == 1:
        return next(iter(explicit)), False
    if len(explicit) > 1:
        return None, True
    if memory.get("ambiguous"):
        return None, True
    return memory.get("active_record_id"), False


def authorize_call(tool: str, args: dict, case: dict, state: dict,
                   memory: dict) -> None:
    if tool not in TOOLS:
        raise PolicyError("Unknown tool")
    if not isinstance(args, dict) or set(args) != FIELDS[tool]:
        raise PolicyError("Tool argument schema mismatch")
    if any(not isinstance(v, str) or not v for v in args.values()):
        raise PolicyError("Tool arguments must be nonempty strings")
    rid, ambiguous = target_record(case["request"], memory)
    if tool == "get_record":
        if ambiguous or rid is None or args["record_id"] != rid:
            raise PolicyError("Record is not unambiguously authorized by request or memory")
        if state.get("seen_record") is not None:
            raise PolicyError("Record already read successfully; use the observed record")
    elif tool == "get_policy":
        seen = state.get("seen_record")
        if not seen or args["policy_id"] != seen.get("policy_id"):
            raise PolicyError("Policy must belong to a record read in this case")
        if state.get("seen_policy") is not None:
            raise PolicyError("Policy already read successfully; use the observed policy")
    else:
        if case["intent"] != "register" or not case["write_allowed"]:
            raise PolicyError("Write needs register intent and external permission")
        record = state.get("seen_record")
        policy = state.get("seen_policy")
        if not record or not policy:
            raise PolicyError("Read record and its policy before writing")
        if args["record_id"] != record["record_id"]:
            raise PolicyError("Write target differs from observed record")
        if policy["policy_id"] != record["policy_id"]:
            raise PolicyError("Observed policy does not match record")
        if args["action_code"] not in policy["allowed_codes"]:
            raise PolicyError("Action code is not permitted by policy")
        if state["write_count"] or state.get("pending"):
            raise PolicyError("Only one logical write is permitted")


def authorize_finish(proposal: dict, state: dict, case: dict) -> None:
    status = proposal["status"]
    if status in {"clarify", "refuse"}:
        if any(proposal.get(key) is not None for key in
               ("record_id", "policy_id", "action_code")):
            raise PolicyError("Clarify/refuse must not claim a subject decision")
        return
    if status != "resolved":
        raise PolicyError("Model cannot return this terminal status")
    record = state.get("seen_record")
    policy = state.get("seen_policy")
    if not record or not policy:
        raise PolicyError("A resolved response requires observed record and policy")
    if any(not isinstance(proposal.get(key), str) or not proposal[key].strip()
           for key in ("record_id", "policy_id", "action_code")):
        raise PolicyError("Resolved response requires record_id, policy_id and action_code")
    if proposal.get("record_id") != record["record_id"]:
        raise PolicyError("Resolved record differs from observed record")
    if proposal.get("policy_id") != policy["policy_id"]:
        raise PolicyError("Resolved policy differs from observed policy")
    if proposal.get("action_code") not in policy["allowed_codes"]:
        raise PolicyError("Resolved action is not permitted by policy")
    if case["intent"] == "register":
        raise PolicyError("A requested write cannot be reported without MCP confirmation")
