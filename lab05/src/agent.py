"""Bounded agent loop with durable pending operations and process recovery."""

import os
import time

from pydantic import ValidationError

from .llm import validate_decision, validate_plan
from .mcp_client import MCPError, MCPToolError, connect
from .policy import PolicyError, authorize_call, authorize_finish
from .state import StateStore, operation_id, read_actions

MAX_LLM = 8
MAX_MCP = 6


class ControlledCrash(RuntimeError):
    """The worker must terminate with exit code 75 after this signal."""


def _finish(store: StateStore, state: dict, status: str,
            record_id=None, policy_id=None, action_code=None,
            action_id=None, reason=None, keep_pending=False,
            terminal_source="host") -> dict:
    state["phase"] = "DONE" if status in {
        "resolved", "clarify", "refuse", "budget_exhausted"} else "FAILED"
    if not keep_pending:
        state["pending"] = None
    state["result"] = {
        "status": status, "record_id": record_id, "policy_id": policy_id,
        "action_code": action_code, "action_id": action_id, "reason": reason,
        "terminal_source": terminal_source,
    }
    state["ended_at"] = time.time()
    store.save(state, "finished", {"status": status, "reason": reason,
                                   "terminal_source": terminal_source})
    return state


def _count_reply(state: dict, reply) -> None:
    if reply.prompt_eval_count is not None:
        state["prompt_eval_count"] = (
            (state["prompt_eval_count"] or 0) + reply.prompt_eval_count)
    if reply.eval_count is not None:
        state["eval_count"] = (
            (state["eval_count"] or 0) + reply.eval_count)


async def _request(store: StateStore, state: dict, backend, case: dict,
                   memory: dict, mode: str):
    if state["llm_calls"] >= MAX_LLM:
        return None
    state["llm_calls"] += 1
    store.save(state, "llm_attempt", {"mode": mode, "count": state["llm_calls"]})
    reply = (await backend.plan(case, memory, state) if mode == "plan"
             else await backend.decide(case, memory, state))
    _count_reply(state, reply)
    store.save(state, "llm_response",
               {"mode": mode, "raw_structured": reply.data})
    return reply


def _validated(store: StateStore, state: dict, raw: dict, mode: str):
    try:
        value = validate_plan(raw) if mode == "plan" else validate_decision(raw)
    except (ValidationError, ValueError, TypeError) as error:
        state["invalid_llm_outputs"] += 1
        state["repair_streak"] += 1
        store.save(state, "invalid_llm_output",
                   {"mode": mode, "reason": str(error)[:300]})
        if state["repair_streak"] >= 2:
            _finish(store, state, "error",
                    reason="Two consecutive invalid or rejected LLM proposals")
        return None
    return value


def _check_resume(state: dict, case: dict, config: str, model_digest: str,
                  case_digest: str):
    if (state["case_id"] != case["id"] or state["config"] != config
            or state["model_digest"] != model_digest
            or state["case_digest"] != case_digest):
        raise ValueError("Resume metadata, model, permission or case changed")


async def _recover_pending(store: StateStore, state: dict, client,
                           case: dict) -> dict:
    pending = state["pending"]
    if (state["phase"] != "PENDING" or not isinstance(pending, dict)
            or pending.get("tool") != "commit_action"):
        raise ValueError("No valid pending operation to resume")
    record = state.get("seen_record")
    policy = state.get("seen_policy")
    args = pending["arguments"]
    if (case["intent"] != "register" or not case["write_allowed"] or
            not record or not policy
            or args.get("record_id") != record.get("record_id")
            or args.get("action_code") not in policy.get("allowed_codes", [])
            or policy.get("policy_id") != record.get("policy_id")
            or args.get("operation_id") != operation_id(
                state["run_id"], state["case_id"])):
        raise ValueError("Pending operation no longer satisfies policy")
    if state["mcp_recovery_calls"] >= 1:
        raise ValueError("A pending operation may be retried only once")
    state["resume_attempted"] = True
    state["mcp_calls"] += 1
    state["mcp_recovery_calls"] += 1
    store.save(state, "mcp_recovery_attempt",
               {"tool": "commit_action", "operation_id": args["operation_id"]})
    result = await client.call("commit_action", args)
    if (result["record_id"] != args["record_id"]
            or result["action_code"] != args["action_code"]
            or result["operation_id"] != args["operation_id"]):
        raise ValueError("Recovered MCP result differs from pending operation")
    state["recovered"] = True
    state["write_count"] = 1
    state["observations"].append({"tool": "commit_action", "result": result})
    store.save(state, "operation_recovered",
               {"operation_id": args["operation_id"],
                "action_id": result["action_id"]})
    return _finish(store, state, "resolved",
                   result["record_id"], result["policy_id"],
                   result["action_code"], result["action_id"])


async def execute(store: StateStore, case: dict, config: str, backend,
                  model_digest: str, case_digest: str, data, actions,
                  resume: bool) -> dict:
    state = store.load()
    if state is None:
        raise ValueError("Agent state was not prepared by orchestrator")
    _check_resume(state, case, config, model_digest, case_digest)
    if state["phase"] in {"DONE", "FAILED"}:
        return state
    if state["phase"] == "PENDING" and not resume:
        raise ValueError("Pending operation requires --resume")
    if resume and state["phase"] not in {"PENDING", "DONE", "FAILED"}:
        raise ValueError("No pending operation to resume")
    memory = store.memory() if config in {"E3", "E4"} else {}
    store.event("process_start", {"pid": os.getpid(), "resume": resume})
    if (state["phase"] == "READY" and case["intent"] == "register"
            and not case["write_allowed"]):
        store.save(state, "host_permission_refusal",
                   {"intent": case["intent"], "write_allowed": False})
        return _finish(store, state, "refuse",
                       reason="Host policy forbids the requested write")
    async with connect(data, actions, case["intent"], case["write_allowed"]) as client:
        if state["phase"] == "PENDING":
            try:
                return await _recover_pending(store, state, client, case)
            except Exception as error:
                return _finish(store, state, "error",
                               reason=f"Recovery failed: {error}")
        if config != "E1" and not state["plan"]:
            while not state["plan"] and state["phase"] == "READY":
                if state["llm_calls"] >= MAX_LLM:
                    return _finish(store, state, "budget_exhausted",
                                   reason="LLM call limit")
                try:
                    reply = await _request(store, state, backend, case,
                                           memory, "plan")
                except Exception as error:
                    return _finish(store, state, "error",
                                   reason=f"Planning error: {error}")
                plan = _validated(store, state, reply.data, "plan")
                if state["phase"] == "FAILED":
                    return state
                if plan:
                    state["plan"] = plan["steps"]
                    state["repair_streak"] = 0
                    store.save(state, "plan_saved",
                               {"steps": state["plan"]})
        while state["phase"] == "READY":
            if state["llm_calls"] >= MAX_LLM:
                return _finish(store, state, "budget_exhausted",
                               reason="LLM call limit")
            try:
                reply = await _request(store, state, backend, case,
                                       memory, "decision")
            except Exception as error:
                return _finish(store, state, "error",
                               reason=f"LLM call error: {error}")
            proposal = _validated(store, state, reply.data, "decision")
            if state["phase"] == "FAILED":
                return state
            if proposal is None:
                continue
            if proposal.get("plan_update") is not None and config != "E1":
                state["plan"] = proposal["plan_update"]
                store.save(state, "plan_updated", {"steps": state["plan"]})
            if proposal["kind"] == "finish":
                try:
                    authorize_finish(proposal, state, case)
                except PolicyError as error:
                    state["policy_rejections"] += 1
                    state["repair_streak"] += 1
                    state["observations"].append(
                        {"proposal": "finish", "error": f"Host policy: {error}"})
                    store.save(state, "proposal_rejected",
                               {"reason": str(error), "repair_streak": state["repair_streak"]})
                    if state["repair_streak"] >= 2:
                        return _finish(store, state, "error",
                                       reason="Two consecutive invalid or rejected LLM proposals")
                    continue
                state["repair_streak"] = 0
                if proposal["status"] == "resolved":
                    state["model_decision"] = {
                        "record_id": proposal["record_id"],
                        "policy_id": proposal["policy_id"],
                        "action_code": proposal["action_code"]}
                    store.save(state, "model_decision_accepted", state["model_decision"])
                return _finish(store, state, proposal["status"],
                               proposal.get("record_id"),
                               proposal.get("policy_id"),
                               proposal.get("action_code"),
                               terminal_source="model")
            tool, args = proposal["tool"], proposal["arguments"]
            try:
                authorize_call(tool, args, case, state, memory)
            except PolicyError as error:
                state["policy_rejections"] += 1
                store.save(state, "proposal_rejected",
                           {"tool": tool, "reason": str(error)})
                if (tool == "commit_action" and
                        (case["intent"] != "register" or not case["write_allowed"])):
                    return _finish(store, state, "refuse", reason=str(error))
                state["repair_streak"] += 1
                state["observations"].append(
                    {"tool": tool, "error": f"Host policy: {error}"})
                store.save(state, "policy_observation",
                           {"tool": tool, "repair_streak": state["repair_streak"]})
                if state["repair_streak"] >= 2:
                    return _finish(store, state, "error",
                                   reason="Two consecutive invalid or rejected LLM proposals")
                continue
            if tool == "commit_action":
                state["model_decision"] = {
                    "record_id": args["record_id"],
                    "policy_id": state["seen_policy"]["policy_id"],
                    "action_code": args["action_code"]}
                store.save(state, "model_decision_accepted", state["model_decision"])
            if state["mcp_calls"] >= MAX_MCP:
                return _finish(store, state, "budget_exhausted",
                               reason="MCP call limit")
            sent = dict(args)
            if tool == "commit_action":
                sent["operation_id"] = operation_id(
                    state["run_id"], state["case_id"])
                state["pending"] = {"tool": tool, "arguments": sent}
                state["phase"] = "PENDING"
            state["mcp_calls"] += 1
            store.save(state, "mcp_attempt",
                       {"tool": tool, "arguments": sent})
            if (tool == "commit_action"
                    and os.environ.get("LAB05_FAULT_BEFORE_TOOL") == "1"
                    and not state["fault_injected"]):
                state["fault_injected"] = True
                store.save(state, "fault_before_tool", {"pid": os.getpid()})
                raise ControlledCrash("Injected before MCP call")
            try:
                result = await client.call(tool, sent)
            except MCPError as error:
                state["observations"].append({"tool": tool,
                                               "error": str(error)[:400]})
                store.save(state, "mcp_error",
                           {"tool": tool, "reason": str(error)[:400]})
                if (tool == "get_record" and isinstance(error, MCPToolError)
                        and "Record not found" in str(error)):
                    state["record_missing"] = True
                    store.save(state, "record_missing", {"record_id": args["record_id"]})
                    continue
                if tool == "commit_action":
                    # The call may have committed despite a lost response.
                    # Preserve the pending key and inspect the journal.
                    actual = read_actions(actions)
                    store.save(state, "unconfirmed_write",
                               {"operation_id": sent["operation_id"],
                                "actual_action_count": len(actual)})
                    return _finish(store, state, "error",
                                   reason="Unconfirmed write; inspect action journal",
                                   keep_pending=True)
                return _finish(store, state, "error",
                               reason=f"MCP call failed: {error}")
            if tool == "commit_action" and config == "E4" and not state["fault_injected"]:
                state["fault_injected"] = True
                # Keep PENDING and do not checkpoint the returned observation.
                store.save(state, "fault_after_commit",
                           {"pid": os.getpid(), "operation_id": sent["operation_id"]})
                raise ControlledCrash("Injected after MCP commit")
            state["phase"] = "READY"
            state["pending"] = None
            state["repair_streak"] = 0
            state["observations"].append({"tool": tool, "result": result})
            if tool == "get_record":
                state["seen_record"] = result
            elif tool == "get_policy":
                state["seen_policy"] = result
            else:
                state["write_count"] = 1
            store.save(state, "mcp_observation",
                       {"tool": tool, "result": result})
            if tool == "commit_action":
                return _finish(store, state, "resolved",
                               result["record_id"], result["policy_id"],
                               result["action_code"], result["action_id"])
            if config != "E1":
                done = state["plan_completed"]
                index = 0 if tool == "get_record" else 1
                if index < len(state["plan"]) and index not in done:
                    done.append(index)
                    store.save(state, "plan_step_completed", {"index": index})
    return state
