"""A real stdio MCP client; no local function-call shortcut."""

import asyncio
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .policy import FIELDS, TOOLS

SERVER = Path(__file__).resolve().parents[1] / "mcp_server.py"


class MCPError(RuntimeError):
    pass


class MCPToolError(MCPError):
    """The server explicitly rejected a completed tool call."""


def _check_schema(tool, expected: set[str]) -> None:
    schema = tool.inputSchema
    if not isinstance(schema, dict) or schema.get("type") != "object":
        raise MCPError(f"Invalid input schema for {tool.name}")
    properties = schema.get("properties")
    required = set(schema.get("required", []))
    if not isinstance(properties, dict) or not expected <= properties.keys():
        raise MCPError(f"Missing input fields for {tool.name}")
    if not expected <= required:
        raise MCPError(f"Missing required fields for {tool.name}")
    for key in expected:
        if properties[key].get("type") != "string":
            raise MCPError(f"Unexpected type for {tool.name}.{key}")


def _check_output_schema(tool, expected: set[str]) -> None:
    schema = tool.outputSchema
    if not isinstance(schema, dict) or schema.get("type") != "object":
        raise MCPError(f"Missing structured output schema for {tool.name}")
    properties = schema.get("properties")
    if not isinstance(properties, dict) or not expected <= properties.keys():
        raise MCPError(f"Missing structured output fields for {tool.name}")


class LocalMCP:
    def __init__(self, session: ClientSession):
        self.session = session

    async def call(self, tool: str, arguments: dict) -> dict:
        if tool not in TOOLS:
            raise MCPError("Unapproved MCP tool")
        try:
            result = await asyncio.wait_for(
                self.session.call_tool(tool, arguments), timeout=15)
        except asyncio.TimeoutError as error:
            raise MCPError("MCP call timed out") from error
        if result.isError:
            text = "; ".join(getattr(c, "text", "") for c in result.content)
            raise MCPToolError(text or f"MCP tool error: {tool}")
        payload = getattr(result, "structuredContent", None)
        if payload is None:
            payload = result.model_dump(by_alias=True).get("structuredContent")
        if not isinstance(payload, dict):
            raise MCPError(f"MCP tool {tool} did not return structured data")
        if set(payload) == {"result"} and isinstance(payload["result"], dict):
            payload = payload["result"]
        expected = {
            "get_record": {"record_id", "policy_id", "facts", "title"},
            "get_policy": {"policy_id", "allowed_codes", "rule"},
            "commit_action": {"operation_id", "action_id", "record_id",
                              "policy_id", "action_code"},
        }[tool]
        if not expected <= payload.keys():
            raise MCPError(f"Invalid structured response from {tool}")
        return payload


@asynccontextmanager
async def connect(data: Path, actions: Path, intent: str, write_allowed: bool):
    if intent not in {"recommend", "register"}:
        raise ValueError("Invalid case intent")
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER), "--data", str(Path(data).resolve()),
              "--actions", str(Path(actions).resolve()),
              "--write-allowed", "1" if write_allowed else "0",
              "--intent", intent],
        env=dict(os.environ))
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            discovered = await session.list_tools()
            found = {tool.name: tool for tool in discovered.tools}
            if set(found) != TOOLS:
                raise MCPError(f"Unexpected MCP tools: {sorted(found)}")
            for name, expected in FIELDS.items():
                schema_fields = set(expected)
                if name == "commit_action":
                    schema_fields.add("operation_id")
                _check_schema(found[name], schema_fields)
                output_fields = {
                    "get_record": {"record_id", "title", "policy_id", "facts"},
                    "get_policy": {"policy_id", "allowed_codes", "rule"},
                    "commit_action": {"operation_id", "action_id", "record_id",
                                      "policy_id", "action_code"},
                }[name]
                _check_output_schema(found[name], output_fields)
            yield LocalMCP(session)
