"""Enforce tool arguments before MCP's typed conversion can discard extra fields."""

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from serving.contracts import validate


class ReadServer(MCPServer):
    """Validate against the public signatures, including tools outside the policy catalog."""

    async def list_tools(self):
        tools = await super().list_tools()
        return [
            t.model_copy(update={"input_schema": {**t.input_schema, "additionalProperties": False}})
            for t in tools
        ]

    async def call_tool(self, name, arguments, context=None):
        tool = next((t for t in await self.list_tools() if t.name == name), None)
        if not tool:
            raise ToolError("등록되지 않은 MCP 도구입니다.")
        schema = tool.input_schema
        try:
            validate(name, arguments, schema)
        except (TypeError, ValueError) as exc:
            raise ToolError(str(exc)) from exc
        return await super().call_tool(name, arguments, context)
