"""Enforce tool arguments before MCP's typed conversion can discard extra fields."""
import re

from jsonschema import Draft202012Validator
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError


def validate(name, args, properties):
    unknown = set(args) - set(properties)
    if unknown:
        hint = " 기업 기사 내 검색어는 term입니다." if name == "search_portal_news" else ""
        raise ValueError(f"{name}에서 지원하지 않는 조회 조건입니다. {', '.join(sorted(unknown))}.{hint}")
    codes = [args[k] for k in ("stock_code", "left_code", "right_code") if k in args]
    if "stock_codes" in args:
        if not isinstance(args["stock_codes"], list) or not args["stock_codes"]:
            raise ValueError("기업 목록이 비어 있습니다.")
        codes.extend(args["stock_codes"])
    if any(not isinstance(c, str) or not re.fullmatch(r"[0-9]{6}", c) for c in codes) or len(set(codes)) != len(codes):
        raise ValueError("기업별 조회에는 확인한 여섯 자리 종목코드를 각각 입력해 주세요.")
    if name == "search_company" and not any(str(args.get(k) or "").strip() for k in ("company_name", "business_number")):
        raise ValueError("기업명 또는 사업자등록번호를 입력해 주세요.")
    if "query" in args and not str(args["query"] or "").strip():
        raise ValueError("검색어가 비어 있습니다.")
    if "limit" in args and (type(args["limit"]) is not int or not 1 <= args["limit"] <= 100):
        raise ValueError("표시 건수는 1~100건입니다. 전체 건수는 검색 결과의 일치 건수를 사용하세요.")
    for lower, upper, exclusive in (("date_from", "date_to_exclusive", True), ("year_from", "year_to", False)):
        a, b = args.get(lower), args.get(upper)
        if a and b and (a > b or exclusive and a == b):
            raise ValueError("조회 기간의 시작과 끝을 확인해 주세요.")


class ReadServer(MCPServer):
    """Validate against the public signatures, including tools outside the policy catalog."""

    async def list_tools(self):
        tools = await super().list_tools()
        return [t.model_copy(update={"input_schema": {**t.input_schema, "additionalProperties": False}})
                for t in tools]

    async def call_tool(self, name, arguments, context=None):
        tool = next((t for t in await self.list_tools() if t.name == name), None)
        if not tool:
            raise ToolError("등록되지 않은 MCP 도구입니다.")
        schema = tool.input_schema
        try:
            validate(name, arguments, schema["properties"])
        except (TypeError, ValueError) as exc:
            raise ToolError(str(exc)) from exc
        error = next(Draft202012Validator(schema).iter_errors(arguments), None)
        if error:
            missing = sorted(set(schema.get("required", ())) - set(arguments))
            keys = missing or list(map(str, error.absolute_path))
            hint = " 기업 지정 없이 기사를 찾으려면 search_news_topics를 사용하세요." if name == "search_portal_news" else ""
            raise ToolError(f"{name} 입력을 확인해 주세요. {', '.join(keys)}{hint}")
        return await super().call_tool(name, arguments, context)
