"""Read-only analysis MCP endpoint. No implicit substitution of benchmark data."""

import asyncio
import time

from mcp.server.fastmcp import FastMCP

from core.planner import bind_summary
from core.schema import FIELDS, decode, validate
from serving import synthesis
from serving.cache import REPORTS
from serving.contracts import validate as validate_arguments
from serving.engine import run, structure, table
from serving.evidence import Evidence
from serving.indicators import value_selector
from serving.memory import remember, write_recap
from serving.model import complete
from serving.routing import route
from serving.scope import Intent
from serving.tools import register
from serving.verify import verify_answer
from serving.writer import Writer
from settings import CONFIG, EXECUTION, read


class ReadServer(FastMCP):
    async def list_tools(self):
        tools = await super().list_tools()
        return [
            tool.model_copy(update={"inputSchema": {**tool.inputSchema, "additionalProperties": False}})
            for tool in tools
        ]

    async def call_tool(self, name, arguments):
        tool = next((t for t in await self.list_tools() if t.name == name), None)
        if tool is None:
            raise ValueError("등록되지 않은 MCP 도구입니다.")
        validate_arguments(name, arguments, tool.inputSchema)
        return await super().call_tool(name, arguments)


mcp = ReadServer("MCP Analytics")
OPTIONS = read(CONFIG)["serve"]


@mcp.tool()
async def capabilities() -> dict:
    """지원하는 모델 경로와 실행 계획의 도구·인수 목록. 자료를 읽지 않습니다."""
    return {"mode": OPTIONS["mode"], "operations": FIELDS}


@mcp.tool()
async def coverage() -> dict:
    """DB에 실제 수록된 기간과 자료 범위를 확인합니다."""

    def read_coverage():
        with Evidence() as db:
            return db("coverage", {})["rows"][0]

    return await asyncio.to_thread(read_coverage)


def respond(question, *, context="", steps=None, compare_term="", options=None, infer=complete):
    """Keep database handles, cached queries and model selection local to each request."""
    opts = options or OPTIONS
    with Evidence() as reader:
        return _respond(question, context, steps, compare_term, opts, reader, infer)


def _respond(question, context, steps, compare_term, opts, reader, infer):
    def generate(prompt, budget):
        return infer(prompt, opts["writer"], budget, opts["port"])

    def decide(prompt, budget):
        return infer(prompt, opts["planner"], budget, opts["port"])

    started = time.monotonic()
    scope = (opts["mode"], opts["planner"])
    cached = REPORTS.get(scope, context)
    previous = cached["output"] if cached else None
    metrics = {"router_calls": 0, "rag_calls": 0}
    select_values = value_selector(question, generate, metrics)
    result = {"model": opts["planner"], "trace": [], "blocks": []}
    try:
        intent = Intent(question)
        if context and not previous:
            result["expired"] = True
            raise ValueError("선택한 결과가 만료됐습니다. 원래 조회를 다시 실행해 주세요.")
        planned_by_model = steps is None
        if planned_by_model:
            if not 1 <= len(question.strip()) <= EXECUTION["max_question_chars"]:
                raise ValueError("질문 길이를 확인하세요.")
            steps, outlook = route(
                question, previous, compare_term, opts["mode"], reader, decide, metrics, select_values
            )
        else:
            metrics["plan_source"] = "explicit"
            outlook = False
            if cached and cached["tool"] == "recap":
                raise ValueError("표를 분석하려면 조회 결과를 선택하세요.")
        steps = bind_summary(validate({"steps": steps}))
        result["route"] = steps[0]["op"] if steps[0]["op"] in ("answer", "clarify") else "plan"
        result["plan"] = steps
        target = steps[-1].get("target")
        sector_report = target == "company_report"
        request = None
        if target in {"synthesis", "company_report"}:
            request = synthesis.Request(question, (question,), outlook)
        if sector_report:
            metrics["sector_report"] = True
        planned = time.monotonic()
        metrics["interpretation_ms"] = round((planned - started) * 1000)
        if target == "recap":
            if not planned_by_model or not cached or cached["tool"] != "recap":
                raise ValueError("요약할 직전 답변이 없습니다.")
            plan = structure(steps)
            plan["nodes"][0].update(
                goal="직전 답변 근거 불러오기", status="완료", output="저장된 근거와 조회 한계"
            )
            plan["nodes"][1]["goal"] = "직전 답변 요약"
            metrics.update(cache_hits=1, mcp_calls=0, calculation_count=0)

            def write(prompt, budget):
                metrics["rag_calls"] += 1
                return generate(prompt, budget)

            try:
                result.update(write_recap(question, previous, context, write))
            except ValueError as exc:
                result.update(
                    heading="요약 검증 보류",
                    state="partial",
                    interaction="continue",
                    recapKey=context,
                    reportKey=previous.get("reportKey"),
                    mode="35B 요약 검증 보류",
                    note=" / ".join(filter(None, [str(exc), previous.get("note")])),
                    blocks=[{"kind": "text", "title": "검증된 이전 근거", "value": previous["summary"]}],
                )
            finally:
                metrics["rag_ms"] = round((time.monotonic() - planned) * 1000)
            written = result.get("responseMode") == "recap"
            plan["nodes"][1].update(
                status="완료" if written else "중단",
                calls=metrics["rag_calls"],
                output="직전 답변의 핵심 내용" if written else "요약 검증 보류",
            )
            result.update(executionPlan=plan, plan=steps)
        elif steps[0]["op"] == "clarify":
            metrics["mcp_calls"] = 0
            result.update(state="needs_input", heading="조건 확인", note=steps[0]["reason"])
        elif steps[0]["op"] == "answer":
            metrics.update(direct_answer_calls=1, mcp_calls=0)
            before = time.monotonic()
            reply = generate(
                [
                    {
                        "role": "system",
                        "content": "일반 질문에 한국어로 간결히 답하라. DB를 조회하지 않았으므로 실적과 순위는 추측하지 않는다.",
                    },
                    {"role": "user", "content": question},
                ],
                EXECUTION["answer_tokens"],
            )
            metrics["direct_answer_ms"] = round((time.monotonic() - before) * 1000)
            result.update(
                state="answered",
                heading="일반 답변 · 조회 없음",
                blocks=[{"kind": "text", "title": "", "value": reply}],
            )
        else:
            advise = intent.strategy and [s["op"] for s in steps] in (
                ["news", "summary"],
                ["previous", "summary"],
            )
            writer = Writer(question, intent, generate, metrics, advise, request, sector_report)
            frames = {}
            result["responseMode"] = "synthesis" if request else "steps"
            options = request.search_options(steps) if request else {}
            if sector_report:
                options["sector_report"] = True
            answer, output = run(
                steps,
                reader,
                previous,
                writer.summarize,
                None,
                select_values,
                verify_scope=True,
                frames=frames,
                advice=advise,
                synthesis=writer.synthesize if request else None,
                search_options=options,
                question=question,
            )
            if planned_by_model:
                verify_answer(question, steps, answer, output)
            metrics.update(answer.pop("timing"))
            metrics["cache_hits"] = sum(s["op"] == "previous" for s in steps)
            if metrics["cache_hits"]:
                result["interaction"] = "continue"
            result.update(answer)
            remember(result, output, frames, scope, steps, context, question=question)
            result["plan"] = steps
        metrics["execution_ms"] = round((time.monotonic() - planned) * 1000)
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        result.update(state="needs_input", heading="계획 확인 필요", note=str(exc)[:180])
    except (RuntimeError, OSError) as exc:
        result.update(
            state="runtime_error",
            heading="실행 중단",
            note=type(exc).__name__ + " · PC 자료 또는 모델 연결을 확인하세요.",
        )
    metrics["total_ms"] = round((time.monotonic() - started) * 1000)
    metrics["source_reads"] = reader.reads
    result["timing"] = metrics
    return result


@mcp.tool()
async def ask(question: str, context: str = "", compare_term: str = "") -> dict:
    """질문을 일반 대화·조건 확인·근거 조회로 분기합니다. 후속 질문에만 직전 결과의 reportKey 또는 recapKey를 전달합니다."""
    return await asyncio.to_thread(respond, question, context=context, compare_term=compare_term)


@mcp.tool()
async def read_result_table(context: str) -> dict:
    """저장한 표 전체를 다시 읽습니다. 조회를 다시 실행하지 않습니다."""
    saved = REPORTS.get((OPTIONS["mode"], OPTIONS["planner"]), context)
    if not saved or saved["tool"] == "recap":
        return {"expired": True}
    return table("", saved["output"]["rows"], preview=None)


@mcp.tool()
async def analyze_records(plan_json: str, context: str = "") -> dict:
    """검증된 JSON 계획에 따라 조회·조인·필터·순위·통계·기간 비교를 실행합니다."""
    steps = decode(plan_json)
    return await asyncio.to_thread(respond, "선행 결과를 요약해 주세요.", context=context, steps=steps)


register(mcp, respond)


if __name__ == "__main__":
    mcp.run(transport="stdio")
