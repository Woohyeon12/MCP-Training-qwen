"""Read-only analysis MCP endpoint. No implicit substitution of benchmark data."""

import asyncio
import json
import os
import re
import time
from functools import lru_cache
from threading import Lock
from typing import Literal

import contracts
import resident
from live_stdio import Reader
from mcp.server.mcpserver import Context

from core.planner import bind_summary
from core.schema import decode
from serving import brief as live_brief
from serving import insight
from serving import reference as live_reference
from serving import synthesis as live_synthesis
from serving.cache import REPORTS
from serving.constraints import MISSING_CONTEXT, absolute_turn
from serving.context import ACTIONS, TurnContext
from serving.engine import progress_blocks, run, structure, table
from serving.indicators import value_selector
from serving.memory import remember, write_recap
from serving.planner import conversation_messages, propose, recalled_text
from serving.research import Research
from serving.scope import Intent
from serving.tools import register
from serving.verify import verify_answer
from serving.writer import Writer
from settings import EXECUTION

mcp = contracts.ReadServer("MCP TEST · PC 로컬")


class LocalReader:
    """Pin one PC data release per session. Avoid transferring the register for every call."""

    def __init__(self):
        self.transport = Reader()
        self.registry = None
        self.release = None
        self.coverage = {}
        self.workers = {}
        self.lock = Lock()

    def __call__(self, name, args):
        with self.lock:
            if name == "companies" and not args and self.registry:
                return self.registry
            result = self.transport(name, args)
            release = result.get("release")
            if not release or self.release and release != self.release:
                raise ValueError("PC 데이터 버전이 바뀌었습니다. MCP TEST를 다시 시작하세요.")
            self.release = release
            if name == "coverage" and not args:
                self.coverage = result["rows"][0]
            if name == "companies" and not args:
                self.registry = result
            return result


reader = LocalReader()


@mcp.tool()
async def ktl_chat_status() -> dict:
    """PC 시험 자료의 수록 범위와 상주 모델 상태."""
    reader.workers = {
        model: await asyncio.to_thread(resident.model_status, model) for model in resident.ACTIVE
    }
    info = reader.workers["base"]
    result = await asyncio.to_thread(reader, "coverage", {})
    return dict(
        dataset="PC 로컬 자료",
        split="local",
        coverage=result["rows"][0],
        tools=len(await mcp.list_tools()),
        model=resident.CONFIG["model"],
        active_models=[
            name
            for name, worker in reader.workers.items()
            if name == "base" or worker.get("state") not in {"offline", "unverified"}
        ],
        model_workers=reader.workers,
        gpu=info.get("gpu"),
        model_state=info["state"],
        model_worker=info,
    )


@lru_cache(maxsize=1)
def tokenizer():
    # Use the resident model's template without importing the evaluation server or its datasets.
    from transformers import AutoTokenizer

    path = os.getenv("KTL_BASE_MODEL")
    if not path:
        raise RuntimeError("KTL_BASE_MODEL 설정을 확인하세요.")
    return AutoTokenizer.from_pretrained(path, local_files_only=True)


def generate(prompt, model, budget, metrics):
    tok = tokenizer()
    text = tok.apply_chat_template(
        prompt, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    ids = tok(text, add_special_tokens=False)["input_ids"]
    result = resident.generate(model, ids, budget, metrics)
    if not result.get("finished") or not result.get("text", "").strip():
        raise ValueError("모델이 응답을 완성하지 못했습니다.")
    return result["text"].strip()


def _interpret_prior(question, ref, history, scope, model, result, metrics, phase):
    back = ref["analysisBack"]
    if back > len(history or []):
        raise ValueError("이 대화에서 분석할 이전 요청을 찾지 못했습니다.")
    key = ref["key"]
    saved = REPORTS.get(scope, key)
    if saved is None and ref.get("restore"):
        # Restore at most one stand-alone, read-only request after a server restart.
        # No prior text, query plan or browser-supplied rows are accepted as a result.
        original = history[-back]["user"]
        phase("이전 결과의 보관 시간이 지나 원래 질문으로 PC 자료를 다시 확인합니다.")
        restored = respond(original, model)
        for key in ("gpu_queue_ms", "gpu_inference_ms"):
            metrics[key] += restored["timing"].get(key, 0)
        result["trace"] = restored.get("trace", [])
        metrics.update(
            restored=True,
            mcp_calls=len(result["trace"]),
            router_calls=restored["timing"].get("router_calls", 0),
            rag_calls=restored["timing"].get("rag_calls", 0),
            rag_ms=restored["timing"].get("rag_ms", 0),
            calculation_count=restored["timing"].get("calculation_count", 0),
        )
        key = restored.get("recapKey")
        saved = REPORTS.get(scope, key)
    if not saved:
        result["expired"] = True
        raise ValueError(
            "기존 조회 근거를 불러올 수 없습니다. 원래 조회 결과에서 추가 분석할 표를 선택해 주세요."
        )
    source = saved["output"]
    if saved["tool"] != "recap":
        # Keep the selected table isolated, even if it came from a multi-source answer.
        source = dict(
            basis=insight.selected_records(source),
            reportKey=key,
            report_title="선택한 자료 보고서",
            result_complete=True,
            rows=[],
            state="complete",
            note="",
        )
    route = ref.get("action", "insight")
    report = route == "report"
    previous = source.get("last_analysis") if report else None
    analysis = previous["kind"] if previous else ("digest" if report else route)
    operation = {
        "report": "보고서 작성",
        "digest": "요약",
        "insight": "해석",
        "titles": "제목 요약",
        "explain": "인용 근거 확인",
    }[route]
    heading = {
        "report": source.get("report_title", "조회 결과 보고서"),
        "digest": "이전 조회 결과 요약",
        "titles": "이전 검색 결과 · 제목 기준 요약",
        "explain": "이전 결과의 항목 확인",
        "insight": "이전 자료에서 도출한 인사이트",
    }[route]
    metrics.update(cache_hits=int(not metrics.get("restored")), plan_source="evidence")
    if not metrics.get("router_calls") or metrics.get("restored"):
        metrics["analysis_back"] = back
    result.update(
        route=route,
        responseMode=route,
        interaction="continue",
        heading=heading,
        mode="35B · 이전 자료 " + operation,
        reportKey=source.get("reportKey"),
    )
    if saved["tool"] == "recap":
        result["recapKey"] = key
    if route == "explain":
        result.update(
            mode="자료 번호 대조 · PC 로컬",
            blocks=insight.explain_position(question, source, ref.get("item_index")),
            state="complete",
            note="",
        )
        return
    if route == "titles":
        phase("이전 검색에서 확보한 제목만 대조하고 있습니다.")
    elif report:
        result["originalQuestion"] = source.get("question", "")
        phase("이전 결과와 인용 근거를 확인해 보고서를 구성합니다.")
    else:
        phase(
            "이전 조회 자료에서 핵심 내용을 요약하고 인용 근거를 대조합니다."
            if route == "digest"
            else "직전 조회에서 확인한 자료를 대조해 시사점을 정리합니다."
        )

    def write(prompt, n):
        metrics["rag_calls"] += 1
        return generate(prompt, model, n, metrics)

    start = time.monotonic()
    initial_calls = metrics["rag_calls"]
    try:
        if previous:
            blocks = source["last_" + analysis]
            total, used = previous["total"], previous["used"]
            result["mode"] = "직전 분석으로 보고서 작성 · PC 로컬"
            metrics["reused_analysis"] = True
        else:
            evidence = insight.title_source(question, source) if route == "titles" else source
            blocks, total, used = insight.interpret(
                question, evidence, write, digest=analysis in ("digest", "titles")
            )
            if route == "titles":
                blocks[0]["title"] = "제목에서 확인한 내용"
                blocks.append(
                    dict(
                        kind="text",
                        title="사용 자료",
                        value="이전 조회의 제목만 사용했습니다. 본문과 초록은 제외했습니다.",
                    )
                )
            if analysis == "digest" and metrics["rag_calls"] == initial_calls:
                metrics["calculation_count"] += 1
                result["mode"] = "기간별 수치 요약 · PC 로컬"
        metrics.update(evidence_groups=total, cited_groups=used)
        note = ""
        if source.get("state", "complete") != "complete":
            note = "이전 답변에서 확인된 자료만 반영했습니다. " + source.get("note", "")
        if used < total:
            note = (
                note + " " + f"이전 자료 {total}개 묶음 중 인용이 확인된 {used}개만 반영했습니다."
            ).strip()
        if blocks[0].get("coverageIssue"):
            note = (note + " " + blocks[0]["coverageIssue"]).strip()
        if report and analysis != "observed":
            blocks_for_display = insight.report_sections(blocks)
        else:
            blocks_for_display = blocks
        result.update(blocks=blocks_for_display, state="partial" if note else "complete", note=note)
        if not previous:
            # Keep the latest checked analysis and its coverage. Formatting never nests reports.
            source["last_" + analysis] = blocks
            source["last_analysis"] = dict(kind=analysis, total=total, used=used)
            source.update(
                summary=blocks[0]["value"][:1300],
                citations=next((b for b in blocks if b.get("citations")), None),
            )
            cached_key = REPORTS.put(scope, dict(tool="recap", arguments={}, output=source))
            if cached_key:
                result["recapKey"] = cached_key
    except ValueError as exc:
        if source.get("last_" + route):
            result.update(
                state="partial",
                heading=f"직전 {operation} 다시 보기",
                blocks=source["last_" + route],
                note=f"새 {operation}의 인용을 확인하지 못해 같은 자료로 검증한 직전 답변을 표시합니다.",
            )
        else:
            result.update(state="partial", heading=operation + " 근거 확인 필요", note=str(exc))
    finally:
        if metrics["rag_calls"] > initial_calls:
            metrics["rag_ms"] = metrics.get("rag_ms", 0) + round((time.monotonic() - start) * 1000)


def respond(
    question,
    model="base",
    context="",
    steps=None,
    notify=None,
    compare_term="",
    history=None,
    reference=None,
    on_update=None,
):
    if model not in resident.ACTIVE:
        raise ValueError("사용할 수 없는 모델입니다.")
    started = time.monotonic()

    def phase(label):
        if on_update:
            on_update(dict(kind="phase", label=label))

    def publish_evidence(block):
        if on_update:
            on_update(dict(kind="evidence", label=block["title"], blocks=progress_blocks([block])))

    scope = ("local", model)
    cached = REPORTS.get(scope, context)
    previous = cached["output"] if cached else None
    metrics = {
        "gpu": reader.workers.get(model, {}).get("gpu"),
        "gpu_queue_ms": 0,
        "gpu_inference_ms": 0,
        "router_calls": 0,
        "rag_calls": 0,
        "policy_calls": 0,
        "mcp_calls": 0,
        "cache_hits": 0,
        "calculation_count": 0,
    }
    result = {
        "model": model,
        "mode": "PC 로컬 · 실행 계획",
        "revision": 7,
        "trace": [],
        "blocks": [],
        "sourceMode": "local",
    }
    original = None
    try:
        ref = live_reference.validate_reference(reference)
        if "analysisBack" in ref:
            if (
                steps is not None
                or context
                or compare_term
                or not 1 <= len(question.strip()) <= EXECUTION["max_question_chars"]
            ):
                raise ValueError("한 번에 한 조회 결과만 해석할 수 있습니다.")
            _interpret_prior(question, ref, history, scope, model, result, metrics, phase)
            elapsed = round((time.monotonic() - started) * 1000)
            metrics.update(remote_total_ms=elapsed, execution_ms=elapsed)
            result["timing"] = metrics
            return result
        turns = None
        if steps is None and (history or context) and not compare_term and not ref:
            turns = TurnContext(history, scope, context)
            # Keep opaque result IDs away from both conversation and planning prompts.
            history = [
                {k: v for k, v in turn.items() if k in ("user", "assistant", "clarification", "refined")}
                for turn in history or []
            ]
            if context and not cached:
                result["expired"] = True
                raise ValueError("선택한 표가 만료되었습니다. 원래 조회를 다시 실행해 주세요.")
        intent = Intent(question)
        # A candidate only supplies column names until the model explicitly refers back.
        possible = REPORTS.get(scope, ref.get("key")) if not context else None
        candidate = possible["output"] if possible and possible["tool"] != "recap" else None
        if (
            context
            and not previous
            and not (
                steps is None and context == ref.get("key") and (ref.get("cited") or ref.get("listed"))
            )
        ):
            result["expired"] = True
            raise ValueError(
                "선택한 결과의 보관 시간이 지났거나 서버가 재시작됐습니다. 원래 조회를 다시 실행해 주세요."
            )
        planned_by_model = steps is None
        if planned_by_model:
            if not 1 <= len(question.strip()) <= EXECUTION["max_question_chars"]:
                raise ValueError("질문 길이를 확인하세요.")
            # Reuse catalogue metadata from the status handshake. A greeting never opens the data source.
            coverage = reader.coverage

            def ask(prompt, n):
                return generate(prompt, model, n, metrics)

            def research(brief):
                planned = time.monotonic()
                metrics.update(
                    interpretation_ms=round((planned - started) * 1000), plan_source="observed"
                )
                phase("요청한 자료별로 원문을 확인하고 후속 조회를 결정합니다.")
                investigation = Research(question, brief, reader, ask, metrics, notify, on_update)
                answer, output, frames, steps = investigation.run()
                result.update(answer, mode="35B 단계별 조회 · PC 로컬", revision=8)
                live_reference.paper_citations(result, output)
                remember(
                    result,
                    output,
                    frames,
                    scope,
                    steps,
                    context,
                    question=question,
                    groups=investigation.groups,
                )
                metrics.update(
                    execution_ms=round((time.monotonic() - planned) * 1000),
                    remote_total_ms=round((time.monotonic() - started) * 1000),
                )
                result["timing"] = metrics
                return result

            if not (
                turns
                or context
                or compare_term
                or metrics.get("refined")
                or (candidate and re.search(r"이전|앞서|그중|그[거건]|방금|위의|직전|번째", question))
            ):
                brief = live_brief.extract(intent, ask, metrics)
                if brief:
                    return research(brief)

            def draft_plan(prompt, n):
                if metrics.get("plan_retry"):
                    phase("요청 조건과 조회 계획을 다시 대조하고 있습니다.")
                return generate(prompt, model, n, metrics)

            steps, outlook, original = propose(
                question,
                coverage,
                previous,
                compare_term,
                draft_plan,
                metrics,
                candidate=candidate,
                reference=ref,
                turns=turns,
            )
            if turns:
                choice = turns.choice
                metrics["context"] = choice.describe()
                if choice.source == "clarification":
                    metrics["refined"] = True
                context, previous = choice.key, choice.table
                cached = REPORTS.get(scope, context) if context else None
                question = choice.question
                intent = Intent(question)
            if steps[0]["op"] == "research":
                return research(steps[0]["brief"])
            if steps[0]["op"] in ACTIONS:
                lookup = dict(
                    action=steps[0]["op"],
                    key=context or ref["key"],
                    analysisBack=choice.back if turns else 0,
                    item_index=choice.item if turns else None,
                )
                metrics["interpretation_ms"] = round((time.monotonic() - started) * 1000)
                _interpret_prior(question, lookup, history, scope, model, result, metrics, phase)
                elapsed = round((time.monotonic() - started) * 1000)
                metrics.update(
                    remote_total_ms=elapsed, execution_ms=elapsed - metrics["interpretation_ms"]
                )
                result["timing"] = metrics
                return result
            if (
                steps[0]["op"] in ("continue", "answer", "recall")
                and not history
                and not previous
                and MISSING_CONTEXT.search(question)
            ):
                steps = [
                    dict(
                        op="clarify",
                        reason="현재 대화에 이전 기업 정보가 없습니다. 비교할 기업명을 알려 주세요.",
                    )
                ]
            elif (
                not turns
                and steps[0]["op"] in ("continue", "recall")
                and (ordinal := absolute_turn(question))
            ):
                if not history or len(history) >= 6 or ordinal > len(history):
                    steps = [
                        dict(
                            op="clarify",
                            reason="현재 참조 가능한 대화 범위로는 요청하신 순번을 확인할 수 없습니다.",
                        )
                    ]
                else:
                    steps = [
                        dict(
                            op="recall",
                            speaker=steps[0].get("speaker", "user"),
                            back=len(history) - ordinal + 1,
                        )
                    ]
            if steps[0]["op"] == "previous" and not previous and candidate:
                previous, context, cached = candidate, ref["key"], possible
            if (
                previous
                and steps[0]["op"] == "previous"
                and ref.get("cited")
                and not compare_term
                and len(steps) > 1
                and steps[1]["op"] in {"rank", "stats", "filter"}
            ):
                previous = live_reference.cited_table(previous, ref)
            if context and not previous and steps[0]["op"] not in {"fields", "recall", "clarify"}:
                result["expired"] = True
                raise ValueError("이전 표의 보관 시간이 지났습니다. 원래 조회를 다시 실행해 주세요.")
            result["mode"] = "35B 실행계획 · PC 로컬"
        else:
            # Direct tool menu / saved plan replay has explicit, user-specified arguments.
            metrics["plan_source"] = "explicit"
            outlook = False
            if cached and cached["tool"] == "recap":
                raise ValueError("표를 분석하려면 조회 결과를 선택하세요.")
        steps = bind_summary(steps)
        action = steps[0]
        result["route"] = (
            action["op"] if action["op"] in {"answer", "clarify", "recall", "continue"} else "plan"
        )
        target = steps[-1].get("target")
        sector_report = target == "company_report"
        request = live_synthesis.Request.from_plan(question, steps, outlook)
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
            if notify:
                notify(plan)
            metrics.update(cache_hits=1, mcp_calls=0, calculation_count=0)

            def write(prompt, budget):
                metrics["rag_calls"] += 1
                return generate(prompt, model, budget, metrics)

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
                    blocks=[dict(kind="text", title="검증된 이전 근거", value=previous["summary"])],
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
        elif action["op"] == "fields":
            result.update(
                live_reference.show_fields(action, previous or candidate, ref, reader, table, metrics)
            )
            if turns:
                metrics["context"]["positions"] = action.get("positions", [])
                metrics["context"]["fields"] = action["fields"]
        elif steps[0]["op"] == "clarify":
            metrics["mcp_calls"] = 0
            result.update(
                state="needs_input", mode="35B 조건 확인", heading="조건 확인", note=steps[0]["reason"]
            )
        elif action["op"] == "recall" or (action["op"] == "continue" and not history):
            metrics["mcp_calls"] = 0
            if (
                history
                and action["back"] <= len(history)
                and history[-action["back"]].get(action["speaker"])
            ):
                metrics["recall_offset"] = action["back"]
            result.update(
                state="answered",
                mode="현재 대화",
                heading="대화 기록",
                interaction="acknowledge",
                blocks=[dict(kind="text", title="", value=recalled_text(action, history))],
            )
        elif action["op"] in {"answer", "continue"}:
            metrics["mcp_calls"] = 0
            metrics["direct_answer_calls"] = 1
            before = time.monotonic()
            recent = history if action["op"] == "continue" else None
            if recent and turns:
                recent = recent[: len(recent) - choice.back + 1]
            if recent:
                metrics["history_used"] = len(recent)
            phase(
                "대화 기록을 참고해 답변을 작성하고 있습니다." if recent else "답변을 작성하고 있습니다."
            )
            reply = generate(
                conversation_messages(question, recent), model, EXECUTION["answer_tokens"], metrics
            )
            metrics["direct_answer_ms"] = round((time.monotonic() - before) * 1000)
            result.update(
                state="answered",
                mode="35B 대화 이어가기" if recent else "35B 일반 대화",
                heading="일반 답변 · 조회 없음",
                blocks=[dict(kind="text", title="", value=reply)],
            )
        else:
            advise = intent.strategy and [s["op"] for s in steps] in (
                ["news", "summary"],
                ["previous", "summary"],
            )

            writer = Writer(
                question,
                intent,
                lambda prompt, budget: generate(prompt, model, budget, metrics),
                metrics,
                advise,
                request,
                sector_report,
                phase,
                publish_evidence if on_update else None,
            )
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
                notify,
                value_selector(question, writer.generate, metrics),
                verify_scope=True,
                frames=frames,
                advice=advise,
                synthesis=writer.synthesize if request else None,
                search_options=options,
                on_update=on_update,
                question=question,
            )
            if planned_by_model:
                verify_answer(question, steps, answer, output)
            metrics.update(answer.pop("timing"))
            metrics["cache_hits"] = sum(s["op"] == "previous" for s in steps)
            if metrics["cache_hits"]:
                result["interaction"] = "continue"
            result.update(answer)
            live_reference.paper_citations(result, output)
            if (
                frames
                and output.get("cited_ids")
                and frames[max(frames)]["rows"] is output["rows"]
                and sum(s["op"] == "papers" for s in steps) < 2
            ):
                frames[max(frames)]["cited_ids"] = output["cited_ids"]
            remember(result, output, frames, scope, steps, context, question=question)
            result["plan"] = steps
        metrics["execution_ms"] = round((time.monotonic() - planned) * 1000)
    except (ValueError, TypeError, KeyError) as exc:
        result.update(state="needs_input", heading="계획 확인 필요", note=str(exc)[:180])
    except resident.Busy as exc:
        result.update(state="busy", heading="모델 사용 대기", note=str(exc))
    except (RuntimeError, OSError) as exc:
        result.update(
            state="runtime_error",
            heading="실행 중단",
            note=type(exc).__name__ + " · PC 자료 또는 모델 연결을 확인하세요.",
        )
    if original is not None:
        metrics["routing_adjusted"] = original != steps
    metrics["remote_total_ms"] = round((time.monotonic() - started) * 1000)
    result["timing"] = metrics
    return result


def progress_channel(ctx):
    """Bind progress to this MCP call only. A closed viewer must not invalidate the result."""
    loop = asyncio.get_running_loop()
    total = done = 0

    def send(event):
        msg = json.dumps(event, ensure_ascii=False)
        task = asyncio.run_coroutine_threadsafe(ctx.report_progress(done, total or None, msg), loop)
        try:
            task.result(timeout=3)
        except (RuntimeError, ValueError, TimeoutError, ConnectionError):
            task.cancel()

    def start(plan):
        nonlocal total
        total = len(plan["nodes"])
        send({"type": "execution_plan", "plan": plan})

    def update(value):
        nonlocal done
        if value["kind"] == "step":
            done = value["node"]["id"]
        send({"type": "execution_update", "value": value})

    return start, update


@mcp.tool()
async def ask_ktl_alpha(
    question: str,
    ctx: Context,
    model: Literal["base", "grpo"] = "base",
    context: str = "",
    compare_term: str = "",
    history: list[dict[str, str]] | None = None,
    reference: dict | None = None,
) -> dict:
    """질문에 맞춰 조회, 연산, 근거 요약을 순서대로 실행."""
    if history and (
        len(history) > EXECUTION["history_turns"]
        or any(
            set(t) - {"user", "assistant", "clarification", "refined", "reportKey", "recapKey", "reset"}
            or not t.get("user", "").strip()
            or any(t[key] != "yes" for key in ("clarification", "refined", "reset") if key in t)
            or any(
                not re.fullmatch(r"[a-zA-Z0-9_-]{32}", t[k]) for k in ("reportKey", "recapKey") if k in t
            )
            or ("clarification" in t and not t.get("assistant", "").strip())
            or len(t["user"]) > EXECUTION["max_question_chars"]
            or len(t.get("assistant", "")) > EXECUTION["history_reply_chars"]
            for t in history
        )
    ):
        raise ValueError("대화 기록의 길이와 사용자·답변 항목을 확인하세요.")
    start, update = progress_channel(ctx)
    return await asyncio.to_thread(
        respond,
        question,
        model,
        context,
        None,
        start,
        compare_term,
        history,
        reference,
        on_update=update,
    )


@mcp.tool()
async def read_result_table(context: str, model: Literal["base", "grpo"] = "base") -> dict:
    """Load a cached table for export. Never execute a new search."""
    from serving.engine import table

    saved = REPORTS.get(("local", model), context) if model in resident.ACTIVE else None
    if not saved or saved["tool"] == "recap":
        return {"expired": True}
    return table("", saved["output"]["rows"], preview=None)


@mcp.tool()
async def analyze_records(
    plan_json: str, ctx: Context, context: str = "", model: Literal["base", "grpo"] = "base"
) -> dict:
    """분석 · 단계별 연산 실행
    JSON 계획의 조회·조인·필터·순위·통계·기간 비교를 실행합니다. SQL은 받지 않습니다."""
    start, update = progress_channel(ctx)
    return await asyncio.to_thread(
        respond, "선행 결과를 요약해 주세요.", model, context, decode(plan_json), start, on_update=update
    )


register(mcp, respond)


if __name__ == "__main__":
    mcp.run(transport="stdio")
