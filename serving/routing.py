"""One routing decision. A general answer must not need a data source."""

from core.schema import MAX_STEPS
from core.trajectory import Session
from core.validator import Fault
from serving.evidence import Lookup
from serving.planner import check, propose
from serving.synthesis import OUTLOOK
from settings import EXECUTION


def route(question, previous, compare_term, mode, reader, decide, metrics, select_values=None):
    if mode == "steps":
        steps, outlook, _ = propose(question, {}, previous, compare_term, decide, metrics)
        return steps, outlook
    if mode != "trajectory":
        raise ValueError("Unknown planning mode")
    prompt = question
    if compare_term:
        if not previous:
            raise ValueError("비교할 직전 표가 필요합니다.")
        prompt += "\n직전 검색과 동일한 조건으로 비교할 검색어 " + compare_term
    lookup = Lookup(reader, previous, select_values)

    def fetch(index, step, parents):
        first = session.steps.get(1, {})
        lookup.q.sector_report = bool(
            first.get("op") == "business"
            and first.get("sector")
            and session.plan[-1]["tool"] == "summary"
            and step.get("from") == 1
            and step.get("limit") == 1
        )
        return lookup(index, step, parents)

    session = Session({"question": prompt, "context": previous}, fetch)
    for _ in range(MAX_STEPS + 1):
        metrics["router_calls"] += 1
        try:
            session.issue(decide(session.history, EXECUTION["trajectory_tokens"]))
        except Fault as exc:
            cause = exc.__cause__
            if isinstance(cause, ValueError):
                raise cause from None
            raise ValueError(f"실행 계획 검증 실패 · {exc.kind} · {exc}") from exc
        if session.closed:
            steps = session.ordered()
            check(question, {"steps": steps}, {}, previous, compare_term)
            metrics.update(plan_source="trajectory", proposed_ops=[s["op"] for s in steps])
            return steps, bool(OUTLOOK.search(question))
    raise ValueError("작업 종료를 확인하지 못했습니다.")
