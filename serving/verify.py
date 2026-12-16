"""Check the plan against the request, then the returned records against the plan."""

import re
from itertools import pairwise

from serving.scope import Intent, search_field

SCHEMAS = {
    "companies": {"company", "sector", "code"},
    "filings": {"year", "count", "company", "code"},
    "news_counts": {"period", "count", "term"},
    "news": {"uid", "title", "date", "body", "media"},
    "patents": {"number", "date", "title", "abstract", "company", "code"},
    "papers": {"cn", "year", "title", "abstract", "citations", "affiliation"},
    "gap": {"year", "left_count", "right_count", "gap", "left", "right"},
    "total_gap": {"gap", "left", "right", "left_sum", "right_sum"},
    "group_filings": {"grp", "year", "count"},
    "paper_count": {"year", "count"},
    "patent_count": {"year", "count"},
    "unique_filings": {"year", "count", "verified"},
    "stats": {"sum", "n", "min", "max", "mean", "std", "median"},
}


def validate_plan(question, steps, previous):
    req = Intent(question)
    ops = {s["op"] for s in steps}
    if "clarify" in ops:
        return
    if (
        "answer" in ops
        and re.search("논문|특허|기사|뉴스|출원", question)
        and re.search("검색|조회|찾아|건수|최신|몇\\s*건", question)
    ):
        raise ValueError("자료 조회 질문에는 원천 조회 단계가 필요합니다.")
    if "news_values" in ops or "answer" in ops:
        return
    if re.search("기업별|회사별|보고서|리포트|종합", question) and "previous" not in ops:
        metrics = {k for s in steps if s["op"] == "business" for k in s["metrics"]}
        for pattern, key, domains in (
            ("논문", "paper_total", {"papers", "paper_count", "paper_companies", "related"}),
            ("뉴스|기사", "news_total", {"news", "news_counts"}),
            (
                "특허|출원",
                "patent_total",
                {
                    "patents",
                    "filings",
                    "patent_count",
                    "group_filings",
                    "unique_filings",
                    "ipc",
                    "related",
                },
            ),
        ):
            if not re.search(pattern, question) or ops & domains or key in metrics:
                continue
            if any(s.get("domain") == key.split("_")[0] for s in steps):
                continue
            raise ValueError(
                pattern.split("|")[0]
                + " 자료 조회가 계획에서 누락됐습니다. 요청한 각 자료를 별도 단계로 연결하세요."
            )
    if steps[-1].get("target") in {"synthesis", "company_report"}:
        from serving.metrics import TERMS, compact, relevant

        if relevant(question, previous):
            required = {key for key, pattern in TERMS.items() if re.search(pattern, compact(question))}
            supplied = {k for s in steps if s["op"] == "business" for k in s["metrics"]}
            if previous and "previous" in ops:
                supplied.update(previous["rows"][0])
            if required - supplied:
                raise ValueError(
                    "기업 지표 조회가 누락됐습니다. " + ", ".join(sorted(required - supplied))
                )
        if re.search(
            r"(?:뉴스|기사)(?:에서|로|에|의)?\s*(?:어떻게|내용|본문|근거|나타|드러|다루)", question
        ) and not ops & {"news", "previous"}:
            raise ValueError("기사 본문이 필요한 질문에는 news 조회를 포함하세요.")
    if (
        "similar" not in ops
        and re.search(r"유사도|비슷한.{0,12}점수", question)
        and "related" not in ops
    ):
        raise ValueError("유사도와 점수를 요구한 질문에는 similar를 포함하세요.")
    if (
        req.change
        and ops & {"news_counts", "filings", "patent_count", "previous"}
        and "compare" not in ops
    ):
        raise ValueError("기간 대비 변화량을 계산할 compare가 빠졌습니다.")
    if req.gap and "filings" in ops and not ops & {"gap", "total_gap"}:
        raise ValueError("비교 대상별 출원을 확보하고 격차를 계산하세요.")
    if req.cumulative and "total_gap" not in ops:
        raise ValueError("누적 합산을 마친 후 기업 간 차이를 계산하세요.")
    if (
        req.stat
        and not ops & {"stats", "summary"}
        and ops & {"paper_count", "news_counts", "patent_count"}
    ):
        raise ValueError("요청한 통계 계산이 빠졌습니다.")
    if req.join and len(ops & {"paper_count", "patent_count"}) == 2 and "join" not in ops:
        raise ValueError("두 기간 표의 공통 열을 지정하세요.")
    if req.narrative and "summary" not in ops and ops & {"news", "papers", "news_counts"}:
        raise ValueError("요청한 설명에 필요한 근거 조회와 요약을 포함하세요.")
    if req.terms and not any(all(s.get(k) == v for k, v in req.terms.items()) for s in steps):
        raise ValueError("포함·제외할 검색어를 한 문서에 적용하세요.")
    columns = {}
    for i, s in enumerate(steps, 1):
        op = s["op"]
        if op == "previous" and previous:
            columns[i] = set(previous["rows"][0])
            continue
        if op == "summary":
            continue
        if op == "business":
            columns[i] = {"code", "company", "size_code", "year", *s["metrics"]}
            continue
        if op == "rollup":
            columns[i] = {"count"}
            if s.get("key") == "citations":
                columns[i].update(SCHEMAS["stats"])
            if s.get("by") in ("year", "month", "media"):
                columns[i].add("period" if s["by"] == "month" else s["by"])
            continue
        source = columns.get(s.get("from"))
        if op in {"rank", "filter", "stats", "share", "join", "compare", "gap", "total_gap"}:
            keys = {s.get("key", "count")}
            if s.get("by"):
                keys.add(s["by"])
            if op in ("gap", "total_gap"):
                keys |= {"year", "company"}
            if source is not None and keys - source:
                raise ValueError(
                    f"{i}단계 연산에 필요한 열이 없습니다. 사용 가능 열 " + " ".join(sorted(source))
                )
            if op == "join":
                rhs = columns.get(s["right"])
                if rhs is not None and s["key"] not in rhs:
                    raise ValueError("오른쪽 표의 결합 열이 없습니다.")
            if source is not None and op not in SCHEMAS:
                more = {
                    "rank": {"rank"},
                    "compare": {"delta", "previous_count", "rate"},
                    "share": {"total", "share"},
                }
                if op != "join":
                    columns[i] = source | more.get(op, set())
        if op in SCHEMAS:
            columns[i] = SCHEMAS[op] | ({s["by"]} if op == "stats" and s.get("by") else set())
        if op in ("news", "news_counts", "papers", "patents") and "term" in s:
            domain = "news" if op == "news_counts" else op
            if domain in req.unbounded and any(
                k in s for k in ("years", "months", "window", "year_set")
            ):
                raise ValueError(f"{i}단계에 다른 자료의 기간을 적용하지 마세요.")
            for key, value in req.scope(op).items():
                if s.get(key) != value and not (op == "news" and s.get("from")):
                    raise ValueError(f"{i}단계의 {key} 기간과 질문을 일치시키세요.")
            field = search_field(req.clauses.get(op, question), op)
            if (
                field
                and s.get("field") != field
                and len(ops & {"news", "papers", "patents"}) == 1
                and not s.get("from")
            ):
                raise ValueError(f"{i}단계의 검색 범위는 {field}입니다.")
        if op in ("related", "patents", "news", "papers"):
            for key in ("number", "uid", "cn"):
                if s.get(key) and s[key] not in question:
                    raise ValueError("질문에 없는 문서 번호를 사용하지 마세요.")


def buckets(step):
    if not step.get("years"):
        return set()
    lo, hi = step["years"]
    years = step.get("year_set", list(range(lo, hi + 1)))
    if step.get("by", "month" if step["op"] == "news_counts" else "year") != "month":
        return set(map(str, years))
    a, b = step.get("months", [1, 12])
    start, stop = step.get("window", ["", "9999-12"])
    return {f"{y}-{m:02d}" for y in years for m in range(a, b + 1) if start <= f"{y}-{m:02d}" <= stop}


def record_issues(steps, data, *, sector_report=False):
    """Only observed rows can satisfy a step. Missing values are never imputed as zero."""
    for n, s in enumerate(steps, 1):
        rows = data.get(n)
        if not rows:
            continue
        op = s["op"]
        if op in {"news_counts", "paper_count", "patent_count", "group_filings"}:
            actual = {str(r.get("period", r.get("year"))) for r in rows}
            wanted = buckets(s)
            if wanted and actual != wanted:
                yield f"{n}단계 · 요청 기간 {len(wanted)}개와 반환 기간 {len(actual)}개를 모두 맞추지 못했습니다."
        if op in {"news", "papers", "patents", "related"}:
            for key in ("cn", "number", "uid"):
                if op != "related" and key in s and (len(rows) != 1 or str(rows[0].get(key)) != s[key]):
                    yield f"{n}단계 · 원문 번호가 일치하지 않습니다."
            for r in rows:
                date = str(r.get("date") or r.get("year") or "")
                if "years" in s and (
                    not date[:4].isdigit() or not s["years"][0] <= int(date[:4]) <= s["years"][1]
                ):
                    yield f"{n}단계 · 조회 문서의 연도가 요청과 다릅니다."
                    break
            if s.get("from") and op == "patents" and not sector_report:
                parent = data.get(s["from"], [])
                if {r.get("code") for r in rows} != {r.get("code") for r in parent}:
                    yield f"{n}단계 · 일부 기업의 문서가 빠졌습니다."
            if "top_cited" in s and any(
                r.get("rank", s["top_cited"] + 1) > s["top_cited"] for r in rows
            ):
                yield f"{n}단계 · 피인용 순위와 표시 범위를 확인하세요."
        if op == "similar" and (
            any("score" not in r for r in rows)
            or any(a["score"] < b["score"] for a, b in pairwise(rows))
        ):
            yield f"{n}단계 · 유사도 순위나 점수가 누락됐습니다."
        if op == "join" and s.get("how", "inner") == "inner":
            lhs = data.get(s["from"], [])
            rhs = data.get(s["right"], [])
            actual = {r.get(s["key"]) for r in rows}
            expected = {r.get(s["key"]) for r in lhs} & {r.get(s["key"]) for r in rhs}
            if actual != expected:
                yield f"{n}단계 · 결합할 기간 일부가 누락됐습니다."
        if (
            op == "share"
            and not s.get("by")
            and abs(sum(r["share"] for r in rows) - 100) > len(rows) * 0.000051
        ):
            yield f"{n}단계 · 비중 합계를 확인하세요."


def verify_answer(question, steps, answer, output):
    req = Intent(question)
    ops = {s["op"] for s in steps}
    issues = []
    checks = []
    if not answer.get("blocks") and not answer.get("note"):
        issues.append("표시할 결과와 조회 근거를 확인할 수 없습니다.")
    if steps[-1].get("target") in {"synthesis", "company_report"}:
        checks.append("종합 답변과 선행 근거")
        node = answer["executionPlan"]["nodes"][-1]
        if not node.get("analysis", {}).get("cited"):
            issues.append("종합 판단에 필요한 인용 근거를 확인하지 못했습니다.")
    if req.narrative and "summary" in ops:
        checks.append("서술 근거")
        if not any(
            n["status"] in {"완료", "일부 확인"} and s["op"] == "summary"
            for s, n in zip(steps, answer["executionPlan"]["nodes"])
        ):
            issues.append("요청한 설명을 완성하지 못했습니다.")
        for step, node in zip(steps, answer["executionPlan"]["nodes"]):
            if step["op"] != "summary" or node["status"] != "완료" or type(step.get("from")) is not int:
                continue
            parent = steps[step["from"] - 1]
            if parent["op"] != "news":
                continue
            clause = req.clauses.get("news", question)
            size = req.size("news")
            if (
                size
                and re.search(
                    r"(?:최신|최근)?\s*(?:뉴스|기사)\s*\d+\s*건(?!\s*(?:이상|이하|까지))", clause
                )
                and "최대" not in clause
            ):
                checks.append("기사별 근거 수")
                if node.get("evidenceCount", 0) != size:
                    issues.append(
                        f"요청한 기사 {size}건 중 {node.get('evidenceCount', 0)}건의 요약 근거를 확인했습니다."
                    )
    if "news_values" not in ops:
        for key, pattern, domains in (
            ("논문", "논문", {"papers", "paper_count", "paper_companies", "related"}),
            (
                "특허",
                "특허|출원",
                {
                    "patents",
                    "patent_count",
                    "filings",
                    "group_filings",
                    "unique_filings",
                    "ipc",
                    "related",
                },
            ),
            ("기사", "뉴스|기사", {"news", "news_counts"}),
        ):
            if not re.search(pattern, question):
                continue
            if "previous" in ops:
                continue
            checks.append(key)
            domain = {"논문": "paper", "특허": "patent", "기사": "news"}[key]
            linked = any(
                domain + "_total" in s.get("metrics", []) for s in steps if s["op"] == "business"
            )
            if not (linked or ops & domains or any(s.get("domain") == domain for s in steps)):
                issues.append(key + " 조회 누락")
        if req.rank and "news_counts" in ops and "rank" not in ops:
            issues.append("요청한 순위가 빠졌습니다.")
        for s, node in zip(steps, answer["executionPlan"]["nodes"]):
            if (
                s["op"] not in ("news", "papers", "patents", "related", "similar")
                or node["status"] != "완료"
            ):
                continue
            op = s["op"]
            size = req.size(op)
            if (
                not size
                or req.limit_filter
                or req.rank
                or re.search("최대|까지|이내|이하|건수|몇\\s*건", question)
            ):
                continue
            actual = s.get("limit", s.get("k", 10))
            if actual != size or (s is steps[-1] and len(output["rows"]) < size):
                issues.append(f"요청한 문서 수 {size}개를 확인하지 못했습니다.")
    if any(
        n.get("status") not in {"완료", "일부 확인"} for n in answer["executionPlan"]["nodes"]
    ) and not answer.get("note"):
        issues.append("완료하지 못한 조회가 있습니다.")
    if issues:
        answer.update(
            state="partial",
            heading="확인 가능한 결과",
            note=" / ".join(filter(None, [answer.get("note"), *issues])),
        )
        output["result_complete"] = False
    answer["validation"] = {
        "checked": checks,
        "satisfied": answer["state"] == "complete",
        "issues": issues,
    }
