"""Check the plan against the request, then the returned records against the plan."""

import re

from serving.scope import COUNT, DOC, DOMAINS, Intent, amount, search_field

SCHEMAS = {
    "companies": {"company", "sector", "code"},
    "filings": {"year", "count", "company", "code"},
    "news_values": {"value", "metric", "unit", "basis", "period", "date"},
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


def check_excerpt_fields(question, summary, columns):
    """A summary needs the selected text itself, even if an earlier step read it."""
    refs = summary["from"] if isinstance(summary["from"], list) else [summary["from"]]
    if summary.get("target") == "recap" or any(ref not in columns for ref in refs):
        return
    fields = set().union(*(columns[ref] for ref in refs))
    for kind, field in (("뉴스|기사", "body"), ("논문", "abstract")):
        pattern = (
            rf"(?:{kind})(?:들)?(?:의|을|를)?\s*(?:내용|본문|원문|초록|요약)"
            r"(?!(?:은|는|을|를)?\s*(?:제외|빼고|말고|없이))"
        )
        if field not in fields and re.search(pattern, question):
            raise ValueError(f"요약에 필요한 {field} 열이 있는 원문 표를 참조하세요.")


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
    if ops == {"news_values"} or "answer" in ops:
        return
    if (
        "business" in ops or re.search("기업별|회사별|보고서|리포트|종합", question)
    ) and "previous" not in ops:
        metrics = {k for s in steps if s["op"] == "business" for k in s["metrics"]}
        for pattern, key, domains in (
            ("논문", "paper_total", {"papers", "paper_count", "paper_companies", "related"}),
            ("뉴스|기사", "news_total", {"news", "news_counts", "news_values"}),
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
        from serving.business import relevant
        from serving.metrics import TERMS, compact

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
        ) and not ops & {"news", "previous", "news_values"}:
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
    if req.narrative and "summary" not in ops and ops & {"news", "papers", "news_counts", "paper_count"}:
        raise ValueError("요청한 설명에 필요한 근거 조회와 요약을 포함하세요.")
    if req.terms and not any(all(s.get(k) == v for k, v in req.terms.items()) for s in steps):
        raise ValueError("포함·제외할 검색어를 한 문서에 적용하세요.")
    # A branch can cover one or several requested intervals. Check the union per
    # search, otherwise an unrelated successful search can hide a missing year.
    split_years = {}
    requested = {y for a, b in req.windows for y in range(a, b + 1)}
    columns = {}
    for i, s in enumerate(steps, 1):
        op = s["op"]
        if op == "previous" and previous:
            columns[i] = set(previous["rows"][0])
            continue
        if op == "summary":
            check_excerpt_fields(question, s, columns)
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
            keys = {
                s.get("key", "value" if op == "compare" and source and "value" in source else "count")
            }
            if s.get("by"):
                keys.add(s["by"])
            if op in ("gap", "total_gap"):
                keys |= {"year", "company"}
            if source is not None and keys - source:
                if op == "compare" and source & {"cn", "uid", "number"}:
                    raise ValueError(
                        f"{i}단계 compare는 기간별 수치 전용입니다. 문서 내용 비교는 대상별 원문 조회 뒤 summary에 원문 표를 연결하세요. 건수 비교는 먼저 rollup으로 집계하세요."
                    )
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
        if op == "news_values" and s.get("by") == "year":
            columns[i].add("year")
        if op in ("news", "news_counts", "papers", "patents") and "term" in s:
            domain = "news" if op == "news_counts" else op
            if domain in req.unbounded and any(
                k in s for k in ("years", "months", "window", "year_set")
            ):
                raise ValueError(f"{i}단계에 다른 자료의 기간을 적용하지 마세요.")
            wanted = req.scope(op)
            if boundary := req.open_bound(domain):
                side, year = boundary
                span = s.get("years", [])
                if len(span) != 2 or span[side] != year or span[0] == span[1]:
                    raise ValueError(
                        f"{i}단계의 기간을 한 해로 좁히지 말고 질문의 기준 연도와 수록 범위를 반영하세요."
                    )
            if requested and not req.clauses and s.get("years") and not s.get("from"):
                lo, hi = s["years"]
                actual = set(s.get("year_set", range(lo, hi + 1)))
                if not actual or not actual <= requested or min(actual) < lo or max(actual) > hi:
                    raise ValueError(f"{i}단계의 기간이 비교 범위를 벗어납니다.")
                group = (op, s["term"], s.get("field"), tuple(s.get("also", [])))
                split_years.setdefault(group, set()).update(actual)
                wanted = {k: v for k, v in wanted.items() if k not in {"years", "year_set"}}
            for key, value in wanted.items():
                if s.get(key) != value and not (op == "news" and s.get("from")):
                    raise ValueError(f"{i}단계의 {key} 기간과 질문을 일치시키세요.")
            field = search_field(req.clauses.get(op, question), op)
            if (
                field
                and s.get("field") != field
                and (op in req.clauses or len(ops & {"news", "papers", "patents"}) == 1)
            ):
                raise ValueError(f"{i}단계의 검색 범위는 {field}입니다.")
            if op == "papers" and not s.get("from") and not previous:
                if "years" in s and not req.interval and not req.latest:
                    raise ValueError("질문에 없는 논문 발행 기간을 추가하지 마세요.")
                bare_topic = re.sub(r"\s+", "", s["term"] + "논문")
                if (
                    re.sub(r"\s+", "", question).rstrip("?.") == bare_topic
                    and s.get("field", "topic") != "topic"
                ):
                    raise ValueError(
                        "단순 논문 주제 검색은 제목과 키워드 범위인 field=topic을 사용하세요."
                    )
        if op == "news" and s.get("from") and (size := requested_articles(question)):
            if s.get("limit") != size:
                raise ValueError(f"{i}단계 news에 요청한 기사 수 limit={size}를 적용하세요.")
        if op in ("related", "patents", "news", "papers"):
            for key in ("number", "uid", "cn"):
                if s.get(key) and s[key] not in question:
                    raise ValueError("질문에 없는 문서 번호를 사용하지 마세요.")
    if any(covered != requested for covered in split_years.values()):
        raise ValueError("비교하는 각 자료에 필요한 기간을 모두 포함하세요.")


def requested_articles(question):
    """Bind an article limit to its noun, not an earlier company rank or patent threshold."""
    match = re.search(r"(?:기사|뉴스)(?:를|는|만)?\s*(?:최신|최근)?\s*" + COUNT.pattern, question)
    return amount(match)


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
                ids = s["from"] if isinstance(s["from"], list) else [s["from"]]
                expected = set(s.get("codes", [])) or {
                    r["code"] for i in ids for r in data.get(i, []) if r.get("code")
                }
                if expected and {r.get("code") for r in rows} != expected:
                    yield f"{n}단계 · 일부 기업의 문서가 빠졌습니다."
            if "top_cited" in s and any(
                r.get("rank", s["top_cited"] + 1) > s["top_cited"] for r in rows
            ):
                yield f"{n}단계 · 피인용 순위와 표시 범위를 확인하세요."
        if op == "similar" and (
            any("score" not in r for r in rows)
            or any(a["score"] < b["score"] for a, b in zip(rows, rows[1:]))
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


def document_limits(question, steps):
    """Bind distinct quantities to the named source rather than applying the first to all."""
    requests = [(i, s) for i, s in enumerate(steps) if s.get("op") in DOMAINS.values() and s.get("term")]
    text = question.casefold()
    anchors = sorted((text.find(s["term"].casefold()), i, s["op"]) for i, s in requests)
    if len(anchors) < 2 or anchors[0][0] < 0 or len({p for p, _, _ in anchors}) != len(anchors):
        return {}
    limits = {}
    for j, (start, i, op) in enumerate(anchors):
        section = text[start : anchors[j + 1][0] if j + 1 < len(anchors) else len(text)]
        docs = re.findall(DOC, section)
        counts = list(COUNT.finditer(section))
        if len(counts) != 1 or not docs or any(DOMAINS[d] != op for d in docs):
            return {}
        limits[i] = amount(counts[0])
    return limits


def verify_answer(question, steps, answer, output):
    req = Intent(question)
    ops = {s["op"] for s in steps}
    issues = []
    checks = []
    if req.single_window and "years" in req.interval:
        lo, hi = req.interval["years"]
        checks.append("요청한 연도와 실제 조회 범위")
        for t in answer.get("trace", []):
            if t.get("tool") not in (
                "filings",
                "business",
                "ipc",
                "unique_filings",
                "patent_count",
                "paper_count",
                "group_filings",
            ):
                continue
            years = t.get("args", {}).get("years")
            if not years or years[0] < lo or years[-1] > hi:
                issues.append("기간 미지정 또는 요청과 다른 기준 연도가 적용됐습니다.")
        for b in answer.get("blocks", []):
            keys = b.get("keys", [])
            if "year" not in keys or "code" not in keys or "size_code" not in keys:
                continue
            if any(
                str(row[keys.index("year")]).isdigit() and not lo <= int(row[keys.index("year")]) <= hi
                for row in b.get("rows", [])
            ):
                issues.append("재무 자료 기준 연도와 사용자 요청 연도가 일치하지 않습니다.")
    if req.linked_paper and not any(
        t.get("tool") == "related" and t.get("args", {}).get("number") for t in answer.get("trace", [])
    ):
        issues.append("기준 특허와 논문 간 연결을 조회하지 못했습니다.")
    if req.windows and req.content_compare:
        checks.append("비교 기간별 인용 근거")
        cited = {str(v)[:4] for v in output.get("cited_dates", ())}
        for lo, hi in req.windows:
            if not any(str(y) in cited for y in range(lo, hi + 1)):
                issues.append(f"{lo}~{hi}년 비교 근거 미확인")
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
                and (
                    req.by_article
                    or re.search(
                        r"(?:최신|최근)?\s*(?:뉴스|기사)\s*\d+\s*건(?!\s*(?:이상|이하|까지))", clause
                    )
                )
                and "최대" not in clause
            ):
                checks.append("기사별 근거 수")
                if node.get("evidenceCount", 0) != size:
                    issues.append(
                        f"요청한 기사 {size}건 중 {node.get('evidenceCount', 0)}건의 요약 근거를 확인했습니다."
                    )
    if ops != {"news_values"}:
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
            ("기사", "뉴스|기사", {"news", "news_counts", "news_values"}),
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
        limits = document_limits(question, steps)
        available = {
            b["step"]: len(b.get("rows", []))
            for b in answer.get("blocks", [])
            if b.get("step") and b.get("kind") == "table"
        }
        for index, (s, node) in enumerate(zip(steps, answer["executionPlan"]["nodes"])):
            if (
                s["op"] not in ("news", "papers", "patents", "related", "similar")
                or node["status"] != "완료"
            ):
                continue
            op = s["op"]
            if op == "papers" and "top_cited" in s:
                continue
            if op == "patents" and req.linked_paper:
                continue
            size = limits.get(index, req.size(op))
            if (
                not size
                or req.limit_filter
                or req.rank
                or re.search("최대|까지|이내|이하|건수|몇\\s*건", question)
            ):
                continue
            actual = s.get("limit", s.get("k", 10))
            if (
                actual != size
                or (index in limits and available.get(index + 1, size) < size)
                or (s is steps[-1] and len(output["rows"]) < size)
            ):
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
