"""Bind the model's entities and operations to explicit scopes before planning."""

import json
import re

from core.planner import decode, indicator_name, messages, value_request
from core.schema import validate
from serving.scope import COUNT, TOKEN, Intent, amount, search_field
from serving.summary import prepare_summary
from serving.verify import validate_plan
from settings import prompt as load_prompt

GUIDANCE = "\n" + load_prompt("intent/guidance")


def planning_messages(question, ranges, previous=None, issue=None):
    """Use the same question-only planning instructions for serving and offline training."""
    prompt = messages(question, list(previous["rows"][0]) if previous else None, issue)
    prompt[0]["content"] += (
        "\n로컬 수록 범위 "
        + json.dumps(ranges, ensure_ascii=False)
        + ". 사용자 지정 연도는 변경하지 않는다."
    )
    prompt[0]["content"] += (
        "\n[자료 종류와 주제를 분리한 예시] 표기: 항공뉴스가 늘어난 달 → 자료 종류는 뉴스이며 term은 항공이다. "
        "붙어 있는 뉴스도 제거한다. 광학논문 → term은 광학. 질문에 언급한 문서 종류를 검색 대상 문자열에 포함하지 않는다."
    )
    if previous:
        prompt[0]["content"] += (
            '\n직전 표를 이용할 때 첫 단계는 반드시 {"op":"previous"}로 출력하고 그 표 번호는 1이다. '
            "0이나 문자열을 표 번호로 사용하지 않는다. 예시: 직전 표의 기업별 평균 → "
            '{"steps":[{"op":"previous"},{"op":"stats","from":1,"key":"count","by":"company"}]}'
        )
        if previous.get("news_filter"):
            prompt[0]["content"] += "\n직전 뉴스 검색 조건 " + json.dumps(
                previous["news_filter"], ensure_ascii=False
            )
    prompt[0]["content"] += GUIDANCE
    if Intent(question).strategy:
        prompt[0]["content"] += (
            "\n사업 방향을 제안하는 요청이다. 개별 기업이 명시되면 news에 질문의 기업명만 term으로 넣고 "
            "범위 지정이 없으면 field=title, limit=10으로 조회한다. 이어서 summary target=articles로 "
            "연결한다. 회사가 여럿이면 각각 조회한다. 주체가 불분명하면 명확히 물어본다."
        )
    return prompt


def append(plan, op, source=None, **kwargs):
    step = {"op": op, **kwargs}
    if source is not None:
        step["from"] = source
    plan.append(step)
    return len(plan)


def ordered(items):
    return list(dict.fromkeys(x.strip() for x in items if isinstance(x, str) and x.strip()))


def finish_series(plan, req, source, metric="count", group=None):
    """Apply transformations to the correct measure. Never rank a monthly total as a delta."""
    if req.limit_filter:
        source = append(plan, "filter", source, **req.limit_filter)
    if req.change:
        source = append(plan, "compare", source)
        metric = "rate" if re.search("증감률|증가율|감소율", req.question) else "delta"
        if re.search(r"증가한|늘어난|줄어든|감소한", req.question):
            source = append(plan, "filter", source, key=metric, cmp="lt" if req.low else "gt", value=0)
    if req.annual_share:
        source = append(plan, "share", source, key=metric)
    if req.rank:
        source = append(
            plan,
            "rank",
            source,
            key=metric,
            order="asc" if req.low else "desc",
            k=req.rank,
            **({"by": group} if group else {}),
        )
    if req.stat:
        source = append(plan, "stats", source, key=metric, **({"by": group} if group else {}))
    return source


def follow_up(req, previous):
    if not previous or not previous.get("rows"):
        return
    s = req.question
    if previous.get("news_filter") and re.search("기사|뉴스", s) and re.search("최근|최신|제목|날짜", s):
        return [dict(op="news", **previous["news_filter"], limit=req.cap or 10)]
    if (req.rank or req.change or req.stat) and "count" in previous["rows"][0] and not req.interval:
        plan = [dict(op="previous")]
        finish_series(plan, req, 1)
        return plan


def terms_for_news(req, steps):
    text = req.question
    if req.terms:
        return [req.terms["term"]]
    if len(req.quoted) == 1 and "논문" not in text:
        return req.quoted
    if m := re.search(
        r"(?:제목|본문)(?:에서|에)\s*(?:정확히\s*)?"
        + TOKEN
        + r"(?:이|가|를|을)\s*(?:들어|나오|있|검색)",
        text,
    ):
        return [m[1]]
    terms = ordered(t.get("term") for t in steps if t["op"] in ("news", "news_counts"))
    explicit = ordered(re.findall(r"(?:^|\s)([a-zA-Z0-9가-힣]+)\s+(?:뉴스|기사)", text))
    explicit = [
        t
        for t in explicit
        if not re.match(
            r"(?:\d+[년월분기]|상반기|하반기|관련|최근|최신|달|해|건|수록된|들어간|없는|나온|모든|전체|각|그|세|두|한)$",
            t,
        )
    ]
    if (
        len(explicit) > 1 and re.search("뉴스와|기사와|기사랑|뉴스랑|뉴스 및|기사 및", text)
    ) or not terms:
        return explicit or terms
    return terms


def news_series(req, steps):
    s = req.question
    terms = terms_for_news(req, steps)
    if not terms:
        return
    by = "month" if req.month else "year"
    field = search_field(s, "news") or "title"
    original = next((x for x in steps if x["op"] in {"news", "news_counts"}), {})
    args = {k: original[k] for k in ("also", "exclude", "logic") if k in original}
    if req.terms:
        args = {k: v for k, v in req.terms.items() if k != "term"}
    plan = []
    for term in terms:
        append(plan, "news_counts", term=term, by=by, field=field, **req.scope("news"), **args)
    if req.join and len(plan) > 1:
        for right in range(2, len(plan) + 1):
            append(plan, "join", 1 if right == 2 else len(plan), right=right, key="period", how="inner")
        return plan
    if len(terms) > 1:
        # A side-by-side comparison needs no additional join or company gap.
        # Do not discard a requested filter, derived value or dependent step.
        if (
            req.rank
            or req.change
            or req.stat
            or req.limit_filter
            or req.annual_share
            or req.gap
            or any(t not in s for t in terms)
            or set(args) & {"also", "logic"}
            or any(x["op"] not in {"news_counts", "gap", "join", "summary", "compare"} for x in steps)
            or any(
                any(
                    x.get(k) != original.get(k)
                    for k in ("field", "years", "window", "months", "exclude")
                )
                for x in steps
                if x["op"] == "news_counts"
            )
        ):
            return
        if req.narrative:
            append(plan, "summary", list(range(1, len(plan) + 1)), target="table")
        return plan
    source = finish_series(plan, req, 1)
    if req.narrative:
        if req.rank or re.search("기사.{0,5}내용|뉴스.{0,5}내용", s):
            doc = append(
                plan,
                "news",
                source if req.rank else None,
                term=terms[0],
                field=field,
                limit=8,
                **args,
                **req.scope("news"),
            )
            append(plan, "summary", doc, target="articles")
        else:
            append(plan, "summary", source, target="table")
    return plan


def enterprise(req, steps):
    s = req.question
    if re.search(r"논문|뉴스|기사", s) and re.search(r"보고서|종합|리포트", s):
        # The patent-only shortcut cannot implement a multi-source report.
        return
    names = ordered(
        name
        for x in steps
        if x["op"] == "companies"
        for name in (x["names"] if isinstance(x.get("names"), list) else [x.get("names")])
    )
    groups = ordered(x.get("group") for x in steps if x["op"] == "group_filings")
    group_match = re.search(
        r"(?:기업집단\s+([가-힣a-zA-Z0-9]+)|([가-힣a-zA-Z0-9]+?)\s*그룹)\s*(?:전체|합산|소속|의)", s
    )
    if group_match:
        groups = [group_match[1] or group_match[2]]
        names = [n for n in names if re.sub(r"\s*그룹$", "", n) not in groups]
        if m := re.search(TOKEN + r"\s+(?:단독|한\s*회사|법인만)", s):
            names = ordered(names + [m[1]])
    if not names and not groups:
        return
    plan = [dict(op="group_filings", group=g, **req.scope("group_filings")) for g in groups]
    if not names:
        return plan
    companies = append(plan, "companies", names=names)
    years = req.scope("patents")
    if re.search(r"\bIPC\b", s, re.I):
        append(plan, "ipc", companies, limit=req.rank or req.cap or 10, **years)
        return plan
    if re.search("중복.{0,8}(?:제외|빼)|공동\\s*출원.{0,6}(?:한\\s*번|제외)|고유\\s*출원", s):
        append(plan, "unique_filings", companies, **years)
        return plan
    docs = next((x for x in steps if x["op"] == "patents"), {})
    listing = (
        re.search(r"특허|출원", s)
        and (re.search(r"출원번호|명칭|최신|최근|문서|초록", s) or docs)
        and not re.search("연도별|건수|특허\\s*수|집계|출원\\s*수", s)
    )
    if listing:
        opts = {}
        if m := re.search(r"(?:초록|제목)에\s+" + TOKEN + r"(?:이|가)\s*(?:들어|있)", s):
            opts["term"] = m[1]
        elif docs.get("term") and docs["term"] not in names and docs["term"] in s:
            if not re.search("뉴스|기사", s):
                opts["term"] = docs["term"]
        if "term" in opts:
            opts["field"] = search_field(s, "patents") or "all"
        append(
            plan,
            "patents",
            companies,
            limit=req.size("patents") or docs.get("limit", 10),
            **years,
            **opts,
        )
        if re.search("뉴스|기사", s):
            terms = terms_for_news(req, steps)
            if not terms:
                raise ValueError("특허와 독립적으로 조회할 기사 검색어가 필요합니다.")
            for term in terms:
                append(
                    plan,
                    "news",
                    term=term,
                    field=search_field(s, "news") or "title",
                    limit=req.size("news") or 10,
                    **req.scope("news"),
                )
        if req.narrative:
            return
        return plan
    if not re.search("출원|특허", s):
        return
    source = append(plan, "filings", companies, **years)
    if req.cumulative:
        append(plan, "total_gap", source)
        return plan
    if req.gap:
        source = append(plan, "gap", source)
        source = finish_series(plan, req, source, "gap")
        if "논문" in s and re.search("몇\\s*편|편수|논문\\s*수", s):
            papers = append(plan, "paper_count", **years)
            source = append(plan, "join", source, right=papers, key="year", how="inner")
    else:
        source = finish_series(plan, req, source, group="company" if len(names) > 1 else None)
    if req.narrative:
        append(plan, "summary", source, target="table")
    return plan


def documents(req, steps):
    """Filter and order on the full matching set; display limits apply last."""
    s = req.question
    for step in steps:
        op = step["op"]
        if op not in {"news", "papers", "patents"}:
            continue
        if "number" in step and not re.fullmatch(r"\d{10,20}", str(step["number"])):
            step.pop("number")
        if any(step.get(k) for k in ("cn", "number", "uid")):
            continue
        if step.get("from") and not step.get("term"):
            continue
        part = req.clauses.get(op, s)
        step.update(req.scope(op))
        f = search_field(part, op)
        if f:
            step["field"] = f
        if (size := req.size(op)) and not req.rank and not req.limit_filter:
            step["limit"] = size
        if len(req.quoted) == 1 and req.quoted[0] in part and "term" in step:
            step["term"] = req.quoted[0]
        if op == "papers" and "피인용" in part and "term" in step:
            if req.rank:
                step.pop("limit", None)
                return [dict(step, top_cited=req.rank)]
            if req.stat:
                return [step, {"op": "stats", "from": 1, "key": "citations"}]
    return steps


def similarity(req, steps):
    text = req.question
    domains = {
        "기업": "company",
        "회사": "company",
        "논문": "paper",
        "특허": "patent",
        "뉴스": "news",
        "기사": "news",
    }

    ops = ordered(x.get("domain") for x in steps if x["op"] == "similar")
    counted = ordered(
        domains[m[1]] for m in re.finditer(r"(기업|회사|뉴스|기사|논문|특허)\s*" + COUNT.pattern, text)
    )
    selected = counted or ops
    term = (
        req.quoted[0]
        if len(req.quoted) == 1
        else next((x["term"] for x in steps if x["op"] == "similar" and x.get("term")), None)
    )
    if not term or not selected:
        return
    plan = []
    for domain in selected:
        sub = next((x for x in steps if x.get("domain") == domain), {})
        size = amount(
            re.search(
                r"(?:"
                + "|".join(k for k, v in domains.items() if v == domain)
                + r")\s*"
                + COUNT.pattern,
                text,
            )
        )
        append(
            plan,
            "similar",
            domain=domain,
            term=term,
            k=size or req.cap or sub.get("k", 5),
            **({} if domain == "company" else req.scope(domain)),
        )
    if selected == ["company"] and re.search(r"출원\s*(?:건)?수", text):
        append(plan, "filings", 1, **req.scope("filings"))
    return plan


def bind(req, steps, previous):
    s = req.question
    ops = {t["op"] for t in steps}
    if req.live:
        return [
            dict(
                op="clarify",
                reason="PC 고정 자료에는 실시간 시세나 현재 값이 없습니다. 해당 시점의 원천 자료가 필요합니다.",
            )
        ]
    if req.profile and not re.search("특허|출원|논문|사업자번호|공시|법인만|등록 정보만", s):
        # The registry and press coverage are independent evidence. A missing stock code
        # must not block literal name lookup or substitute the parent company.
        names = ordered(
            n
            for t in steps
            if t["op"] == "companies" and isinstance(t.get("names"), list)
            for n in t["names"]
            if isinstance(n, str) and n in s
        )
        if len(names) == 1 and not re.search("비교|제외|말고|조회하지|일반론", s):
            if "등록" in s and not re.search("종합|뉴스|기사", s):
                return [
                    dict(op="companies", names=names),
                    {"op": "summary", "from": 1, "target": "table"},
                ]
            return [
                dict(op="companies", names=names),
                dict(op="news", term=names[0], field="title", limit=8, **req.scope("news")),
                {"op": "summary", "from": 2, "target": "articles"},
            ]
    if previous and (continued := follow_up(req, previous)):
        return continued
    if m := re.search(r"(?:출원|특허)\s*번호\s*[:：]?\s*(\d{10,20})", s):
        if "논문" in s:
            return [dict(op="related", number=m[1], limit=req.cap or 10)]
        return [dict(op="patents", number=m[1])]
    if "논문" in s and (cn := re.findall(r"(?<![A-Za-z0-9])([A-Z]{2,12}\d{6,})(?!\d)", s)):
        return [dict(op="papers", cn=key) for key in ordered(cn)]
    if re.search("유사|비슷", s) and not req.narrative:
        if plan := similarity(req, steps):
            return plan
    if "paper_companies" in ops or re.search(r"논문.{0,14}(?:쓴|발표한)\s*(?:기업|회사)", s):
        return steps
    if (
        ("news_values" in ops or value_request(s))
        and not re.search("출원|논문|특허", s)
        and not req.annual_share
    ) or re.search(r"(?:금리|이율|비율)\s*(?:자체|수준)", s):
        step = next((x for x in steps if x["op"] == "news_values"), None)
        if not step:
            raise ValueError("기사에서 지표명만 추출해 news_values로 실제 수치를 요청하세요.")
        if re.search("상승률|하락률|증감률|증가율|변동률", s):
            step["measure"] = "change"
            step["term"] = indicator_name(step.get("term", ""))
        elif re.search("금리|이율|비율", s) and not re.search("퍼센트포인트|%p", s):
            step["measure"] = "rate"
        if step.get("measure") == "rate":
            issuer = re.search(
                r"([가-힣A-Za-z]+(?:은행|공사|연구원|위원회|협회))(?:의)?\s+([가-힣]+(?:금리|이율|비율))",
                s,
            )
            if issuer:
                step.update(issuer=issuer[1], term=issuer[2])
        if "월별" in s:
            step["by"] = "month"
        return [step]
    if ops & {"companies", "group_filings"} and (re.search("출원|특허", s) or "group_filings" in ops):
        if not previous and any(
            isinstance(name, str)
            and re.sub(r"\s+", "", name).casefold() not in re.sub(r"\s+", "", s).casefold()
            for t in steps
            if t["op"] == "companies" and type(t.get("names")) is list
            for name in t["names"]
        ):
            raise ValueError(
                "기업명은 질문에 직접 제시된 대상만 사용하고 업종 전체라면 sector를 지정하세요."
            )
        if plan := enterprise(req, steps):
            return plan
    if "논문" in s and "특허" in s and req.join and not re.search("뉴스|기사", s):
        return [
            dict(op="paper_count", **req.scope("paper_count")),
            dict(op="patent_count", **req.scope("patent_count")),
            {"op": "join", "from": 1, "right": 2, "key": "year", "how": "inner"},
        ]
    if (
        not re.search("기사|뉴스", s)
        and ops & {"paper_count", "patent_count"}
        and not ops & {"papers", "patents", "companies", "group_filings"}
    ):
        op = next(x["op"] for x in steps if x["op"] in {"patent_count", "paper_count"})
        plan = [dict(op=op, **req.scope(op))]
        n = finish_series(plan, req, 1)
        if req.narrative:
            append(plan, "summary", n, target="table")
        return plan
    if (
        re.search("기사|뉴스", s)
        and not re.search("특허|논문", s)
        and not any(x.get("uid") for x in steps)
    ):
        aggregate = (
            req.limit_filter
            or req.stat
            or req.month
            and req.rank
            or req.change
            or req.annual_share
            or req.terms
            or re.search(
                r"건수|월별|연도별|몇\s*(?:건|개)|기사\s*수|뉴스\s*수|세어|세고|최다|가장\s*많", s
            )
        )
        if aggregate and (plan := news_series(req, steps)):
            return plan
        if not aggregate and req.cap and re.search("최신|최근", s):
            terms = terms_for_news(req, steps)
            if terms:
                plan = [
                    dict(
                        op="news",
                        term=t,
                        limit=req.cap,
                        field=search_field(s, "news") or "title",
                        **req.scope("news"),
                    )
                    for t in terms
                ]
                if req.narrative:
                    append(
                        plan,
                        "summary",
                        1 if len(plan) == 1 else list(range(1, len(plan) + 1)),
                        target="articles",
                    )
                return plan
    return documents(req, steps)


def checked_dependencies(req, steps, previous):
    """Preserve validated result references before attempting keyword-based repairs."""
    try:
        plan = validate({"steps": steps})
        ops = {node["op"] for node in plan}
        if ops == {"clarify"}:
            return plan
        if not any("from" in node for node in plan):
            return None
        if req.live or req.profile or ("previous" in ops and not previous):
            return None
        if req.limit_filter and "filter" not in ops:
            return None
        if "news_counts" in ops and value_request(req.question):
            return None
        if req.annual_share and "share" not in ops:
            return None
        if req.rank and not ops & {"rank", "ipc"} and not any("top_cited" in s for s in plan):
            return None
        if req.stat and "stats" not in ops and "total_gap" not in ops:
            return None
        if req.narrative and "summary" not in ops:
            return None
        if (
            req.join
            and "join" not in ops
            and len(ops & {"news_counts", "paper_count", "patent_count"}) > 1
        ):
            return None
        bound_term = ((previous or {}).get("news_filter") or {}).get("term")
        for node in plan:
            term = node.get("term")
            if term and term not in req.question and not ("previous" in ops and term == bound_term):
                return None
            if node["op"] == "news" and node.get("from"):
                continue
            if node["op"] in (
                "news_counts",
                "news",
                "papers",
                "patents",
                "filings",
                "unique_filings",
                "group_filings",
                "ipc",
            ):
                if any(node.get(k) != v for k, v in req.scope(node["op"]).items()):
                    return None
        validate_plan(req.question, plan, previous)
        return plan
    except (TypeError, KeyError, ValueError):
        return None


def compile_plan(question, raw, previous=None):
    if (
        not isinstance(raw, list)
        or not 1 <= len(raw) <= 12
        or any(not isinstance(x, dict) or not isinstance(x.get("op"), str) for x in raw)
    ):
        raise ValueError("steps에 작업 목록을 넣으세요.")
    req = Intent(question)
    steps = [{k: v for k, v in x.items() if v not in (None, [], "")} for x in raw]
    if checked := checked_dependencies(req, steps, previous):
        return checked
    bound = bind(req, steps, previous)
    for idx, node in enumerate(bound):
        parent = node.get("from")
        if node["op"] != "summary" or type(parent) is not int or not 1 <= parent <= idx:
            continue
        source = bound[parent - 1]["op"]
        # Infer the kind from a validated dependency. A tool name is not a summary type.
        if node.get("target") not in {"articles", "papers", "table", "mixed"}:
            typed = {
                "news": "articles",
                "papers": "papers",
                "related": "papers",
                "companies": "table",
                "patents": "table",
                "filings": "table",
                "news_counts": "table",
                "stats": "table",
            }
            if source in typed:
                node["target"] = typed[source]
    decoded = decode(json.dumps({"steps": bound}, ensure_ascii=False), question=question)
    if (
        req.narrative
        or decoded[-1]["op"] == "summary"
        or not any(t["op"] == "news_counts" for t in decoded)
    ):
        decoded = prepare_summary(question, decoded, previous)
    return validate({"steps": decoded})
