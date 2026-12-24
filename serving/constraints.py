"""Bind unambiguous constraints to model proposals. Never add a lookup or choose an entity."""

import json
import re
from copy import deepcopy

from core.planner import indicator_name, value_request
from core.requirements import check_paper_ranking
from serving.business import check_scope as check_business_scope
from serving.scope import NUMBERS, search_field

ANNUAL = {"business", "filings", "unique_filings", "ipc", "group_filings", "patent_count", "paper_count"}
OPERATORS = {
    ">": "gt",
    ">=": "ge",
    "gte": "ge",
    "≥": "ge",
    "<": "lt",
    "<=": "le",
    "lte": "le",
    "≤": "le",
    "=": "eq",
    "==": "eq",
}
SEARCH_FIELDS = ("term", "field", "also", "exclude", "logic")
MISSING_CONTEXT = re.compile(r"(?:저번|아까|전에|앞서|방금|이전|그때).{0,14}(?:기업|회사|업체|기관)")
ORDINAL = re.compile(
    r"(?:제\s*)?(\d+|첫|두|세|네|다섯|여섯)\s*(?:번\s*째|번째|번째로|번)\s*(?:로\s*)?(?:내가\s*)?(?:질문|물어|물었|물은|했던|한\s*말|보낸|메시지)"
)


def absolute_turn(question):
    if re.search(r"마지막|최근|뒤에서|전(?:에|의)\s*질문", question):
        return
    m = ORDINAL.search(question)
    if m:
        return int(m[1]) if m[1].isdigit() else {"첫": 1, **NUMBERS}[m[1]]
    if re.search(
        r"(?:맨\s*처음|최초|첫)\s*(?:에\s*)?(?:내가\s*)?(?:질문|물어|물었|물은|메시지)", question
    ):
        return 1


def request_hints(req, previous):
    """Describe constraints to the planner, independently of its eventual tool choices."""
    q = req.question
    hints = []
    if req.registry or req.profile:
        hints.append(
            "명부의 기업별 업종과 주요 제품은 companies names로 조회한다. business 지표의 business가 주요 제품이고 products는 상용화 건수다. 등록 업종의 모집단은 companies sector다. 회사 수는 반환 표 전체 행 수로 자동 표시되므로 summary는 생략한다."
        )
    if req.group_filings:
        hints.append("기업집단 합산은 group_filings, 개별 법인은 companies와 filings로 분리한다.")
    if req.interval:
        hints.append(
            "질문에 명시된 시간 범위 "
            + json.dumps(req.interval, ensure_ascii=False)
            + ". years는 반드시 양 끝 연도 두 정수다. 같은 기준연도는 후보 선정과 모든 연도별 집계에 적용한다."
        )
    if req.limit_filter:
        hints.append(
            "필터 연산자와 값 "
            + json.dumps({k: v for k, v in req.limit_filter.items() if k != "key"})
            + ". 비교하는 지표의 열을 사용한다."
        )
    if req.terms:
        hints.append(
            "기사 필터 "
            + json.dumps(req.terms, ensure_ascii=False)
            + ". term은 문자열, also와 exclude는 문자열 배열이다. 건수 계산 전에 조회 조건에 넣는다."
        )
    if req.gap and req.rank:
        hints.append(
            "두 회사의 filings → gap from=출원표 → rank key=gap. 등수는 rank, 임계값 필터만 filter이다. 최솟값은 order=asc, 최댓값은 desc."
        )
        if re.search("기사|뉴스|보도", q):
            hints.append(
                "해당 연도의 news는 from=순위 단계에 term, field, limit만 추가한다. 문서 제목 포함은 field=title."
            )
        else:
            hints.append(
                "격차와 연도는 rank의 결과에 있다. 요청하지 않은 다른 자료를 추가 조회하지 않는다."
            )
        if not req.limit_filter:
            hints.append("수치 문턱이 없으므로 filter 금지.")
    if req.latest and not req.rank:
        hints.append(
            "최신순은 문서 검색 자체의 정렬이다. 기간별 순위나 최다 기간을 추가하지 않는다. 지정한 기간 전체를 검색한다."
        )
    if req.linked_paper:
        hints.append(
            "선택한 특허에 연결된 논문은 related from=특허 결과 단계, limit=요청 편수. 특허 한 건을 먼저 선택한다. 별개 키워드 검색으로 대체하지 않는다."
        )
    if req.similar_firm:
        hints.append(
            "기준 기업은 companies names로 식별한 후 similar domain=company from=기업표 k=요청 수. 점수와 사업은 결과에 포함된다. 문서나 별도 요약은 요구될 때만."
        )
    if req.citation_rank:
        hints.append(
            "인용을 많이 받은 문서는 papers의 top_cited=요청편수, field=사용자 지정 또는 all로 끝낸다. stats, rank, limit 불필요."
        )
    if req.table_requested:
        hints.append(
            "표만 요청한 경우 summary 생략. 회사별 매출·연구개발비·출원 수는 business의 metrics 한 배열에 넣을 수 있다."
        )
    if req.by_article:
        hints.append(
            "개별 원문과 요약은 news limit=건수, summary target=articles from=뉴스 단계 번호. 분량·서식·출처는 검색어가 아니다."
        )
    if value_request(q) and re.search("뉴스|기사", q):
        hints.append(
            "본문 속 지표 수치는 news_values term=지표명 measure=변화율이면 change. 기간별 수치와 기사 발행일이 함께 표시된다."
        )
    if previous and previous.get("news_filter"):
        hints.append(
            "이전 기간별 집계에서 기간을 고르면 previous → rank key=count → news from=순위표 단계. news_counts로 재집계 금지. 조회어와 범위 "
            + json.dumps(previous["news_filter"], ensure_ascii=False)
        )
    if re.search("매출|영업이익|순이익|재무", q):
        hints.append(
            "기업 선별은 business → rank. 순위표에서 문서를 찾을 때만 해당 순위를 from으로 연결. company_report는 업종별 문서 보고서 전용. 전망이 필요하면 실적과 문서 원문을 참조하는 마지막 summary target=synthesis, 최상위 outlook=true."
        )
        if req.rank:
            hints.append(
                f"기업 순위는 rank의 key에 business 지표, k에는 {req.rank} 사용. 같은 해 문서는 from=순위 단계 번호. 기사 수나 특허 수로 다시 정렬하지 않는다. 특허 요약은 target=synthesis."
            )
    if not hints:
        return ""
    return "\n질문 조건 점검\n" + "\n".join(hints)


def period_pair(value):
    if type(value) is int:
        return [value, value]
    if isinstance(value, str) and re.fullmatch(r"\d{1,4}(?:\s*[-~–]\s*\d{1,4})?", value):
        value = re.findall(r"\d+", value)
    if (
        isinstance(value, list)
        and len(value) in (1, 2)
        and all(type(x) in (str, int) and str(x).isdigit() for x in value)
    ):
        return [int(value[0]), int(value[-1])]
    return value


def bind_arguments(req, obj, previous):
    """Lossless argument normalization; conflicting explicit values go back to the model."""
    obj = deepcopy(obj)
    steps = obj.get("steps") if isinstance(obj, dict) else None
    if not isinstance(steps, list) or not all(isinstance(s, dict) for s in steps):
        return obj
    # A list, exact total or keyed projection already carries its own supporting columns.
    # Only prune terminal presentation nodes. Dependencies and model-selected reads stay intact.
    if (
        not previous
        and not obj.get("outlook")
        and not req.narrative
        and not re.search(
            "전망|해석|이유|소개|보고서|동향|분석|판단|종합|흐름|왜|서술|내용|의미|평가|어떻게",
            req.question,
        )
    ):
        exact = (
            req.table_requested
            or req.rank
            or req.registry
            or req.citation_rank
            or (req.cap and req.latest)
            or re.search(r"몇\s*(?:건|곳|편|개)", req.question)
        )
        if exact and len(steps) > 1 and steps[-1].get("op") == "summary":
            steps.pop()
        if (
            req.table_requested
            and not (req.rank or req.change or req.gap or req.stat or req.limit_filter)
            and not re.search(r"격차|차이|차액|증감|비율|배율|비중|대비", req.question)
            and len(steps) > 1
            and steps[-1].get("op") in ("compare", "gap")
            and steps[-1].get("from") == len(steps) - 1
            and steps[-2].get("op") == "business"
        ):
            steps.pop()
    if req.similar_firm and not req.narrative and not re.search("뉴스|논문|특허|전망", req.question):
        if steps and steps[-1].get("op") == "summary" and any(s.get("op") == "similar" for s in steps):
            steps.pop()
    for s in steps:
        op = s.get("op")
        if not isinstance(op, str):
            continue
        if (
            op == "business"
            and isinstance(s.get("metrics"), list)
            and req.registry
            and "제품상용화" not in re.sub(r"\s+", "", req.question)
        ):
            s["metrics"] = ["business" if k == "products" else k for k in s["metrics"]]
        if (
            op == "news_values"
            and "by" in s
            and not re.search("월별|연별|연도별|년별|분기|추이|추세|매년|매월", req.question)
        ):
            s.pop("by")
        if op == "news_values" and s.get("measure") == "change" and isinstance(s.get("term"), str):
            s["term"] = indicator_name(s["term"])
        if op in ("news", "news_counts") and s.get("also"):
            s.setdefault("logic", "and")
            s.setdefault("field", "all")
        if op in ("summary", "summarize") and type(s.get("from")) is int and 1 <= s["from"] < len(steps):
            parent = steps[s["from"] - 1]
            if isinstance(parent, dict) and parent.get("op") == "news":
                # A newly fetched article is an input to summary, not the cached-summary route.
                s["op"] = op = "summary"
                if s.get("target") in (None, "content", "body"):
                    s["target"] = "articles"
        if op in ("news", "news_counts", "papers", "patents"):
            if isinstance(s.get("term"), list) and len(s["term"]) == 1 and isinstance(s["term"][0], str):
                s["term"] = s["term"][0]
            for k in ("also", "exclude"):
                if isinstance(s.get(k), str) and s[k].strip():
                    s[k] = [s[k]]
        for field in ("years", "months"):
            if field in s:
                s[field] = period_pair(s[field])
        for key in ("from", "right", "limit", "k", "top_cited"):
            val = s.get(key)
            if isinstance(val, str) and val.isdecimal():
                s[key] = int(val)
        if op == "filter":
            if isinstance(s.get("cmp"), str):
                s["cmp"] = OPERATORS.get(s["cmp"], s["cmp"])
            if isinstance(s.get("value"), str) and re.fullmatch(r"\d+(?:,\d{3})*", s["value"]):
                s["value"] = int(s["value"].replace(",", ""))
        if op in ANNUAL and req.single_window and "years" in req.interval:
            s.setdefault("years", req.interval["years"])
        if op in ("news", "news_counts", "papers", "patents") and s.get("term") and not s.get("from"):
            domain = "news" if op == "news_counts" else op
            if req.single_window:
                for k, v in req.scope(op).items():
                    if k in ("years", "months", "window") and not (
                        k == "months" and op == "news_counts" and s.get("by") == "year"
                    ):
                        s.setdefault(k, v)
            field = search_field(req.clauses.get(domain, req.question), domain)
            if field and (domain != "papers" or field != "all" or not s.get("field")):
                s["field"] = field
        if (
            op == "summary"
            and isinstance(s.get("from"), list)
            and len(s["from"]) == 1
            and s.get("target") in ("table", "papers", "articles")
        ):
            s["from"] = s["from"][0]
        if op == "news" and s.get("from") and previous and steps[0].get("op") == "previous":
            source = previous.get("news_filter") or {}
            if source.get("term") and not s.get("term") and "uid" not in s:
                s.update({k: source[k] for k in SEARCH_FIELDS if k in source and k not in s})
    return obj


def check_citation_scope(req, steps, previous):
    """A display limit never defines the population for an aggregate."""
    for step in steps:
        if step["op"] not in {"stats", "rollup"} or step.get("key") != "citations":
            continue
        source = steps[step["from"] - 1]
        if source["op"] == "previous":
            if (previous or {}).get("selection", {}).get("name") != "papers":
                continue
        elif source["op"] != "papers" or not source.get("term"):
            continue
        sample = req.paper_sample or "top_cited" in source
        if sample and step["op"] != "stats":
            raise ValueError("선택한 논문 표본의 피인용 수는 stats로 계산하세요.")
        if not sample and step["op"] != "rollup":
            raise ValueError("전체 검색 결과의 피인용 수는 rollup key=citations로 계산하세요.")


def check_requirements(req, steps, previous=None):
    ops = {s["op"] for s in steps}
    if "clarify" in ops:
        return
    if "business" in ops:
        check_business_scope(req, steps)
    if ops & {"papers", "paper_companies"}:
        check_paper_ranking(req.question, steps)
    if req.group_filings and ops & {"filings", "patent_count"} and "group_filings" not in ops:
        raise ValueError("기업집단 전체 출원은 group_filings로 조회하고 개별 법인과 분리하세요.")
    if req.stat:
        check_citation_scope(req, steps, previous)
    if previous and previous.get("news_filter") and req.latest and req.size("news"):
        if re.search("기사|뉴스", req.question) and "news" not in ops:
            raise ValueError("이전 집계표에서 기사 원문을 보려면 news를 해당 기간 표에 연결하세요.")
    if req.registry and not previous and not ops & {"companies", "business", "similar"}:
        raise ValueError(
            "업종이나 주요 제품, 기업 수는 기업 명부(companies) 또는 business에서 조회하세요."
        )
    if (
        req.gap
        and not previous
        and ops & {"news", "news_counts"}
        and not re.search("기사|뉴스|보도|언론|사회|이슈|사건|배경|이유|원인", req.question)
    ):
        raise ValueError(
            "출원 격차 계산에 요청하지 않은 기사 조회가 있습니다. 계산 결과로 마무리하세요."
        )
    if req.similar_firm and "similar" not in ops and not previous:
        raise ValueError("비슷한 기업은 similar domain=company를 사용하세요.")
    if req.linked_paper and not any(s["op"] == "related" and s.get("from") for s in steps):
        raise ValueError(
            "같은 주제 검색과 특허의 연결 논문은 다릅니다. related from에 선택한 특허 단계 번호를 지정하세요."
        )
    if (
        req.citation_rank
        and not previous
        and "papers" in ops
        and not any("top_cited" in s for s in steps)
    ):
        raise ValueError("인용 순위는 papers top_cited로 전체 검색 결과에 적용하세요.")
    if (
        value_request(req.question)
        and ("뉴스" in req.question or "기사" in req.question)
        and "news" in ops
        and "news_values" not in ops
        and not req.narrative
    ):
        raise ValueError(
            "기사에서 지표의 관측값을 추출해야 합니다. news_values로 기사 원문과 지표의 값을 함께 조회하세요."
        )
    if req.latest and not (
        req.rank
        or req.change
        or req.limit_filter
        or previous
        or re.search("순위|상위|하위|최다|많은|적은|높은|낮은", req.question)
    ):
        if "news_counts" in ops and any(
            s["op"] == "rank" and s.get("key", "count") == "count" for s in steps
        ):
            raise ValueError("요청하지 않은 순위입니다. 전체 요청 범위에서 최신 문서를 조회하세요.")
    for s in steps:
        if (
            req.single_window
            and "years" in req.interval
            and s["op"] in ANNUAL
            and s.get("years") != req.interval["years"]
        ):
            raise ValueError("질문의 기간을 모든 연도별 조회와 선별 기준에 적용하세요.")
        if s["op"] == "news" and previous and steps[0]["op"] == "previous" and s.get("from"):
            source = previous.get("news_filter") or {}
            if source.get("term") and all(
                k not in req.question for k in ("대신", "바꿔", "변경", "말고")
            ):
                for key in SEARCH_FIELDS:
                    if source.get(key) != s.get(key) and not (
                        key == "field" and (s.get(key) or "title") == (source.get(key) or "title")
                    ):
                        raise ValueError(
                            "이전 기사의 검색 조건이 달라졌습니다. 선정한 기간과 기존 검색어, 필드를 함께 유지하세요."
                        )
    if previous and previous.get("news_filter") and req.rank and "news" in ops and "news_counts" in ops:
        raise ValueError(
            "이미 기간과 건수가 있습니다. previous 다음에 기존 표를 rank하고 news로 원문을 조회하세요."
        )
