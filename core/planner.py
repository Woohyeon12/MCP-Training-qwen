"""Model-only plan interpretation. Explicit JSON goes directly to core.schema."""

import json
import re

from core.requirements import RANKING_GUIDE, ensure_paper_outputs, ranked_papers
from core.schema import _pairs, validate
from settings import prompt

GUIDE = prompt("planner").strip()


def messages(question, previous=None, issue=None):
    system = GUIDE
    if "특허" in question:
        system += """
특허 주제 검색은 patents term으로 제목과 초록을 함께 조회한다. 제목만 지정하면 field=title, 초록만은 field=abstract.
건수는 limit에만 쓴다. number는 실제 출원번호를 명시한 상세 조회 전용 문자열이다. 여러 해에 걸친 검색은 years만 쓰고 months를 생략한다.
한 주제의 여러 종류 자료를 요청하면 각 자료를 독립 조회한다. from은 앞의 기업·기간 표에 의존할 때만 붙인다. 빈 인수는 키까지 생략한다.
X 관련 특허와 뉴스 → {"steps":[{"op":"patents","term":"X"},{"op":"news","term":"X"}]}"""
    if re.search(r"(?<!\d)\d{4}\s*년", question):
        system += "\n연도는 정수 두 개다. 한 해도 years=[2019,2019]로 쓴다. 공통 기간과 건수는 각 문서 조회에 개별로 넣고 각각 다른 기간이면 구분한다."
    if value_request(question):
        system += """
기사 개수를 세지 않는다. 지표 원문을 읽어 값을 얻는다. news_values의 결과는 재무 등 다른 자료와 함께 분석할 수 있다.
X지수의 추이 → {"steps":[{"op":"news_values","term":"X지수","measure":"level"}]}
뉴스로 본 Y의 전년 대비 하락률 → {"steps":[{"op":"news_values","term":"Y","measure":"change"}]}"""
    if ranked_papers(question):
        system += RANKING_GUIDE
    elif mixed_request(question):
        system += """
논문과 뉴스 양쪽을 근거로 해석·제안할 때는 papers와 news를 독립적으로 먼저 조회한 뒤 하나의 summary에 두 표를 연결한다.
같은 주제를 두 자료에서 그대로 검색한다. 각각의 기간과 건수 조건을 지킨다. 집계표에는 초록·본문이 없다.
X 관련 논문과 기사로 연구 방향 제시 → {"steps":[{"op":"papers","term":"X","field":"all"},{"op":"news","term":"X"},{"op":"summary","from":[1,2]}]}
중간에 요약을 넣거나 answer를 이어 쓰지 않는다."""
    if re.search("논문|뉴스|기사", question) and re.search(
        "비교|대조|공통점|차이|각각.*(?:요약|정리)", question
    ):
        system += """
문서 내용 비교는 검색 대상마다 독립된 문서 표를 먼저 만든 뒤 summary를 맨 끝에 한 번만 쓴다.
두세 개 주제를 결합한 검색어를 만들지 않는다. summary의 from에는 2~4개 문서 표 번호를 배열로 넣는다.
X와 Y의 관련 논문을 각각 요약해 비교 → {"steps":[{"op":"papers","term":"X","field":"all"},{"op":"papers","term":"Y","field":"all"},{"op":"summary","from":[1,2],"target":"papers"}]}
기사 내용 비교는 같은 형식으로 news와 target=articles를 쓴다. 문서 요약을 숫자 연산 compare나 gap으로 비교하지 않는다. 건수·추이만 비교하는 경우에는 원래 집계 연산을 유지한다."""
    if previous:
        system += "\n직전 표 열: " + ",".join(previous) + ". 명시적인 후속 요청에만 previous 허용."
    if issue:
        system += "\n이전 출력의 오류를 수정하라. " + str(issue)[:180]
    return [{"role": "system", "content": system.rstrip()}, {"role": "user", "content": question}]


def decode(text, *, question=None):
    raw = re.sub(r"^" + r"\x60{3}(?:json)?\s*|\s*\x60{3}$", "", text.strip())
    plan = json.loads(raw, object_pairs_hook=_pairs)
    # Only model output gets normalized. Explicit JSON plans always use strict validation.
    if question is not None and isinstance(plan, dict) and isinstance(plan.get("steps"), list):
        _document_options(plan["steps"], question)
        _merge_summaries(plan["steps"], question)
        ensure_paper_outputs(plan["steps"], question)
    steps = validate(plan)
    if question and steps[0]["op"] == "news_values" and steps[0]["measure"] == "change":
        steps[0]["term"] = indicator_name(steps[0]["term"])
    if question and value_request(question) and any(s["op"] == "news_counts" for s in steps):
        raise ValueError("기사 수가 아닌 기사에 적힌 지표는 news_values로 측정하세요.")
    return steps


def indicator_name(term):
    # The change qualifier describes the measure, not the adjacent search term.
    return (
        re.sub(
            r"(?:(?:전년|전월|전분기)\s*(?:동월|동기)?\s*대비\s*)?(?:증감률|상승률|하락률|증가율|감소율|변동률)$",
            "",
            term,
        ).strip()
        or term
    )


def value_request(question):
    """Distinguish observations in reports from the volume of reporting."""
    q = re.sub(r"\s+", "", question)
    counts = r"(?:등장|언급|보도|검색)(?:횟수|건수|량|빈도)|(?:기사|뉴스)(?:의)?(?:수|건수|개수|량|빈도)"
    if re.search(
        r"(?:자료|수치|실적|통계)(?:를|을)?(?:조회|검색)(?:하지말|없이|하지않)", q
    ) and not re.search("기사|뉴스", q):
        return False
    if re.search(r"(?:" + counts + r")(?:가|이|는|은)?(?:말고|아니|대신|제외)", q):
        return True
    if re.search(
        r"(?:기사|뉴스)(?:를|를모아|들을|의수)?(?:월별|연도별|분기별|일별)?(?:로)?(?:세줘|세고|세어|집계)",
        q,
    ):
        return False
    if re.search(counts, q) or re.search("논문|특허|출원", q):
        return False
    return bool(
        re.search(r"지수|가격|금액|수치|증감률|상승률|하락률|증가율|감소율|변동률|비중|%p", q, re.I)
        and re.search(r"추이|수치|추세|변화|얼마|증감률|상승률|하락률|증가율|감소율|변동률", q)
    )


def _shared_years(steps, question):
    """A single leading interval can scope multiple independent reads of the same topic."""
    reads = [s for s in steps if s["op"] != "summary"]
    if len(reads) < 2 or any(
        s["op"] not in {"news", "papers", "patents"} or s.get("from") is not None for s in reads
    ):
        return
    term = reads[0].get("term")
    if not isinstance(term, str) or term not in question or any(s.get("term") != term for s in reads):
        return
    match = re.match(
        r"^\s*(\d{4})\s*(?:(?:년\s*)?(?:[~～∼–-]|부터)\s*(\d{4})\s*)?년(?:까지)?\s+", question
    )
    if not match or re.search(
        r"\d{4}|월|분기|이후|이전|전후|부터|까지|작년|올해|최근|직전", question[match.end() :]
    ):
        return
    start, stop = match.groups()
    return [int(start), int(stop or start)]


def _keyword_options(step, question, shared, period, independent):
    """Repair only when the lookup can be justified by the original question."""
    op = step["op"]
    if independent and step.get("from") is None:
        step.pop("from", None)
    interval = step.get("years")
    if shared and interval is None:
        step["years"] = shared.copy()
    elif isinstance(interval, list) and len(interval) == 1 and type(interval[0]) is int:
        if re.findall(r"(?<!\d)\d{4}(?!\d)", question) == [str(interval[0])] and not re.search(
            r"이후|이전|부터|까지|전후", question
        ):
            step["years"] = interval * 2
    elif not period and interval is None:
        step.pop("years", None)
    if shared and step.get("years") != shared:
        raise ValueError("독립 문서 검색마다 질문에 명시한 공통 조회 기간을 모두 반영하세요.")

    amounts = re.findall(r"(?<!\d)(\d{1,3})\s*(?:건|편|개)", question)
    if step.get("limit") is None and not amounts:
        step.pop("limit", None)
    if op == "news":
        if step.get("months") in (None, [1, 12]) and not re.search(
            r"\d+\s*월|지난달|이번\s*달|월별|분기", question
        ):
            step.pop("months", None)
        if step.get("uid") is None and not re.search(r"기사\s*(?:ID|번호)|[a-f0-9]{32}", question, re.I):
            step.pop("uid", None)
    if op == "patents" and not re.search(r"출원\s*번호|특허\s*번호|\d{10,}", question):
        number = step.get("number")
        # A repeated display count is not a patent identifier.
        if number is None or (
            type(number) is int and number == step.get("limit") and str(number) in amounts
        ):
            step.pop("number", None)


def _document_options(steps, question):
    """Omit unset options only for self-contained model-generated keyword lookups."""
    if not all(isinstance(s, dict) and isinstance(s.get("op"), str) for s in steps):
        return
    standalone = [s["op"] for s in steps] in (
        ["papers"],
        ["papers", "summary"],
        ["companies", "papers"],
        ["companies", "papers", "summary"],
    )
    standalone |= all(s["op"] in {"papers", "summary"} for s in steps)
    period = re.search(r"\d{4}|년|월|기간|올해|작년|금년|지난|최근|이후|이전|분기", question)
    documents = {"news", "papers", "patents"}
    shared = _shared_years(steps, question)
    for index, s in enumerate(steps):
        op = s["op"]
        if op not in documents or not isinstance(s.get("term"), str) or not s["term"].strip():
            continue
        if s["term"].strip().casefold() in question.casefold():
            independent = all(p["op"] in documents and "from" not in p for p in steps[:index])
            _keyword_options(s, question, shared, period, independent)
        if op != "papers":
            continue
        if not re.search(r"\bcn\b|식별자|논문\s*(?:번호|ID)", question, re.I):
            cn = s.get("cn")
            if cn is None or type(cn) is bool or cn in ("", 0):
                s.pop("cn", None)
        if not period and (standalone or s.get("years") in (None, [])):
            s.pop("years", None)
        if s.get("field") in (None, ""):
            s.pop("field", None)
        if standalone and "from" in s and s["from"] == 1 and steps[0].get("names") == [s["term"]]:
            s.pop("from")
        if not standalone or s.get("field", "topic") not in ("topic", "all"):
            continue
        # Keep the same scope for both models on simple topic and broad relevance requests.
        if re.search(r"제목|키워드|초록|소속|저자|본문|전체\s*항목", question):
            continue
        if "관련" in question:
            s["field"] = "all"
        elif s.get("field") == "all" and re.sub(r"\s+", "", question).startswith(
            re.sub(r"\s+", "", s["term"]) + "논문"
        ):
            s["field"] = "topic"


def mixed_request(question):
    return (
        "논문" in question
        and re.search(r"뉴스|기사|보도", question)
        and re.search(
            r"요약|분석|비교|종합|해석|방향|목표|인사이트|시사점|제안|도출|아이디어|정리", question
        )
        and not re.search(
            r"건수|편수|빈도|언급량|증감|월별|연도별|논문\s*수|기사\s*수|뉴스\s*수", question
        )
        and not ranked_papers(question)
    )


def _merge_mixed(steps):
    """Combine terminal summaries only. Never renumber dependent queries or discard other operations."""
    if not steps or not all(isinstance(s, dict) and isinstance(s.get("op"), str) for s in steps):
        return
    if any(
        s["op"] not in {"papers", "news", "summary"} or ("from" in s and s["op"] != "summary")
        for s in steps
    ):
        return
    reads = {i: s for i, s in enumerate(steps, 1) if s["op"] != "summary"}
    if {r["op"] for r in reads.values()} != {"news", "papers"}:
        raise ValueError(
            "요청한 논문 초록과 뉴스 본문을 각각 조회하고 summary의 from에 원문 단계 번호를 지정하세요."
        )
    if (
        steps[-1]["op"] == "summary"
        and steps[-1].get("target") in (None, "synthesis")
        and isinstance(steps[-1].get("from"), list)
    ):
        refs = steps[-1]["from"]
        if not all(type(n) is int for n in refs) or len(refs) != len(reads) or set(refs) != set(reads):
            raise ValueError("비교할 원문을 모두 참조하세요.")
        return
    for i, s in enumerate(steps, 1):
        if s["op"] != "summary":
            continue
        refs = s.get("from")
        refs = refs if isinstance(refs, list) else [refs]
        if (
            set(s) - {"op", "from", "target"}
            or s.get("target") not in (None, "papers", "articles", "mixed")
            or not refs
            or any(type(k) is not int or k not in reads or k >= i for k in refs)
            or len(set(refs)) != len(refs)
        ):
            raise ValueError("논문과 기사 조회 단계의 번호를 중복 없이 참조하세요.")
    steps[:] = [
        *reads.values(),
        {"op": "summary", "from": list(range(1, len(reads) + 1)), "target": "mixed"},
    ]


def _merge_summaries(steps, question):
    """Compile parallel document reads with separate summary instructions into one joint readout."""
    if mixed_request(question):
        return _merge_mixed(steps)
    if not re.search("요약|정리|내용|차이|공통점", question) or not re.search(
        "비교|대조|차이|공통점|각각", question
    ):
        return
    if not all(isinstance(s, dict) and type(s.get("op")) is str for s in steps):
        return
    # Never discard aggregations, branches or search restrictions from a composite plan.
    reads = [s for s in steps if s["op"] in {"papers", "news"}]
    if not 2 <= len(reads) <= 4 or len({s["op"] for s in reads}) != 1:
        return
    target = "papers" if reads[0]["op"] == "papers" else "articles"
    for s in steps:
        if s in reads:
            if "from" in s or "term" not in s:
                return
        elif s["op"] == "summary":
            if set(s) - {"op", "from", "target"} or s.get("target", target) != target:
                return
        elif (
            s["op"] not in ("compare", "gap")
            or s.get("key") != "summary"
            or set(s) - {"op", "from", "key"}
        ):
            return
    if any(isinstance(s.get("from"), list) for s in steps if s["op"] == "summary"):
        return  # typed plans must pass the original reference checks
    steps[:] = reads + [{"op": "summary", "target": target, "from": list(range(1, len(reads) + 1))}]


def total_search(steps):
    """Each search feeds one total and nothing needs a display page."""
    sources = set()
    totals = []
    for i, step in enumerate(steps, 1):
        if step["op"] == "rollup":
            if step.get("by", "total") != "total" or step.get("key", "count") != "count":
                return False
            totals.append(step["from"])
        elif (
            step["op"] in {"papers", "news", "patents"}
            and step.get("term")
            and not step.keys() & {"from", "cn", "number", "uid", "top_cited", "limit"}
        ):
            sources.add(i)
        else:
            return False
    return bool(sources) and len(totals) == len(sources) and set(totals) == sources


def bind_summary(steps):
    """Resolve a validated summary's writer without changing any read, dependency or filter."""
    last = steps[-1]
    if last.get("op") != "summary" or last.get("target") in ("recap", "company_report"):
        return steps
    refs = last["from"]
    target = last.get("target")
    if isinstance(refs, list) or target in ("mixed", "synthesis"):
        # Older clients used 'mixed' for multiple documents. Keep the exact evidence IDs.
        refs = refs if isinstance(refs, list) else [refs]
        target = "synthesis"
    elif target is None:
        source = steps[refs - 1]["op"]
        target = {
            "papers": "papers",
            "related": "papers",
            "news": "articles",
            "patents": "synthesis",
        }.get(source)
        if target == "synthesis":
            refs = [refs]
    if target == last.get("target") and refs == last["from"]:
        return steps
    return [*steps[:-1], {**last, "target": target, "from": refs}]
