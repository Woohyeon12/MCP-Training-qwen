"""Validate browser and MCP plans before resolving any data dependencies."""

import json
import re

from live_ops import BUSINESS, LABELS, numeric
from live_runtime import COMPUTE, normalize
from live_requirements import RANKING_GUIDE, ranked_papers, ensure_paper_outputs

FIELDS = {
    "companies": "names sector scope",
    "similar": "domain term k years from",
    "filings": "from years",
    "related": "number from limit",
    "group_filings": "group years",
    "paper_companies": "term field years recent_years latest",
    "paper_count": "years",
    "ipc": "from years limit",
    "unique_filings": "from years",
    "patent_count": "years",
    "patents": "from term years limit number field also codes requires",
    "papers": "term years limit cn field from top_cited also affiliation requires",
    "news_values": "term measure years months by issuer",
    "news": "term years months field limit from uid also exclude logic window year_set sampling requires",
    "news_counts": "term years months by field from also exclude logic window year_set requires",
    "previous": "",
    "filter": "from key cmp value",
    "rank": "from key k by order",
    "stats": "from key by",
    "join": "from right key how",
    "compare": "from",
    "gap": "from",
    "summary": "from target",
    "clarify": "reason",
    "answer": "",
    "share": "from key by",
    "total_gap": "from",
    "rollup": "from key by",
    "business": "from names sector size years metrics series",
}

ENUMS = {
    "series": {"statement"},
    "measure": {"level", "change", "rate", "point"},
    "target": {"articles", "papers", "table", "mixed", "synthesis", "company_report", "recap"},
    "domain": {"company", "patent", "paper", "news"},
    "order": {"asc", "desc"},
    "field": {"title", "content", "all"},
    "how": {"left", "inner"},
    "cmp": {"eq", "gt", "ge", "lt", "le", "contains"},
}
GUIDE = """PC에 복사한 시험 자료의 읽기 전용 분석기다. 운영 DB·전국 통계로 해석하지 않는다. 기간을 주지 않으면 수록 기간을 사용한다. 요청 연도는 그대로 둔다. 질문을 실행할 JSON 하나만 출력한다. {"steps":[{"op":"..."}]}.
각 단계 from은 앞 단계 번호(1부터), 직전 대화는 previous로 명시. 아래 인수 외에는 금지. []는 선택 인수.
companies names(각 회사명 문자열의 배열) 또는 sector(등록 업종 부분문자열). 특정 회사의 연도별 출원 건수는 companies 다음 filings from [years]. 회사 없는 전체 출원은 patent_count years.
similar domain(company/patent/paper/news) term [k,years] 또는 회사의 유사기업은 companies 다음 similar domain=company from [k]. 유사성은 기업 확인이 아님.
patents [term,from,number,years,limit] 회사 특허 문서는 from으로 기업 결과 연결.
논문 검색은 papers term(질문의 원문 검색어 문자열). 기업명도 직접 검색한다. 기업 식별과 종목코드는 필요 없다.
- 선택 조건은 요청이 있을 때만 쓴다. 비어 있는 조건, null, [], true, false, 0을 넣지 않는다. 기간 미지정은 years 자체를 생략한다. 기본 목록 10편.
- field=topic은 제목·키워드, all은 제목·키워드·저자 소속·초록, affiliation은 저자 소속, abstract는 초록이다. 관련 논문은 all. 정식 기업명·약칭을 임의로 바꾸지 않는다.
- cn은 특정 논문의 고유 식별자 문자열이다. 논문 번호로 상세 조회할 때만 papers cn을 단독으로 쓴다. 언어·국가·표시 여부에 쓰지 않는다.
- 기업 소속과 기술 주제를 동시에 요구하면 companies 다음 papers from=기업표 번호, term=주제어, field=text를 쓴다. 소속만 조회하면 from과 field=affiliation을 쓴다. 추가로 모두 일치해야 하는 주제어는 also 배열로 넣는다. cn은 독립 상세 조회에만 쓴다.
X 논문 → {"steps":[{"op":"papers","term":"X","field":"topic"}]}
Y 관련 논문 → {"steps":[{"op":"papers","term":"Y","field":"all"}]}
Y 관련 논문 요약 → {"steps":[{"op":"papers","term":"Y","field":"all","limit":8},{"op":"summary","from":1,"target":"papers"}]}
Y 소속 연구자가 2018년에 발표한 논문 → {"steps":[{"op":"papers","term":"Y","field":"affiliation","years":[2018,2018]}]}
news term [field,years,months,limit]은 기사 제목·날짜·본문을 반환한다. 특정 순위 기간 기사는 news from, term. news_counts term by(month/year) [field,years] 또는 기업별 from. 단일 연도 내 월 범위는 news 또는 news_counts에 months=[시작월,종료월]. 뉴스 주제는 term만으로 바로 조회. field 기본 title, 본문 content, 둘 다 all. years=[시작연도,끝연도]. 건수 열은 count, 기업은 company/code/sector, 뉴스 기간 period, 출원 기간 year, 논문 피인용 citations, 유사도 score.
기업 목록의 공동출원 중복을 제외한 연도별 합계는 unique_filings from years. 한 법인의 IPC 기술분야 순위는 ipc from years [limit]. 기업집단 합계는 group_filings group(공시 집단명) years, 법인과 구분한다. 선택한 특허의 유사 논문은 related from(선행 특허 단계 번호) [limit], 출원번호가 주어지면 related number [limit]. 전체 논문 수는 paper_count years. 기사 ID는 news uid만 사용.
계산은 기존 표 from 필수. filter key cmp(eq,ge,gt,le,lt,contains) value, rank key [k,by,order=desc/asc], stats key [by] 합계·평균·중앙값·표준편차 등, join right(다른 단계 번호) key [how=inner/left], compare 전기대비 delta,rate 증가 추이, gap 두 기업 연도별 절대차 gap. 요약은 마지막에 summary from으로 수행한다. 무엇을 요약할지 먼저 구분한다.
- 뉴스·기사 요약이나 핵심 사건은 news로 본문을 조회하고 summary target=articles로 그 기사 표를 참조한다. 집계·추이 표에는 본문이 없다.
- 기사·언급 횟수 자체의 증감만 news_counts로 계산한다. 기사에 나온 지표의 실제 값이나 변화율은 news_values term measure [years,months,by=month/quarter/year]로 조회한다. 다른 자료와 함께 분석할 때는 각 자료를 조회하고 summary의 from 배열에 근거를 지정한다. 검색어는 원문 속 지표명만 쓰고 증감률, 기간 등은 분리한다. 수치 종류 measure는 지수·금액·수량 level, 상승률·하락률·증감률 change, 비중·금리 등 비율 rate, %p 변화 point. news_values는 기간별 값과 변화를 함께 반환한다. 수치 자체를 요약해 달라고 한 경우에만 summary target=table을 붙인다.
- 집계와 기사 요약을 함께 물으면 news_counts와 news를 분리하고 summary는 news를 참조한다. 최다 연도나 월이 조건이면 news_counts → rank → news from(선정 기간) → summary 순서다.
- 직전 조회가 집계이고 후속 질문이 기사 내용이면 이전 자료에서 검색 조건만 가져와 news로 다시 조회한다.
X 관련 뉴스 내용 요약 → {"steps":[{"op":"news","term":"X","limit":8},{"op":"summary","from":1,"target":"articles"}]}
Y 뉴스가 가장 많은 해의 기사 요약 → {"steps":[{"op":"news_counts","term":"Y","by":"year"},{"op":"rank","from":1,"key":"count","k":1},{"op":"news","term":"Y","from":2,"limit":8},{"op":"summary","from":3,"target":"articles"}]}
 Excel·보고서·그래프는 표로 자동 생성하므로 별도 op 불필요.
기간별 건수 표를 사용하는 연산은 다음과 같다.
- 같은 연도의 두 기업 차이 → gap. 입력은 두 기업의 filings 원본 표이다. 열은 company,year,count. 차이만 요청하면 gap에서 끝낸다.
- 각 기업 또는 주제의 직전 기간 대비 변화 → compare. 입력은 filings, news_counts, patent_count, paper_count 같은 기간별 원본 표이다.
- compare와 gap의 인수는 from 하나뿐이다. 둘 다 stats 뒤에 쓰지 않는다. stats는 합계·평균·분산 통계를 명시한 경우에만 쓴다.
이름·기간·개수 보존. 사용자가 제시하지 않은 기업·특정 연도를 만들지 않는다. 검색어는 조사와 요청어를 뺀 주제. 기사·뉴스·논문·특허는 자료 종류다. 주제어에 붙여 써도 자료 종류를 term에서 제외한다. 따옴표로 지정한 구절·정식 이름은 그대로 둔다. 지원 불가나 필수 조건 누락은 clarify reason, 데이터가 필요 없는 일반 대화만 answer.
예시: X뉴스가 증가한 기간 → {"steps":[{"op":"news_counts","term":"X","by":"month"},{"op":"compare","from":1},{"op":"filter","from":2,"key":"delta","cmp":"gt","value":0}]}
A와 B의 2018~2019년 특허 출원을 연도별로 비교하고 차이를 구해 줘 → {"steps":[{"op":"companies","names":["A","B"]},{"op":"filings","from":1,"years":[2018,2019]},{"op":"gap","from":2}]}
X 분야와 유사한 기업 3곳 특허 → {"steps":[{"op":"similar","domain":"company","term":"X","k":3},{"op":"patents","from":1}]}
같은 입력으로 여러 연산을 할 때 각각 원래 표 번호를 참조한다."""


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


def _pairs(items):
    d = dict(items)
    if len(d) != len(items):
        raise ValueError("중복 필드입니다.")
    return d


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
        r"(?:기사|뉴스)(?:를|를모아|들을|의수)?(?:월별|연도별|분기별|일별)?(?:로)?(?:세줘|세고|세어|집계)", q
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
    match = re.match(r"^\s*(\d{4})\s*(?:(?:년\s*)?(?:[~～∼–-]|부터)\s*(\d{4})\s*)?년(?:까지)?\s+", question)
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
        if number is None or (type(number) is int and number == step.get("limit") and str(number) in amounts):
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
        and re.search(r"요약|분석|비교|종합|해석|방향|목표|인사이트|시사점|제안|도출|아이디어|정리", question)
        and not re.search(r"건수|편수|빈도|언급량|증감|월별|연도별|논문\s*수|기사\s*수|뉴스\s*수", question)
        and not ranked_papers(question)
    )


def _merge_mixed(steps):
    """Combine terminal summaries only. Never renumber dependent queries or discard other operations."""
    if not steps or not all(isinstance(s, dict) and isinstance(s.get("op"), str) for s in steps):
        return
    if any(
        s["op"] not in {"papers", "news", "summary"} or ("from" in s and s["op"] != "summary") for s in steps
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
            or any(type(k) != int or k not in reads or k >= i for k in refs)
            or len(set(refs)) != len(refs)
        ):
            raise ValueError("논문과 기사 조회 단계의 번호를 중복 없이 참조하세요.")
    steps[:] = [*reads.values(), {"op": "summary", "from": list(range(1, len(reads) + 1)), "target": "mixed"}]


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
        elif s["op"] not in ("compare", "gap") or s.get("key") != "summary" or set(s) - {"op", "from", "key"}:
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
        target = {"papers": "papers", "related": "papers", "news": "articles", "patents": "synthesis"}.get(
            source
        )
        if target == "synthesis":
            refs = [refs]
    if target == last.get("target") and refs == last["from"]:
        return steps
    return [*steps[:-1], {**last, "target": target, "from": refs}]


def validate(plan):
    if (
        not isinstance(plan, dict)
        or set(plan) != {"steps"}
        or not isinstance(plan["steps"], list)
        or not 1 <= len(plan["steps"]) <= 12
    ):
        raise ValueError("steps에 1~12단계가 필요합니다.")
    steps = normalize(plan["steps"])
    for idx, s in enumerate(steps, 1):
        op = s.get("op") if type(s) is dict else None
        if type(op) is not str or not op:
            raise ValueError(f"{idx}단계의 op에 실행할 도구 또는 연산 이름을 지정하세요.")
        if op not in FIELDS:
            name = op if re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]{0,48}", op) else "미등록 이름"
            raise ValueError(
                f"{idx}단계의 연산({name})이 도구 목록에 없습니다. 표와 문서 요약은 summary로 선행 단계를 참조하세요."
            )
        if set(s) - {"op", *FIELDS[op].split()}:
            raise ValueError(f"{idx}단계 {op}의 허용 인수는 {FIELDS[op] or '없음'}입니다.")
        if op == "business":
            if not s.keys() & {"from", "names", "sector", "size"} or {"from", "names"} <= s.keys():
                raise ValueError("조회할 기업명, 업종, 규모 또는 이전 기업 표를 지정하세요.")
            if "size" in s and s["size"] not in ("대기업", "중견기업", "중소기업"):
                raise ValueError("등록된 기업규모를 확인하세요.")
            if not s.get("metrics"):
                raise ValueError("기업 분석 지표를 선택하세요.")
        for key, x in s.items():
            if key == "requires":
                if (
                    type(x) != list
                    or not x
                    or any(type(v) != int or not 1 <= v < idx for v in x)
                    or len(set(x)) != len(x)
                    or "from" in s
                    or not s.keys() & {"term", "codes", "affiliation"}
                ):
                    raise ValueError("이미 확정한 인수의 선행 조회 번호를 확인하세요.")
            elif key == "scope":
                if x != "registry":
                    raise ValueError("등록된 명부 범위를 확인하세요.")
            elif key == "codes":
                if (
                    not isinstance(x, list)
                    or not 1 <= len(x) <= 60
                    or not all(type(v) == str and re.fullmatch("[0-9]{6}", v) for v in x)
                ):
                    raise ValueError("기업코드를 확인하세요.")
            elif key == "sampling":
                if x not in ("spread", "passage"):
                    raise ValueError("기사 표본 방식 오류")
            elif key == "metrics":
                if (
                    type(x) != list
                    or not all(type(k) == str and k in BUSINESS for k in x)
                    or len(set(x)) != len(x)
                ):
                    raise ValueError("기업 지표 이름과 중복 여부를 확인하세요.")
            elif key == "from" and op == "summary" and type(x) is list:
                if not x or any(type(n) != int or not 1 <= n < idx for n in x) or len(set(x)) != len(x):
                    raise ValueError("요약에 사용할 앞 단계 번호를 중복 없이 지정하세요.")
                if s.get("target") == "company_report":
                    if x != list(range(1, idx)):
                        raise ValueError("기업별 보고서에 기업 목록과 요청 자료를 모두 연결하세요.")
                    continue
                if s.get("target") in (None, "synthesis", "mixed", "table"):
                    continue
                if len(x) < 2:
                    raise ValueError("단일 자료 요약은 from에 단계 번호 하나를 지정하세요.")
                allowed = {"papers": {"papers", "related"}, "articles": {"news"}}
                if (
                    type(s.get("target")) is not str
                    or s["target"] not in allowed
                    or any(steps[n - 1]["op"] not in allowed[s["target"]] for n in x)
                ):
                    raise ValueError(
                        "비교할 표와 target을 논문(papers) 또는 기사(articles) 중 한 종류로 맞추세요."
                    )
            elif key in ("from", "right"):
                if type(x) is not int or not 1 <= x < idx:
                    raise ValueError(
                        f"{idx}단계 {op}.{key}는 앞 단계의 정수 번호여야 합니다. 독립 검색은 from을 생략하세요."
                    )
            elif key in ("recent_years", "latest"):
                if type(x) is not int or not 1 <= x <= (100 if key == "recent_years" else 5000):
                    raise ValueError("최근 연수나 최신 논문 수를 확인하세요.")
            elif key in ("limit", "k", "top_cited"):
                if type(x) is not int or not 1 <= x <= 100:
                    raise ValueError("개수는 1~100입니다.")
            elif key == "names":
                if (
                    type(x) is not list
                    or not 1 <= len(x) <= 20
                    or not all(type(v) is str and 0 < len(v.strip()) <= 80 for v in x)
                ):
                    raise ValueError("각 기업 이름을 별도 문자열로 넣어 주세요.")
            elif key in ("also", "exclude"):
                if (
                    type(x) != list
                    or not 1 <= len(x) <= 8
                    or not all(type(word) == str and 0 < len(word.strip()) <= 100 for word in x)
                ):
                    raise ValueError("조합 검색어는 1~8개 문자열 목록입니다.")
            elif key == "logic":
                if x not in ("and", "or"):
                    raise ValueError("논리 조건을 확인하세요.")
            elif key == "year_set":
                if (
                    type(x) != list
                    or not 1 <= len(x) <= 30
                    or any(type(y) != int or not 1900 <= y <= 2100 for y in x)
                ):
                    raise ValueError("비교 연도 목록을 확인하세요.")
            elif key == "window":
                if (
                    type(x) != list
                    or len(x) != 2
                    or not all(
                        type(t) == str and re.fullmatch(r"(?:19|20)\d\d-(?:0[1-9]|1[0-2])", t) for t in x
                    )
                    or x[0] > x[1]
                ):
                    raise ValueError("월별 구간은 시작 연월과 종료 연월로 지정하세요.")
            elif key == "months":
                if (
                    type(x) is not list
                    or len(x) != 2
                    or not all(type(m) is int for m in x)
                    or not 1 <= x[0] <= x[1] <= 12
                ):
                    raise ValueError("월은 [시작월,종료월] 정수입니다.")
            elif key == "years":
                if (
                    type(x) is not list
                    or len(x) != 2
                    or not all(type(y) is int for y in x)
                    or not 1900 <= x[0] <= x[1] <= 2100
                ):
                    raise ValueError("연도는 [시작,종료] 정수입니다.")
            elif key == "value" and numeric(x):
                continue
            elif type(x) is not str or not x.strip() or len(x) > 150:
                raise ValueError(
                    f"{idx}단계 {op}.{key}는 문자열이어야 합니다. 불필요한 선택 인수는 생략하세요."
                )
            elif key == "field" and op == "paper_companies":
                if x not in {"topic", "title", "keyword", "text", "abstract"}:
                    raise ValueError("기업 순위는 논문 주제어로 검색해야 합니다.")
            elif key == "field" and op == "patents":
                if x not in ("title", "abstract", "all"):
                    raise ValueError("특허는 제목·초록 검색을 지원합니다.")
            elif key == "field" and op == "papers":
                if x not in {"topic", "text", "title", "keyword", "affiliation", "abstract", "all"}:
                    raise ValueError(
                        "논문 field는 topic/title/keyword/affiliation/abstract/all 중 하나입니다."
                    )
            elif key in ENUMS and x not in ENUMS[key]:
                raise ValueError("허용되지 않는 " + key + " 값입니다.")
            elif key == "key" and x not in LABELS:
                raise ValueError("조회 열을 확인해 주세요.")
            elif key == "by" and op == "rollup":
                if x not in ("total", "year", "month", "media"):
                    raise ValueError("전체 자료의 집계 단위를 확인하세요.")
            elif key == "by" and op == "news_values":
                if x not in ("month", "quarter", "year"):
                    raise ValueError("by는 month, quarter 또는 year입니다.")
            elif key == "by" and x not in ({"year", "month"} if op == "news_counts" else set(LABELS)):
                raise ValueError("그룹 기준을 확인해 주세요.")
        if op == "rollup":
            if not s.get("from") or steps[s["from"] - 1]["op"] not in (
                "papers",
                "news",
                "patents",
                "previous",
            ):
                raise ValueError("전체 집계에 사용할 원본 문서 검색을 지정하세요.")
            if s.get("key", "count") not in ("count", "citations"):
                raise ValueError("건수 또는 논문 피인용 수만 집계할 수 있습니다.")
        if op == "paper_companies" and len(s.keys() & {"years", "recent_years", "latest"}) > 1:
            raise ValueError("논문 기간과 최신 편수 중 한 조건만 적용하세요.")
        if op in ("papers", "patents") and "also" in s and ("term" not in s or s.keys() & {"cn", "number"}):
            raise ValueError("추가 키워드는 기본 검색어와 함께 지정하세요.")
        if op == "patents" and "codes" in s and s.keys() & {"from", "number"}:
            raise ValueError("특허의 기업코드와 다른 식별자를 중복 지정하지 마세요.")
        if op in {"news", "news_counts", "news_values"} and re.search(
            r"(?:from[_ ]step|\$\{|\{\{|^#?step[_ .]?\d+)", s.get("term", ""), re.I
        ):
            raise ValueError("검색어에 단계 이름을 쓸 수 없습니다. from으로 선행 결과를 참조하세요.")
        if (
            op in {"stats", "rank"}
            and s.get("from")
            and steps[s["from"] - 1]["op"] == "papers"
            and s.get("key", "count") == "count"
        ):
            raise ValueError(
                "논문 목록에 count 열이 없습니다. 기업별 건수는 paper_companies로 먼저 집계하세요."
            )
        needs = {
            "news_values": {"term", "measure"},
            "paper_companies": {"term"},
            "filter": {"key", "cmp", "value"},
            "join": {"right", "key"},
            "similar": {"domain"},
            "group_filings": {"group", "years"},
            "patent_count": {"years"},
            "paper_count": {"years"},
            "unique_filings": {"years", "from"},
            "ipc": {"years", "from"},
            "clarify": {"reason"},
        }.get(op, set())
        if needs - set(s) or (op in COMPUTE | {"summary", "filings"} and "from" not in s):
            raise ValueError(f"{op} 필수 인수가 빠졌습니다.")
        selectors = {
            "companies": {"names", "sector", "scope"},
            "similar": {"term", "from"},
            "news_counts": {"term", "from"},
            "related": {"number", "from"},
            "papers": {"cn", "from", "affiliation"} if s.keys() & {"from", "affiliation"} else {"term", "cn"},
        }
        if op in selectors and len(selectors[op] & s.keys()) != 1:
            raise ValueError(op + " 검색 대상을 하나 지정하세요.")
        if (
            op == "related"
            and "from" in s
            and steps[s["from"] - 1]["op"] not in ("patents", "rank", "filter", "previous")
        ):
            raise ValueError("연결 논문은 출원번호가 담긴 특허 표를 참조하세요.")
        if op in ("gap", "compare") and steps[s["from"] - 1]["op"] == "stats":
            raise ValueError(f"{op}은 stats로 묶기 전 기간별 건수 표를 참조하세요.")
        if op == "papers":
            if "top_cited" in s and ("term" not in s or "limit" in s):
                raise ValueError("전체 피인용 순위에는 검색어와 순위만 지정하세요.")
            if "cn" in s and ("field" in s or "years" in s):
                raise ValueError("논문 번호와 검색 조건은 따로 사용하세요.")
            if "from" in s and not s.get("term") and s.get("field", "affiliation") != "affiliation":
                raise ValueError("선행 기업의 소속으로 검색할 때는 field=affiliation을 사용하세요.")
        if (
            op == "patents"
            and "number" in s
            and (not re.fullmatch(r"\d{10,20}", s["number"]) or "from" in s or "term" in s)
        ):
            raise ValueError("특허 상세 조회는 실제 출원번호만 지정하세요.")
        if op == "news" and "uid" in s and set(s) != {"op", "uid"}:
            raise ValueError("기사 ID 조회는 다른 조건과 함께 사용할 수 없습니다.")
        if op in ("patents", "news") and not set(s) & {"term", "number", "from", "uid", "codes"}:
            raise ValueError("검색어 또는 출처가 필요합니다.")
        if op == "similar" and (
            "from" in s and s["domain"] != "company" or s["domain"] == "company" and "years" in s
        ):
            raise ValueError("기업 유사도는 연도 조건을 사용하지 않습니다.")
        if op == "summary" and type(s.get("from")) is int:
            source = steps[s["from"] - 1]["op"]
            required = {"papers": {"papers", "related", "previous"}, "articles": {"news", "previous"}}
            if s.get("target") in required and source not in required[s["target"]]:
                raise ValueError(
                    f"{source}의 자료 유형과 요약 대상이 다릅니다. 특허는 synthesis 또는 table을 사용하세요."
                )
        if s.get("target") == "company_report" and not isinstance(s.get("from"), list):
            raise ValueError("기업별 보고서의 참조는 단계 목록이어야 합니다.")
        if s.get("target") == "recap" and (idx != 2 or steps[0]["op"] != "previous" or s["from"] != 1):
            raise ValueError("직전 답변 요약은 previous와 summary from=1 target=recap 두 단계가 필요합니다.")
        if s.get("target") == "company_report":
            root = steps[0]
            if root["op"] != "business" or not (root.get("sector") or root.get("names") or root.get("size")):
                raise ValueError("기업별 보고서에 기업 목록, 규모 또는 업종을 지정하세요.")
            if set(root) - {"op", "sector", "names", "metrics", "size", "years"} or (
                root.get("names") and root.get("sector")
            ):
                raise ValueError("업종과 기업 목록의 범위를 구분하세요.")
            docs = steps[1 : idx - 1]
            if any(
                d["op"] not in {"news", "papers", "patents"}
                or d.get("from") != 1
                or set(d) - {"op", "from", "limit", "years"}
                for d in docs
            ) or len({d["op"] for d in docs}) != len(docs):
                raise ValueError("기업별 자료는 첫 기업 표를 참조하고 종류별 요청 건수를 지정하세요.")
        if op in ("answer", "clarify") and len(steps) > 1:
            raise ValueError("일반 답변·조건 확인은 조회 계획과 함께 사용할 수 없습니다.")
        if op == "summary" and idx != len(steps):
            raise ValueError(
                "조회 결과를 함께 분석하려면 먼저 원문을 조회하고 마지막 summary가 각 표를 참조해야 합니다."
            )
        if s in steps[: idx - 1]:
            raise ValueError("동일 단계가 중복됐습니다.")
    return steps
