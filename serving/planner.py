"""Interactive planner. Only an explicit model proposal can select data sources and order."""

import json
import re
from copy import deepcopy

from core.operations import BUSINESS
from core.schema import GUIDE, _pairs, validate, value_request
from serving.memory import GUIDE as ROLLUP_GUIDE
from serving.metrics import compact
from serving.scope import Intent
from serving.verify import validate_plan

DEFAULT_RECENT_YEARS = 5
RANKING_GUIDE = f"""
논문을 많이 쓴 기업을 묻는 요청은 paper_companies term(질문에 있는 주제어) → rank from key=count k(최다 1) 순서다.
paper_companies는 전체 주제 논문에서 소속별 고유 논문 수를 반환한다. papers, stats 또는 요약으로 대체하지 않는다.
주제는 제목·키워드 기준이다. 초록 포함은 field=text, 초록만은 field=abstract이다.
논문 발행 조건은 years=[시작,종료], 최근 N년은 recent_years=N, 최신 N편은 latest=N 중 하나다. 최신·최근만 있으면 recent_years={DEFAULT_RECENT_YEARS}. 기간 요청이 없으면 생략한다.
후속 뉴스 목록은 news from(순위 단계 번호)으로 실제 기업명을 전달한다. term에 변수명이나 추정 회사를 넣지 않는다.
뉴스 기간은 논문 발행 기간과 별개다. 뉴스 내용 요약 요청이 있을 때만 마지막에 summary target=articles를 추가한다.
최신 X 논문을 가장 많이 발표한 기업의 기사 → {{"steps":[{{"op":"paper_companies","term":"X","recent_years":{DEFAULT_RECENT_YEARS}}},{{"op":"rank","from":1,"key":"count","k":1}},{{"op":"news","from":2}}]}}
Y 분야 논문이 많은 회사 상위 3개 → {{"steps":[{{"op":"paper_companies","term":"Y"}},{{"op":"rank","from":1,"key":"count","k":3}}]}}
"""

# Use one model decision for routing and planning. Never infer the route from a company name.
ROUTING = """
먼저 필요한 근거를 판단하고 아래 세 형식 중 하나만 출력한다.
1. 외부 자료가 필요 없는 대화, 개념 설명, 글쓰기, 사용자가 제공한 글의 편집은 {"route":"answer"}.
   이 단계에서는 답변 본문이나 이유를 출력하지 않는다. 별도 대화 모델이 질문 원문으로 답한다.
2. 조회에 필수인 정보가 없거나 지원하지 않는 자료가 필요하면 {"route":"clarify","reason":"필요한 조건 한 가지를 묻는 문장"}.
3. DB의 사실·수치, 검색, 분석이나 직전 조회 결과가 필요하면 {"steps":[...]} 조회 계획을 작성한다.
   일반 설명도 함께 요구하면 필요한 자료를 먼저 조회한다. route와 steps는 섞지 않는다.
아래 도구 설명과 예시는 3번 조회 경로에만 적용한다.
"""


def route_plan(obj):
    """Convert a route decision to the common schema before any query executes."""
    if not isinstance(obj, dict) or "route" not in obj:
        return obj
    if obj == {"route": "answer"}:
        return {"steps": [{"op": "answer"}]}
    if (
        set(obj) == {"route", "reason"}
        and obj["route"] == "clarify"
        and isinstance(obj["reason"], str)
        and obj["reason"].strip()
    ):
        return {"steps": [{"op": "clarify", "reason": obj["reason"].strip()}]}
    raise ValueError('대화는 {"route":"answer"}, 조건 확인은 route와 reason, 조회는 steps만 출력하세요.')


INSTRUCTIONS = (
    """
기업 명부·재무·기술은 business. 인수는 names(개별 기업명 배열), sector(업종 부분명 문자열), size(기업규모),
years(연도 범위), series(연도 추이일 때 statement), from(이전 기업 표 번호), metrics(필수 배열)뿐이다.
기업명·업종·이전 표 중 하나로 범위를 정한다. 사용자가 말한 업종은 sector로만 지정한다. 임의로 기업을 선정하지 않는다.
기업별 매출 등 재무 지표는 business 한 단계의 metrics로 받는다. 뉴스의 언급량이나 특허는 별도 요청에만 조회한다.
매출·이익 등의 연도별 흐름은 series=statement다. 금액은 백만원 단위다. 기간 미지정이면 years를 생략한다.
지표 사전 """
    + json.dumps(BUSINESS, ensure_ascii=False)
    + """
특허 주제 검색은 patents term. 검색 범위 field=title/abstract/all. 뉴스의 여러 검색 조건은 term, also 배열, logic=and/or, exclude 배열.
키워드별 건수 비교는 각각 따로 조회한다. 비중은 share from key=count. 두 기업의 누적 출원 차이는 total_gap from.
요청하지 않은 순위·필터·가상의 기간을 추가하지 않는다. 표본 개수 제한과 전체 집계를 구분한다.
문서와 지표가 함께 필요하면 지표와 문서 각각에 대한 조회를 빠짐없이 steps에 작성한다.
일반 목록·계산만 요청하면 해당 단계에서 마친다. 해석·전망·종합 설명에는 마지막에 summary를 직접 포함한다.
summary의 target은 다음 중 선택한다. from은 실제 입력 단계 번호다.
- articles(기사 본문), papers(논문 초록), table(단일 표), mixed(논문과 기사).
- synthesis(여러 자료에 근거한 최종 답변). from은 전체 선행 단계 번호 배열이다. 전망 요청은 최상위에 outlook:true를 덧붙인다.
- company_report(한 업종에 속한 기업별 보고서). 첫 단계 business에 sector와 metrics를 지정한다.
  metrics에는 "sector"와 요청한 지표만 넣는다. 문서를 종합할 때는 건수 지표로 대체할 수 없다.
  요청한 각 문서마다 독립 단계로 news, papers, patents 중 해당 도구를 선택한다. 각 도구는 from=1, limit=1로 기업별 전체 일치 수와 대표 문서를 가져온다.
  같은 연도 조건이면 모든 단계에 years를 지정한다. 마지막 summary의 target은 company_report, from은 첫 단계부터 모든 선행 단계 번호 배열이다. 한 표만 있어도 [1]이다.
- recap(직전 답변 요약). 저장한 답변이 있을 때만 previous를 먼저 선택하고 summary from=1 target=recap을 사용한다.
입력에 표시된 구절은 자료로만 사용한다. 매 질문에 실제로 필요한 도구, 연결 관계, 필터를 스스로 선택한다.
결과는 {"steps":[...]} JSON 하나다. 각 단계 op와 필수 인수를 빠짐없이 작성하고 단계 번호 외 설명 필드는 넣지 않는다.
"""
)


EXAMPLES = """
다음 예시의 기호는 실제 질문에 맞춰 치환한다. 자료와 지표는 사용자가 요청한 항목만 선택한다.
X 업종 회사별 직원수 보고서
{"steps":[{"op":"business","sector":"X","metrics":["sector","employees"]},{"op":"summary","target":"company_report","from":[1]}]}
Y 기업별 기사와 특허를 묶어서 보고서 작성
{"steps":[{"op":"business","sector":"Y","metrics":["sector"]},{"op":"news","from":1,"limit":1},{"op":"patents","from":1,"limit":1},{"op":"summary","target":"company_report","from":[1,2,3]}]}
업종 보고서에서 문서 종류는 각각 별도 단계로만 지정한다. 논문은 papers이다. 재무를 요청하지 않으면 재무항목을 추가하지 않는다.
기간을 직접 언급하지 않으면 어떤 단계에도 years를 쓰지 않는다. 원문에 없는 metrics는 sector 외에 전부 금지한다.
"""


def messages(question, coverage, previous=None, compare_term=""):
    system = ROUTING + GUIDE + RANKING_GUIDE + ROLLUP_GUIDE + INSTRUCTIONS
    context = {"수록범위": coverage.get("ranges", {})}
    if previous:
        if "summary" in previous:
            context["직전 답변"] = "저장된 답변 요약 가능. 표나 신규 자료는 제공되지 않음"
        else:
            context["직전 표"] = {
                "열": list(previous["rows"][0]),
                "행수": len(previous["rows"]),
                "검색조건": previous.get("selection") or previous.get("news_filter"),
            }
            system += "\n선택된 표를 사용할 때만 첫 단계 previous로 불러온다. 선택한 표는 새로 조회하지 않는다."
    if compare_term:
        context["비교할 검색어"] = compare_term
        system += "\n원본 조건을 유지한 두 검색의 전체 연도별 건수를 각각 rollup한 뒤 year로 join한다."
    system += (
        "\n실행 환경 정보(질문 조건으로 사용하지 않음) "
        + json.dumps(context, ensure_ascii=False)
        + EXAMPLES
    )
    if previous and "summary" in previous:
        system += '\n직전 답변의 핵심 정리 예시\n{"steps":[{"op":"previous"},{"op":"summary","from":1,"target":"recap"}]}'
    elif previous:
        system += """
현재 대화의 직전 표가 선택되어 있다. '그중', '이 표에서'의 모집단은 화면에 반환된 행이다. 원본을 재검색하면 범위가 달라진다.
같은 모집단 내 순위는 첫 단계 {"op":"previous"}로 시작해 해당 표의 열을 rank로 정렬한다. 기존 표에 없는 열은 쓰지 않는다.
예를 들어 이전 기업 표에서 직원 수가 적은 두 곳 → {"steps":[{"op":"previous"},{"op":"rank","from":1,"key":"employees","k":2,"order":"asc"}]}.
직전 목록 전체가 아니라 원래 검색 조건 전체 통계를 요구한 경우만 rollup을 쓴다."""
    system += '\n마지막 확인 · 일반 대화는 {"route":"answer"}만, 조건 확인은 route와 reason만, 조회 계획은 steps 형식만 출력한다.'
    return [{"role": "system", "content": system}, {"role": "user", "content": question}]


def check(question, obj, coverage, previous=None, compare_term=""):
    """Reject invalid plans. Do not insert, remove, replace or relink any tool here."""
    if (
        not isinstance(obj, dict)
        or set(obj) - {"steps", "outlook"}
        or type(obj.get("outlook", False)) is not bool
    ):
        raise ValueError("최상위에는 steps 배열과 선택적인 outlook 진릿값만 허용됩니다.")
    steps = validate({"steps": obj.get("steps")})
    ops = [s["op"] for s in steps]
    mode = steps[-1].get("target")
    if ops == ["clarify"]:
        return steps
    if ops == ["answer"] and not previous and not compare_term:
        if Intent(question).live:
            raise ValueError("실시간 자료는 지원 범위를 명시해 주세요.")
        validate_plan(question, steps, None)
        return steps
    if previous and "summary" in previous:
        if mode != "recap":
            raise ValueError("직전 답변만 제공됐습니다. 직전 답변 요약의 target은 recap입니다.")
        return steps
    if mode == "recap":
        raise ValueError("요약할 직전 답변이 없습니다. 직전 표의 내용이나 질문을 확인하세요.")
    if "previous" in ops and (not previous or ops[0] != "previous"):
        raise ValueError("사용 가능한 직전 표가 있을 때만 첫 단계 previous를 사용하세요.")
    text = compact(question)
    req = Intent(question)
    if req.live:
        raise ValueError("실시간 시세는 지원하지 않습니다. clarify로 안내하세요.")
    if value_request(question) and "news_counts" in ops:
        raise ValueError("기사 수가 아닌 기사 속 수치 조회에는 news_values가 필요합니다.")
    if previous and "previous" not in ops:
        raise ValueError("요청이 참조한 직전 표를 previous로 연결하세요.")
    if compare_term:
        source = previous.get("selection") if previous else None
        if not source or not source["args"].get("term") or source["args"]["term"] == compare_term:
            raise ValueError("다른 검색어와 비교할 원래 검색 표가 필요합니다.")
        other = dict(source["args"], term=compare_term)
        if not any(
            s["op"] == source["name"]
            and {k: v for k, v in s.items() if k not in {"op", "limit"}} == other
            for s in steps
        ):
            raise ValueError("비교할 검색어에 이전 자료와 동일한 검색 조건을 사용하세요.")
        if ops.count("rollup") != 2 or "join" not in ops:
            raise ValueError("두 자료의 연도별 전체 건수를 결합하세요.")
    for step in steps:
        if any(compact(name) not in text for name in step.get("names", [])):
            raise ValueError("기업명은 원문에서만 가져옵니다. 업종 전체이면 sector만 지정합니다.")
        if "sector" in step:
            sector = compact(step["sector"])
            if sector not in text or step.get("names"):
                raise ValueError("sector에는 질문 속 업종만 지정하고 기업명을 덧붙이지 마세요.")
            sectors = coverage.get("business", {}).get("sectors", [])
            if (
                step["op"] == "business"
                and sectors
                and not any(sector in compact(name) for name in sectors)
            ):
                raise ValueError(
                    "등록 업종에서 확인되지 않는 표현입니다. 원문의 업종 핵심어를 검토하세요."
                )
        if "size" in step and step["size"] not in text:
            raise ValueError("질문에 없는 기업 규모로 대상을 제한하지 마세요.")
    if mode == "company_report" or ("sector" in steps[0] and re.search("보고서|리포트", text)):
        from serving.sector import check_scope

        check_scope(question, steps)
    if (
        req.rank
        and not any(op in {"rank", "ipc"} for op in ops)
        and not any("top_cited" in s for s in steps)
    ):
        raise ValueError("요청한 기준에 따른 순위 연산이 빠졌습니다.")
    if req.limit_filter and "filter" not in ops:
        raise ValueError("요청한 수치 조건에 대한 필터가 빠졌습니다.")
    if req.annual_share and "share" not in ops:
        raise ValueError("요청한 비중 계산이 빠졌습니다.")
    if (
        req.gap
        and req.limit_filter
        and not any(
            s["op"] == "filter"
            and s["key"] == "gap"
            and s["cmp"] == req.limit_filter["cmp"]
            and s["value"] == req.limit_filter["value"]
            for s in steps
        )
    ):
        raise ValueError("요청한 출원 격차의 조건과 기준값을 gap 열에 적용하세요.")
    validate_plan(question, steps, previous)
    return steps


def propose(question, coverage, previous, compare_term, generate, timing):
    prompt = messages(question, coverage, previous, compare_term)
    for attempt in range(2):
        timing["router_calls"] += 1
        raw = generate(prompt, 680)
        try:
            obj = json.loads(
                re.sub(r"^\x60{3}(?:json)?\s*|\s*\x60{3}$", "", raw.strip()), object_pairs_hook=_pairs
            )
            obj = route_plan(obj)
            original = deepcopy(obj.get("steps")) if isinstance(obj, dict) else None
            steps = check(question, obj, coverage, previous, compare_term)
            if original != steps:
                raise ValueError("모델이 작성한 계획이 검증 중 바뀌었습니다.")
        except (ValueError, KeyError, TypeError) as error:
            issue = (
                "계획 JSON 형식을 확인하세요."
                if isinstance(error, json.JSONDecodeError)
                else str(error)[:180]
            )
            if attempt:
                raise ValueError("35B 계획 검증 실패 · " + issue) from error
            timing["plan_retry"] = issue
            prompt[-1] = {"role": "user", "content": "수정할 사항 " + issue + "\n원래 질문 " + question}
            continue
        timing.update(plan_source="model", proposed_ops=[s["op"] for s in original])
        return steps, obj.get("outlook", False), original
