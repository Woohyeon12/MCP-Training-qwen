"""Canonical plan vocabulary and validation for every execution path."""

import json
import re

from core.executor import COMPUTE, normalize
from core.operations import BUSINESS, LABELS, numeric
from settings import EXECUTION

MAX_STEPS = EXECUTION["max_steps"]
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

GOALS = {
    "paper_companies": "저자 소속별 고유 논문 수",
    "companies": "기업 명부 확인",
    "similar": "유사도 순위",
    "filings": "기업별 연도별 출원",
    "patent_count": "연도별 출원",
    "group_filings": "공시 집단별 출원",
    "related": "연관 논문 후보",
    "ipc": "IPC 기술분야",
    "paper_count": "발행 연도별 논문 수",
    "unique_filings": "공동출원 중복 제거 후 연도별 출원",
    "patents": "특허",
    "news_values": "기사 속 지표 추이",
    "news_counts": "기간별 기사 수",
    "news": "뉴스",
    "papers": "논문",
    "filter": "조건 필터",
    "stats": "기초 통계",
    "rank": "순위",
    "compare": "직전 기간 대비",
    "gap": "기업 간 차이",
    "join": "표 연결",
    "summary": "근거 요약",
    "previous": "직전 표",
}


GOALS.update(share="비중 계산", total_gap="누적 합계와 절대 차이", rollup="검색 결과 전체 집계")
GOALS["business"] = "기업규모·재무·기술 및 문서 연계"


def _pairs(items):
    d = dict(items)
    if len(d) != len(items):
        raise ValueError("중복 필드입니다.")
    return d


def validate(plan):
    if (
        not isinstance(plan, dict)
        or set(plan) != {"steps"}
        or not isinstance(plan["steps"], list)
        or not 1 <= len(plan["steps"]) <= MAX_STEPS
    ):
        raise ValueError(f"steps에 1~{MAX_STEPS}단계가 필요합니다.")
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
                    type(x) is not list
                    or not x
                    or any(type(v) is not int or not 1 <= v < idx for v in x)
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
                    or not all(type(v) is str and re.fullmatch("[0-9]{6}", v) for v in x)
                ):
                    raise ValueError("기업코드를 확인하세요.")
            elif key == "sampling":
                if x not in ("spread", "passage"):
                    raise ValueError("기사 표본 방식 오류")
            elif key == "metrics":
                if (
                    type(x) is not list
                    or not all(type(k) is str and k in BUSINESS for k in x)
                    or len(set(x)) != len(x)
                ):
                    raise ValueError("기업 지표 이름과 중복 여부를 확인하세요.")
            elif key == "from" and op == "summary" and type(x) is list:
                if (
                    not x
                    or any(type(n) is not int or not 1 <= n < idx for n in x)
                    or len(set(x)) != len(x)
                ):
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
                if type(x) is not int or not 1 <= x <= (
                    100 if key == "recent_years" else EXECUTION["max_recent_papers"]
                ):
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
                    type(x) is not list
                    or not 1 <= len(x) <= 8
                    or not all(type(word) is str and 0 < len(word.strip()) <= 100 for word in x)
                ):
                    raise ValueError("조합 검색어는 1~8개 문자열 목록입니다.")
            elif key == "logic":
                if x not in ("and", "or"):
                    raise ValueError("논리 조건을 확인하세요.")
            elif key == "year_set":
                if (
                    type(x) is not list
                    or not 1 <= len(x) <= 30
                    or any(type(y) is not int or not 1900 <= y <= 2100 for y in x)
                ):
                    raise ValueError("비교 연도 목록을 확인하세요.")
            elif key == "window":
                if (
                    type(x) is not list
                    or len(x) != 2
                    or not all(
                        type(t) is str and re.fullmatch(r"(?:19|20)\d\d-(?:0[1-9]|1[0-2])", t) for t in x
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
        if (
            op in ("papers", "patents")
            and "also" in s
            and ("term" not in s or s.keys() & {"cn", "number"})
        ):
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
            "papers": {"cn", "from", "affiliation"}
            if s.keys() & {"from", "affiliation"}
            else {"term", "cn"},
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
            raise ValueError(
                "직전 답변 요약은 previous와 summary from=1 target=recap 두 단계가 필요합니다."
            )
        if s.get("target") == "company_report":
            root = steps[0]
            if root["op"] != "business" or not (
                root.get("sector") or root.get("names") or root.get("size")
            ):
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


def decode(text):
    """Only a data request can enter through the explicit plan endpoint."""
    if len(text) > EXECUTION["max_plan_chars"]:
        raise ValueError("계획 길이를 확인하세요.")
    steps = validate(json.loads(text, object_pairs_hook=_pairs))
    if steps[0]["op"] in {"answer", "clarify"}:
        raise ValueError("대화는 질문 도구를 사용해 주세요.")
    return steps
