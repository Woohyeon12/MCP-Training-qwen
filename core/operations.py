"""Bounded, deterministic operators on named columns. No expression evaluation."""

from collections import defaultdict
from math import isfinite
from statistics import mean, median, pstdev

from settings import EXECUTION

METRICS = {
    "count",
    "citations",
    "score",
    "delta",
    "rate",
    "gap",
    "sum",
    "mean",
    "median",
    "min",
    "max",
    "std",
    "n",
    "right_count",
    "left_count",
    "rank",
    "previous_count",
}
KEYS = {"code", "year", "period", "number", "uid", "cn", "company", "sector", "date", "market"}
LABELS = dict(
    origin="자료 출처",
    label="기술분야 설명",
    grp="기업집단",
    ipc="IPC 분야",
    verified="기간 내 출원 확인 기업 수",
    code="종목코드",
    company="기업",
    sector="업종",
    market="시장",
    business="사업·제품",
    alias="별칭",
    number="출원번호",
    title="제목",
    abstract="초록 발췌",
    solution="해결수단 발췌",
    year="연도",
    period="기간",
    date="일자",
    uid="기사 ID",
    body="본문 발췌",
    url="링크",
    media="언론사",
    cn="논문 ID",
    citations="피인용 수",
    keyword="키워드",
    affiliation="소속",
    count="건수",
    rank="순위",
    score="유사도",
    previous_count="전기 건수",
    delta="증감",
    rate="증감률(%)",
    gap="절대 차이",
    left_count="왼쪽 건수",
    right_count="오른쪽 건수",
    n="표본 수",
    sum="합계",
    mean="평균",
    median="중앙값",
    min="최소",
    max="최대",
    std="표준편차(모집단)",
    term="검색어",
    left="왼쪽 기업",
    right="오른쪽 기업",
    basis="비교 근거",
)


LABELS.update(share="전체 중 비율(%)", total="전체 합계", left_sum="왼쪽 누적", right_sum="오른쪽 누적")
METRICS.update({"share", "total", "left_sum", "right_sum", "value"})
LABELS.update(previous_value="직전 관측값")
LABELS.update(value="관측값", metric="지표명", unit="단위")

AMOUNTS = dict(
    sales="매출액",
    op_profit="영업이익",
    net_profit="당기순이익",
    liabilities="부채총계",
    equity="자본총계",
    current_assets="유동자산",
    current_debt="유동부채",
)
BUSINESS = dict(
    size="기업규모(명부)",
    sector="업종",
    market="시장",
    business="주요 제품",
    industry="산업",
    established="설립연도",
    listed="상장일",
    avg_staff="평균 직원(명)",
    employees="직원 수(명)",
    tech_staff="기술직(명)",
    tech_ratio="기술직 비중(%)",
    advanced_staff="고급 기술직(명)",
    institute="부설연구소",
    institute_year="연구소 설립연도",
    venture="벤처 인증",
    innobiz="이노비즈",
    new_tech="신기술 인증(건)",
    new_product="신제품 인증(건)",
    designs="디자인 등록",
    developments="기술개발(3년)",
    transfers="기술 상용화(3년)",
    products="제품 상용화(3년)",
    rnd="연구개발비(백만원)",
    margin="영업이익률(%)",
    patent_total="특허 출원(건)",
    news_total="제목에 기업명(기사)",
    paper_total="소속 일치 논문(편)",
)
BUSINESS.update({k: v + "(환산 백만원)" for k, v in AMOUNTS.items()})
LABELS.update(
    BUSINESS,
    size_code="규모 코드",
    source_unit="재무 단위 코드",
    check="금액 검증",
    reference="공시 근거",
    tech_note="인력 검증",
    staff_note="인원 확인",
)
LABELS.update({"raw_" + k: v + "(원값·비교 제외)" for k, v in AMOUNTS.items()})
LABELS.update(statement_year="재무표 기준연도", statement_period="비교 기간")
LABELS.update(
    patent_doc_total="특허 문서 일치 수",
    news_example="뉴스 예시",
    papers_example="논문 예시",
    patents_example="특허 문서 예시",
)
METRICS.update(AMOUNTS)
METRICS.update(
    (
        "avg_staff",
        "employees",
        "tech_staff",
        "tech_ratio",
        "advanced_staff",
        "new_tech",
        "new_product",
        "designs",
        "developments",
        "transfers",
        "products",
        "rnd",
        "margin",
        "patent_total",
        "news_total",
        "paper_total",
    )
)
KEYS.update({"size", "size_code", "industry"})


def numeric(x):
    return type(x) in (int, float) and isfinite(x)


def time_index(x):
    s = str(x)
    if len(s) == 4 and s.isdigit():
        return int(s)
    if len(s) == 7 and s[4] == "-" and s[:4].isdigit() and s[-2:].isdigit() and 1 <= int(s[-2:]) <= 12:
        return int(s[:4]) * 12 + int(s[-2:])
    raise ValueError("기간 키가 연도 또는 연월 형식이 아닙니다.")


def groups(rows, keys):
    result = defaultdict(list)
    for row in rows:
        value = tuple(row.get(k) for k in keys)
        if any(x in (None, "") for x in value):
            raise ValueError("그룹 키가 빠졌습니다.")
        result[value].append(row)
    return result


def join(left, right, key, how):
    if key not in KEYS or how not in {"inner", "left"}:
        raise ValueError("조인 키 또는 방식을 확인해 주세요.")
    a, b = groups(left, [key]), groups(right, [key])
    out = []
    if any(len(a[k]) > 1 and len(b[k]) > 1 for k in a.keys() & b.keys()):
        raise ValueError("다대다 조인은 먼저 한쪽을 집계해 중복을 제거하세요.")
    for k, items in a.items():
        for row in items:
            for other in b.get(k, [{}] if how == "left" else []):
                merged = dict(row)
                for col, value in other.items():
                    if col == key or (col in merged and merged[col] == value and col not in METRICS):
                        continue
                    dst = "right_" + col if col in merged else col
                    if dst in merged:
                        raise ValueError("중복 열을 구분할 수 없습니다.")
                    merged[dst] = value
                out.append(merged)
                if len(out) > EXECUTION["max_join_rows"]:
                    raise ValueError("조인 결과가 너무 큽니다.")
    return out


def periods(rows):
    when = "period" if "period" in rows[0] else "year"
    keys = [k for k in ("code", "term", "metric", "unit", "basis") if k in rows[0]]
    out = []
    for items in groups(rows, keys).values():
        prior = {}
        for r in sorted(items, key=lambda x: time_index(x[when])):
            i = time_index(r[when])
            if i in prior:
                raise ValueError("동일 기간의 중복 행을 먼저 집계하세요.")
            old = prior.get(i - 1)
            now = r.get("value") if "metric" in r else r["count"]
            if not numeric(now):
                raise ValueError("기간 비교에 필요한 값이 없습니다.")
            change = now - old if old is not None else None
            preceding = "previous_value" if "metric" in r else "previous_count"
            out.append(
                dict(
                    r,
                    delta=change,
                    rate=round(100 * change / old, 4) if old else None,
                    **{preceding: old},
                )
            )
            prior[i] = now
    return out


def gap(rows):
    companies = list(groups(rows, ["company"]).values())
    if len(companies) != 2:
        raise ValueError("절대 차이는 두 기업의 같은 기간끼리 비교합니다.")
    a, b = companies
    out = []
    for r in join(a, b, "year", "inner"):
        x, y = r["count"], r["right_count"]
        out.append(
            dict(
                year=r["year"],
                left=a[0]["company"],
                right=b[0]["company"],
                left_count=x,
                right_count=y,
                gap=abs(x - y),
            )
        )
    return out


def calculate(step, rows, right=None):
    op = step["op"]
    if not rows:
        raise ValueError("연산할 행이 없습니다.")
    key = step.get("key", "count")
    by = step.get("by")
    if op == "join":
        return join(rows, right, key, step.get("how", "inner"))
    if op == "compare":
        return periods(rows)
    if op == "gap":
        return gap(rows)
    if op == "total_gap":
        companies = list(groups(rows, ["company"]).items())
        if len(companies) != 2:
            raise ValueError("누적 차이에 필요한 두 회사를 확인하세요.")
        (left, a), (right, b) = companies
        if {r["year"] for r in a} != {r["year"] for r in b} or not a:
            raise ValueError("양쪽 집계의 연도가 달라 누적 차이를 산출하지 않았습니다.")
        x, y = (sum(r["count"] for r in part) for part in (a, b))
        return [dict(left=left[0], right=right[0], left_sum=x, right_sum=y, gap=abs(x - y))]
    if not all(key in r for r in rows):
        raise ValueError("결과에 " + key + " 열이 없습니다.")
    if op == "filter":
        val = step["value"]

        def test(x):
            if x is None:
                return False
            cmp = step["cmp"]
            if cmp == "contains":
                return str(val).casefold() in str(x).casefold()
            if cmp == "eq":
                return x == val
            if not (numeric(x) and numeric(val)):
                raise ValueError("수치 필터의 형식을 확인하세요.")
            return {"ge": x >= val, "gt": x > val, "lt": x < val, "le": x <= val}[cmp]

        return [r for r in rows if test(r[key])]
    if key not in METRICS or (by and by not in KEYS | {"term"}):
        raise ValueError("집계 또는 그룹 열이 올바르지 않습니다.")
    keys = [by] if by else []
    out = []
    for group, items in groups(rows, keys).items():
        subset = [r for r in items if r[key] is not None]
        if not all(numeric(r[key]) for r in subset):
            raise ValueError("수치 열을 선택하세요.")
        if not subset:
            continue
        if op == "share":
            total = sum(r[key] for r in subset)
            if not total or len(subset) != len(items):
                raise ValueError("분모가 0이거나 누락값이 있어 비중을 계산할 수 없습니다.")
            out.extend(dict(r, total=total, share=round(100 * r[key] / total, 4)) for r in subset)
        elif op == "stats":
            x = [r[key] for r in subset]
            out.append(
                dict(zip(keys, group))
                | dict(
                    n=len(x),
                    sum=round(sum(x), 6),
                    min=min(x),
                    max=max(x),
                    mean=round(mean(x), 6),
                    median=median(x),
                    std=round(pstdev(x), 6),
                )
            )
        elif op == "rank":
            prev = None
            for pos, row in enumerate(
                sorted(subset, key=lambda r: r[key], reverse=step.get("order", "desc") == "desc"), 1
            ):
                if prev != row[key]:
                    rank = pos
                if rank > step.get("k", EXECUTION["default_k"]):
                    break
                prev = row[key]
                out.append(dict(rank=rank, **{k: v for k, v in row.items() if k != "rank"}))
        else:
            raise ValueError("알 수 없는 연산입니다.")
    return out
