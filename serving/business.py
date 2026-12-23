"""Verify corporate queries against the shared metric catalogue."""

import json
import re

from core.operations import BUSINESS
from core.schema import validate
from serving.metrics import DOCS, STATEMENT, TERMS, compact
from serving.scope import Intent, rank_size


def relevant(question, previous):
    text = compact(question)
    if (
        previous
        and "size_code" in previous["rows"][0]
        and re.search(
            r"그중|그기업|그회사|해당|위기업|같은기업|앞서|이중|그해|이결과|이표|^각각|^그럼", text
        )
    ):
        return True
    # A source qualifier constrains its clause, not financial requests preceding it.
    if marker := re.search(r"(뉴스|기사)(에서|속|본문|제목)", text):
        before = text[: marker.start()]
        if not (
            any(re.search(p, before) for p in TERMS.values())
            or "재무" in before
            or re.search(r"(?:재무표|재무제표|공시자료|기업정보)", text)
        ):
            return False
    return bool(
        re.search(
            r"기업정보|기업개요|회사정보|재무|기술정보|연구소설립|신기술인증|신제품인증|기업크기|회사크기|고급기술|company_(info|finance|tech_info)",
            text,
        )
        or any(re.search(p, text) for p in TERMS.values())
    )


def messages(question, previous, issue):
    guide = """PC에서 검증한 기업 지표를 조회한다. JSON {"steps":[...]} 하나만 출력한다.
기본은 한 단계 {"op":"business","names":["기업명1","기업명2"],"years":[시작연도,종료연도],"metrics":["sales","patent_total"]}.
원문에 있는 기업명만 names에 넣는다. 'X 업종', 'X 기업별', 'X 관련 회사들'은 sector 하나로 범위를 지정하고 임의로 기업명을 고르지 않는다.
기업별 보고서는 대상 전부를 유지하며 명시한 순위·개수 조건이 없으면 rank와 filter를 추가하지 않는다.
여러 문서 종류를 요구하면 기업 표를 공통 선행 단계로 하여 문서 종류마다 별도 조회한다. 특허 조회로 뉴스나 논문을 대체하지 않는다.
대기업·중견기업·중소기업 범위 제한은 size 문자열로 지정. 기업규모 조회는 metrics에 size를 넣는다.
기업명, 업종, 규모나 이전 표가 필요하다. 기간 생략 시 years를 생략. 여러 지표와 문서 건수는 전부 같은 business 행에 넣는다. 자료 예시의 연도를 복사하지 않는다.
재무는 sales,op_profit,net_profit,rnd. 기술은 employees,tech_staff,tech_ratio,institute. news_total은 제목, paper_total은 저자 소속, patent_total은 출원 건수.
순위·조건·평균 요청만 다음 단계로 추가한다. {"op":"rank","from":1,"key":"sales","k":3,"order":"desc"} 또는 {"op":"stats","from":1,"key":"rnd","by":"size"} 또는 {"op":"filter","from":1,"key":"employees","cmp":"ge","value":100}. 금액은 백만원 단위.
자료 목록이나 내용·보도 근거가 필요하면 business 뒤에 {"op":"news","from":1}처럼 해당 자료를 연결한다. 논문은 papers, 특허는 patents. 기사 수만 필요할 때만 news_total을 쓴다. 기업명과 term을 다시 붙이지 않는다.
지표 추이는 business에 해당 지표를 넣고 연도 미지정 시 years를 생략한다. 특허·문서 건수는 질문에 명시된 경우만 넣는다. 단순 수치 비교는 summary 불필요.
요약·해석 요청 시 마지막에 {"op":"summary","from":1,"target":"table"} 추가. 뉴스 본문이면 articles, 논문 초록이면 papers.
기업 전체 자산은 유동자산과 구별한다. 미지원 재무항목은 {"op":"clarify","reason":"..."}.
선택 가능한 metrics """ + json.dumps(BUSINESS, ensure_ascii=False)
    if previous:
        guide += (
            "\n이전 결과를 가리킬 때만 1단계 previous, 다음 business에 names 대신 from=1 또는 rank, stats, 문서 상세. 이전 열 "
            + ",".join(previous["rows"][0])
        )
    if issue:
        guide += "\n수정 사항 " + issue
    return [{"role": "system", "content": guide}, {"role": "user", "content": question}]


def followup(question, previous):
    """Reuse selected corporate rows for unambiguous drill-downs. Keep new subjects independent."""
    if not previous or not previous.get("rows") or "size_code" not in previous["rows"][0]:
        return
    text = compact(question).rstrip("?!.,")
    match = re.fullmatch(
        r"(?:(?:그럼|그러면|그리고|앞서|앞에서|이어서|같은조건으로))*"
        r"(?:(?:그|해당|위|같은|이)(?:회사|기업|종목|표|결과)(?:들)?(?:의|에서)?)?"
        r"(?:(?:그해|해당연도|같은해|같은기간|해당기간|(?P<year>(?:19|20)\d{2})년)(?:의|에)?)?"
        r"(?:각각|기업별|회사별)?(?:최신|최근)?(?P<kind>뉴스|기사|논문|특허|출원)"
        r"(?:들|의|을|를|최신|최근|제목|목록|상세|링크|원문|초록)*"
        r"(?:(?P<n>\d{1,3})(?:건|개|편)(?:씩|만)?)?(?:의|제목|목록|상세|링크|원문|초록)*"
        r"(?:(?:을|를|도|만)?(?:조회|보여|알려|찾아|출력|가져와|검색|확인)(?:해|해줘|줘|주세요|해주세요)?)?",
        text,
    )
    if not match:
        return
    op = next(k for k, v in DOCS.items() if re.fullmatch(v, match["kind"]))
    doc = {"op": op, "from": 1}
    if match["n"]:
        doc["limit"] = int(match["n"])
    if match["year"]:
        doc["years"] = [int(match["year"])] * 2
    return [{"op": "previous"}, doc]


def _align_scope(steps, text):
    """Respect an explicit industry qualifier and combine duplicate projections before execution."""
    for step in steps:
        if step.get("op") != "business":
            continue
        names = step.get("names")
        if isinstance(names, list) and len(names) == 1 and isinstance(names[0], str):
            name = re.sub(r"(?:관련)?(?:업종|산업|분야)$", "", compact(names[0]))
            same_sector = isinstance(step.get("sector"), str) and compact(step["sector"]) == name
            if name and (
                same_sector or re.search(re.escape(name) + r"(?:관련)?(?:업종|산업|분야)", text)
            ):
                step.pop("names")
                step["sector"] = name
        if "sector" in step and isinstance(step["sector"], str):
            sector = compact(step["sector"])
            if sector not in text:
                raise ValueError("조회할 업종 표현을 질문에서 그대로 가져오세요.")
        for size in ("중소기업", "중견기업", "대기업"):
            if step.get("names") == [size] and size in text:
                step.pop("names")
                step["size"] = size
    if len(steps) < 2 or any(s.get("op") != "business" for s in steps[:2]):
        return
    first, second = steps[:2]
    if any(
        type(s.get("metrics")) is not list or not all(type(k) is str for k in s["metrics"])
        for s in (first, second)
    ):
        return
    one, two = ({key: val for key, val in s.items() if key != "metrics"} for s in (first, second))
    if one == two and not any(isinstance(s.get("from"), list) for s in steps):
        first["metrics"] = list(dict.fromkeys(first["metrics"] + second["metrics"]))
        steps.pop(1)
        for s in steps[1:]:
            if type(s.get("from")) is int and s["from"] >= 2:
                s["from"] -= 1


def _check_documents(steps, text):
    """A document count cannot satisfy a request for titles or text, even if it is nonzero."""
    wanted = {op for op, pattern in DOCS.items() if re.search(pattern, text)}
    details = {
        op
        for op in wanted
        if re.search(
            "(?:"
            + DOCS[op]
            + r")(?:들|의|을|를|별|최신|\d+[건편개]){0,3}(?:제목|목록|원문|내용|초록|상세|링크|출처|요약)",
            text,
        )
    }
    calls = [s for s in steps if s.get("op") in DOCS]
    if len(wanted) == 1 and len(calls) == 1 and calls[0]["op"] not in wanted:
        calls[0]["op"] = next(iter(wanted))
        calls[0].pop("field", None)
    if wanted and any(s["op"] not in wanted for s in calls):
        raise ValueError("요청한 종류와 일치하는 문서만 조회하세요.")
    missing = details - {s["op"] for s in calls}
    if missing:
        parent = next(
            (
                i
                for i in range(len(steps), 0, -1)
                if steps[i - 1]["op"] in {"business", "rank", "filter", "previous"}
            ),
            None,
        )
        if not parent or steps[-1]["op"] == "summary":
            raise ValueError("요약 전 원문 조회를 추가하세요. " + ", ".join(sorted(missing)))
        for op in sorted(missing):
            steps.append({"op": op, "from": parent})
    for s in steps:
        if s["op"] in DOCS and not s.get("from"):
            raise ValueError("기업 문서 목록은 대상 기업 표를 from으로 연결하세요.")


def _document_evidence(steps, question):
    """Bind unqualified document requests only when a parent is unambiguous."""
    intent = Intent(question)
    text = compact(question)
    for kind, pattern in DOCS.items():
        if not re.search(pattern, text):
            continue
        count_only = re.search(
            "(?:" + pattern + r")(?:의)?(?:건수|개수|편수|수(?!익)|량|빈도|집계)", text
        )
        if count_only and not re.search("(?:" + pattern + r")(?:의)?(?:내용|본문|초록|에서|요약)", text):
            continue
        calls = [s for s in steps if s["op"] == kind]
        if not calls:
            parents = [
                i
                for i, s in enumerate(steps, 1)
                if s["op"] in {"business", "previous", "filter", "rank"}
            ]
            if not parents or sum(steps[i - 1]["op"] == "business" for i in parents) > 1:
                raise ValueError("근거 문서를 해당 기업의 표 번호로 연결하세요.")
            doc = {"op": kind, "from": parents[-1]}
            if limit := intent.size(kind):
                doc["limit"] = limit
            steps.append(doc)
            calls = [doc]
        for doc in calls:
            if not doc.get("from") and len([s for s in steps if s["op"] == "business"]) == 1:
                doc["from"] = next(i for i, s in enumerate(steps, 1) if s["op"] == "business")
            p = doc.get("from")
            if type(p) is not int or not 1 <= p <= len(steps):
                raise ValueError("근거 문서에는 기업 표 번호가 필요합니다.")
            if doc.get("term") in steps[p - 1].get("names", []):
                doc.pop("term")
            if doc.get("key") in steps[p - 1].get("metrics", []):
                doc.pop("key")
            if doc.get("term"):
                raise ValueError("기업 문서에는 term 대신 from으로 출처를 지정하세요.")
            if not re.search(r"(?:19|20)\d{2}|최근|작년|올해|지난", text):
                doc.pop("years", None)


def plan(question, raw, previous, *, synthesis=False):
    if not isinstance(raw, list) or not raw or not all(type(s) is dict for s in raw):
        raise ValueError("기업 분석 단계가 필요합니다.")
    steps = [s.copy() for s in raw]
    text = compact(question)
    if steps[0].get("op") == "clarify":
        return validate({"steps": steps})
    if re.search("자산총계|총자산", text):
        raise ValueError("현재 재무 자료의 자산 항목은 유동자산입니다. 총자산은 미확인입니다.")
    if any(
        s.get("op")
        not in {
            "business",
            "previous",
            "stats",
            "rank",
            "filter",
            "summary",
            "news",
            "papers",
            "patents",
        }
        for s in steps
    ):
        raise ValueError("기업 분석은 business에서 시작하고 문서 건수도 metrics에 포함하세요.")
    if steps[0].get("op") == "previous" and not previous:
        raise ValueError("재사용할 기업 표가 없습니다.")
    if previous and steps[0].get("op") == "business" and isinstance(steps[0].get("names"), list):
        names = steps[0]["names"]
        if (
            len(names) == 1
            and type(names[0]) is str
            and re.fullmatch(r"(그|해당|이|위|같은)(회사|기업|종목)들?", compact(names[0]))
        ):
            steps[0].pop("names")
            for s in steps:
                if type(s.get("from")) is int:
                    s["from"] += 1
            steps[0]["from"] = 1
            steps.insert(0, {"op": "previous"})
    _align_scope(steps, text)
    if not re.search(
        r"순위|상위|하위|가장|최다|최대|최소|높은|낮은|많은|적은|정렬|순서|순으로|랭킹|top\s*\d", text
    ):
        # A model-supplied top-k is not a requested limit. Rewire direct descendants.
        for i in range(len(steps) - 1, 0, -1):
            node = steps[i]
            if (
                node.get("op") != "rank"
                or type(node.get("from")) is not int
                or not 1 <= node["from"] <= i
            ):
                continue

            def remap(ref):
                return (
                    node["from"]
                    if ref == i + 1
                    else ref - 1
                    if type(ref) is int and ref > i + 1
                    else ref
                )

            steps.pop(i)
            for child in steps[i:]:
                if "from" in child:
                    ref = child["from"]
                    child["from"] = (
                        list(dict.fromkeys(map(remap, ref))) if type(ref) is list else remap(ref)
                    )
    tables = [s for s in steps if s.get("op") == "business"]
    if not tables and (not previous or steps[0]["op"] != "previous"):
        raise ValueError("기업 지표를 business로 조회하세요.")
    periods = [int(y) for y in re.findall(r"(?<!\d)((?:19|20)\d{2})(?!\d)", question)]
    if (
        steps[-1].get("op") == "summary"
        and len(steps) > 1
        and (
            synthesis
            or not re.search(
                r"설명|서술|요약|해석|분석|인사이트|시사점|정리|어떤|알수있|의미|판단|특징|이유|차이점",
                text,
            )
        )
    ):
        steps.pop()
    if synthesis:
        _document_evidence(steps, question)
    _check_documents(steps, text)
    if len(tables) == 1:
        s = tables[0]
        if periods and len(set(periods)) == 1 and not re.search("이후|이전|부터|까지", text):
            for node in steps:
                if node["op"] == "business" or (node["op"] in DOCS and "years" in node):
                    node["years"] = [periods[0], periods[0]]
        if periods and not any(t.get("op") in ("news", "papers", "patents") for t in steps):
            if s.get("years") != [min(periods), max(periods)]:
                raise ValueError("질문에 지정된 연도 범위를 적용하세요.")
        if not periods and "years" in s and not re.search("최근|지난|최신", text):
            s.pop("years")
        fields = s.get("metrics", [])
        if not isinstance(fields, list) or not all(isinstance(k, str) for k in fields):
            raise ValueError("metrics를 지표 목록으로 지정하세요.")
        needed = [k for k, p in TERMS.items() if re.search(p, text)]
        for pattern, k in (
            ("특허|출원", "patent_total"),
            ("뉴스|기사", "news_total"),
            ("논문", "paper_total"),
        ):
            if re.search(pattern, text) and (
                not synthesis
                or re.search("(?:" + pattern + r")(?:의)?(?:건수|개수|편수|수|량|집계|빈도)", text)
            ):
                needed.append(k)
            elif synthesis:
                fields = [field for field in fields if field != k]
        requested = rank_size(question)
        for t in steps:
            if t["op"] == "rank" and requested:
                t["k"] = requested
            if t.get("key") in BUSINESS:
                needed.append(t["key"])
        s["metrics"] = list(dict.fromkeys(fields + needed))
    for s in tables:
        if (
            isinstance(s.get("metrics"), list)
            and any(isinstance(k, str) and k in STATEMENT for k in s["metrics"])
            and re.search(r"추이|추세|흐름|연도별|년도별|전년|증감|변화|성장률|몇년간", text)
        ):
            s["series"] = "statement"
        if isinstance(s.get("names"), list) and any(
            compact(n) not in text for n in s["names"] if isinstance(n, str)
        ):
            raise ValueError("기업명은 원문에 나온 이름만 사용하세요.")
        if "size" in s and (not isinstance(s["size"], str) or s["size"] not in text):
            raise ValueError("질문에 없는 기업규모로 범위를 제한하지 마세요.")
    if re.search(r"상위\d+|하위\d+|가장많|가장높|가장적|최다|최대인", text) and not any(
        s.get("op") == "rank" for s in steps
    ):
        raise ValueError("요청한 지표의 순위를 계산하세요.")
    return validate({"steps": steps})
