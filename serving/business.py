"""Verify corporate queries against the shared metric catalogue."""

import re

from serving.metrics import DOCS, TERMS, compact
from settings import EXECUTION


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


def check_scope(req, steps):
    """A sector, a single firm and its documents are distinct query scopes."""
    text = compact(req.question)
    for step in steps:
        if step["op"] == "business":
            if any(
                re.search(re.escape(compact(name)) + r"(?:관련)?업종", text)
                for name in step.get("names", [])
            ):
                raise ValueError("업종으로 지정한 범위는 기업명 대신 sector에 지정하세요.")
        if step["op"] == "rank" and req.rank and steps[step["from"] - 1]["op"] == "business":
            if step.get("k", EXECUTION["default_k"]) != req.rank:
                raise ValueError(f"요청한 기업 수에 맞게 rank k={req.rank}을 적용하세요.")
    ops = {s["op"] for s in steps}
    for op, pattern in DOCS.items():
        if (
            re.search(
                rf"(?:{pattern})(?:들|의|을|를|별|최신|\d+[건편개])*"
                r"(?:제목|목록|원문|내용|초록|상세|링크|출처)",
                text,
            )
            and op not in ops
        ):
            raise ValueError(f"문서 세부 정보는 건수로 대체할 수 없습니다. {op} 조회를 연결하세요.")
