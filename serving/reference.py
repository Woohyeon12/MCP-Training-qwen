"""Resolve a follow-up against this chat's result, without guessing a new search term."""

import json
import re
from ast import literal_eval

from core.operations import LABELS
from serving.scope import NUMBERS
from settings import EXECUTION

PAPER_FIELDS = ("title", "year", "cn", "affiliation", "citations", "keyword", "origin")
COLUMNS = {**LABELS, "author": "저자명", "position": "번호"}


def validate_reference(value):
    if value is None:
        return {}
    if not isinstance(value, dict) or set(value) - {
        "key",
        "listed",
        "cited",
        "analysisBack",
        "restore",
        "action",
    }:
        raise ValueError("직전 자료 형식을 확인하세요.")
    if "action" in value and (
        value["action"] not in ("digest", "report", "titles", "explain") or "analysisBack" not in value
    ):
        raise ValueError("이전 자료에 적용할 작업을 확인하세요.")
    key = value.get("key")
    if key is not None and (not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_-]{32}", key)):
        raise ValueError("직전 표 식별자를 확인하세요.")
    if "analysisBack" in value or "restore" in value:
        if value.get("action") == "explain" and "restore" in value:
            raise ValueError("번호가 있는 근거는 새 조회로 대체할 수 없습니다.")
        back = value.get("analysisBack")
        if (
            not key
            or type(back) is not int
            or not 0 <= back <= EXECUTION["history_turns"]
            or set(value) & {"listed", "cited"}
            or "restore" in value
            and (not back or value["restore"] is not True)
        ):
            raise ValueError("이전 분석 결과의 참조 범위를 확인하세요.")
        return value
    for name in ("cited", "listed"):
        if name not in value:
            continue
        ids = value[name]
        if (
            not isinstance(ids, list)
            or not 1 <= len(ids) <= 100
            or not all(isinstance(cn, str) and re.fullmatch(r"[a-zA-Z0-9._-]{1,64}", cn) for cn in ids)
        ):
            raise ValueError("직전 논문 식별자를 확인하세요.")
    return value


def paper_citations(result, output):
    """Persist the exact citation order separately from the (usually longer) search page."""
    for block in result.get("blocks", []):
        keys = block.get("keys", [])
        if block.get("step") or not {"cn", "excerpt"} <= set(keys):
            continue
        ids = [r[keys.index("cn")] for r in block["rows"]]
        if ids and all(ids):
            output["cited_ids"] = ids
            return


def schema(previous, ref):
    """Only structural metadata reaches the planner. No earlier companies or queries."""
    rows = (previous or {}).get("rows") or []
    cited = (previous or {}).get("cited_ids") or ref.get("cited", [])
    fields = set(rows[0]) if rows else set()
    if "cn" in fields or (not rows and (cited or ref.get("listed"))):
        fields = set(PAPER_FIELDS) | {"author"}
    else:
        fields &= COLUMNS.keys()
    if not fields:
        return {}
    return dict(
        columns={k: COLUMNS[k] for k in sorted(fields)},
        listed=len(rows) or len(ref.get("listed", [])),
        cited=len(cited) if "cn" in fields else 0,
    )


def cited_table(previous, ref):
    """An implicit comparison of summarized documents must not reintroduce excluded rows."""
    ids = previous.get("cited_ids") or ref.get("cited")
    if not ids:
        return previous
    index = {r["cn"]: r for r in previous["rows"] if r.get("cn")}
    if not all(cn in index for cn in ids):
        raise ValueError("직전 인용 논문과 조회 목록을 대조할 수 없습니다.")
    return {
        **previous,
        "rows": [index[cn] for cn in ids],
        "sources": [*previous.get("sources", []), f"직전 요약에 인용한 논문 {len(ids)}편 기준"],
    }


def guidance(view):
    if not view:
        return ""
    text = (
        """
선택 가능한 직전 자료(열 이름과 건수만 제공) """
        + json.dumps(view, ensure_ascii=False)
        + """
현재 질문의 대상이 생략되고 직전 자료의 특정 항목만 물으면 조건을 되묻지 말고 {"route":"fields","fields":["열이름"]}을 사용한다.
필드에는 columns의 영문 키만 쓴다. 원문이나 결과값을 추측하지 않는다. 사용자가 지정한 번호만 positions에 1부터 시작하는 번호 배열로 넣는다.
가장 높거나 많은 항목을 찾는 요청은 steps에서 previous 다음에 rank를 사용한다. 위치 번호를 추측하면 안 된다.
직전 결과와 무관한 새 검색 대상·주제·기간을 주면 이전 조건을 섞지 않는다. 새 조회, 통계, 정렬과 재분석에는 steps를 사용한다."""
    )
    if "cn" in view["columns"]:
        text += """
직전 자료는 논문이다. 글쓴이·저자·집필자에 대한 질문은 {"route":"fields","fields":["author","affiliation"]}.
실제 이름 수록 여부는 서버가 확인한다. 어느 연구기관에서 했는지 묻는다면 {"route":"fields","fields":["affiliation"]}.
몇 년에 나왔는지 물으면 {"route":"fields","fields":["year"]}. 처음 두 편의 피인용 수는 {"route":"fields","fields":["citations"],"positions":[1,2]}.
번호가 명시되면 반드시 positions로 제한한다. 한 예로 4번의 출처 요청은 {"route":"fields","fields":["origin"],"positions":[4]}.
기본은 방금 요약한 논문 순서다. 요약에 쓰지 않은 문서까지 처음 조회한 목록 전부를 요청할 때만 scope를 "listed"로 추가한다.
직전 요약이나 목록이 몇 편인지 묻는 것은 {"route":"fields","fields":["count"]}. citations는 논문별 피인용 수에만 쓴다."""
    return text


def explicit_positions(question):
    """Check a proposed document reference. Never use this to select a route or a past turn."""
    # "한 번 더" repeats the request. Only ordinals like "첫 번째" identify a row.
    question = re.sub(
        r"(?:\d+\s*번(?:째)?|(?:첫|두|세|네|다섯|여섯|일곱|여덟|아홉|열)\s*(?:번\s*째)?)\s*(?:회사|기업|기관|대상)",
        "",
        question,
    )
    indices = [
        int(n) if n else NUMBERS.get(word, 1)
        for n, word in re.findall(
            r"(?<!\d)(\d{1,3})\s*번(?!호|\s*전)|(첫|두|세|네|다섯|여섯|일곱|여덟|아홉|열)\s*번\s*째",
            question,
        )
    ]
    indices.extend(int(n) for n in re.findall(r"\[([1-9]\d{0,2})\]", question))
    return list(dict.fromkeys(indices))


def field_step(obj, view, question=""):
    fields = obj.get("fields")
    counting = fields == ["count"] and "cn" in view.get("columns", {})
    if (
        not view
        or set(obj) - {"route", "fields", "positions", "scope"}
        or obj.get("route") != "fields"
        or not isinstance(fields, list)
        or not 1 <= len(fields) <= 12
        or not counting
        and not all(isinstance(k, str) and k in view["columns"] for k in fields)
    ):
        raise ValueError("직전 자료에 있는 열 이름만 fields 배열에 지정하세요.")
    scope = obj.get("scope", "cited" if view["cited"] else "listed")
    if scope not in ("listed", "cited") or not view[scope]:
        raise ValueError("요청한 문서 목록을 찾지 못했습니다.")
    result = dict(op="fields", fields=list(dict.fromkeys(fields)), scope=scope)
    if "positions" in obj:
        positions = obj["positions"]
        if (
            not isinstance(positions, list)
            or not 1 <= len(positions) <= 100
            or not all(type(i) is int and 1 <= i <= view[scope] for i in positions)
        ):
            raise ValueError(f"직전 자료의 1~{view[scope]}번 안에서 번호를 지정하세요.")
        result["positions"] = list(dict.fromkeys(positions))
    explicit = explicit_positions(question)
    if len(explicit) == 1 and "부터" not in question and explicit[0] not in result.get("positions", []):
        raise ValueError(f"요청한 자료 번호 {explicit[0]}가 positions에서 빠졌습니다.")
    return result


def affiliations(value):
    """The source may store an institution once per coauthor. Do not infer names or counts."""
    raw = (value or "").strip()
    if raw.startswith(("[", "(")) and not raw.startswith("(주)"):
        try:
            raw = literal_eval(raw[:2400])
        except (SyntaxError, ValueError, RecursionError):
            return "소속 판독 불가"
    items = raw if isinstance(raw, (list, tuple)) else [raw]
    valid = [
        s.strip()
        for s in items
        if isinstance(s, str)
        and s.strip().casefold() not in {"", "none", "null", "미상", "nan", "-", "미제공"}
    ]
    return " · ".join(dict.fromkeys(valid)) or "소속 미기재"


def show_fields(step, previous, ref, reader, table, metrics):
    """Present fields without another text generation or any unverified client row values."""
    rows = (previous or {}).get("rows") or []
    cited = step["scope"] == "cited"
    ids = (
        ((previous or {}).get("cited_ids") or ref.get("cited", []))
        if cited
        else ([] if rows else ref.get("listed", []))
    )
    trace = []
    if ids:
        index = {r["cn"]: r for r in rows if r.get("cn")}
        if not all(cn in index for cn in ids):
            payload = reader("paper_details", {"ids": ids})
            trace.append(
                dict(
                    tool="paper_details",
                    args={"ids": ids},
                    source=payload["source"],
                    executor="읽기 전용",
                )
            )
            index = {r["cn"]: r for r in payload["rows"]}
        if not all(cn in index for cn in ids):
            raise ValueError(
                "직전 논문 중 일부가 현재 로컬 자료에 없습니다. 원래 목록을 다시 조회해 주세요."
            )
        rows = [index[cn] for cn in ids]
    if not rows:
        raise ValueError("직전 자료가 만료됐습니다. 원래 조회를 다시 실행해 주세요.")
    positions = step.get("positions") or list(range(1, len(rows) + 1))
    if len(positions) > 200 or any(i > len(rows) for i in positions):
        raise ValueError("표시할 행 번호나 범위를 확인하세요. 한 번에 최대 200행을 표시합니다.")
    fields = list(step["fields"])
    papers = "cn" in rows[0]
    if papers and fields == ["count"]:
        scope = "직전 요약에 인용한" if cited else "직전 조회 목록의"
        metrics.update(mcp_calls=len(trace), cache_hits=int(not trace), reference_rows=len(positions))
        return dict(
            route="fields",
            mode="직전 자료 확인",
            heading="논문 수",
            state="complete",
            blocks=[dict(kind="text", title="", value=f"{scope} 논문은 {len(positions)}편입니다.")],
            trace=trace,
            interaction="acknowledge",
        )
    identifying = (
        ["title", "cn"]
        if papers
        else [k for k in ("company", "title", "year", "period") if k in rows[0]]
    )
    if papers and "author" in fields and "affiliation" not in fields:
        fields.append("affiliation")
    columns = list(dict.fromkeys([*identifying, *fields]))
    projected = []
    missing = set()
    for i in positions:
        row = rows[i - 1]
        out = {"position": f"[{i}]"}
        for k in columns:
            v = row.get(k)
            if k == "affiliation":
                v = affiliations(v)
                if v in ("소속 미기재", "소속 판독 불가"):
                    missing.add(k)
            if v in ("", None):
                if k in fields:
                    missing.add(k)
                v = "미수록" if k == "author" else "미확인"
            out[k] = v
        projected.append(out)
    label = ("직전 요약에 사용한 논문" if cited else "직전 조회 논문") if papers else "직전 조회 결과"
    title = label + f" {len(projected)}" + ("편" if papers else "행")
    block = table(title, projected)
    block["columns"] = [COLUMNS.get(k, k) for k in block["keys"]]
    note = []
    if "author" in missing:
        note.append("로컬 논문 자료에는 저자명이 없습니다. 논문에 기재된 소속만 표시합니다.")
    if "affiliation" in fields:
        count = sum(r["affiliation"] not in ("소속 미기재", "소속 판독 불가") for r in projected)
        note.append(f"선택한 {len(projected)}편 중 {count}편에서 소속을 확인했습니다.")
    other = missing - {"author", "affiliation"}
    if other:
        note.append("일부 값 미확인 · " + ", ".join(COLUMNS[k] for k in sorted(other)))
    metrics.update(mcp_calls=len(trace), cache_hits=int(not trace), reference_rows=len(projected))
    return dict(
        route="fields",
        mode="직전 자료 확인",
        heading="논문별 저자와 소속" if "author" in fields else "직전 자료의 요청 항목",
        state="partial" if missing else "complete",
        note=" ".join(note),
        blocks=[block],
        trace=trace,
        interaction="acknowledge",
    )
