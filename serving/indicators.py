"""The model can only select existing news observations. Values and dates stay in the reader."""

import json
import re
import time
from collections import defaultdict

from core.planner import indicator_name
from settings import EXECUTION, fingerprint
from settings import prompt as load_prompt

GUIDE = load_prompt("indicators/guide").rstrip()


def point_reports(question):
    return bool(
        re.search(r"발행일|게재일|기사\s*(?:날짜|일자)|원문\s*수치", question)
        and not re.search(r"추이|추세|연도별|월별|비교|시간별", question)
    )


def selection_messages(question, step, rows):
    candidates = [
        dict(
            id=i,
            **{key: r[key] for key in ("period", "value", "unit", "basis", "raw", "date", "excerpt")},
            title=r["title"][:85],
        )
        for i, r in enumerate(rows, 1)
    ]
    content = json.dumps(
        dict(question=question, query=step, records=candidates),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    guide = GUIDE
    if point_reports(question):
        guide = load_prompt("indicators/point_reports").rstrip()
    if step.get("issuer") and step.get("measure") == "rate":
        guide += "\n" + load_prompt("indicators/issuer").rstrip()
    return [{"role": "system", "content": guide}, {"role": "user", "content": content}]


def value_selector(question, generate, metrics):
    """Verify the same article candidates once during planning and final rendering."""
    cache = {}

    def select(step, rows):
        key = fingerprint((step, rows))
        if key in cache:
            return cache[key]
        messages = selection_messages(question, step, rows)
        before = time.monotonic()
        try:
            for attempt in range(2):
                metrics["rag_calls"] = metrics.get("rag_calls", 0) + 1
                raw = generate(messages, EXECUTION["value_tokens"])
                try:
                    cache[key] = series(raw, rows, step, question)
                    return cache[key]
                except ValueError as exc:
                    if attempt:
                        raise
                    messages[0]["content"] += "\n수정 사항 " + str(exc)
        finally:
            metrics["rag_ms"] = metrics.get("rag_ms", 0) + round((time.monotonic() - before) * 1000)

    return select


def verified_values(step, candidates, select):
    if not candidates:
        raise ValueError("해당 기간 기사에서 지표와 관측 기간이 함께 적힌 수치를 찾지 못했습니다.")
    if not select:
        raise ValueError("원문을 대조할 모델이 연결되지 않았습니다.")
    rows, note = select(step, candidates)
    if not rows:
        raise ValueError(note or "기사 속 지표를 검증하지 못했습니다.")
    return rows, note


def series(raw, rows, step, question=""):
    """Use one coherent scale. Drop conflicts rather than averaging competing reports."""
    try:
        reply = json.loads(re.sub(r"^\x60{3}(?:json)?\s*|\s*\x60{3}$", "", raw.strip()))
        metric, ids = reply["metric"], reply["ids"]
    except (ValueError, TypeError, KeyError) as exc:
        raise ValueError("metric과 ids만 담은 JSON을 반환하세요.") from exc
    if (
        not isinstance(metric, str)
        or not isinstance(ids, list)
        or any(type(i) is not int or not 1 <= i <= len(rows) for i in ids)
    ):
        raise ValueError("주어진 기사 후보 번호만 선택하세요.")
    metric = metric.strip()
    if step["measure"] == "change":
        metric = indicator_name(metric)
    name = "".join(metric.casefold().split())
    if ids and (not name or len(name) > 80 or "".join(step["term"].casefold().split()) not in name):
        raise ValueError("검색어를 포함한 실제 지표명을 metric에 쓰세요.")
    requested = (
        set(re.findall(r"전년|전월|전분기", question))
        if step["measure"] in ("change", "point")
        else set()
    )
    if len(requested) > 1:
        raise ValueError("기준별로 분리하도록 전년·전월·전분기 중 한 가지를 지정하세요.")
    groups = defaultdict(lambda: defaultdict(dict))
    confirmed = {}
    for i in ids:
        r = rows[i - 1]
        if name not in "".join(r["excerpt"].casefold().split()):
            continue
        period = r["period"]
        if requested and r["basis"].split()[0] not in requested:
            continue
        if point_reports(question) and compact_raw(r["raw"]) in compact_raw(r["excerpt"]):
            confirmed[r["uid"], r["raw"]] = dict(metric=metric, **r)
        grain = "quarter" if "-Q" in period else "month" if "-" in period else "year"
        group = groups[r["unit"], r["basis"], grain]
        group[period].setdefault(r["value"], r)
    if point_reports(question):
        return list(confirmed.values())[
            :8
        ], "" if confirmed else "발행일·지표명·원문 수치가 일치하는 기사 미확인"
    if not groups:
        return [], "기간과 단위, 비교 기준이 일치하는 실측값을 확인하지 못했습니다."

    def score(group):
        periods = [p for p, v in group.items() if len(v) == 1]
        return len(periods), max(periods, default="")

    chosen = max(groups.values(), key=score)
    hits = [next(iter(v.values())) for _, v in sorted(chosen.items()) if len(v) == 1]
    missing = len(chosen) - len(hits)
    note = f"같은 기간에 수치가 다른 {missing}개 기간을 제외했습니다." if missing else ""
    return [dict(metric=metric, **r) for r in hits], note


def compact_raw(value):
    return re.sub(r"[\s,]+", "", str(value))


def display(rows, table, *, conflicted=False, independent=False):
    if independent:
        b = table(
            "기사별 관측값 · 발행일과 관측 기간 구분 · 지역과 대상은 각 원문 기준",
            [
                {k: r.get(k) for k in ("date", "title", "metric", "period", "basis", "raw", "excerpt")}
                for r in rows
            ],
        )
        b["rowLinks"] = [r["url"] for r in rows]
        b["columns"] = [
            "기사 발행일",
            "제목",
            "지표",
            "관측 기간",
            "비교 기준",
            "원문 수치",
            "근거 문장",
        ]
        return [b]
    first, last = rows[0], rows[-1]
    unit = first["unit"]
    label = f"{first['metric']} · {unit} · {first['basis']}"
    values = [{k: r[k] for k in ("period", "value")} for r in rows]
    observations = table(label, values)
    observations["columns"] = ["관측 기간", first["metric"] + f" ({unit})"]
    references = [
        {k: r[k] for k in ("title", "period", "date", "media", "raw", "excerpt")} for r in rows
    ]
    links = table("관측 기간별 원문과 기사 발행일", references)
    links.update(rowLinks=[r["url"] for r in rows], fold=True)
    links["columns"][links["keys"].index("raw")] = "원문 수치"
    blocks = [observations, links]
    if len(rows) > 1 and not conflicted:
        direction = (
            "상승"
            if last["value"] > first["value"]
            else "하락"
            if last["value"] < first["value"]
            else "변동 없음"
        )
        text = (
            f"{first['period']}의 {first['value']} → {last['period']}의 {last['value']}. "
            f"첫 관측값 대비 {direction}. 기사로 확인한 기간만 표시합니다."
        )
        blocks.insert(0, dict(kind="text", title=label, value=text))
    return blocks
