"""Shared planning instructions, metric intent and validated summary bindings."""

import re

from settings import prompt

GUIDE = prompt("planner").strip()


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
