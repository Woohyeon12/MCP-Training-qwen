"""Find period-bound observations near a literal news keyword. Never restore missing punctuation."""

import re
from collections import Counter
from datetime import date
from math import isfinite

# Dates, baseline years and quarter labels are context, never the measurement itself.
_DATE = re.compile(
    r"(?<!\d)(?:(?P<year>(?:19|20)\d\d)\s*년\s*|(?P<relative>지난해|작년|올해|금년)\s*)?"
    r"(?:(?P<month>1[0-2]|0?[1-9])\s*월|(?P<quarter>[1-4])\s*분기|(?P<prev>지난\s*달|전월|이달|이번\s*달))"
)
_YEAR = re.compile(r"(?<!\d)((?:19|20)\d\d)년|지난해|작년|올해|금년")
_BASE = re.compile(r"((?:19|20)\d\d)\s*년?\s*(?:=|기준|수준)?\s*100(?!\d)")
_NUMBER = re.compile(
    r"(?<![\d.])([+−–\-▲△▼▽]?\d+(?:,\d{3})*(?:\.\d+)?)"
    r"[ \t]*(%[pP]|%포인트|%|퍼센트포인트|퍼센트|조원|억원|만원|원|억달러|달러|명|만명|만대|대|톤|건|배럴|포인트|점|배)?"
)
_CHANGE = re.compile(
    r"전년\s*(?:동월|동기)?|작년\s*같은\s*(?:달|기간)|지난해\s*같은\s*(?:달|기간)|1년\s*전|전월|지난달\s*대비|전달|전분기"
)
_DOWN = re.compile(r"감소|하락|급감|급락|떨어|줄었|줄어|내렸|내려|축소|낮아|빠졌|↓")
_UP = re.compile(r"증가|상승|올랐|올라|늘었|늘어|확대|높아|↑")
_FORECAST = re.compile(r"전망했|예상했|예상치|전망치|예측했|추정했|전망이다|예상된다|내다봤|목표치")
_PART_PERIOD = re.compile(
    r"\d{1,2}\s*[월일]?\s*(?:[~∼～]|부터)\s*\d{1,2}\s*[월일]|(?:월|분기)\s*(?:말\s*)?누적|이달\s*\d{1,2}일\s*까지"
)
MAX_CHOICES = 48


def observation_period(prefix, issued):
    """Resolve an observed period relative to the article date, never use the date as the observation."""
    prefix = re.sub(
        r"(?:지난\s*달|전월|지난해|작년|전년)\s*(?:대비|보다|같은|동기|동월)", "", _BASE.sub("", prefix)
    )
    dates = list(_DATE.finditer(prefix))
    if dates:
        m = dates[-1]
        year = int(m["year"] or issued.year) - (m["relative"] in ("지난해", "작년"))
        if m["quarter"]:
            if not m["year"] and not m["relative"] and (int(m["quarter"]) - 1) * 3 + 1 > issued.month:
                year -= 1
            return f"{year}-Q{m['quarter']}"
        if m["prev"]:
            month = issued.month - int(m["prev"].startswith(("지난", "전월")))
            if not month:
                year -= 1
                month = 12
        else:
            month = int(m["month"])
            if not m["year"] and not m["relative"] and month > issued.month:
                year -= 1
        return f"{year}-{month:02}"
    years = list(_YEAR.finditer(prefix))
    if years:
        last = years[-1]
        return last[1] or str(issued.year - int(last[0] in ("지난해", "작년")))
    return None


def measurement(line, match, mode):
    raw, unit = match.groups()
    if re.match(r"^[^\d]*0\d", raw):
        return
    unit = {"%p": "%p", "%P": "%p", "%포인트": "%p", "퍼센트포인트": "%p", "퍼센트": "%"}.get(unit, unit)
    start, end = match.span()
    left, right = line[max(0, start - 30) : start], line[end : end + 16]
    if not unit and ("." not in raw or re.match(r"년|월|일|분기|시간|개월|위|[~%0-9]", right)):
        return
    if unit == "대" and right.startswith(("비", "신")):
        return
    if unit in ("원", "달러", "억원", "만원", "만명", "만대") and re.search(r"\d(?:조|억|만)\s*$", left):
        return
    if re.match(r"\s*(?:[~∼]|\d+억)", right) or left.rstrip().endswith(("~", "∼")):
        return
    number = float(
        raw.replace(",", "")
        .replace("−", "-")
        .replace("–", "-")
        .replace("▼", "-")
        .replace("▽", "-")
        .lstrip("▲△")
    )
    if not isfinite(number):
        return
    if unit in ("%", "%p"):
        if mode == "point" and unit != "%p" or mode != "point" and unit == "%p" or mode == "level":
            return
        kinds = list(_CHANGE.finditer(left))
        base = kinds[-1][0] if kinds else ""
        direction = re.split(r"[,，…]|[.]\s|\d", right)[0][:10]
        changed = (
            base
            or re.search("증가율|증감률|상승률|하락률|감소율", left)
            or _UP.search(direction)
            or _DOWN.search(direction)
        )
        if (mode == "change" and not changed) or (mode == "rate" and bool(base)):
            return
        if mode != "rate" and (
            _DOWN.search(direction) or re.search(r"(?:하락률|감소율)\s*[은는이가]?\s*$", left)
        ):
            number = -abs(number)
        basis = (
            "비율"
            if mode == "rate"
            else "전월 대비"
            if base.startswith(("전월", "전달", "지난달"))
            else "전분기 대비"
            if base == "전분기"
            else "전년 대비"
            if base
            else "기준 미기재"
        )
    else:
        if mode != "level":
            return
        base = _BASE.search(line[max(0, start - 32) : end + 23])
        basis = base[1] + "=100" if base else "기준 미기재"
        unit = unit or ("지수" if base else "단위 미기재")
    return number, unit, basis


def nearby(article, anchor, mode):
    issued = date.fromisoformat(article["date"])
    for body in (article["title"], article["body"]):
        if not body:
            continue
        for sentence in re.split(r"(?<!\d)[.!?。！？]\s*|\n+", body):
            for found in anchor.finditer(sentence):
                start, end = found.span()
                lo = max(start - 80, 0)
                line = sentence[lo : end + 96]
                if _FORECAST.search(line) or _PART_PERIOD.search(line):
                    continue
                for m in _NUMBER.finditer(line):
                    diff = max(m.start() + lo - end, start - m.end() - lo, 0)
                    if diff > 58 or m.start() + lo < end and m.end() + lo > start:
                        continue
                    parsed = measurement(line, m, mode)
                    if not parsed:
                        continue
                    prefix = sentence[max(0, start - 64) : start]
                    between = sentence[end : lo + m.start()]
                    if not _DATE.search(prefix):
                        # A date following the indicator can also be a comparison date.
                        current = re.sub(r"\d{1,2}월\s*(?:\([^()]*\))?\s*(?:보다|대비)", "", between)
                        prefix += " " + current
                    period = observation_period(prefix, issued)
                    if (
                        not period
                        or period[:4] > str(issued.year)
                        or (period[5:].isdigit() and period > article["date"][:7])
                    ):
                        continue
                    number, unit, basis = parsed
                    if mode == "level" and unit == "단위 미기재" and diff > 20:
                        continue
                    if _FORECAST.search(line[m.end() : m.end() + 18]):
                        continue
                    yield dict(
                        period=period,
                        value=number,
                        unit=unit,
                        basis=basis,
                        raw=m[0].strip(),
                        excerpt=line.strip(),
                        distance=diff,
                        **{k: article[k] for k in ("title", "date", "uid", "media", "url")},
                    )


def announcements(row, anchor, issuer):
    """Use dated announcements, keeping the publication month distinct from a reference period."""
    for sentence in [row["title"], *re.split(r"(?<=[다요][.])\s+|\n+", (row["body"] or "")[:550])]:
        if not sentence or re.search(
            r"전망|예상|추정|가능성|유력|예측|계획|관측|할 것|지난해|작년|지난달|내년|검토|과거|당시|이후|이전|전례",
            sentence,
        ):
            continue
        if any(y != row["date"][:4] for y in re.findall(r"((?:19|20)\d{2})년", sentence)):
            continue
        if any(int(m) != int(row["date"][5:7]) for m in re.findall(r"(?<!\d)(\d{1,2})월", sentence)):
            continue
        if issuer not in sentence and sentence != row["title"]:
            continue
        matched = anchor.search(sentence)
        if not matched:
            continue
        nearby_text = sentence[max(0, matched.start() - 15) : matched.end() + 42]
        if not re.search(
            r"동결|(?:로|를|을|선제|깜짝)\s*(?:인상|인하|올렸|내렸)|결정했다|유지했", nearby_text
        ):
            continue
        window = sentence[matched.end() : matched.end() + 60]
        values = []
        for m in _NUMBER.finditer(window):
            if m[2] != "%" or re.search(r"포인트|[pP]|에서|보다|대비", window[m.end() : m.end() + 4]):
                continue
            # A nearby number can be the movement of a different indicator in the same article.
            bridge = window[: m.start()]
            if not re.fullmatch(
                r"(?:을|를|은|는|이|가|도)?[\s,·…‘’'\":]*(?:(?:동결|인상|인하|유지)[\s,·…‘’'\":]*)?(?:연\s*)?",
                bridge,
            ):
                continue
            if re.match("에도|에도 불구|보다|넘게|에 육박", window[m.end() :]):
                continue
            if re.search(r"[\d.][~∼~-]\s*$", window[: m.start()]):
                continue
            parsed = measurement(window, m, "rate")
            if parsed:
                values.append((m, parsed[0]))
        if len(values) != 1:
            continue
        m, number = values[0]
        proof = sentence[max(0, matched.start() - 100) : matched.end() + 100]
        if issuer not in proof and sentence != row["title"]:
            continue
        yield dict(
            period=row["date"][:7],
            value=number,
            unit="%",
            basis="결정 보도월",
            raw=m[0].strip(),
            excerpt=proof,
            distance=m.start(),
            **{k: row[k] for k in ("title", "date", "uid", "media", "url")},
        )


def collect(db, args):
    mode = args.get("measure")
    words = args.get("term", "").split()
    if not words or len(words) > 6 or mode not in ("level", "change", "rate", "point"):
        raise ValueError("기사에 있는 지표명과 수치 종류를 지정하세요.")
    anchor = re.compile(r"\s*".join(map(re.escape, words)), re.IGNORECASE)
    needle = max(words, key=len)
    columns = ["title", "body"]
    if not needle.isascii():
        clauses = [f"instr({c},?)>0" for c in columns]
    else:
        clauses = [f"instr(lower({c}),lower(?))>0" for c in columns]
    cursor = db.execute(
        "SELECT uid,date,title,body,url,media FROM news WHERE " + " OR ".join(clauses), [needle, needle]
    )
    stats = Counter()
    years = args.get("years", [1900, 2100])
    months = args.get("months")
    best = {}
    for row in cursor:
        if not any(anchor.search(row[c] or "") for c in columns):
            continue
        issuer = args.get("issuer")
        if issuer and not any(issuer in (row[c] or "") for c in columns):
            continue
        stats["articles"] += 1
        for hit in (
            announcements(row, anchor, issuer)
            if issuer and mode == "rate"
            else nearby(row, anchor, mode)
        ):
            period = hit["period"]
            grain = "quarter" if "-Q" in period else "month" if "-" in period else "year"
            if args.get("by", grain) != grain:
                continue
            if (
                hit["unit"] == "단위 미기재"
                or mode in ("change", "point")
                and hit["basis"] == "기준 미기재"
            ):
                continue
            if not years[0] <= int(period[:4]) <= years[1]:
                continue
            if months and not (period[5:].isdigit() and months[0] <= int(period[5:]) <= months[1]):
                continue
            key = (period, hit["value"], hit["unit"], hit["basis"], hit["excerpt"])
            best.setdefault(key, hit)
    # Prefer explicit comparison bases and close matches. Keep distinct periods before repeated reports.
    ordered = sorted(
        best.values(),
        key=lambda h: (
            h["basis"] == "기준 미기재",
            h["distance"],
            -int(h["date"].replace("-", "")),
            h["uid"],
        ),
    )
    distinct, rest = {}, []
    for hit in ordered:
        key = hit["period"], hit["basis"], hit["unit"]
        if key in distinct:
            rest.append(hit)
        else:
            distinct[key] = hit
    stats["candidates"] = len(ordered)
    return (list(distinct.values()) + rest)[:MAX_CHOICES], dict(stats)
