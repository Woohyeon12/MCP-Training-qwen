"""Count unique papers per observed corporate affiliation without guessing an employer."""

import re
import unicodedata
from ast import literal_eval
from collections import defaultdict

_LEGAL = re.compile(r"(?:주식회사|유한회사|\(주\)|\(유\))")
_DEPARTMENT = re.compile(
    r"^(?:[^\s,()]{0,18}(?:연구소|연구원|사업부|본부|부문|센터|개발원|연구실|팀|공장|사업장)|R&D|research|lab\b)",
    re.I,
)
_PARTICLES = r"(?:(?:은|는|이|가|와|과|의|을|를|도|에|서|에서|으로|로|만|까지|부터|에게|보다|처럼|에는|라도|에도|하고|및|관련|측|주가))?"


def normalized(name):
    return unicodedata.normalize("NFKC", name).strip()


def normal(value):
    """Normalize registry lookups and company labels with the same rules."""
    return re.sub(r"[\s.,·_-]+|주식회사|\(주\)", "", normalized(value or "").casefold())


def key(name):
    return re.sub(r"[\s.,·_-]+", "", normalized(name)).casefold()


def labels(raw):
    """The mirror contains plain labels and serialized author lists. Truncated lists are unusable."""
    if not isinstance(raw, str) or not raw.strip():
        return []
    raw = raw.strip()
    if raw.startswith(("[", "('", '("')):
        try:
            raw = literal_eval(raw)
        except (ValueError, SyntaxError, RecursionError):
            return []
    items = raw if isinstance(raw, (list, tuple)) else [raw]
    return list(
        dict.fromkeys(
            normalized(a)
            for a in items
            if isinstance(a, str)
            and a.strip().casefold() not in {"", "-", "none", "null", "nan", "미상", "미제공"}
        )
    )


def registry(db):
    result = defaultdict(set)
    for term, code, name in db.execute(
        "SELECT a.term,c.code,c.company FROM aliases a JOIN companies c USING(code)"
    ):
        result[key(term)].add((code, name))
    return result


def company_terms(db, term):
    """Expand a uniquely resolved name only to aliases tied to the same code in the local register."""
    normalized_term = key(_LEGAL.sub("", term))
    if len(normalized_term) < 2:
        return ()
    if (
        db.execute(
            "SELECT count(*) FROM sqlite_master WHERE type='table' AND name IN ('aliases','companies')"
        ).fetchone()[0]
        != 2
    ):
        return ()
    matches = db.execute("SELECT DISTINCT code FROM aliases WHERE term=?", (normalized_term,)).fetchall()
    if not matches and len(normalized_term) >= 3:
        # A short form is eligible only for a unique whole brand after a Latin group prefix.
        matches = [
            (code,)
            for code, name in db.execute("SELECT code,company FROM companies")
            if re.sub(r"^[a-z]+(?=[가-힣])", "", key(name)) == normalized_term
        ]
    if len(matches) != 1:
        return ()
    code = matches[0][0]
    names = [
        name
        for (name,) in db.execute(
            "SELECT a.term FROM aliases a WHERE a.code=? AND length(a.term)>1 "
            "AND NOT EXISTS (SELECT 1 FROM aliases b WHERE b.term=a.term AND b.code!=a.code) ORDER BY a.term",
            (code,),
        )
    ]
    return tuple(names)


def resolve(label, register):
    """Prefer a unique full legal name. Only strip a recognized department after the longest name."""
    marked = _LEGAL.search(label)
    text = _LEGAL.sub(" ", label).strip()
    splits = [m.start() for m in re.finditer(r"[\s,(]+", text)]
    for stop in [len(text), *reversed(splits)]:
        name = key(text[:stop])
        matches = register.get(name)
        if not matches:
            continue
        if stop < len(text) and not _DEPARTMENT.match(text[stop:].strip(" ,()")):
            continue
        if len(matches) != 1:
            return None
        code, firm = next(iter(matches))
        return code, firm, "기업 명부"
    if marked:
        # Keep a marked non-listed corporation visible without inventing a stock code.
        firm = label[: marked.start()].strip() or label[marked.end() :].strip()
        firm = re.split(
            r"[,;/]|\s+(?=\S*(?:연구소|사업부|센터|개발팀|연구팀|연구실))", firm, maxsplit=1
        )[0].strip()
        if (
            2 <= len(key(firm)) <= 70
            and not re.search(r"대학|대학교", firm)
            and not register.get(key(firm))
        ):
            return None, firm, "법인 표기 · 명부 미확인"
    return None


def count_companies(db, ordered, *, recent_years=None, latest=None):
    """Read CNs newest first. A company gets at most one credit per paper, including coauthors."""
    register = registry(db)
    totals = defaultdict(dict)
    firms = {}
    scanned = with_labels = linked = 0
    newest = oldest = None
    for row in ordered:
        year = row["year"]
        if newest is None:
            newest = year
        if (recent_years and year < newest - recent_years + 1) or (latest and scanned >= latest):
            break
        oldest = year
        scanned += 1
        names = labels(row["affiliation"])
        with_labels += bool(names)
        credited = False
        for label in names:
            match = resolve(label, register)
            if not match:
                continue
            code, firm, basis = match
            company_id = code or "label:" + key(firm)
            firms.setdefault(company_id, (code, firm, basis))
            totals[company_id].setdefault(row["cn"], label)
            credited = True
        linked += credited
    rows = []
    for identity, papers in totals.items():
        code, firm, basis = firms[identity]
        rows.append(
            dict(
                company=firm,
                count=len(papers),
                code=code,
                basis=basis,
                sample_cn=", ".join(list(papers)[:3]),
                affiliation=next(iter(papers.values())),
            )
        )
    rows.sort(key=lambda r: (-r["count"], r["company"]))
    coverage = dict(
        scanned=scanned,
        with_labels=with_labels,
        linked=linked,
        companies=len(rows),
        newest=newest,
        oldest=oldest,
    )
    return rows, coverage


def company_pattern(company):
    spelling = r"\s*".join(re.escape(c) for c in normalized(company) if not c.isspace())
    token = r"[a-zA-Z0-9가-힣]"
    return re.compile(r"(?<!" + token + ")" + spelling + _PARTICLES + "(?!" + token + ")", re.I)


def company_news(rows, company, field, limit):
    """Require full company-name boundaries. Filter before applying the page limit."""
    match = company_pattern(company)
    groups = {"제목": [], "본문 언급": []}
    counts = {"제목": 0, "본문 언급": 0}
    seen = set()
    for row in rows:
        headline = normalized(row["title"] or "")
        body = normalized(row["body"] or "")
        found = match.search(headline) if field != "content" else None
        basis = "제목" if found else "본문 언급"
        if not found and field != "title":
            found = match.search(body)
        if not found:
            continue
        counts[basis] += 1
        # Aggregate per article ID. Collapse same-day duplicate headlines only in the display.
        story = (row["date"], key(headline) or row["uid"])
        if story in seen or len(groups[basis]) >= limit:
            continue
        seen.add(story)
        article = dict(row)
        start = max(0, found.start() - 420) if basis == "본문 언급" else 0
        article["body"] = body[start : start + 1800]
        article["basis"] = basis
        article["mention"] = (
            body[max(0, found.start() - 40) : found.end() + 60].strip() if basis == "본문 언급" else None
        )
        groups[basis].append(article)
    return (groups["제목"] + groups["본문 언급"])[:limit], counts
