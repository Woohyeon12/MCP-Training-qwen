"""Local read-only materialized evidence. Fixed query templates only, no network client."""

from difflib import SequenceMatcher
import json
import os
from pathlib import Path
import re
import sqlite3
import statistics
import sys
import unicodedata

# The isolated (-I) worker imports our sibling module from this project only.
if __name__ == "__main__" and sys.flags.isolated:
    sys.path.append(str(Path(__file__).resolve().parent))
if __package__:
    from .business import Business, METRICS as BUSINESS_FIELDS
    from .news_values import collect as news_values
    from .affiliations import count_companies, company_news, company_terms
else:
    from business import Business, METRICS as BUSINESS_FIELDS
    from news_values import collect as news_values
    from affiliations import count_companies, company_news, company_terms

DEFAULT = Path(os.getenv("MCP_DATA_DIR", Path.home() / "AppData/Local/KTL/MCP-Test")) / "test.sqlite"
FIELDS = {
    "business": "names sector codes size years metrics series",
    "business_documents": "codes years kind limit focus overview",
    "coverage": "",
    "companies": "",
    "aliases": "term",
    "filings": "codes years",
    "unique_filings": "codes years",
    "ipc": "codes years limit",
    "patent_count": "years",
    "patents": "codes term years number limit semantic field rollup metric also",
    "papers": "term cn years limit semantic field top_cited affiliation rollup metric also",
    "paper_companies": "term years recent_years latest field",
    "paper_details": "ids",
    "news_values": "term measure years months by issuer",
    "news": "term years months limit field uid semantic entity also exclude logic window year_set sampling rollup metric",
    "news_counts": "term years months field by also exclude logic window year_set",
    "paper_count": "years",
    "group_filings": "group years",
    "related": "number limit",
}


def check(name, args):
    if name not in FIELDS or not isinstance(args, dict) or set(args) - set(FIELDS[name].split()):
        raise ValueError("지원하지 않는 로컬 조회입니다.")
    if "sampling" in args and (
        args["sampling"] not in ("spread", "passage") or args.keys() & {"semantic", "entity", "uid", "rollup"}
    ):
        raise ValueError("기간 표본은 일반 기사 검색에만 적용합니다.")
    if (
        name in ("papers", "patents")
        and "also" in args
        and (not args.get("term") or args.keys() & {"cn", "number", "semantic"})
    ):
        raise ValueError("추가 검색어는 일반 문서 검색에만 적용합니다.")
    if (
        name == "papers"
        and "affiliation" in args
        and (not args.get("term") or args.keys() & {"cn", "semantic"})
    ):
        raise ValueError("소속과 함께 검색할 주제어를 지정하세요.")
    if name == "paper_details":
        ids = args.get("ids")
        if (
            not isinstance(ids, list)
            or not 1 <= len(ids) <= 100
            or not all(isinstance(v, str) and re.fullmatch(r"[a-zA-Z0-9._-]{1,64}", v) for v in ids)
        ):
            raise ValueError("기존 목록의 논문 ID를 확인하세요.")
        return
    if name == "business":
        fields = args.get("metrics")
        if (
            not isinstance(fields, list)
            or not 1 <= len(fields) <= len(BUSINESS_FIELDS)
            or not all(isinstance(f, str) and f in BUSINESS_FIELDS for f in fields)
            or len(set(fields)) != len(fields)
        ):
            raise ValueError("조회 가능한 기업 지표를 지정하세요.")
        if not args.keys() & {"codes", "names", "sector", "size"} or {"names", "codes"} <= args.keys():
            raise ValueError("기업명 또는 업종과 규모를 지정하세요.")
        if "size" in args and args["size"] not in ("대기업", "중견기업", "중소기업"):
            raise ValueError("기업규모 구분을 확인하세요.")
    if "series" in args and args["series"] != "statement":
        raise ValueError("지원하지 않는 재무 비교 방식입니다.")
    if "focus" in args and args.get("kind") != "news":
        raise ValueError("기사 선별 기준은 뉴스에만 적용합니다.")
    if "rollup" in args or "metric" in args:
        if (
            args.get("rollup") not in ("total", "year", "month", "media")
            or args.get("metric", "count") not in ("count", "citations")
            or (name != "papers" and args.get("metric") == "citations")
            or (name == "papers" and args["rollup"] == "month")
            or (name != "news" and args["rollup"] == "media")
            or set(args) & {"semantic", "limit", "top_cited", "uid", "cn", "number", "entity"}
        ):
            raise ValueError("전체 집계에는 자료에 맞는 기간·지표와 검색 조건만 지정하세요.")
    for key, value in args.items():
        if key == "metrics":
            continue
        if key == "names":
            if (
                not isinstance(value, list)
                or not 1 <= len(value) <= 20
                or not all(type(v) == str and 0 < len(v.strip()) <= 80 for v in value)
            ):
                raise ValueError("기업명을 하나씩 입력하세요.")
        elif key == "codes" and name in ("business", "business_documents"):
            if (
                not isinstance(value, list)
                or not 1 <= len(value) <= 60
                or not all(type(v) == str and re.fullmatch("[0-9A-Z]{6}", v) for v in value)
            ):
                raise ValueError("기업코드를 확인하세요.")
        elif key == "codes":
            if (
                not isinstance(value, list)
                or not 1 <= len(value) <= 60
                or not all(isinstance(c, str) and re.fullmatch(r"[0-9]{6}", c) for c in value)
            ):
                raise ValueError("기업 식별자를 확인하세요.")
        elif key in ("also", "exclude", "focus"):
            if (
                type(value) != list
                or not 1 <= len(value) <= 8
                or not all(type(x) == str and 0 < len(x.strip()) <= 100 for x in value)
            ):
                raise ValueError("검색 조건은 1~8개의 문자열로 지정하세요.")
        elif key == "logic":
            if value not in ("and", "or"):
                raise ValueError("결합 조건은 and 또는 or입니다.")
        elif key == "year_set":
            if (
                type(value) != list
                or not 1 <= len(value) <= 30
                or any(type(x) != int or not 1900 <= x <= 2100 for x in value)
            ):
                raise ValueError("비교 연도를 확인하세요.")
        elif key == "window":
            if (
                type(value) != list
                or len(value) != 2
                or not all(
                    type(v) == str and re.fullmatch(r"(?:19|20)\d\d-(?:0[1-9]|1[0-2])", v) for v in value
                )
                or value[0] > value[1]
            ):
                raise ValueError("월별 구간은 시작 연월과 종료 연월로 지정하세요.")
        elif key in ("years", "months"):
            low, high = (1900, 2100) if key == "years" else (1, 12)
            if (
                not isinstance(value, list)
                or len(value) != 2
                or any(type(v) != int for v in value)
                or not low <= value[0] <= value[1] <= high
            ):
                raise ValueError("기간을 확인하세요.")
        elif key in ("recent_years", "latest"):
            if type(value) != int or not 1 <= value <= (100 if key == "recent_years" else 5000):
                raise ValueError("논문 기간이나 표본 수를 확인하세요.")
        elif key == "by" and name == "news_values" and value not in ("month", "year", "quarter"):
            raise ValueError("지표의 기간 단위를 확인하세요.")
        elif key == "overview":
            if value is not True or "limit" not in args:
                raise ValueError("기업별 개요에 반환할 문서 수를 지정하세요.")
        elif key == "entity" and value != "company":
            raise ValueError("지원하지 않는 기사 검색 대상입니다.")
        elif key in ("limit", "top_cited"):
            if type(value) != int or not 1 <= value <= 100:
                raise ValueError("반환 건수는 1~100건입니다.")
        elif key == "semantic":
            if value is not True and value != "lexical":
                raise ValueError("유사도 후보 조건을 확인하세요.")
        elif not isinstance(value, str) or not value.strip() or len(value) > 150:
            raise ValueError("입력 문자열을 확인하세요.")


LATIN_TERM = re.compile(r"[A-Za-z][A-Za-z0-9]*")


def search_clauses(columns, args, *, word_boundary=False):
    if args.get("semantic") is True:
        return [], []
    term = args.get("term", "").strip()
    words = list(dict.fromkeys(term.split()))[:4] if args.get("semantic") else [term]
    if not term:
        return [], []
    checks, params = [], []
    for col in columns:
        for word in words:
            hit = f"instr(lower({col}),lower(?))>0"
            params.append(word)
            if word_boundary and LATIN_TERM.fullmatch(word):
                # Apply before LIMIT and aggregation. Korean particles and digits may adjoin a
                # Latin term. Only build a padded text for rows passing the cheap SQL prefilter.
                hit = f"(CASE WHEN {hit} THEN (' '||lower({col})||' ') GLOB ? ELSE 0 END)"
                params.append("*[^a-z]" + word.lower() + "[^a-z]*")
            checks.append(hit)
    return ["(" + " OR ".join(checks) + ")"], params


def news_predicate(columns, args):
    """Evaluate a set of literal terms on each article, before grouping and paging."""
    clauses, params = search_clauses(columns, args, word_boundary=True)
    if not any(k in args for k in ("also", "exclude", "logic")):
        return clauses, params
    if not clauses or "semantic" in args or "entity" in args or "uid" in args:
        raise ValueError("조합 검색은 일반 기사 검색에 적용하세요.")
    for term in args.get("also", []):
        pred, values = search_clauses(columns, {"term": term}, word_boundary=True)
        clauses.extend(pred)
        params.extend(values)
    joiner = " OR " if args.get("logic") == "or" else " AND "
    clauses = ["(" + joiner.join(clauses) + ")"]
    for term in args.get("exclude", []):
        pred, values = search_clauses(columns, {"term": term}, word_boundary=True)
        clauses.append("NOT COALESCE(" + pred[0] + ",0)")
        params.extend(values)
    return clauses, params


def news_page(cursor, limit):
    """Collapse cross-portal copies only in keyword lists, before applying the display limit."""
    page, seen, skipped = [], {}, 0
    for row in cursor:
        publisher = (row["media"] or "").partition(";")[0].strip()
        # Portals change ellipses and spaces. Keep day, publisher and body similarity gates.
        key = (row["date"], publisher, re.sub(r"\W", "", row["title"] or ""))
        body = re.sub(r"\W", "", (row["body"] or "")[:1800])
        if publisher and body and key[2]:
            peers = seen.setdefault(key, [])
            if any(
                body == other or SequenceMatcher(None, body, other, autojunk=False).ratio() >= 0.9
                for other in peers
            ):
                skipped += 1
                continue
            peers.append(body)
        page.append(dict(row))
        if len(page) == limit:
            break
    return page, skipped


def news_word(term):
    """Use the same ASCII word boundaries as the SQL filter."""
    pattern = re.escape(term)
    if LATIN_TERM.fullmatch(term):
        pattern = r"(?<![A-Za-z])" + pattern + r"(?![A-Za-z])"
    return re.compile(pattern, re.I | re.ASCII)


def describe_news_match(article, term, field, width):
    """Retain the actual match, including one beyond the default body preview."""
    match = news_word(term)
    title = field != "content" and match.search(article.get("title") or "")
    text = article.get("body") or ""
    found = field != "title" and match.search(text)
    if title or found:
        article["basis"] = "제목·본문" if title and found else "제목" if title else "본문"
    if found and not title:
        sample = text[max(0, found.start() - 28) : found.end() + 28]
        article["basis"] += " · " + " ".join(sample.split())
    if len(text) > width:
        start = max(0, found.start() - 90) if found and found.end() > width else 0
        article["body"] = text[start : start + width]


PAPER_FIELDS = {
    "text": ("title", "keyword", "abstract"),
    "topic": ("title", "keyword"),
    "title": ("title",),
    "keyword": ("keyword",),
    "affiliation": ("affiliation",),
    "abstract": ("abstract",),
    "all": ("title", "keyword", "affiliation", "abstract"),
}
PAPER_LABELS = {"title": "제목", "keyword": "키워드", "affiliation": "저자 소속", "abstract": "초록"}


def paper_matches(args, aliases=()):
    names = PAPER_FIELDS.get(args.get("field", "topic"))
    if not names:
        raise ValueError("논문 검색 범위를 확인하세요.")
    # The same SQL expressions select the documents and label the reason for a hit.
    if not args.get("term") or args.get("semantic"):
        clauses, params = search_clauses(["p." + k for k in names], args)
        return clauses, params, "", []
    clauses, params, basis = [], [], []

    def condition(keys, word):
        if "affiliation" not in keys or not aliases:
            return paper_term(keys, word)
        variants = [paper_term(keys, name) for name in aliases]
        # OR inside one company's scope. Additional keywords still use independent AND clauses.
        return (
            "(" + " OR ".join(item[0] for item in variants) + ")",
            [v for item in variants for v in item[1]],
            "rtrim(" + " || ".join("(" + item[2] + " || ' · ')" for item in variants) + ",' ·')",
        )

    if args.get("affiliation"):
        pred, values, label = condition(("affiliation",), args["affiliation"])
        clauses.append(pred)
        params.extend(values)
        basis.append(label)
        if "affiliation" in names:
            names = PAPER_FIELDS["text"]
    for word in dict.fromkeys([args["term"], *args.get("also", [])]):
        pred, values, label = condition(names, word) if word == args["term"] else paper_term(names, word)
        clauses.append(pred)
        params.extend(values)
        basis.append(label)
    return clauses, params, "," + " || ' / ' || ".join(basis) + " AS basis", params.copy()


def paper_term(names, word):
    # Terms may occur in different fields, but all must belong to the same paper.
    checks = []
    params = []
    for key in names:
        value = word.strip()
        column = f"p.{key}"
        if key == "affiliation":
            column = "REPLACE(REPLACE(" + column + ",' ',''),'-','')"
            value = value.replace(" ", "").replace("-", "")
            if not value:
                raise ValueError("소속 검색어를 입력하세요.")
        # SQLite lower() only folds ASCII. Avoid copying large Korean text when no ASCII is present.
        checks.append(
            f"instr(lower({column}),lower(?))>0" if re.search("[A-Za-z]", value) else f"instr({column},?)>0"
        )
        params.append(value)
    basis = " || ".join(
        f"CASE WHEN {c} THEN '{PAPER_LABELS[k]} · ' ELSE '' END" for c, k in zip(checks, names)
    )
    return "(" + " OR ".join(checks) + ")", params, "rtrim(" + basis + ",' ·')"


def period_sample(db, where, args, limit, extra, *, full_text=False):
    """Count all archive IDs. Sample distinct day/title pairs across the ordered results."""
    groups = "SELECT date,title,min(uid) AS uid,count(*) AS copies FROM news" + where + " GROUP BY date,title"
    rows = db.execute(groups + " ORDER BY date DESC,uid", args).fetchall()
    extra.update(matched=sum(r["copies"] for r in rows), unique_titles=len(rows))
    if not rows:
        return []
    n = min(limit, len(rows))
    ids = [rows[round(i * (len(rows) - 1) / max(1, n - 1))]["uid"] for i in range(n)]
    body = "body" if full_text else "substr(body,1,1800)"
    sql = (
        f"SELECT uid,date,title,media,url,{body} AS body,origin FROM news "
        "WHERE uid IN (" + ",".join("?" for _ in ids) + ") ORDER BY date DESC,uid"
    )
    return [dict(r) for r in db.execute(sql, ids)]


def describe_compound_match(article, args, width=1800):
    """Explain matched terms and preserve original passages even when terms are far apart."""
    title, body = article.get("title") or "", article.get("body") or ""
    field = args.get("field", "title")
    positions, evidence = [], []
    for word in dict.fromkeys([args["term"], *args.get("also", [])]):
        match = news_word(word.strip())
        heading = field != "content" and match.search(title)
        text = field != "title" and match.search(body)
        if heading or text:
            place = "제목·본문" if heading and text else "제목" if heading else "본문"
            evidence.append(f"{word}({place})")
        if text:
            positions.append(text.span())
    article["basis"] = " · ".join(evidence)
    if len(body) <= width or not positions:
        article["body"] = body[:width]
        return
    left, right = min(p[0] for p in positions), max(p[1] for p in positions)
    if right - left <= width:
        start = min(left, max(0, right + 120 - width), len(body) - width)
        article["body"] = body[start : start + width]
        return
    # Separate literal excerpts with a hard boundary so distant assertions cannot form one sentence.
    gap = "\n…\n"
    size = (width - len(gap) * (len(positions) - 1)) // len(positions)
    ranges = []
    for a, b in sorted(positions):
        length = max(size, b - a)
        start = min(max(0, a - (length - (b - a)) // 2), len(body) - length)
        end = start + length
        if ranges and start <= ranges[-1][1]:
            ranges[-1] = min(ranges[-1][0], start), max(ranges[-1][1], end)
        else:
            ranges.append((start, end))
    article["body"] = gap.join(body[a:b] for a, b in ranges)


def matching_passage(text, terms, width=550):
    """Select a contiguous passage with the most query terms, including late mentions."""
    text = text or ""
    if len(text) <= width:
        return text
    keys = {term.casefold() for term in terms if term}
    content = text.casefold()
    offsets = {max(0, m.start() - 90) for word in keys for m in re.finditer(re.escape(word), content)}
    start = max(sorted(offsets | {0}), key=lambda x: sum(k in content[x : x + width] for k in keys))
    return text[start : start + width]


def bounded(asked, span):
    lo, hi = asked or span
    if hi < span[0] or lo > span[1]:
        raise ValueError(
            f"로컬 자료는 {span[0]}~{span[1]}년만 수록합니다. 요청한 기간의 건수는 미확인입니다."
        )
    note = (
        ""
        if span[0] <= lo <= hi <= span[1]
        else f"요청 기간 중 로컬 자료에 있는 {span[0]}~{span[1]}년 범위만 표시했습니다."
    )
    return [max(lo, span[0]), min(hi, span[1])], note


def document_totals(db, name, source, where, params, options, extra):
    """Reuse the list predicate, without LIMIT. Return aggregate rows only."""
    group = options["rollup"]
    date = "date" if name == "news" else "p.date"
    column, expression = {
        "year": ("year", "p.year" if name == "papers" else f"CAST(substr({date},1,4) AS INTEGER)"),
        "month": ("period", f"substr({date},1,7)"),
        "media": ("media", "COALESCE(NULLIF(trim(media),''),'미기재')"),
        "total": (None, "'all'"),
    }[group]
    if options.get("metric") == "citations":
        # Only numeric fields cross this boundary. Missing citations are not zero.
        buckets = {}
        for k, v in db.execute("SELECT " + expression + ",p.citations" + source + where, params):
            buckets.setdefault(k, []).append(v)
        result = []
        for k, values in sorted(buckets.items(), key=lambda item: (item[0] is None, item[0])):
            numeric = [v for v in values if v is not None]
            row = dict(
                count=len(values),
                n=len(numeric),
                sum=None,
                mean=None,
                median=None,
                min=None,
                max=None,
                std=None,
            )
            if numeric:
                row.update(
                    sum=sum(numeric),
                    mean=round(statistics.mean(numeric), 6),
                    median=statistics.median(numeric),
                    min=min(numeric),
                    max=max(numeric),
                    std=round(statistics.pstdev(numeric), 6),
                )
            result.append(({column: k} if column else {}) | row)
    else:
        sql = (
            "SELECT "
            + expression
            + " AS bucket,COUNT(*)"
            + source
            + where
            + " GROUP BY bucket ORDER BY bucket"
        )
        result = [({column: k} if column else {}) | {"count": v} for k, v in db.execute(sql, params)]
    extra["matched"] = sum(r["count"] for r in result)
    extra["aggregated"] = True
    return result


class Store:
    def __init__(self, path=DEFAULT, *, company_path=None):
        self.db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("PRAGMA query_only=ON; PRAGMA trusted_schema=OFF; PRAGMA temp_store=MEMORY;")
        self.meta = json.loads(
            self.db.execute("SELECT value FROM metadata WHERE key='coverage'").fetchone()[0]
        )
        if self.meta["format"] != 1:
            raise ValueError("로컬 자료 형식이 다릅니다.")
        self.ranges = self.meta["ranges"]
        self.sources = self.meta["sources"]
        self.business = None
        if company_path is None and path == DEFAULT:
            company_path = path.with_name("companies.sqlite")
        if company_path and company_path.is_file():
            try:
                self.business = Business(self.db, company_path, self.meta)
            except (ValueError, sqlite3.Error, KeyError, OSError):
                self.meta["business_error"] = "기업 자료의 연결 상태와 색인 버전을 확인하세요."

    def rows(self, sql, args=()):
        return [dict(r) for r in self.db.execute(sql, args)]

    def __call__(self, name, a):
        check(name, a)
        source = "corpus"
        label = ""
        extra = {}
        limit = a.get("limit", 10)
        if name in ("business", "business_documents"):
            if not self.business:
                raise ValueError(self.meta.get("business_error", "기업 자료를 먼저 설치하세요."))
            handler = self.business.query if name == "business" else self.business.documents
            data, extra = handler(a)
            return dict(
                rows=data,
                read_only=True,
                origin="pc_sqlite",
                source="PC 로컬 · 기업·재무·기술 연계",
                release=self.meta["release"],
                **extra,
            )
        if name == "coverage":
            data = [{k: v for k, v in self.meta.items() if k != "inputs"}]
            label = "수록 범위"
        elif name in {"companies", "aliases"}:
            label, source = "기업 명부", "filings"
            query = "SELECT c.code,c.company,c.sector,c.business,c.market FROM companies c"
            args = []
            if name == "aliases":
                key = re.sub(
                    r"[\s.,·_-]+|주식회사|\(주\)", "", unicodedata.normalize("NFKC", a["term"]).casefold()
                )
                query += " JOIN aliases a ON a.code=c.code WHERE a.term=?"
                args = [key]
            data = self.rows(query + " ORDER BY c.code", args)
        elif name in {"filings", "unique_filings", "ipc", "patent_count", "group_filings"}:
            period, note = bounded(a.get("years"), self.ranges["filings"])
            extra.update(years=period, partial=note)
            source = "filings"
            if name == "patent_count":
                label = "기업 명부·공시 집단의 고유 출원번호 · 전국 통계 제외"
                data = self.rows(
                    """SELECT year,count(*) AS count FROM (
                    SELECT year,number FROM filings WHERE year BETWEEN ? AND ?
                    UNION SELECT year,number FROM group_filings WHERE year BETWEEN ? AND ?
                    ) GROUP BY year ORDER BY year""",
                    period * 2,
                )
            elif name == "group_filings":
                label, source = "공시 기업집단 · 연결된 계열사 내 중복 제거", "group_filings"
                members = self.rows(
                    "SELECT COUNT(*) AS n,SUM(linked) AS mapped FROM memberships WHERE grp=?", [a["group"]]
                )[0]
                if not members["n"]:
                    raise ValueError("공시 기업집단 명칭과 일치하는 그룹이 없습니다.")
                label += f" · {self.sources['groups']} 기준 {members['mapped']}/{members['n']}곳 연결"
                data = self.rows(
                    """SELECT grp,year,COUNT(*) AS count FROM group_filings
                                  WHERE grp=? AND year BETWEEN ? AND ? GROUP BY grp,year ORDER BY year""",
                    [a["group"], *period],
                )
            else:
                codes = a["codes"]
                where = " WHERE f.year BETWEEN ? AND ? AND f.code IN (" + ",".join("?" * len(codes)) + ")"
                args = [*period, *codes]
                if name == "filings":
                    label = "기업별 출원인 APT · 고유 출원번호"
                    data = self.rows(
                        """SELECT f.code,c.company,c.mapped,f.year,COUNT(*) AS count
                                      FROM filings f JOIN companies c ON c.code=f.code"""
                        + where
                        + " GROUP BY f.code,f.year ORDER BY f.code,f.year",
                        args,
                    )
                elif name == "unique_filings":
                    label = "기업 간 공동출원 중복 제거"
                    verified = self.db.execute(
                        "SELECT COUNT(DISTINCT f.code) FROM filings f" + where, args
                    ).fetchone()[0]
                    data = self.rows(
                        "SELECT f.year,COUNT(DISTINCT f.number) AS count FROM filings f"
                        + where
                        + " GROUP BY f.year ORDER BY f.year",
                        args,
                    )
                    for r in data:
                        r["verified"] = verified
                else:
                    if len(codes) != 1:
                        raise ValueError("IPC는 한 법인을 선택하세요.")
                    label, source = "IPC 서브클래스가 확인된 출원", "ipc"
                    data = self.rows(
                        """SELECT i.ipc,l.label,COUNT(DISTINCT f.number) AS count FROM filings f
                        JOIN ipc i ON i.number=f.number LEFT JOIN ipc_labels l ON l.ipc=i.ipc"""
                        + where
                        + " GROUP BY i.ipc ORDER BY count DESC,i.ipc LIMIT ?",
                        [*args, limit],
                    )
        elif name == "paper_companies":
            if not a.get("term") or a.get("field", "topic") not in {
                "topic",
                "title",
                "keyword",
                "abstract",
                "text",
            }:
                raise ValueError("주제어와 검색할 논문 필드를 확인하세요.")
            if len(a.keys() & {"years", "recent_years", "latest"}) > 1:
                raise ValueError("발행 기간, 최근 연수, 최신 논문 수 중 한 조건만 사용하세요.")
            period, note = bounded(a.get("years"), self.ranges["papers"])
            fields = PAPER_FIELDS[a.get("field", "topic")]
            clauses, args, _, _ = paper_matches(a)
            query = (
                "SELECT cn,year,affiliation FROM papers p WHERE p.year BETWEEN ? AND ? AND "
                + " AND ".join(clauses)
                + " ORDER BY year DESC,cn"
            )
            ordered = self.db.execute(query, [*period, *args])
            data, stats = count_companies(
                self.db, ordered, recent_years=a.get("recent_years"), latest=a.get("latest")
            )
            if stats["newest"] is not None:
                if a.get("recent_years"):
                    period = [max(period[0], stats["newest"] - a["recent_years"] + 1), stats["newest"]]
                elif not a.get("years"):
                    period = [stats["oldest"], stats["newest"]]
            label = "논문 " + "/".join(PAPER_LABELS[f] for f in fields) + " 검색 · 저자 소속별 고유 논문 수"
            extra.update(years=period, partial=note, affiliation_stats=stats)
        elif name == "paper_details":
            # Rehydrate only the selected publication IDs after the in-memory cache expires.
            ids = a["ids"]
            label = "이전 논문 ID 대조"
            found = self.rows(
                "SELECT cn,year,title,keyword,affiliation,citations,origin FROM papers "
                "WHERE cn IN (" + ",".join("?" for _ in ids) + ")",
                ids,
            )
            indexed = {row["cn"]: row for row in found}
            data = [indexed[cn] for cn in ids if cn in indexed]
        elif name in {"papers", "related", "paper_count"}:
            period, note = bounded(a.get("years"), self.ranges["papers"])
            extra.update(partial=note)
            label = "수록 논문 · CN 기준"
            fields = """p.cn,p.year,p.title,p.keyword,substr(p.abstract,1,2400) AS abstract,
                      substr(p.affiliation,1,1200) AS affiliation,p.citations,p.origin"""
            if name == "paper_count":
                extra.update(years=period)
                data = self.rows(
                    "SELECT year,COUNT(*) AS count FROM papers WHERE year BETWEEN ? AND ? GROUP BY year ORDER BY year",
                    period,
                )
            elif name == "related":
                label = "출원번호와 연결된 검색 후보 · 관련성 검증 전"
                data = self.rows(
                    "SELECT "
                    + fields
                    + ",r.score FROM related r JOIN papers p ON p.cn=r.cn WHERE r.number=? "
                    "ORDER BY r.score DESC,p.cn LIMIT ?",
                    [a["number"], limit],
                )
            else:
                company = a.get("affiliation") or (
                    a.get("term") if a.get("field") in ("affiliation", "all") else ""
                )
                variants = company_terms(self.db, company) if company and not a.get("semantic") else ()
                # A literal text search retains the user's spelling. Only explicit affiliation
                # filters restrict matches to registered aliases of the identified company.
                literal = bool(variants and a.get("field") == "all" and not a.get("affiliation"))
                if literal and company.casefold() not in variants:
                    variants = (*variants, company)
                clauses, args, basis, labels = paper_matches(a, variants)
                if variants:
                    if literal:
                        label += (
                            " · 검색어와 명부 별칭의 문자열 일치 ("
                            + ", ".join(variants)
                            + ") · 소속 확정 아님"
                        )
                    else:
                        label += (
                            " · 기업 명부의 등록 명칭·별칭 일치 ("
                            + ", ".join(variants)
                            + ") · 미확인 옛 명칭 제외"
                        )
                if a.get("field"):
                    label += " · " + "/".join(PAPER_LABELS[n] for n in PAPER_FIELDS[a["field"]]) + " 일치"

                if "cn" in a:
                    clauses.append("p.cn=?")
                    args.append(a["cn"])
                if not (a.get("cn") or a.get("term")):
                    raise ValueError("논문 검색어나 CN이 필요합니다.")
                if a.get("years"):
                    clauses.append("p.year BETWEEN ? AND ?")
                    args.extend(period)
                    extra["years"] = period
                where = " WHERE " + " AND ".join(clauses) if clauses else ""
                if "rollup" in a:
                    data = document_totals(self.db, name, " FROM papers p", where, args, a, extra)
                elif "top_cited" in a:
                    if not a.get("term") or "semantic" in a or "cn" in a:
                        raise ValueError("논문 검색어로 전체 피인용 순위를 요청하세요.")
                    page = (
                        "WITH matched AS (SELECT p.cn,COUNT(*) OVER() AS hits,"
                        "RANK() OVER(ORDER BY p.citations DESC) AS position FROM papers p"
                        + where
                        + " AND p.citations IS NOT NULL) "
                    )
                    data = self.rows(
                        page + "SELECT " + fields + basis + ",m.hits,m.position AS rank FROM matched m "
                        "JOIN papers p ON m.cn=p.cn WHERE m.position<=? ORDER BY m.position,p.cn LIMIT 201",
                        [*args, *labels, a["top_cited"]],
                    )
                    if len(data) > 200:
                        raise ValueError("동률 포함 200편 초과입니다. 기간이나 검색어를 좁혀 주세요.")
                    extra["matched"] = data[0]["hits"] if data else 0
                    for row in data:
                        row.pop("hits")
                elif "term" in a and not a.get("semantic"):
                    # Count over IDs before paging. Large abstracts are read into the result only for this page.
                    page = (
                        "WITH page AS (SELECT p.cn,COUNT(*) OVER() AS hits FROM papers p"
                        + where
                        + " ORDER BY p.year DESC,p.cn LIMIT ?) "
                    )
                    data = self.rows(
                        page
                        + "SELECT "
                        + fields
                        + basis
                        + ",page.hits FROM page JOIN papers p ON p.cn=page.cn"
                        " ORDER BY p.year DESC,p.cn",
                        [*args, limit, *labels],
                    )
                    extra["matched"] = data[0]["hits"] if data else 0
                    for row in data:
                        row.pop("hits")
                else:
                    data = self.rows(
                        "SELECT "
                        + fields
                        + basis
                        + " FROM papers p"
                        + where
                        + " ORDER BY p.year DESC,p.cn LIMIT ?",
                        [*labels, *args, limit],
                    )
                extra["sample"] = "cn" not in a and "rollup" not in a
        elif name == "patents":
            label, source = "특허 문서 · 제목·초록 수록분", "evidence"
            cols = {"title": ["p.title"], "abstract": ["p.abstract"], "all": ["p.title", "p.abstract"]}
            if a.get("field", "all") not in cols:
                raise ValueError("특허는 제목, 초록 또는 두 필드에서 검색하세요.")
            clauses, args = search_clauses(cols[a.get("field", "all")], a)
            for term in a.get("also", []):
                filters, values = search_clauses(cols[a.get("field", "all")], {"term": term})
                clauses.extend(filters)
                args.extend(values)
            if a.get("field") in ("title", "abstract"):
                label += " · " + ("제목" if a["field"] == "title" else "초록") + " 검색"
            fields = "p.number,p.date,p.title,substr(p.abstract,1,1000) AS abstract"
            tables = " FROM patents p"
            if a.get("codes"):
                if len(a["codes"]) != 1:
                    raise ValueError("문서 조회는 기업별로 요청하세요.")
                fields += ",c.code,c.company"
                tables += " JOIN patent_owners o ON o.number=p.number JOIN companies c ON c.code=o.code"
                clauses.append("o.code=?")
                args += a["codes"]
            if a.get("number"):
                fields += ",substr(p.solution,1,2000) AS solution"
                clauses.append("p.number=?")
                args.append(a["number"])
            elif not a.get("codes") and not a.get("term"):
                raise ValueError("특허 주제, 출원번호 또는 기업 조건이 필요합니다.")
            if a.get("years"):
                span = [int(t[:4]) for t in self.ranges["patents"]]
                period, note = bounded(a["years"], span)
                extra.update(years=period, partial=note)
                clauses.append("p.date BETWEEN ? AND ?")
                args.extend([str(period[0]) + "-01-01", str(period[1]) + "-12-31"])
            where = " WHERE " + " AND ".join(clauses) if clauses else ""
            if "rollup" in a:
                data = document_totals(self.db, name, tables, where, args, a, extra)
            else:
                data = self.rows(
                    "SELECT " + fields + tables + where + " ORDER BY p.date DESC,p.number DESC LIMIT ?",
                    [*args, limit],
                )
                extra["sample"] = "number" not in a
                if extra["sample"] and "semantic" not in a:
                    extra["matched"] = self.db.execute("SELECT count(*)" + tables + where, args).fetchone()[0]
        elif name == "news_values":
            data, extra["observation_stats"] = news_values(self.db, a)
            label = "기사 제목·본문 지표 후보"
        elif name in {"news", "news_counts"}:
            field = a.get("field", "title")
            columns = {"title": ["title"], "content": ["body"], "all": ["title", "body"]}[field]
            clauses, args = news_predicate(columns, a)
            compound = bool(a.get("also") or a.get("exclude"))
            label = "수록 기사 · " + {"title": "제목", "content": "본문", "all": "제목 또는 본문"}[field]
            if (
                not a.get("entity")
                and not a.get("semantic")
                and any(
                    LATIN_TERM.fullmatch(w)
                    for w in [a.get("term", ""), *a.get("also", []), *a.get("exclude", [])]
                )
            ):
                label += " · 영문 단어 경계 적용"
            if a.get("entity") == "company":
                if "semantic" in a or not a.get("term"):
                    raise ValueError("선정 기업명만 입력하세요.")
                columns = [f"replace({c},' ','')" for c in columns]
                value = a["term"].replace(" ", "")
                if not value:
                    raise ValueError("조회할 기업명을 확인하세요.")
                if re.search("[a-zA-Z]", value):
                    clauses, args = search_clauses(columns, {"term": value})
                else:
                    # Skip whitespace normalization of long bodies without the name's initial.
                    target = {"title": ["title"], "content": ["body"], "all": ["title", "body"]}[field]
                    clauses = [
                        "("
                        + " OR ".join(
                            f"(instr({raw},?)>0 AND instr({col},?)>0)" for raw, col in zip(target, columns)
                        )
                        + ")"
                    ]
                    args = [value[0], value] * len(columns)
                label += " · 기업명 경계 대조"
            if "uid" in a:
                if set(a) != {"uid"}:
                    raise ValueError("기사 ID만 입력하세요.")
                label = "수록 기사 ID"
                clauses.append("uid=?")
                args.append(a["uid"].lower())
            else:
                if not a.get("term"):
                    raise ValueError("기사 검색어를 입력하세요.")
                span = [int(t[:4]) for t in self.ranges["news"]]
                period, note = bounded(a.get("years"), span)
                months = a.get("months", [1, 12])
                if "months" in a and (period[0] != period[1] or a.get("by", "month") != "month"):
                    raise ValueError("월 범위는 한 해에만 지정할 수 있습니다.")
                start, stop = f"{period[0]}-{months[0]:02}", f"{period[1]}-{months[-1]:02}"
                if start > self.ranges["news"][1][:7] or stop < self.ranges["news"][0][:7]:
                    raise ValueError("수록된 기사 기간을 확인하세요.")
                if "window" in a:
                    start = max(start, a["window"][0])
                    stop = min(stop, a["window"][1])
                if start > stop:
                    raise ValueError("기간 조건이 서로 일치하지 않습니다.")
                scope = ["date BETWEEN ? AND ?"]
                dates = [start + "-01", stop + "-31"]
                if "year_set" in a:
                    scope.append("substr(date,1,4) IN (" + ",".join("?" for _ in a["year_set"]) + ")")
                    dates.extend(map(str, a["year_set"]))
                clauses.extend(scope)
                args.extend(dates)
                extra.update(years=period, partial=note, last=self.ranges["news"][-1])
            where = " WHERE " + " AND ".join(clauses)
            if "rollup" in a:
                data = document_totals(self.db, name, " FROM news", where, args, a, extra)
            elif a.get("sampling") == "spread":
                data = period_sample(self.db, where, args, limit, extra, full_text=compound)
            elif name == "news_counts":
                length = {"month": 7, "year": 4}[a.get("by", "month")]
                data = self.rows(
                    "SELECT substr(date,1,?) AS period,COUNT(*) AS count FROM news"
                    + where
                    + " GROUP BY period ORDER BY period",
                    [length, *args],
                )
                # Only fill zero counts for periods with at least one archived article.
                known = self.rows(
                    "SELECT DISTINCT substr(date,1,?) AS period FROM news WHERE "
                    + " AND ".join(scope)
                    + " ORDER BY period",
                    [length, *dates],
                )
                by_period = {r["period"]: r["count"] for r in data}
                data = [dict(period=r["period"], count=by_period.get(r["period"], 0)) for r in known]
                label += " · 기사 보유 기간만 집계"
            else:
                if a.get("entity") == "company":
                    cursor = self.db.execute(
                        "SELECT uid,date,title,media,url,body,origin FROM news"
                        + where
                        + " ORDER BY date DESC,uid",
                        args,
                    )
                    data, extra["company_matches"] = company_news(cursor, a["term"], field, limit)
                else:
                    passage = a.get("sampling") == "passage"
                    literal = not a.keys() & {"uid", "semantic", "also", "exclude"}
                    content = (
                        "body"
                        if passage or compound or (literal and field != "title")
                        else "substr(body,1,1800)"
                    )
                    sql = (
                        f"SELECT uid,date,title,media,url,{content} AS body,origin FROM news"
                        + where
                        + " ORDER BY date DESC,uid"
                    )
                    if "uid" in a or "semantic" in a:
                        data = self.rows(sql + " LIMIT ?", [*args, limit])
                    else:
                        data, extra["copies_skipped"] = news_page(self.db.execute(sql, args), limit)
                        if literal:
                            for row in data:
                                describe_news_match(row, a["term"].strip(), field, 550 if passage else 1800)
                        elif passage and not compound:
                            for row in data:
                                row["body"] = matching_passage(row["body"], [a["term"], *a.get("also", [])])
                        if passage:
                            label += " · 핵심어 주변 원문"
                        extra["matched"] = self.db.execute(
                            "SELECT count(*) FROM news" + where, args
                        ).fetchone()[0]
                extra["sample"] = "uid" not in a
            if name == "news" and compound and "rollup" not in a:
                width = 550 if a.get("sampling") == "passage" else 1800
                for row in data:
                    describe_compound_match(row, a, width)
        else:
            raise ValueError("로컬 조회가 지원되지 않습니다.")
        # Use the capture time of the relevant collection, keeping register dates separate.
        collection = {
            "news_values": "news",
            "news": "news",
            "news_counts": "news",
            "papers": "papers",
            "paper_count": "papers",
            "paper_details": "papers",
            "paper_companies": "papers",
            "patents": "patents",
        }.get(name)
        if collection in self.sources:
            source = collection
            label += " · 표본 최종 수집"
        return dict(
            rows=data,
            read_only=True,
            origin="pc_sqlite",
            source="PC 로컬 · " + label,
            asof=self.sources[source],
            release=self.meta["release"],
            **extra,
        )


def main():
    store = Store()
    for line in sys.stdin:
        request = {}
        try:
            request = json.loads(line)
            data = store(request["name"], request["args"])
        except ValueError as exc:
            data = {"error": str(exc)[:200]}
        except (KeyError, TypeError, sqlite3.Error):
            data = {"error": "로컬 조회 조건 또는 자료 파일을 확인하세요."}
        print(
            json.dumps({"id": request.get("id"), "data": data}, ensure_ascii=False, separators=(",", ":")),
            flush=True,
        )


if __name__ == "__main__":
    main()
