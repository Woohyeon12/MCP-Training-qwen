"""Read-only projection of the three original tables. No private IDs leave this process."""

import hashlib
import json
import os
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from settings import data_dir

CHECKS = Path(os.getenv("MCP_FINANCE_CHECKS", data_dir() / "finance_checks.json"))
MONEY = {
    "sales": "sales_base",
    "op_profit": "operating_profit_base",
    "net_profit": "net_profit_base",
    "liabilities": "total_liabilities_base",
    "equity": "total_equity_base",
    "current_assets": "base_assets",
    "current_debt": "base_liabilities",
}
TECH = {
    "employees": "total_employees",
    "tech_staff": "total_technical_staff",
    "new_tech": "new_technology_certification",
    "new_product": "new_product_certification",
    "institute_year": "research_institute_est_year",
    "advanced_staff": "senior_technical_staff",
    "designs": "design_registration_count",
    "developments": "tech_development_count_3_years",
    "transfers": "tech_commercialization_count_3_years",
    "products": "product_commercialization_3y",
}
FLAGS = {
    "institute": "has_research_institute",
    "venture": "venture_certification",
    "innobiz": "innobiz_certification",
}
STAFF = set(TECH) | set(FLAGS) | {"tech_ratio"}
FINANCE = set(MONEY) | {"rnd", "margin", "avg_staff"}
COMPARABLE = {k for k, v in MONEY.items() if v.endswith("_base")} | {"margin", "rnd"}
DOCUMENTS = {"patent_total", "news_total", "paper_total"}
PROFILE = {"size", "sector", "market", "business", "industry", "established", "listed"}
METRICS = PROFILE | STAFF | FINANCE | DOCUMENTS


def norm(value):
    return re.sub(
        r"[\s.,·_-]+|주식회사|\(주\)", "", unicodedata.normalize("NFKC", value or "").casefold()
    )


def number(value):
    return int(value) if value is not None and re.fullmatch(r"-?\d+", value) else None


def percentage(a, b):
    return round(100 * a / b, 2) if a is not None and b and b > 0 else None


def technical(rec):
    row = {k: number(rec.get(col)) for k, col in TECH.items()}
    row.update(
        {
            k: {"Y": "예", "N": "아니오", "1": "예", "0": "아니오"}.get(rec.get(col))
            for k, col in FLAGS.items()
        }
    )
    people, staff = row["employees"], row["tech_staff"]
    if people is not None and staff is not None and not 0 <= staff <= people:
        row["tech_staff"] = None
        row["tech_note"] = "기술직 수와 직원 수 불일치"
    row["tech_ratio"] = percentage(row["tech_staff"], people)
    return row


class MoneyChecks:
    """Use independent published totals as checks, never as substitutes for a database value."""

    def __init__(self, db):
        self.samples = {}
        checked = defaultdict(list)
        self.digest = hashlib.sha256(CHECKS.read_bytes()).hexdigest()
        for ref in json.loads(CHECKS.read_text("utf8")):
            record = db.execute(
                """SELECT * FROM biz.company_finance WHERE stock_code=? AND base_year=?
                                    AND unit=?""",
                (ref["code"], str(ref["year"]), ref["unit"]),
            ).fetchone()
            if not record:
                continue
            group = (record["base_year"], record["unit"])
            self.samples[record["id"]] = ref
            checked[group].append(self.matches(record["sales_base"], ref["sales"], ref))
        self.groups = {k for k, v in checked.items() if all(v)}

    @staticmethod
    def matches(raw, expected, ref):
        value = number(raw)
        return value is not None and abs(value * int(ref["unit"]) - expected) <= ref["tolerance"]

    def project(self, rec, wanted):
        if not rec:
            return {}
        # R&D has a field-specific unit in the source schema, independent of the income statement.
        row = {"rnd": number(rec["rnd_expenses_base"])}
        if "avg_staff" in wanted:
            value = rec["avg_employee_cnt"]
            if value and float(value) > 1:
                row["avg_staff"] = round(float(value), 2)
            elif value:
                row["staff_note"] = "평균 인원 1 이하 · 원자료 확인 필요"
        keys = wanted & MONEY.keys()
        if "margin" in wanted:
            keys |= {"op_profit", "sales"}
        if not keys:
            return row
        unit = rec["unit"]
        check = self.samples.get(rec["id"], {})
        usable = (rec["base_year"], unit) in self.groups
        row["source_unit"] = unit or "미기재"
        statuses = set()
        for key in sorted(keys):
            raw = rec[MONEY[key]]
            value = number(raw)
            if value is None:
                continue
            if not usable or (key in check and not self.matches(raw, check[key], check)):
                row["raw_" + key] = f"{value:,}"
                statuses.add("공시 불일치" if key in check else "단위 미확인")
                continue
            row[key] = round(value * int(unit) / 1_000_000, 6)
            statuses.add("공시 대조" if key in check else "단위 적용 · 미대조")
        if check and statuses:
            row["reference"] = check["url"]
        if statuses:
            row["check"] = " / ".join(sorted(statuses))
        row["margin"] = percentage(row.get("op_profit"), row.get("sales"))
        return row

    def periods(self, rec, wanted):
        """Use a single statement's comparative columns, never another row's unit or audit."""
        current = self.project(rec, wanted)
        for lag, suffix in enumerate(("base", "prev", "pprev")):
            values = dict(current) if not lag else {}
            if lag:
                for key, col in MONEY.items():
                    if key not in COMPARABLE or current.get(key) is None:
                        continue
                    value = number(rec.get(col.removesuffix("_base") + "_" + suffix))
                    if value is not None:
                        values[key] = round(value * int(rec["unit"]) / 1_000_000, 6)
                values["margin"] = percentage(values.get("op_profit"), values.get("sales"))
                values["rnd"] = number(rec.get("rnd_expenses_" + suffix))
                if wanted & (MONEY.keys() | {"margin"}):
                    values.update(
                        check="기준 재무표 동일 단위 · 비교값 별도 대조 안 됨", source_unit=rec["unit"]
                    )
            if any(values.get(k) is not None for k in wanted & COMPARABLE):
                values["statement_year"] = int(rec["base_year"])
                values["statement_period"] = ("당기", "전기", "전전기")[lag]
                yield values["statement_year"] - lag, values


class Business:
    def __init__(self, db, source, coverage):
        self.db = db
        db.execute("ATTACH DATABASE ? AS biz", (source.resolve().as_uri() + "?mode=ro&immutable=1",))
        meta = json.loads(db.execute("SELECT data FROM biz.provenance").fetchone()[0])
        ix = json.loads(db.execute("SELECT data FROM biz.business_index").fetchone()[0])
        if ix["corpus"] != coverage["release"] or ix["source"] != meta["sha256"]:
            raise ValueError("기업과 문서 자료의 버전이 다릅니다. 기업 색인을 다시 만드세요.")
        self.asof = meta["snapshot"]["captured_at"]
        self.ranges = coverage["ranges"]
        self.tech_years = [int(y) for y in ix["tech_years"]]
        self.paper_coverage = {}
        self.checks = MoneyChecks(db)
        self.best_year = int(
            db.execute("""SELECT base_year FROM biz.company_finance
            WHERE length(base_year)=4 AND sales_base IS NOT NULL AND unit!=''
            GROUP BY base_year ORDER BY count(*) DESC, base_year DESC LIMIT 1""").fetchone()[0]
        )
        coverage["release"] = ix["release"] + "-" + self.checks.digest[:8]
        coverage["counts"].update(meta["counts"])
        coverage["business"] = {
            "asof": self.asof,
            "matched": ix["matched"],
            "default_year": self.best_year,
            "tech_years": self.tech_years,
            "sizes": ix["reference"].get("count", 0),
            "bad_year": ix["bad_year"],
            "mismatched": ix["mismatched"],
        }
        self.size_date = ix["reference"].get("asof", "미확인")
        self.company = {}
        self.exact = defaultdict(set)
        for r in db.execute("""SELECT i.stock_code AS code,i.comp_name AS company,i.company_size AS size_code,
                         i.sector,i.market,coalesce(nullif(trim(i.main_products),''),nullif(trim(i.industry),'')) AS business,
                         i.industry,i.establishment_year AS established,
                         i.listing_date AS listed,s.size,c.company AS old_name,c.mapped
                         FROM biz.company_info i LEFT JOIN biz.size_reference s ON s.code=i.stock_code
                         LEFT JOIN main.companies c ON c.code=i.stock_code ORDER BY i.stock_code"""):
            self.company[r["code"]] = dict(r)
            self.exact[norm(r["company"])].add(r["code"])
            self.exact[norm(r["code"])].add(r["code"])
        self.aliases = defaultdict(set)
        coverage["business"]["sectors"] = sorted(
            {r["sector"] for r in self.company.values() if r["sector"]}
        )
        for term, c in db.execute("SELECT term,code FROM main.aliases"):
            if self.linked(c):
                self.aliases[norm(term)].add(c)

    def linked(self, code):
        c = self.company.get(code)
        return c and c["old_name"] == c["company"]

    def select(self, a, notes):
        if a.get("names"):
            codes = []
            for name in a["names"]:
                k = norm(name)
                hits = self.exact.get(k) or self.aliases.get(k) or set()
                if len(hits) != 1:
                    raise ValueError(name + " 기업명 또는 종목코드를 한 곳으로 확인하지 못했습니다.")
                codes.extend(hits)
        elif a.get("codes"):
            codes = a["codes"]
            if any(c not in self.company for c in codes):
                raise ValueError("기업 명부에서 종목코드를 확인하지 못했습니다.")
        else:
            codes = list(self.company)
        if "sector" in a:
            term = norm(a["sector"])
            if not term:
                raise ValueError("업종명이 필요합니다.")
            matching = [c for c in codes if term in norm(self.company[c]["sector"])]
            if not matching:
                shorter = re.sub(r"(?:관련)?(?:업종|산업|분야|업체|기업|회사|관련)$", "", term)
                if len(shorter) >= 2 and shorter != term:
                    matching = [c for c in codes if shorter in norm(self.company[c]["sector"])]
                    notes.append("등록 업종명 검색어 · " + shorter)
            codes = matching
        if "size" in a:
            codes = [c for c in codes if self.company[c]["size"] == a["size"]]
            notes.append("규모 필터는 기업명이 대조된 사내 명부의 분류만 사용합니다.")
        return list(dict.fromkeys(codes))

    def records(self, table, codes, years):
        # Never join on business number alone, or coerce e.g. a fiscal sequence 76 into a year.
        rows = self.db.execute(f"""SELECT f.* FROM biz.{table} f
                 JOIN biz.company_info i USING(stock_code,business_number)
                 WHERE length(f.base_year)=4 AND length(i.business_number)=10
                 AND i.business_number NOT GLOB '*[^0-9]*'""")
        found = {}
        for row in rows:
            k = row["stock_code"], number(row["base_year"])
            if k[0] in codes and k[1] in years:
                found[k] = None if k in found else dict(row)
        return found

    def counts(self, years, requested):
        out = {}
        span = min(years), max(years)
        if "patent_total" in requested:
            for code, y, n in self.db.execute(
                """SELECT code,year,count(DISTINCT number) FROM filings
                                        WHERE year BETWEEN ? AND ? GROUP BY code,year""",
                span,
            ):
                out[code, y, "patent_total"] = n
        if requested & {"news_total", "paper_total"}:
            for code, y, kind, n in self.db.execute(
                """SELECT code,year,kind,count(*) FROM biz.document_link
                                        WHERE year BETWEEN ? AND ? GROUP BY code,year,kind""",
                span,
            ):
                out[code, y, kind + "_total"] = n
        return out

    def available_papers(self, years):
        """No usable affiliation field in the whole year is different from zero matched papers."""
        missing = set(years) - self.paper_coverage.keys()
        if missing:
            self.paper_coverage.update(dict.fromkeys(missing, 0))
            marks = ",".join("?" for _ in missing)
            self.paper_coverage.update(
                self.db.execute(
                    f"""SELECT year,count(*) FROM papers WHERE year IN ({marks})
                      AND trim(affiliation) NOT IN ('','[]','None','null','-') GROUP BY year""",
                    list(missing),
                )
            )
        return [y for y in years if self.paper_coverage[y]]

    def statement_rows(self, codes, wanted, span):
        """Pick the latest usable statement per company. A gap stays missing."""
        records = self.records("company_finance", set(codes), range(1900, 2101))
        selected = {}
        for (code, y), record in sorted(records.items(), reverse=True):
            if code in selected or not record:
                continue
            periods = {
                year: values
                for year, values in self.checks.periods(record, wanted)
                if not span or span[0] <= year <= span[1]
            }
            if periods:
                selected[code] = periods
        return selected

    def query(self, a):
        notes = [
            f"기업규모 코드는 원본 그대로 표시합니다. 규모명은 사내 명부({self.size_date})와 종목코드·법인명이 일치한 경우만 표시합니다."
        ]
        fields = a["metrics"]
        wanted = set(fields)
        codes = self.select(a, notes)
        if not codes:
            raise ValueError("대상 기업을 확인하지 못했습니다. 등록 업종 또는 규모를 확인해 주세요.")
        series = a.get("series") == "statement"
        if series and not wanted & COMPARABLE:
            raise ValueError("해당 재무 항목에 비교 기간 필드가 없습니다.")
        history = self.statement_rows(codes, wanted, a.get("years")) if series else {}
        if series:
            notes.append(
                "기업별 최신 사용 가능 재무표의 당기·전기·전전기만 비교했습니다. 비교 연도는 기준연도에서 역산했고, 이전 기간의 값은 개별 공시와 별도로 대조하지 않았습니다."
            )
        if wanted <= PROFILE:
            years = [None]
        elif "years" in a:
            lo, hi = a["years"]
            if hi - lo >= 15:
                raise ValueError("기업 분석은 15년 이내로 지정해 주세요.")
            years = list(range(lo, hi + 1))
        elif series:
            years = sorted({y for periods in history.values() for y in periods}) or [self.best_year]
        else:
            years = sorted(
                set(
                    (self.tech_years if wanted & STAFF else [])
                    + ([self.best_year] if wanted & FINANCE or not wanted & STAFF else [])
                )
            )
            notes.append(
                "연도 미지정 · 기술정보 수록 연도 또는 단위가 기재된 매출 관측이 가장 많은 연도를 적용했습니다."
            )
        if len(codes) * len(years) > 5000:
            raise ValueError("5,000행을 넘습니다. 업종 또는 연도를 좁혀 주세요.")
        if wanted & STAFF:
            notes.append(
                "기술정보는 "
                + ", ".join(map(str, self.tech_years))
                + "년 자료만 사용합니다. 3년 실적은 기준연도에 기록한 누적값입니다."
            )
        if wanted & FINANCE:
            notes.append(
                "같은 종목코드·사업자번호·기준연도만 결합했습니다. 연구개발비는 컬럼 정의상 백만원입니다."
            )
        if wanted & (MONEY.keys() | {"margin"}):
            notes.append(
                "금액은 해당 연도·단위의 매출 표본을 공시와 대조한 뒤 원값×단위÷100만으로 계산했습니다. 미대조액은 추정치이며 연결·별도 기준이 혼재할 수 있습니다. 단위 미확인 또는 공시 불일치 원값은 비교에서 제외합니다."
            )
        if wanted & DOCUMENTS:
            notes.append(
                "PC 수록 자료 기준 · 출원은 동일 출원번호 중복 제외, 뉴스는 등록 기업명이 제목에 등장한 기사 ID, 논문은 저자 소속과 기업명·별칭이 일치한 논문 ID로 전수 집계합니다. 0은 일치 문서가 없다는 뜻이며 미연결·미수록 기간은 비워 둡니다."
            )
        selected = set(codes)
        if "sector" in a:
            notes.append(
                "등록 업종 대조 · "
                + ", ".join(sorted({self.company[c]["sector"] for c in codes}))
                + f" · {len(codes)}종목 중 지표가 확인된 행만 순위와 평균에 사용합니다."
            )
        finance = self.records("company_finance", selected, years) if wanted & FINANCE else {}
        tech = self.records("company_tech_info", selected, years) if wanted & STAFF else {}
        counts = self.counts(years, wanted) if wanted & DOCUMENTS else {}
        paper_years = self.available_papers(years) if "paper_total" in wanted else []
        if "paper_total" in wanted:
            notes.append(
                "논문 소속란에 값이 있는 자료 · "
                + ", ".join(f"{y}년 {self.paper_coverage[y]:,}편" for y in years)
                + " · 소속이 없는 연도는 미확인입니다."
            )
        data = []
        missing = Counter()
        for code in codes:
            base = self.company[code]
            for year in years:
                values = dict(base)
                item = {"company": base["company"], "code": code, "size_code": base["size_code"]}
                if year is not None:
                    item["year"] = year
                if wanted & STAFF:
                    values.update(technical(tech.get((code, year)) or {}))
                if wanted & FINANCE:
                    if series:
                        standalone = wanted & (FINANCE - COMPARABLE)
                        if standalone:
                            values.update(self.checks.project(finance.get((code, year)), standalone))
                        values.update(history.get(code, {}).get(year, {}))
                    else:
                        values.update(self.checks.project(finance.get((code, year)), wanted))
                if self.linked(code):
                    for metric, source in (
                        ("patent_total", "filings"),
                        ("news_total", "news"),
                        ("paper_total", "papers"),
                    ):
                        if metric not in wanted or (source == "filings" and not base["mapped"]):
                            continue
                        if source == "papers" and year not in paper_years:
                            continue
                        if source == "news" and len(norm(base["company"])) < 2:
                            continue
                        lo, hi = [int(str(v)[:4]) for v in self.ranges[source]]
                        if lo <= year <= hi:
                            values[metric] = counts.get((code, year, metric), 0)
                for field in fields:
                    item[field] = values.get(field)
                    if item[field] is None or item[field] == "":
                        missing[field] += 1
                for k in (
                    "source_unit",
                    "check",
                    "statement_year",
                    "statement_period",
                    "tech_note",
                    "staff_note",
                    "reference",
                    *sorted(x for x in values if x.startswith("raw_")),
                ):
                    if k in values:
                        item[k] = values[k]
                data.append(item)
        meta = {"business_notes": notes, "missing": dict(missing), "asof": self.asof}
        if series and any(
            sum(v.get(key) is not None for v in history.get(code, {}).values()) < 2
            for code in codes
            for key in wanted & COMPARABLE
        ):
            meta["partial"] = "비교 가능한 기간이 두 개 미만인 재무 지표는 추이를 판단하지 않았습니다."
        return data, meta

    def documents(self, a):
        """Use the same identifiers as the counts, then limit detail rows per company."""
        overview = a.get("overview") is True
        if (
            a.get("kind") not in ("news", "papers", "patents")
            or "codes" not in a
            or (not overview and "years" not in a and a["kind"] != "news")
        ):
            raise ValueError("문서 종류와 기업·연도를 확인하세요.")
        data = []
        limit = a.get("limit", 5)
        domain = {"patents": "filings", "news": "news", "papers": "papers"}[a["kind"]]
        available = [int(str(y)[:4]) for y in self.ranges[domain]]
        span = a.get("years") or available
        if overview and (span[0] < available[0] or span[1] > available[1]):
            raise ValueError(f"기업 연계 자료의 수록 범위는 {available[0]}~{available[1]}년입니다.")
        covered = (
            not overview
            or a["kind"] != "papers"
            or bool(self.available_papers(range(span[0], span[1] + 1)))
        )
        focus = a.get("focus", [])
        totals = []
        notes = [
            "기업별 집계와 같은 문서 ID를 사용한 상세 목록입니다. 특허는 상세 자료가 있는 출원만 표시합니다."
        ]
        if focus:
            notes.append(
                "기업명으로 연결한 기사 중 요청 지표가 제목 또는 본문에 나타나는 기사를 우선했습니다. 전체 보도량을 나타내지 않습니다."
            )
        for code in a["codes"]:
            if overview:
                firm = self.company.get(code)
                if not firm:
                    raise ValueError("기업 명부에 없는 종목코드입니다.")
                if (
                    not self.linked(code)
                    or not covered
                    or (a["kind"] == "patents" and not firm["mapped"])
                    or (a["kind"] == "news" and len(norm(firm["company"])) < 2)
                ):
                    totals.append(
                        {"company": firm["company"], "code": code, "matched": None, "years": span}
                    )
                    continue
            if not self.linked(code):
                raise ValueError("기존 자료의 기업명과 일치하지 않습니다.")
            params = [code, *span]
            if a["kind"] == "patents":
                sql = """SELECT p.number,p.title,p.date,p.abstract,p.solution,count(*) OVER() AS matches
                   FROM filings f JOIN patents p ON f.number=p.number
                   WHERE f.code=? AND f.year BETWEEN ? AND ? GROUP BY p.number ORDER BY p.date DESC,p.number LIMIT ?"""
            elif a["kind"] == "news":
                sql = """SELECT n.uid,n.date,n.title,n.media,n.url,substr(n.body,1,1800) AS body,count(*) OVER() AS matches
                   FROM biz.document_link d JOIN news n ON d.doc=n.uid
                   WHERE d.kind='news' AND d.code=? AND d.year BETWEEN ? AND ? GROUP BY n.uid"""
                if focus:
                    # Score all linked articles before applying LIMIT. Only placeholders contain user values.
                    scores = [
                        "(CASE WHEN instr(n.title,?)>0 THEN 2 WHEN instr(n.body,?)>0 THEN 1 ELSE 0 END)"
                        for _ in focus
                    ]
                    sql += (
                        " ORDER BY "
                        + " + ".join(scores)
                        + " DESC, instr(replace(n.title,' ',''),?)=1 DESC,n.date DESC,n.uid LIMIT ?"
                    )
                    params.extend(word for word in focus for _ in range(2))
                    params.append(self.company[code]["company"].replace(" ", ""))
                else:
                    sql += " ORDER BY n.date DESC,n.uid LIMIT ?"
            else:
                sql = """SELECT p.cn,p.year,p.title,p.affiliation,p.keyword,p.abstract,p.citations,count(*) OVER() AS matches
                   FROM biz.document_link d JOIN papers p ON d.doc=p.cn
                   WHERE d.kind='paper' AND d.code=? AND d.year BETWEEN ? AND ? GROUP BY p.cn ORDER BY p.year DESC,p.cn LIMIT ?"""
            # Count unique linked documents before LIMIT. A filing without a document is not a detail hit.
            company = self.company[code]["company"]
            count = 0
            for row in self.db.execute(sql, (*params, limit)):
                item = dict(row, code=code, company=company)
                count = item.pop("matches")
                if overview:
                    # One compact reference per company. COUNT(*) OVER() runs before LIMIT.
                    for key in ("abstract", "body", "solution", "affiliation", "keyword"):
                        if isinstance(item.get(key), str):
                            item[key] = item[key][:400]
                data.append(item)
            totals.append({"company": company, "code": code, "matched": count, "years": span})
        return data, {
            "asof": self.asof,
            "business_notes": notes,
            "years": span,
            "document_totals": totals,
        }
