"""Source-specific retrieval, in-request caching and explicit evidence boundaries."""

import json
import re
from collections import Counter

from core.operations import BUSINESS
from settings import EXECUTION

from .affiliations import normal
from .config import EMBEDDINGS, TOOLS
from .embeddings import describe, similar


def pick(s, *keys):
    return {k: s[k] for k in keys if k in s}


def company_codes(rows, limit=60):
    codes = list(dict.fromkeys(r.get("code") for r in rows))
    if not codes or any(not v for v in codes) or len(codes) > limit:
        raise ValueError(f"선행 표에서 기업 1~{limit}곳을 선택하세요.")
    return codes


class Query:
    def __init__(self, reader, *, news_focus=(), open_news=False, sector_report=False):
        self.reader = reader
        self.sector_report = sector_report
        self.news_focus = news_focus
        self.open_news = open_news
        self.trace = []
        self.cache = {}
        self.notes = []
        self.warnings = []
        self.omissions = []
        self.step = 0
        self.selections = {}
        self.filters = {}

    def read(self, name, **args):
        if (
            name == "news_counts"
            and "months" in args
            and (
                args.get("by", "month") != "month"
                or "years" in args
                and args["years"][0] != args["years"][1]
            )
        ):
            raise ValueError("같은 해의 월별 집계에만 월 범위를 사용할 수 있습니다.")
        key = json.dumps([name, args], sort_keys=True)
        if name in ("papers", "patents", "news") and not args.keys() & {
            "top_cited",
            "uid",
            "cn",
            "number",
            "semantic",
            "entity",
            "rollup",
        }:
            self.selections.setdefault(self.step, []).append((name, args))
        if (
            name in ("news", "news_counts")
            and args.get("term")
            and not args.keys() & {"semantic", "entity", "rollup"}
        ):
            self.filters.setdefault(self.step, []).append(
                {k: v for k, v in args.items() if k not in ("limit", "by")}
            )
        if key in self.cache:
            return self.cache[key]
        if len(self.trace) >= TOOLS["max_reads"]:
            raise ValueError(f"한 요청의 로컬 조회는 {TOOLS['max_reads']}회까지 지원합니다.")
        trace = {
            "tool": name,
            "args": args,
            "source": "PC 로컬 자료",
            "planStep": self.step,
            "executor": "읽기 전용",
        }
        self.trace.append(trace)
        try:
            result = self.reader(name, args)
        except ValueError as e:
            trace["error"] = str(e)
            raise
        trace["source"] = result["source"] + " · " + result["asof"][:19]
        if result.get("origin") == "pc_sqlite":
            self.notes.append(
                "PC 테스트 자료 기준 · 출원 집계와 초록·상세가 있는 문서 목록은 수록 범위가 다릅니다."
                if name
                in {"filings", "unique_filings", "patent_count", "patents", "group_filings", "ipc"}
                else "PC에 저장된 표본 기준이며 원천 전체 통계와 다를 수 있습니다."
            )
        if result.get("years"):
            if result.get("last"):
                self.notes.append(
                    "뉴스 수록 최종일 "
                    + result["last"]
                    + " · 수록분만 비교하며 마지막 달과 연도는 일부 기간입니다."
                )
            trace["source"] += " · %d~%d년" % tuple(result["years"])
        self.notes.append(trace["source"])
        if "business_notes" in result:
            self.notes.extend(result["business_notes"])
            missing = result.get("missing", {})
            if missing:
                detail = ", ".join(f"{BUSINESS[k]} {n}행" for k, n in missing.items())
                self.notes.append("누락 또는 검증 보류 · " + detail + " · 계산에서 제외")
                if args.get("names") or args.get("codes") or len(result["rows"]) in missing.values():
                    self.omissions.append("미확인 또는 비교 제외 · " + detail)
                trace["missing"] = missing
        if result.get("copies_skipped"):
            trace["copies_skipped"] = result["copies_skipped"]
            self.notes.append(
                f"같은 날 같은 언론사의 동일 제목 기사 중 본문 발췌가 90% 이상 유사한 {result['copies_skipped']}건은 목록에서 제외했습니다. 기사 건수 집계는 원래 기사 ID 기준입니다."
            )
        if "company_matches" in result:
            trace["company_matches"] = result["company_matches"]
        if result.get("document_totals"):
            trace["documentTotals"] = result["document_totals"]
        if "observation_stats" in result:
            stats = result["observation_stats"]
            trace.update(coverage=stats)
            self.notes.append(
                f"검색어를 포함한 기사 {stats.get('articles', 0):,}건 중 수치 후보 {stats.get('candidates', 0):,}개. 기간·기준과 검색어 거리를 고려한 {len(result['rows'])}개를 원문과 대조했습니다."
            )
            self.notes.append(
                "발행일과 지표의 관측 기간을 구분합니다. 단위와 기준이 같은 한 계열만 표시하며 누락된 기간과 깨진 수치는 추정하지 않습니다."
            )
        if "affiliation_stats" in result:
            stats = result["affiliation_stats"]
            trace.update(coverage=stats, years=result["years"])
            self.notes.append(
                f"대상 논문 {stats['scanned']}편 중 소속 기재 {stats['with_labels']}편, 기업 확인 {stats['linked']}편. 기업별로 동일 논문 ID를 한 번만 셌습니다."
            )
            self.notes.append(
                "기업 명부의 이름·별칭과 저자 소속을 대조했습니다. 명부 밖 회사는 법인 표기가 있는 소속만 포함합니다."
            )
        if "matched" in result:
            trace["matched"] = result["matched"]
            if "unique_titles" in result:
                trace["unique_titles"] = result["unique_titles"]
            label = {"news": "기사 ID", "patents": "출원번호", "papers": "논문 ID"}.get(name, name)
            if result.get("aggregated"):
                trace["population"] = True
                self.notes.append(
                    f"{label} 기준 · 검색 조건에 일치한 전체 {result['matched']:,}건 집계. 목록 표시 수와 무관합니다."
                )
                if args.get("metric") == "citations":
                    self.notes.append("피인용 수는 값이 기록된 논문만 계산하며 0회도 포함합니다.")
            else:
                order = "피인용 순위 · 동률 포함" if "top_cited" in args else "최신"
                if "unique_titles" in result:
                    order = "날짜·제목 중복 제거 후 기간 분산 표본"
                self.notes.append(
                    f"{args.get('term', '기업별 검색')} · {label} {result['matched']:,}건 일치 · {order} {len(result['rows']):,}건 표시."
                )
        elif result.get("sample"):
            self.notes.append(
                f"{name} 목록 {len(result['rows'])}건 기준. 전수 통계로 사용할 수 없습니다."
            )
        if name == "news_counts" and result["rows"] and not any(r.get("count") for r in result["rows"]):
            self.warnings.append("수록 기사에 검색어와 일치하는 기사가 없어 추이를 확인할 수 없습니다.")
        if result.get("partial"):
            self.warnings.append(result["partial"])
        self.cache[key] = result["rows"]
        return result["rows"]

    def companies(self, s):
        register = self.read("companies")
        if s.get("scope") == "registry":
            return register
        if s.get("sector"):
            match = normal(s["sector"])
            if not match:
                raise ValueError("업종명을 입력해 주세요.")
            return [r for r in register if match in normal(r.get("sector"))]
        records = {}
        for name in s["names"]:
            target = normal(name)
            if not target:
                raise ValueError("기업명을 확인해 주세요.")
            exact = [r for r in register if target in {normal(r["company"]), r["code"]}]
            if not exact:
                exact = self.read("aliases", term=name)
            if not exact:
                exact = [r for r in register if target in normal(r["company"])]
                # Instrument names can contain a company name, e.g. a fund or note.
                productive = [r for r in exact if r.get("sector") and r.get("business")]
                if len(productive) == 1:
                    exact = productive
                if len(exact) == 1:
                    self.notes.append(name + " 부분 일치 · " + exact[0]["company"])
            if len({r["code"] for r in exact}) != 1:
                options = exact
                if not options and 2 <= len(target) <= 5:
                    # Initial syllables are suggestions only. Never run a query on a fuzzy match.
                    sequence = ".*?".join(map(re.escape, target))
                    options = [
                        r
                        for r in register
                        if r.get("sector")
                        and r.get("business")
                        and re.match(sequence, re.sub("^[a-z]+", "", normal(r["company"])))
                    ]
                hint = " · 후보 " + ", ".join(r["company"] for r in options[:8]) if options else ""
                self.warnings.append(f"{name} 기업 미확정{hint} · 비교할 정식 기업명을 알려 주세요.")
                continue
            records[exact[0]["code"]] = exact[0]
        return list(records.values())

    def search(self, s, prior):
        domain = s["domain"]
        k = s.get("k", EXECUTION["default_k"])
        q = s.get("term", "")
        if domain == "company":
            excluded = set()
            if "from" in s:
                if len(prior) != 1:
                    raise ValueError("유사기업의 기준 기업 한 곳이 필요합니다.")
                q = describe(prior[0])
                excluded.add(prior[0]["code"])
            pool = [r for r in self.read("companies") if r["code"] not in excluded and describe(r)]
        else:
            name = {"news": "news", "paper": "papers", "patent": "patents"}[domain]
            params = dict(term=q, **pick(s, "years"))
            rows = self.read(
                name, semantic="lexical", limit=max(EMBEDDINGS["lexical_candidates"], k), **params
            )
            # Extend keyword candidates with independent documents to recover
            # synonyms even when a literal title search is empty.
            extra = self.read(name, semantic=True, limit=EMBEDDINGS["sample_candidates"], **params)
            key = {"news": "uid", "paper": "cn", "patent": "number"}[domain]
            pool = list({r[key]: r for r in rows + extra if r.get(key)}.values())
        self.notes.append(
            f"BGE-M3 코사인 유사도 · {len(pool):,}개 후보 내 순위 · "
            + ("사업·업종 기준" if domain == "company" else "어휘 검색과 별도 문서 표본을 결합")
        )
        candidates = similar(q, pool, k)
        if domain == "company" and "from" in s:
            self.notes.append(
                "기준 기업의 업종·사업 설명과 후보의 설명을 비교했습니다. 유사도는 사업 관계를 의미하지 않습니다."
            )
            for row in candidates:
                common = sorted(
                    set(re.findall(r"[가-힣A-Za-z]{2,}", q))
                    & set(re.findall(r"[가-힣A-Za-z]{2,}", describe(row)))
                )
                row["similar_basis"] = (
                    "공통 사업 표현 · " + ", ".join(common[:4]) if common else describe(row)[:125]
                )
        return candidates

    def rollup(self, step, source, *, count_only=False):
        """Aggregate a validated source, including rows beyond the document display page."""
        kind, args = source["name"], source["args"]
        if kind not in ("papers", "patents", "news"):
            raise ValueError("집계할 문서의 종류를 확인하세요.")
        group = step.get("by", "total")
        metric = step.get("key", "count")
        before = len(self.warnings)
        if kind == "news" and group in ("year", "month") and metric == "count":
            rows = self.read("news_counts", **args, by=group)
            if group == "year":
                rows = [dict(year=int(r["period"]), count=r["count"]) for r in rows]
            hits = sum(r["count"] for r in rows)
            self.notes.append(f"검색 조건에 일치한 전체 기사 ID {hits:,}건 집계 · 표시 수 제한 제외")
            return rows
        params = dict(args, rollup=group, metric=metric)
        rows = self.read(kind, **params)
        if count_only:
            observed = next(
                (t for t in reversed(self.trace) if t["tool"] == kind and t["args"] == params), {}
            )
            hits = sum(r["count"] for r in rows)
            if (
                not observed.get("population")
                or observed.get("matched") != hits
                or len(rows) > 1
                or (not rows and len(self.warnings) > before)
            ):
                raise ValueError("검색 범위와 전체 일치 건수를 확인하지 못했습니다.")
            return [dict(count=hits)]
        if metric == "citations" and not any(r["n"] for r in rows):
            raise ValueError("피인용 수가 확인된 논문이 없습니다.")
        return rows

    def sector_documents(self, s, prior):
        """Batch by the API's code limit. Verify each code, including empty and unknown matches."""
        codes = company_codes(prior, EXECUTION["max_rows"])
        rows = []
        for offset in range(0, len(codes), 60):
            batch = codes[offset : offset + 60]
            part = self.read(
                "business_documents",
                kind=s["op"],
                codes=batch,
                limit=s.get("limit", 1),
                overview=True,
                **pick(s, "years"),
            )
            totals = self.trace[-1].get("documentTotals", [])
            if len(totals) != len(batch) or {r["code"] for r in totals} != set(batch):
                raise ValueError("대상 기업별 일치 건수 확인이 누락됐습니다.")
            expected = {
                r["code"]: min(s.get("limit", 1), r["matched"]) for r in totals if r.get("matched")
            }
            if Counter(r["code"] for r in part) != expected:
                raise ValueError("요청한 기업별 표본과 전체 일치 수가 다릅니다.")
            if s.get("limit", 1) > 1:
                for d in totals:
                    if d.get("matched") is not None and d["matched"] < s["limit"]:
                        self.omissions.append(
                            f"{d['code']} {s['op']} 요청 {s['limit']}건 중 {d['matched']}건 확인"
                        )
            rows.extend(part)
        unknown = sum(
            d.get("matched") is None
            for t in self.trace
            if t["planStep"] == self.step
            for d in t.get("documentTotals", [])
        )
        if unknown:
            name = {"news": "뉴스", "papers": "논문", "patents": "특허"}[s["op"]]
            self.omissions.append(f"{name} 연결 미확인 {unknown}곳 · 0건과 구분")
        return rows

    def fetch(self, s, prior):
        op = s["op"]
        if op == "business":
            args = pick(s, "names", "sector", "size", "metrics", "years", "series")
            if "from" in s:
                args["codes"] = company_codes(prior)
                years = {r.get("year") for r in prior}
                if "years" not in s and len(years) == 1 and None not in years:
                    args["years"] = [min(years), max(years)]
            return self.read("business", **args)
        if (
            op in ("news", "papers", "patents")
            and prior
            and "size_code" in prior[0]
            and not (op == "papers" and s.get("term"))
        ):
            if self.sector_report:
                if set(s) - {"op", "from", "limit", "years"}:
                    raise ValueError("업종 보고서의 대표 문서 조건을 확인하세요.")
                return self.sector_documents(s, prior)
            if set(s) - {"op", "from", "years", "limit", "field"} or s.get("field") not in (
                None,
                "affiliation" if op == "papers" else "title" if op == "news" else "all",
            ):
                raise ValueError("기업 연계 문서 상세에서는 추가 키워드 없이 기업·기간을 지정하세요.")
            rows = []
            for code in company_codes(prior, 10):
                years = sorted({r["year"] for r in prior if r["code"] == code and r.get("year")})
                independent = op == "news" and self.open_news and "years" not in s
                if (
                    not independent
                    and "years" not in s
                    and (not years or years[-1] - years[0] + 1 != len(years))
                ):
                    raise ValueError("연계할 연속 연도를 지정하세요.")
                params = pick(s, "limit", "years")
                if not independent and "years" not in params:
                    params["years"] = [years[0], years[-1]]
                if op == "news" and self.news_focus:
                    params["focus"] = list(self.news_focus)
                part = self.read("business_documents", kind=op, codes=[code], **params)
                if not part or "limit" in s and len(part) < s["limit"]:
                    self.warnings.append(code + f" · 상세 문서 {len(part)}건 확인")
                rows.extend(part)
            return rows
        if op == "companies":
            return self.companies(s)
        if op == "group_filings":
            self.notes.append(
                "공시 집단명으로 확인한 계열사 중 출원인 연결이 가능한 범위만 사용했습니다."
            )
        if op == "similar":
            return self.search(s, prior)
        if op == "related":
            self.notes.append(
                "특허와 논문의 연결은 기존 검색 색인 점수 기준입니다. 인용이 확인된 논문만을 의미하지 않습니다."
            )
            rows = self.read(op, **pick(s, "number", "limit"))
            if not rows:
                self.warnings.append(
                    f"출원번호 {s['number']}에 연결된 논문이 저장된 색인에 없습니다. 주제 검색으로 대체하지 않았습니다."
                )
            return rows
        if op in ("ipc", "unique_filings"):
            codes = company_codes(prior, 1 if op == "ipc" else 60)
            self.notes.append(
                "유형 10 · 출원인 APT · 고유 출원번호 기준. "
                + (
                    "IPC 앞 네 자리별 중복 제거. 복수 분야에 걸친 출원은 분야마다 포함."
                    if op == "ipc"
                    else "기업 간 공동출원 중복 제거. 미연결 기업의 실적은 포함되지 않습니다."
                )
            )
            rows = self.read(op, codes=codes, **pick(s, "years", "limit"))
            if rows and op == "unique_filings" and rows[0].get("verified", 0) < len(codes):
                self.warnings.append(
                    f"기간 내 출원이 확인된 기업은 {rows[0]['verified']}/{len(codes)}곳입니다."
                )
            return rows
        if op == "filings":
            codes = company_codes(prior)
            years = s.get("years")
            if years and years[1] - years[0] > 14:
                raise ValueError("기업별 출원 집계는 15년 이내로 지정하세요.")
            span = "%d~%d년" % tuple(years) if years else "출원 집계 수록 기간"
            self.notes.append(
                span + " · 유형 10 · 동일 기업·연도 내 출원번호 중복 제외. 공동출원은 각 기업에 포함."
            )
            self.notes.append(
                "연도별 실적이 없는 항목은 미확인으로 제외합니다. 평균은 확인된 연도 기준입니다."
            )
            found = self.read(op, codes=codes, **pick(s, "years"))
            for code in codes:
                observed = [r for r in found if r["code"] == code and r.get("mapped")]
                if not any(r.get("year") is not None for r in observed):
                    self.warnings.append(code + " 출원 연결 또는 지정 기간 실적 미확인")
                elif years:
                    missing = set(range(years[0], years[1] + 1)) - {r["year"] for r in observed}
                    if missing:
                        self.warnings.append(
                            code + " 출원 미확인 연도 · " + ", ".join(map(str, sorted(missing)))
                        )
            return sorted(
                (
                    pick(r, "code", "company", "year", "count")
                    for r in found
                    if r.get("year") is not None
                ),
                key=lambda r: (r["code"], r["year"]),
            )
        if op == "papers" and "from" in s:
            company_codes(prior, 5)
            names = list(dict.fromkeys(r.get("company") for r in prior))
            if not all(names):
                raise ValueError("저자 소속을 조회하려면 기업명이 있는 표가 필요합니다.")
            found = {}
            for name in names:
                args = pick(s, "years", "limit", "also")
                if s.get("term"):
                    field = s.get("field", "text")
                    args.update(
                        affiliation=name,
                        term=s["term"],
                        field="text" if field in ("all", "affiliation") else field,
                    )
                else:
                    args.update(term=name, field="affiliation")
                papers = self.read("papers", **args)
                if not papers:
                    self.warnings.append(name + " 소속 논문 미확인")
                for paper in papers:
                    found[paper["cn"]] = dict(paper, company=name)
            return list(found.values())
        if op == "patents" and "from" in s:
            rows = []
            for code in company_codes(prior, 10):
                data = self.read(op, codes=[code], **pick(s, "term", "also", "years", "limit", "field"))
                if not data:
                    self.warnings.append(code + " 특허 목록 미확인")
                rows.extend(data)
            return rows
        if (
            op == "news"
            and "from" in s
            and all("sample_cn" in row and "company" in row for row in prior)
        ):
            if "term" in s:
                raise ValueError("순위표의 기업명을 사용해야 합니다. 별도 검색어는 지원하지 않습니다.")
            names = list(dict.fromkeys(row["company"] for row in prior))
            if len(self.trace) + len(names) > TOOLS["max_reads"]:
                raise ValueError(
                    f"공동 순위 포함 {len(names)}곳입니다. 누락 없이 조회할 수 있도록 범위를 좁혀 주세요."
                )
            args = pick(s, "years", "months", "field", "limit")
            args.setdefault("field", "all")
            rows = []
            for name in names:
                try:
                    found = self.read("news", term=name, entity="company", **args)
                except ValueError as exc:
                    self.warnings.append(f"{name} · {exc}")
                    continue
                if "limit" in args and len(found) < args["limit"]:
                    self.warnings.append(
                        f"{name} · 요청한 기사 {args['limit']}건 중 {len(found)}건만 확인했습니다."
                    )
                rows.extend(dict(row, company=name) for row in found)
            self.notes.append(
                "기업명 전체를 대조합니다. 기사 ID별로 집계한 뒤 제목 일치를 우선하고 같은 날짜에 같은 제목은 한 번만 표시합니다. 본문 언급은 해당 기업이 보도의 중심이라는 뜻은 아닙니다."
            )
            return rows
        if op in ("news", "news_counts") and "from" in s:
            args = pick(
                s,
                "years",
                "months",
                "field",
                "by",
                "limit",
                "logic",
                "also",
                "exclude",
                "year_set",
                "window",
            )
            if any("period" in r or "year" in r for r in prior):
                periods = sorted({str(r.get("period", r.get("year"))) for r in prior})
                if (
                    len(periods) > 5
                    or not s.get("term")
                    or any(not re.fullmatch(r"\d{4}(?:-(?:0[1-9]|1[0-2]))?", p) for p in periods)
                ):
                    raise ValueError("선택한 기간 1~5개와 검색어가 필요합니다.")
                rows = []
                for period in periods:
                    year = int(period[:4])
                    if "years" in args and not args["years"][0] <= year <= args["years"][1]:
                        raise ValueError("선행 연도와 요청 기간이 일치하지 않습니다.")
                    scoped = dict(args, years=[year, year], term=s["term"])
                    if len(period) == 7:
                        month = int(period[-2:])
                        if "months" in args and not args["months"][0] <= month <= args["months"][1]:
                            raise ValueError("선행 월과 요청 기간이 일치하지 않습니다.")
                        scoped["months"] = [month, month]
                    rows.extend(self.read(op, **scoped))
                return rows
            company_codes(prior, 5)
            if s.get("term"):
                raise ValueError("기업명과 추가 검색어의 논리 조건을 지정해 주세요.")
            return [
                dict(r, term=name)
                for name in dict.fromkeys(r["company"] for r in prior)
                for r in self.read(op, term=name, **args)
            ]
        return self.read(op, **{k: v for k, v in s.items() if k != "op"})
