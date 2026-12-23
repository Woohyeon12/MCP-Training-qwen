"""Typed local test shortcuts. Each emits the same validated steps as the chat planner."""

import asyncio
from typing import Literal


def companies(*names):
    return {"op": "companies", "names": list(names)}


def after(op, index=1, **args):
    return {"op": op, "from": index, **args}


def register(mcp, respond):
    from serving.metrics import FINANCE, LINKS, PROFILE, TECH

    async def execute(*steps):
        return await asyncio.to_thread(respond, "", steps=list(steps))

    @mcp.tool()
    async def company_info(names: list[str]) -> dict:
        """기업 · 기업규모와 기본정보
        원본 규모 코드와 법인명·종목코드를 대조한 기업규모, 업종, 주요 제품을 확인합니다."""
        return await execute({"op": "business", "names": names, "metrics": PROFILE})

    @mcp.tool()
    async def company_finance(names: list[str], year_from: int, year_to: int) -> dict:
        """기업 · 연도별 재무와 연구개발비
        매출·영업이익·순이익·연구개발비와 유동자산·부채·자본을 확인합니다. 단위 불명 금액은 원값만 표시합니다."""
        return await execute(
            {
                "op": "business",
                "names": names,
                "years": [year_from, year_to],
                "metrics": FINANCE
                + ["margin", "current_assets", "current_debt", "liabilities", "equity", "avg_staff"],
            }
        )

    @mcp.tool()
    async def company_tech_info(names: list[str]) -> dict:
        """기업 · 인력과 기술 역량
        기술정보 수록 연도의 직원·기술직 수와 비중, 연구소, 인증 및 최근 3년간 기술개발·상용화 실적을 조회합니다."""
        return await execute(
            {
                "op": "business",
                "names": names,
                "metrics": TECH
                + [
                    "institute_year",
                    "advanced_staff",
                    "new_tech",
                    "new_product",
                    "designs",
                    "developments",
                    "transfers",
                    "products",
                ],
            }
        )

    @mcp.tool()
    async def company_analysis(
        names: list[str],
        year_from: int,
        year_to: int,
        focus: Literal["재무", "기술", "연구개발비"] = "연구개발비",
    ) -> dict:
        """기업 · 기업 지표와 특허·뉴스·논문 비교
        같은 기업·연도별 지표에 고유 출원 수, 기업명 등장 기사 제목 수, 소속이 확인된 논문 수를 연결합니다."""
        fields = {"재무": FINANCE, "기술": TECH, "연구개발비": ["rnd"]}[focus]
        return await execute(
            {
                "op": "business",
                "names": names,
                "years": [year_from, year_to],
                "metrics": ["size", *fields, *LINKS],
            }
        )

    @mcp.tool()
    async def get_group_patent_filings(group: str, year_from: int, year_to: int) -> dict:
        """특허 · 기업집단별 출원 수
        공시 집단명으로 연결된 계열사의 출원번호를 합산합니다. 같은 출원은 한 번만 셉니다."""
        return await execute({"op": "group_filings", "group": group, "years": [year_from, year_to]})

    @mcp.tool()
    async def get_related_papers(applicate_number: str, limit: int = 5) -> dict:
        """논문 · 특허 연관 논문 후보
        출원번호와 연결한 기존 검색 후보와 점수를 표시합니다. 인용 관계는 별도로 확인해야 합니다."""
        return await execute({"op": "related", "number": applicate_number.strip(), "limit": limit})

    @mcp.tool()
    async def search_company(company_name: str) -> dict:
        """기업 · 기업 찾기
        기업명이나 종목코드로 등록 업종과 사업을 확인합니다. 출원인 별칭도 대조합니다."""
        return await execute(companies(company_name))

    @mcp.tool()
    async def list_sector_companies(sector: str) -> dict:
        """기업 · 업종별 기업 목록
        등록 업종명에 입력한 단어가 들어 있는 기업을 찾습니다."""
        return await execute({"op": "companies", "sector": sector})

    @mcp.tool()
    async def find_peer_companies(company_name: str, limit: int = 5) -> dict:
        """기업 · 유사 기업 찾기
        기준 기업을 제외하고 사업과 제품 설명이 비슷한 기업을 찾습니다."""
        return await execute(companies(company_name), after("similar", domain="company", k=limit))

    @mcp.tool()
    async def count_patents_by_year(year_from: int, year_to: int) -> dict:
        """특허 · 수록 기업·집단 출원 집계
        기업 명부와 공시 집단의 고유 출원번호를 연도별로 셉니다. 집계 범위는 수록 기간을 따릅니다."""
        return await execute({"op": "patent_count", "years": [year_from, year_to]})

    @mcp.tool()
    async def compare_company_patent_filings(
        left: str, right: str, year_from: int, year_to: int
    ) -> dict:
        """특허 · 두 기업의 출원 수 차이
        두 기업의 출원 건수가 모두 확인된 연도의 절대 차이를 비교합니다."""
        return await execute(
            companies(left, right), after("filings", years=[year_from, year_to]), after("gap", 2)
        )

    @mcp.tool()
    async def rank_sector_patents(sector: str, year_from: int, year_to: int, limit: int = 5) -> dict:
        """특허 · 업종별 출원 기업 순위
        등록 업종에 속한 최대 60곳의 기간 합계를 비교합니다. 실적 미확인 기업이 있으면 순위를 보류합니다."""
        return await execute(
            {"op": "companies", "sector": sector},
            after("filings", years=[year_from, year_to]),
            after("stats", 2, by="company", key="count"),
            after("rank", 3, key="sum", k=limit),
        )

    @mcp.tool()
    async def aggregate_sector_patents(sector: str, year_from: int, year_to: int) -> dict:
        """특허 · 업종별 특허 출원 집계
        최대 60곳을 대상으로 같은 연도의 공동출원은 한 번만 셉니다. 출원인이 연결된 기업 기준입니다."""
        return await execute(
            {"op": "companies", "sector": sector}, after("unique_filings", years=[year_from, year_to])
        )

    @mcp.tool()
    async def compare_patent_peak_years(names: list[str], year_from: int, year_to: int) -> dict:
        """특허 · 합산 출원이 가장 많은 해
        기업별 연도 실적과 공동출원 중복을 제거한 고유 출원 합계를 확인하고 최대 연도를 찾습니다."""
        years = [year_from, year_to]
        return await execute(
            companies(*names),
            after("filings", years=years),
            after("unique_filings", years=years),
            after("rank", 3, key="count", k=1),
        )

    @mcp.tool()
    async def rank_corporate_patent_fields(
        company_name: str, year_from: int, year_to: int, limit: int = 5
    ) -> dict:
        """특허 · 기업별 IPC 기술분야 순위
        단일 법인의 특허를 IPC 앞 네 자리로 분류합니다. 여러 분야에 해당하는 특허는 각 분야에 포함됩니다."""
        return await execute(
            companies(company_name), after("ipc", years=[year_from, year_to], limit=limit)
        )

    @mcp.tool()
    async def search_company_patents(
        company_name: str, year_from: int, year_to: int, term: str = "", limit: int = 5
    ) -> dict:
        """특허 · 기업 특허 목록
        기업과 기간을 지정해 최근 출원 순으로 제목과 초록을 확인합니다. 제목 검색어는 선택입니다."""
        options = {"term": term.strip()} if term.strip() else {}
        return await execute(
            companies(company_name), after("patents", years=[year_from, year_to], limit=limit, **options)
        )

    @mcp.tool()
    async def search_patent_topics(term: str, limit: int = 10) -> dict:
        """특허 · 기술 주제별 특허 검색
        기업 지정 없이 수록 특허의 제목과 초록을 검색합니다."""
        return await execute({"op": "patents", "term": term, "limit": limit})

    @mcp.tool()
    async def get_patent(applicate_number: str) -> dict:
        """특허 · 특허 상세
        출원번호로 제목, 초록과 해결 수단 발췌를 확인합니다."""
        return await execute({"op": "patents", "number": applicate_number.strip(), "limit": 1})

    @mcp.tool()
    async def search_papers(
        query: str,
        year_from: int | None = None,
        year_to: int | None = None,
        limit: int = 10,
        field: Literal["all", "topic", "title", "keyword", "affiliation", "abstract"] = "all",
    ) -> dict:
        """논문 · 논문 검색
        제목·키워드·저자 소속·초록을 검색하고 일치한 항목을 표시합니다. 두 연도를 비우면 수록 기간 전체를 검색합니다."""
        if (year_from is None) != (year_to is None):
            raise ValueError("시작 연도와 종료 연도를 함께 입력하거나 모두 비워 주세요.")
        step = {"op": "papers", "term": query.strip(), "field": field, "limit": limit}
        if year_from is not None:
            step["years"] = [year_from, year_to]
        return await execute(step)

    @mcp.tool()
    async def rank_paper_companies(
        query: str,
        year_from: int | None = None,
        year_to: int | None = None,
        top_n: int = 1,
        recent_years: int | None = None,
        field: Literal["topic", "text", "title", "keyword", "abstract"] = "topic",
    ) -> dict:
        """논문 · 주제별 논문 소속 기업 순위
        저자 소속이 확인되는 회사를 논문별로 한 번씩 셉니다. 기간과 최근 연수를 모두 비우면 전 기간을 집계합니다."""
        if (year_from is None) != (year_to is None):
            raise ValueError("시작 연도와 종료 연도를 함께 지정하세요.")
        source = {"op": "paper_companies", "term": query.strip(), "field": field}
        if year_from is not None:
            source["years"] = [year_from, year_to]
        if recent_years is not None:
            source["recent_years"] = recent_years
        return await execute(source, after("rank", key="count", k=top_n))

    @mcp.tool()
    async def get_paper(cn: str) -> dict:
        """논문 · 논문 상세
        논문 식별자로 초록 발췌, 소속과 피인용 수를 확인합니다."""
        return await execute({"op": "papers", "cn": cn.strip(), "limit": 1})

    @mcp.tool()
    async def count_papers_by_year(year_from: int, year_to: int) -> dict:
        """논문 · 연도별 논문 수
        수록 논문의 고유 식별자를 발행 연도별로 셉니다."""
        return await execute({"op": "paper_count", "years": [year_from, year_to]})

    @mcp.tool()
    async def search_portal_news(
        term: str,
        year_from: int,
        year_to: int,
        field: Literal["title", "content", "all"] = "title",
        limit: int = 10,
    ) -> dict:
        """뉴스 · 뉴스 검색
        기업명이나 주제어로 제목·본문을 찾습니다. 종목코드는 필요하지 않습니다."""
        return await execute(
            {"op": "news", "term": term, "years": [year_from, year_to], "field": field, "limit": limit}
        )

    @mcp.tool()
    async def get_portal_news(url_md5: str) -> dict:
        """뉴스 · 기사 상세
        뉴스 검색 결과의 기사 ID로 원문 주소와 본문 발췌를 엽니다."""
        return await execute({"op": "news", "uid": url_md5.strip()})

    @mcp.tool()
    async def compare_company_news(names: list[str], year_from: int, year_to: int) -> dict:
        """뉴스 · 기업별 기사 수
        최대 5곳의 등록 기업명이 제목에 포함된 기사 수를 기업별로 집계합니다. 한 기사에 여러 기업이 포함될 수 있습니다."""
        return await execute(
            companies(*names), after("news_counts", years=[year_from, year_to], by="year")
        )

    @mcp.tool()
    async def search_similar(
        term: str, domain: Literal["company", "patent", "paper", "news"] = "company", limit: int = 5
    ) -> dict:
        """유사도 · 의미 유사도 검색
        BGE-M3로 기업 사업·제품 또는 문서 후보의 의미 유사도를 계산합니다."""
        return await asyncio.to_thread(
            respond, "", steps=[{"op": "similar", "domain": domain, "term": term, "k": limit}]
        )

    @mcp.tool()
    async def company_filings(names: list[str], year_from: int, year_to: int) -> dict:
        """특허 · 기업별 특허 추이
        기업명 또는 종목코드로 연도별 출원 건수와 전년 대비 증감을 계산합니다."""
        return await asyncio.to_thread(
            respond,
            "",
            steps=[
                {"op": "companies", "names": names},
                {"op": "filings", "from": 1, "years": [year_from, year_to]},
                {"op": "compare", "from": 2},
            ],
        )

    @mcp.tool()
    async def extract_news_values(
        term: str,
        measure: Literal["level", "change", "rate", "point"] = "level",
        year_from: int | None = None,
        year_to: int | None = None,
    ) -> dict:
        """뉴스 · 기사 속 지표 추이
        검색어 주변 수치와 관측 기간을 찾아 비교 기준이 같은 값을 기사 원문과 함께 표시합니다."""
        step = {"op": "news_values", "term": term, "measure": measure}
        if year_from is not None or year_to is not None:
            if year_from is None or year_to is None:
                raise ValueError("관측 기간의 시작 연도와 종료 연도를 모두 입력하세요.")
            step["years"] = [year_from, year_to]
        return await asyncio.to_thread(respond, term, steps=[step])

    @mcp.tool()
    async def news_series(
        term: str,
        year_from: int,
        year_to: int,
        by: Literal["year", "month"] = "month",
        month_from: int | None = None,
        month_to: int | None = None,
    ) -> dict:
        """뉴스 · 기사 건수 추이
        제목에서 검색어가 확인된 기사를 월별 또는 연도별로 집계하고 증감률을 계산합니다."""
        source = {"op": "news_counts", "term": term, "by": by, "years": [year_from, year_to]}
        if month_from is not None or month_to is not None:
            if year_from != year_to or by != "month" or month_from is None or month_to is None:
                raise ValueError("월 범위는 같은 해에 시작월과 종료월을 함께 지정하세요.")
            source["months"] = [month_from, month_to]
        return await asyncio.to_thread(respond, "", steps=[source, {"op": "compare", "from": 1}])
