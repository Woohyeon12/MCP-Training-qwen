import re

PROFILE = ["size", "sector", "market", "business", "established", "listed"]

FINANCE = ["sales", "op_profit", "net_profit", "rnd"]

TECH = ["employees", "tech_staff", "tech_ratio", "institute", "venture", "innobiz"]

LINKS = ["patent_total", "news_total", "paper_total"]

STATEMENT = {*FINANCE, "liabilities", "equity", "margin"}

TERMS = {
    "size": r"기업규모|회사규모|규모코드|대기업|중소기업|중견기업|기업크기|회사크기",
    "sales": r"매출",
    "op_profit": r"영업(?:이익(?!률)|손익|손실)",
    "margin": r"영업이익률",
    "net_profit": r"순이익|순손익|순손실",
    "rnd": r"연구개발비|연구비|r&d(?:비|투자)",
    "liabilities": r"(?:총부채|부채총계)",
    "equity": r"자본총계|자기자본",
    "current_assets": r"유동자산",
    "current_debt": r"유동부채",
    "employees": r"(?<!평균)(?:종업원|전체인원|직원수|직원규모|임직원|직원인원)",
    "avg_staff": r"평균직원|평균인원",
    "tech_staff": r"기술(?:직|인력|인원|인재)",
    "tech_ratio": r"기술(?:직|인력|인원).{0,4}(?:비율|비중)",
    "institute": r"부설연구소|연구소유무",
    "venture": r"벤처인증",
    "innobiz": r"이노비즈|innobiz",
    "designs": r"디자인등록",
    "developments": r"기술개발(?:실적|건수)",
    "transfers": r"기술상용화",
    "products": r"제품상용화",
}

DOCS = {"papers": "논문", "news": "뉴스|기사", "patents": "특허|출원"}


def compact(s):
    return re.sub(r"\s+", "", s.casefold())
