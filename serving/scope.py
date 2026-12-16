"""Extract explicit user constraints. No domain dictionaries or data-dependent defaults."""

import re
from dataclasses import dataclass

YEAR = r"(?<!\d)((?:19|20)\d{2})(?!\d)"
NUMBERS = dict(zip(["한", "두", "세", "네", "다섯", "여섯", "일곱", "여덟", "아홉", "열"], range(1, 11)))
N = r"(?<!\d)(\d{1,3}|" + "|".join(NUMBERS) + r")"
DOC = r"(?:뉴스|기사|논문|특허)"
DOMAINS = {"논문": "papers", "특허": "patents", "기사": "news", "뉴스": "news"}
UNBOUNDED = re.compile(
    r"(뉴스|기사|논문|특허)(?:은|는|만|의|에\s*대해서는)?\s*"
    r"(?:(?:연도|기간)(?:는|을|를)?\s*제한(?:하지\s*말|하지\s*않|을?\s*없)|"
    r"(?:전체|전)\s*(?:기간|연도)(?:에|에서|으로|로|\s|$))"
)
COUNT = re.compile(
    r"(?:(?<!\d)(\d{1,3})|(?<![가-힣A-Za-z])("
    + "|".join(NUMBERS)
    + r"))\s*(?:개|편|건|곳|위|기사)(?!\s*(?:이상|초과|이하|미만))"
)
QUOTED = r"""[‘'“"]([^‘’'“”"]+)[’'”"]"""
FIELD = r"(?:제목|본문|초록|키워드)"
TOKEN = r"([가-힣a-zA-Z0-9·+.-]+?)"


def amount(match, default=None):
    if not match:
        return default
    v = match[1] or match[2]
    return int(v) if v.isdecimal() else NUMBERS[v]


def period(text):
    years = [int(y) for y in re.findall(YEAR, text)]
    if not years:
        return {}
    if len(years) == 1:
        return {"years": years * 2}
    result = {"years": [min(years), max(years)]}
    if re.search(r"년\s*(?:과|및|,|하고|또는|이랑)\s*\d{4}", text) and not re.search(
        r"부터|[~〜～]", text
    ):
        result["year_set"] = sorted(set(years))
    return result


def calendar(text):
    """Select actual calendar buckets, including a year boundary in a monthly interval."""
    out = period(text)
    bounds = re.findall(YEAR + r"년\s*(\d{1,2})월", text)
    if len(bounds) == 2 and bounds[0][0] != bounds[1][0]:
        out["window"] = [f"{y}-{int(m):02}" for y, m in bounds]
    elif q := re.search(r"([1-4])\s*분기", text):
        out["months"] = [int(q[1]) * 3 - 2, int(q[1]) * 3]
    elif "상반기" in text or "하반기" in text:
        out["months"] = [1, 6] if "상반기" in text else [7, 12]
    elif m := re.search(r"(?<!\d)(\d{1,2})\s*월?\s*(?:[~〜～–-]|부터)\s*(\d{1,2})월", text):
        out["months"] = list(map(int, m.groups()))
    elif m := re.search(r"(?<!\d)(\d{1,2})\s*월", text):
        out["months"] = [int(m[1])] * 2
    if "years" in out and out["years"][0] != out["years"][1]:
        out.pop("months", None)
    return out


def branches(text):
    """Bind independent year and size modifiers to document clauses, leaving common modifiers shared."""
    expressions = re.split(r"[,，;]|(?<=건)이랑\s+|(?<=건)과\s+|(?<=편)과\s+|(?<=건)하고\s+", text)
    out = {}
    for part in expressions:
        domains = {DOMAINS[k] for k in re.findall(DOC, part)}
        if len(domains) == 1:
            out[next(iter(domains))] = part
    return out if len(out) > 1 else {}


def news_predicates(text):
    """Bind AND, OR, NOT to a single article before counting distinct articles."""
    prefix = r"(?:제목|본문)(?:에만|에서|에)\s*"
    both = re.search(
        prefix + TOKEN + r"(?:와|과|및)\s+" + TOKEN + r"(?:이|가|를|을)?\s*(?:둘\s*다|모두|동시)", text
    )
    either = re.search(prefix + TOKEN + r"(?:이?나|또는)\s+" + TOKEN + r"\s*(?:중|가운데)\s*하나", text)
    diff = re.search(
        prefix
        + TOKEN
        + r"(?:이|가|은|는)\s*(?:있|들어|나오|포함)\S*\s+"
        + TOKEN
        + r"(?:은|는|이|가)\s*(?:없|빠|제외|들어가지)",
        text,
    )
    if both or either:
        a, b = (both or either).groups()
        return {"term": a, "also": [b], "logic": "and" if both else "or"}
    if diff:
        return {"term": diff[1], "exclude": [diff[2]]}
    return {}


def search_field(text, domain):
    if domain == "news":
        if re.search("제목.{0,8}본문|본문.{0,8}제목", text) and not re.search(
            "제목.{0,12}제외|본문.{0,12}제외", text
        ):
            return "all"
        if re.search(r"본문(?:에|만|으?로|에서)", text) or re.search("제목.{0,12}제외", text):
            return "content"
        if "제목" in text:
            return "title"
    elif domain == "papers":
        if "소속" in text:
            return "affiliation"
        if re.search(r"초록에", text) and "제목" not in text:
            return "abstract"
        if re.search(r"(?:제목|키워드)에", text):
            return "topic"
        if "관련" in text:
            return "all"
    elif domain == "patents":
        if re.search("제목에만|초록.{0,9}빼", text):
            return "title"
        if "초록에" in text:
            return "all" if "제목" in text else "abstract"


def rank_size(text):
    point = re.search(r"(?:상위|하위|최다|최소|큰\s*해|작은\s*해)\s*" + N, text)
    if point:
        return amount(point)
    if re.search(
        r"(?:가장|제일)\s*(?:많|적|크|큰|작|높|낮|줄|늘)|공동\s*꼴찌|최다|최소|최대|최저|최고", text
    ):
        return 1


def threshold(text):
    m = re.search(
        r"(?<![\d.])(\d+|"
        + "|".join(NUMBERS)
        + r")\s*(?:건|개|편)(?:을|를)?\s*(이상|초과|넘|이하|미만)",
        text,
    )
    if m:
        return {
            "key": "count",
            "cmp": {"이상": "ge", "초과": "gt", "넘": "gt", "이하": "le", "미만": "lt"}[m[2]],
            "value": amount(m),
        }


@dataclass
class Intent:
    question: str

    def __post_init__(self):
        # A thousands separator is neither a clause boundary nor a request for 000 rows.
        s = re.sub(r"(?<=\d),(?=\d{3}(?:,\d{3})*(?!\d)\s*(?:건|편|개))", "", self.question)

        def has(p):
            return bool(re.search(p, s))

        self.interval = calendar(s)
        self.clauses = branches(s)
        self.unbounded = {DOMAINS[m[1]] for m in UNBOUNDED.finditer(s)}
        self.month = (
            has(
                r"월별|월평균|각\s*달|전월|직전\s*달|[은는한인던을든난]?\s*달(?:에|을|만|과|이|은|도|\s|$)|월\s*\d+건"
            )
            or "months" in self.interval
            or "window" in self.interval
        )
        self.rank = rank_size(s)
        self.low = has("제일\\s*적|가장\\s*(?:적|낮|작)|꼴찌|최저|최소|하위|줄어|감소량")
        self.change = has(r"전년|전월|직전\s*(?:달|해)|증감|증가한\s*기간|늘어난\s*달|줄어든\s*달")
        self.gap = has("차이|격차") and has("출원|특허") and not has("차이점")
        self.cumulative = self.gap and has("총합|누적|합계.{0,6}차이")
        self.join = has("붙여|같은\\s*(?:달|해|연도)|한\\s*표로|결합|조인") and not has("각각.*따로")
        self.narrative = has("요약|공통점|차이점|한\\s*문장|설명|인사이트|제안|서술|간추려")
        # Distinguish a request for advice from a request to report an existing strategy.
        compact = re.sub(r"\s+", "", s)
        self.strategy = bool(
            re.search(r"사업|제품|시장진입|경영|성장전략", compact)
            and re.search(
                r"어떻게(?:해야|하면좋|할까|하는게|하는것이)|(?:전략|방향|방안|아이디어|대안)(?:을|를)?(?:추천|제안|조언|도출)|무엇을해야|어떤사업을(?:해야|하면)",
                compact,
            )
            and not re.search(
                r"논문|특허|출원|비교|요약만|제안하지|제안없이|조언없이|일반론|조회없이|뉴스없이",
                compact,
            )
        )
        self.narrative = self.narrative or self.strategy
        self.annual_share = has("비중|점유율|차지.{0,5}비율")
        self.stat = has("평균|표준편차|중앙값|피인용.{0,6}(?:합계|총합)")
        self.cap = amount(COUNT.search(s))
        self.terms = news_predicates(s)
        self.limit_filter = threshold(s)
        self.quoted = re.findall(QUOTED, s)
        self.live = has("실시간|현재가|지금 이 시각") and not has("뉴스|기사|논문|특허")
        self.profile = bool(
            re.search(
                r"(?:뭐|뭘|무엇을?|어떤사업을?).{0,5}(?:하는|하는지)(?:기업|업체|회사|곳)|어떤(?:기업|회사|업체)인지|주요사업.{0,6}(?:설명|분석|요약)",
                re.sub(r"\s+", "", s),
            )
        )

    def scope(self, op):
        domain = "news" if op == "news_counts" else op
        if domain in self.unbounded:
            return {}
        part = self.clauses.get(domain, self.question)
        dates = calendar(part) or self.interval
        if domain != "news":
            dates = {k: v for k, v in dates.items() if k == "years"}
        return dates

    def size(self, op):
        if op in self.clauses:
            return amount(COUNT.search(self.clauses[op]))
        return self.cap
