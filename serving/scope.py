"""Extract explicit user constraints. No domain dictionaries or data-dependent defaults."""

import re
from dataclasses import dataclass

YEAR = r"(?<!\d)((?:19|20)\d{2})(?!\d)"
NUMBERS = dict(zip("한 두 세 네 다섯 여섯 일곱 여덟 아홉 열".split(), range(1, 11)))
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


def comparison_windows(text):
    """Preserve each comparison operand. A reference year need not be an operand."""
    years = [int(y) for y in re.findall(YEAR, text)]
    if not years or not re.search(r"비교|대비|차이|앞\s*뒤|전후|어느\s*(?:해|연도)", text):
        return ()
    if len(years) == 1 and re.search(r"앞\s*뒤|전\s*후|전년.{0,8}(?:다음\s*해|이듬해|후년)", text):
        y = years[0]
        return ((y - 1, y - 1), (y + 1, y + 1))
    if re.search(r"\d+월|분기", text):
        return ()
    parts = re.findall(YEAR + r"\s*(?:년(?:도)?)?\s*(?:(?:[~〜～–—-]|부터)\s*" + YEAR + r")?", text)
    windows = tuple(dict.fromkeys((int(a), int(b or a)) for a, b in parts))
    if len(windows) < 2 or any(lo > hi for lo, hi in windows):
        return ()
    return windows


def period(text):
    groups = comparison_windows(text)
    if groups:
        members = sorted({y for a, b in groups for y in range(a, b + 1)})
        result = {"years": [members[0], members[-1]]}
        if len(members) < members[-1] - members[0] + 1:
            result["year_set"] = members
        return result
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
    expressions = re.split(
        r"[,，;]|(?<=건)이랑\s+|(?<=건)과\s+|(?<=편)과\s+|(?<=건)하고\s+"
        + rf"|(?<={DOC})\s*(?:와|과|및|하고|이랑)\s*(?=(?:19|20)\d{{2}}(?!\d))",
        text,
    )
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
        return dict(term=a, also=[b], logic="and" if both else "or")
    if diff:
        return dict(term=diff[1], exclude=[diff[2]])
    return {}


def document_total(text):
    """Recognise a single search total, without swallowing a second requested output."""
    q = re.sub(r"\s+", "", text).rstrip("?.!？")
    if re.search(
        r"요약|목록|분석|비교|인용|통계|추이|순위|이상|이하|증감|추세|설명|제안|가장|최다|어느|누가|각각"
        r"|그중|이전|앞서|방금|특허|출원|매출|[0-9]+(?:편|건)|별(?:로|논문|기사|뉴스)",
        q,
    ):
        return
    if re.search(
        r"(?:기간|년도|연도|연|분기|월|일|기업|회사|기관|업체|저자|업종|분야|키워드|연구자)별|매년|매월",
        q,
    ):
        return
    if re.fullmatch(
        r"(?:(?:19|20)\d{2}년?(?:[~∼–-](?:19|20)\d{2}년?)?)?(?:(?:수록|전체|총|기간내|발행된))*(?:논문|뉴스|기사)(?:총|전체)?[편건개]?수(?:만|알려줘|보여줘)?",
        q,
    ):
        return
    if re.search(r"\d+위기업|(?:중|에서).{0,12}(?:최대|최소|가장)", q):
        return
    if len(re.findall("논문|뉴스|기사", q)) != 1:
        return
    match = re.search(
        r"(논문|뉴스|기사)[이가은는의]?(?:총|전체|모두)?(?:몇[건편개]|[건개편]?수)"
        r"[만가는를은이]?(?:얼마|몇[건편개])?(?:야|지|죠|인지|이지|인가|될까|예요|이에요)?"
        r"(?:알려|보여|궁금해|확인해?)?(?:줘|주세요|요)?$",
        q,
    )
    if (
        match
        and match.start()
        and q[: match.start()] not in {"전체", "총", "수록", "전체수록", "관련", "그", "이", "해당"}
    ):
        return "papers" if match[1] == "논문" else "news"


def comparison_total(text):
    """Multi-subject totals use the same fields as the corresponding single search."""
    q = re.sub(r"\s+", "", re.sub(QUOTED, "검색어", text))
    if not re.search("비교|차이|대조", q) or re.search(
        r"요약|내용|추이|기간별|연도별|년도별|월별|분기|통계|증감|피인용|순위|매출|특허|언급량|"
        r"이상|미만|상위|하위|이전|방금|앞서|보도량|실패|오류|어느해|기간대비|회사별|기업별|[0-9]월",
        q,
    ):
        return None
    domains = {DOMAINS[word] for word in re.findall(DOC, q)}
    if len(domains) != 1 or len(re.findall(YEAR, q)) > 1:
        return None
    if re.search(DOC + r"(?:의)?(?:전체|총)?(?:편수|건수|개수|수(?!집|록|정))", q):
        return next(iter(domains))


def compare_documents(text):
    """An unqualified document comparison is about the material, not a time series."""
    q = re.sub(QUOTED, "", text)
    if not re.search(DOC, q) or not re.search(
        r"비교|차이|다른\s*(?:게|거|점|건|부분)|다르|달라|대조|공통점", q
    ):
        return False
    # A requested sample size (e.g. three papers each) is not a count metric.
    measures = (
        DOC + r"\s*(?:의\s*)?(?:발행|게재|출원|등록|보도)?\s*(?:[편건개]?수(?!집|록|정)|몇\s*[건편개])"
        r"|건수|개수|편수|집계|합계|통계|출원|인용|언급량|빈도|비중|증가|감소|증감|격차|순위|추이|추세|어디가\s*더\s*많"
    )
    return not re.search(measures, q)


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
        # A topic can be covered in the article without appearing in its headline.
        if re.search(r"(?:관련(?:된|한)?|관한|대한)\s*(?:뉴스|기사|보도)", text):
            return "all"
    elif domain == "papers":
        if "소속" in text:
            return "affiliation"
        if re.search(r"초록에", text) and "제목" not in text:
            return "abstract"
        if re.search(r"주제(?:로|인|어로)|제목\s*·?\s*키워드", text):
            return "topic"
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
    point = re.search(
        r"(?:큰|작은|많은|적은|높은|낮은)\s*(?:기업|업체|기관|회사)\s*" + N + r"\s*(?:곳|개|개사)", text
    )
    if point:
        return amount(point)
    if re.search(
        r"(?:중|에서).{0,18}더\s*(?:큰|작은|많은|적은|높은|낮은)\s*(?:곳|기업|업체|기관|회사)", text
    ):
        return 1
    if re.search(
        r"(?:가장|제일)\s*(?:많|적|크|큰|작|높|낮|줄|늘)|공동\s*꼴찌|최다|최소|최대|최저|최고", text
    ):
        return 1


def threshold(text):
    m = re.search(
        r"(?<![\d.])(\d+|"
        + "|".join(NUMBERS)
        + r")\s*([십백천만억]?)\s*(?:건|개|편)(?:을|를)?\s*(이상|초과|넘|이하|미만)",
        text,
    )
    if m:
        comparison = {"이상": "ge", "초과": "gt", "넘": "gt", "이하": "le", "미만": "lt"}[m[3]]
        multiplier = {"": 1, "십": 10, "백": 100, "천": 1000, "만": 10000, "억": 100000000}[m[2]]
        if re.match(
            r"(?:인|의)?\s*(?:해|연도|기간|항목|기업|기관|회사|경우)?(?:는|은|을|를|만)?\s*(?:빼|제외|거르|삭제)",
            text[m.end() :],
        ):
            comparison = {"lt": "ge", "le": "gt", "gt": "le", "ge": "lt"}[comparison]
        return dict(key="count", cmp=comparison, value=amount(m) * multiplier)


@dataclass
class Intent:
    question: str

    def __post_init__(self):
        # A thousands separator is neither a clause boundary nor a request for 000 rows.
        s = re.sub(r"(?<=\d),(?=\d{3}(?:,\d{3})*(?!\d)\s*(?:건|편|개))", "", self.question)

        def has(p):
            return bool(re.search(p, s))

        self.interval = calendar(s)
        self.windows = comparison_windows(s)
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
        self.low = has(r"(?:제일|가장|더)\s*(?:적|낮|작)|꼴찌|최저|최소|하위|줄어|감소량")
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
        self.content_compare = has(
            r"(?:내용|논점|쟁점|주제|본문|초록).{0,14}(?:비교|어떻게\s*다|차이)|비교.{0,12}(?:내용|논점|본문|초록)"
        ) or compare_documents(s)
        self.narrative = self.narrative or self.content_compare
        self.annual_share = has("비중|점유율|차지.{0,5}비율")
        self.stat = has("평균|표준편차|중앙값|피인용.{0,6}(?:합계|총합)")
        self.paper_sample = bool(
            re.search(
                r"표시(?:된|한)|화면|반환(?:된|한)|목록에\s*있는|표본|(?:최근|최신|상위|앞|하위)\s*"
                + N
                + r"\s*편|"
                + N
                + r"\s*편만",
                self.clauses.get("papers", s),
            )
        )
        self.group_filings = has("출원|특허") and has(r"(?:그룹|기업집단|계열사)\s*(?:전체|합산)")
        self.cap = amount(COUNT.search(s))
        self.terms = news_predicates(s)
        self.limit_filter = threshold(s)
        self.quoted = re.findall(QUOTED, s)
        self.latest = has(r"최근|최신|가장\s*새로운")
        self.registry = has(
            r"등록(?:된)?\s*(?:기업|회사|업체)|무슨\s*업종|주요\s*제품|뭘\s*만드|영위하는\s*사업|업종.{0,12}몇\s*(?:곳|개)"
        )
        self.linked_paper = has(
            r"특허.{0,70}?(?:그|해당|이|위)\s*특허.{0,12}(?:유사|연결|연관).{0,12}논문"
        )
        self.by_article = has(r"사건별|기사별|건별|한\s*줄씩|한\s*문장씩")
        requested = re.search(
            r"(?:주제|과제|아이디어|활용법|방안|가설|후보|방법|제안)\s*(?:를|을)?\s*"
            + N
            + r"\s*(?:가지|개|건)",
            s,
        )
        self.suggestions = (
            amount(requested, 1) if has(r"제안|추천") and not has(r"제안하지|추천하지|제안서") else 0
        )
        self.citation_rank = (
            has("논문") and has("피?인용") and has(r"가장\s*많|최다|순위|상위|많이\s*받")
        )
        self.similar_firm = has(r"(?:비슷|유사).{0,8}(?:업체|기업|회사)")
        self.table_requested = has(r"한\s*표|표\s*하나|표로|표\s*형태")
        self.single_window = not (
            self.windows or "year_set" in self.interval or self.clauses or self.unbounded
        )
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
        if self.open_bound(domain):
            dates = {k: v for k, v in dates.items() if k != "years"}
        if domain != "news":
            dates = {k: v for k, v in dates.items() if k == "years"}
        return dates

    def open_bound(self, domain):
        """Return the fixed endpoint of a one-sided document request."""
        part = self.clauses.get(domain, self.question)
        if domain in self.unbounded or len(re.findall(YEAR, part)) != 1:
            return None
        match = re.search(YEAR + r"\s*년(?:도)?\s*(이후|이전|부터|까지)", part)
        if match:
            return (0 if match[2] in ("이후", "부터") else 1), int(match[1])

    def size(self, op):
        if op in self.clauses:
            return amount(COUNT.search(self.clauses[op]))
        return self.cap
