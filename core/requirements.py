"""Output requirements for a topic leaderboard. The model supplies the topic and requested filters."""

import re

from settings import EXECUTION
from settings import prompt as load_prompt

DEFAULT_RECENT_YEARS = EXECUTION["recent_years"]
RANKING_GUIDE = "\n" + load_prompt("requirements/ranking_guide").replace(
    "$RECENT_YEARS", str(DEFAULT_RECENT_YEARS)
)


def ranked_papers(question):
    """Recognize an output relationship, not specific entities. Do not invert a news-first question."""
    q = re.sub(r"\s+", "", question)
    topic = q.find("논문")
    article = re.search("뉴스|기사|보도", q)
    segment = q[: article.start()] if article else q
    if topic < 0 or topic >= len(segment):
        return False
    return bool(
        re.search("회사|기업|법인|업체", segment)
        and re.search(
            "가장많|제일많|최다|많이쓴|많이쓰|많이발표|많이낸|상위|순위|편수순|건수순|1위", segment
        )
    )


def _scope(question, source):
    """Use only the paper time window, leaving downstream article conditions separate."""
    q = re.sub(r"\s+", "", question)
    window = re.search(r"(?:최신|최근)(\d+)(년|편|건)", q)
    if window:
        return {"recent_years" if window[2] == "년" else "latest": int(window[1])}
    years = re.findall(r"(?<!\d)((?:19|20)\d\d)(?!\d)", q)
    if years:
        if "years" in source:
            return {"years": source["years"]}
        if len(years) <= 2:
            return {"years": [int(years[0]), int(years[-1])]}
        raise ValueError("논문 발행 연도를 한 구간으로 지정하세요.")
    if "최신" in q or "최근" in q:
        return {"recent_years": DEFAULT_RECENT_YEARS}
    return {}


def ensure_paper_outputs(steps, question):
    """Repair a single-topic route, preserving explicit conditions. Unhandled branches must be replanned."""
    if (
        not ranked_papers(question)
        or not steps
        or not all(isinstance(s, dict) and isinstance(s.get("op"), str) for s in steps)
    ):
        return
    if steps[0]["op"] == "clarify":
        return
    sources = [s for s in steps if s["op"] in ("papers", "paper_companies")]
    if len(sources) != 1 or any(
        s["op"] not in {"papers", "paper_companies", "stats", "rank", "news", "summary"} for s in steps
    ):
        raise ValueError(
            "논문 주제는 paper_companies로 조회하고 rank로 기업을 선정하세요. 별도 조건은 보존하세요."
        )
    source = sources[0]
    term = source.get("term")
    if (
        not isinstance(term, str)
        or not term.strip()
        or re.sub(r"\s+", "", term).casefold() not in re.sub(r"\s+", "", question).casefold()
    ):
        raise ValueError("paper_companies의 term은 질문에 있는 주제어여야 합니다.")
    # A news-only date next to the article noun must not become the publication date.
    article = re.search(r"뉴스|기사|보도", question)
    paper = question[: article.start()] if article else question
    dated_news = (
        re.search(r"((?:19|20)\d{2}(?:년)?(?:\s*[~\-–]\s*\d{4}년?)?)\s*$", paper) if article else None
    )
    if dated_news:
        paper = paper[: dated_news.start()]
    scope = _scope(paper, source)
    field = "topic"
    if re.search("제목|키워드|초록|본문", paper):
        field = source.get("field", "text" if "초록" in paper else "topic")
        if field == "all":
            field = "text"
    first = dict(op="paper_companies", term=term.strip(), field=field, **scope)
    rank = next((s for s in steps if s["op"] == "rank"), {})
    k = rank.get("k", 1) if re.search("상위|순위", paper) else 1
    top = re.search(r"상위\s*(\d+)", paper)
    if top:
        k = int(top[1])
    plan = [first, {"op": "rank", "from": 1, "key": "count", "k": k}]
    if article:
        news = next((s for s in steps if s["op"] == "news"), {})
        tail = question[article.start() :]
        if re.search(r"추이|증감|집계|건수|기사\s*수|뉴스\s*수", tail):
            raise ValueError("기업별 기사 목록과 기간별 건수 집계를 분리해 주세요.")
        read = {"op": "news", "from": 2}
        article_limit = re.search(r"(\d+)\s*(건|개|편)", tail)
        if article_limit:
            read["limit"] = int(article_limit[1])
        if dated_news:
            years = re.findall(r"\d{4}", dated_news[1])
            read["years"] = [int(years[0]), int(years[-1])]
        elif re.search(r"\d{4}|년|월", tail):
            read.update({k: news[k] for k in ("years", "months") if k in news})
        if re.search("제목에만|제목만|제목에서", tail):
            read["field"] = "title"
        elif re.search("본문에만|본문만|본문에서", tail):
            read["field"] = "content"
        plan.append(read)
        if re.search("요약|정리|간추|핵심|설명", tail):
            plan.append({"op": "summary", "from": 3, "target": "articles"})
    steps[:] = plan
