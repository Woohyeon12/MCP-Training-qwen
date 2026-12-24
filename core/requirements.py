"""Output requirements for a topic leaderboard. The model supplies the topic and requested filters."""

import re

from settings import EXECUTION
from settings import prompt as load_prompt

DEFAULT_RECENT_YEARS = EXECUTION["recent_years"]
RANKING_GUIDE = "\n" + load_prompt("requirements/ranking_guide").replace(
    "$RECENT_YEARS", str(DEFAULT_RECENT_YEARS)
)
YEAR = r"((?:19|20)\d{2})"
NEWS_INTERVAL = rf"(?<!\d){YEAR}(?:\s*년?\s*(?:[~〜～–—-]|부터)\s*{YEAR})?"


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


def check_paper_ranking(question, steps):
    """Validate the model's window and links without constructing a replacement plan."""
    if not ranked_papers(question):
        return
    sources = {i: s for i, s in enumerate(steps, 1) if s["op"] == "paper_companies"}
    if not sources:
        raise ValueError("논문을 많이 발표한 기업은 paper_companies로 전체 소속을 집계하세요.")
    paper, *news = re.split(r"뉴스|기사|보도", question, maxsplit=1)
    if news:
        interval = re.search(NEWS_INTERVAL + r"\s*(?:년도?|년까지)?\s*$", paper)
        if interval:
            paper = paper[: interval.start()]
        else:
            interval = re.match(r"(?:는|를|의)?\s*" + NEWS_INTERVAL + r"\s*년", news[0])
    paper = "".join(paper.split()).casefold()
    window = re.search(r"(?:최신|최근)(\d+)(년|편|건)", paper)
    for source in sources.values():
        term = "".join(source.get("term", "").split()).casefold()
        if not term or term not in paper:
            raise ValueError("paper_companies의 주제어는 질문의 논문 조건에서 가져오세요.")
        if window:
            key = "recent_years" if window[2] == "년" else "latest"
            if source.get(key) != int(window[1]):
                raise ValueError(f"논문 집계에는 {key}={window[1]} 조건이 필요합니다.")
        elif years := re.findall(r"(?:19|20)\d{2}", paper):
            if source.get("years") != [int(years[0]), int(years[-1])]:
                raise ValueError("논문 발행 기간과 후속 기사 기간을 구분하세요.")
    ranks = {
        i
        for i, s in enumerate(steps, 1)
        if s["op"] == "rank" and s["from"] in sources and s.get("key", "count") == "count"
    }
    if not ranks:
        raise ValueError("논문 집계 결과에서 rank key=count로 기업을 선정하세요.")
    if not news:
        return
    linked = [s for s in steps if s["op"] in ("news", "news_counts") and s.get("from") in ranks]
    if not linked:
        raise ValueError("선정된 기업의 뉴스는 from에 기업 순위 단계 번호를 연결하세요.")
    if interval:
        years = [int(interval[1]), int(interval[2] or interval[1])]
        if any(s.get("years") != years for s in linked):
            raise ValueError(f"선정된 기업의 뉴스에 요청한 기간 years={years}를 적용하세요.")
