"""Extract an evidence request, not a speculative chain of tool calls."""

from dataclasses import dataclass, replace
from live_plan import value_request
import json
import re
from live_scope import DOC, DOMAINS, Intent, document_total
from live_query import normal

LABEL = {"news": "뉴스", "papers": "논문", "patents": "특허"}
PLAN = """질문에서 반드시 확인할 원문 자료의 조건만 JSON으로 작성한다. 도구 호출과 결론은 쓰지 않는다.
{"mode":"review","sources":["news"],"entities":[["질문의 기업 표기","정식 기업명"]],"terms":["원문 핵심어"],"link":false}
sources는 질문에 나온 자료 종류를 순서대로 news(기사), papers(논문), patents(특허) 중 고른다.
entities는 언급된 회사마다 한 쌍이다. 약칭은 정식명으로 풀되 불확실하면 원문 그대로 둔다. 업종·제품·기술명은 회사가 아니다.
terms는 한 문서에서 동시에 확인할 검색 명사들을 원문 그대로 분리한 배열이다. 기업명, 기간, 동사, 조사, 관련, 최신, 문서 종류, 단위, 집계·요약·검색 명령어를 넣지 않는다. 해당 사항이 없으면 빈 배열.
mode는 문서 내용 비교·요약·종합은 review, 자료에서 두 대상의 거래·공급 등 관계를 확인하면 relation, 다른 통계·기능·후속 요청이나 단순 목록은 standard.
문서의 수·추이·인용 지표를 따로 지정하지 않은 비교는 원문 내용 비교(review)다. 기업이 여러 곳이어도 자료 종류는 질문에서 언급한 것만 쓴다.
뒤의 기업에서 자료명이 생략돼도 같은 문서 종류를 비교한다. 모든 비교 기업을 entities에 따로 넣고 비교, 다른 점, 다루는 내용은 검색어에서 뺀다.
앞 자료의 주제나 기술을 추출해 다음 자료를 찾아야 할 때만 link=true. 단순 병렬 조회·비교는 false. 기준 연도와 기간 계산은 서버가 처리한다.
자료를 조회해 요약하면 반드시 review다. 원문 비교를 보고서로 요청해도 자료 종류와 대상은 유지한다.
회사명은 entities에만, 기간·자료 유형·보고서 등 출력 형식과 작업 지시는 terms에 넣지 않는다.
예시 (가상 명칭이며 응답에는 현재 질문의 정보만 사용)
2015~2016년과 2017~2018년 풍력 기사 수와 기사 내용 비교
{"mode":"review","sources":["news"],"entities":[],"terms":["풍력"],"link":false}
의료 분야 특허 중 영상만 찾아서 정리
{"mode":"review","sources":["patents"],"entities":[],"terms":["의료","영상"],"link":false}
늘정, 가람산업 논문과 기사 보고 차이점은
{"mode":"review","sources":["papers","news"],"entities":[["늘정","늘봄정밀"],["가람산업","가람산업"]],"terms":[],"link":false}
늘봄정밀의 논문과 가람산업의 차이는?
{"mode":"review","sources":["papers"],"entities":[["늘봄정밀","늘봄정밀"],["가람산업","가람산업"]],"terms":[],"link":false}
가람산업 논문 조회 요약
{"mode":"review","sources":["papers"],"entities":[["가람산업","가람산업"]],"terms":[],"link":false}
가람산업의 보도에서 부품 납품 업체를 찾아줘 (보도=뉴스)
{"mode":"relation","sources":["news"],"entities":[["가람산업","가람산업"]],"terms":["부품","납품"],"link":false}
가람산업 특허 내용과 관련된 논문을 찾아서 요약
{"mode":"review","sources":["patents","papers"],"entities":[["가람산업","가람산업"]],"terms":[],"link":true}
검색어와 답변 요구사항을 분리한다. 기업의 문서 자체가 모집단인 경우 terms=[]다. 분석의 관점과 최종 산출물의 이름은 terms에 넣지 않는다.
현재 질문에 없는 기업이나 주제는 추가하지 않는다. JSON 객체만 반환한다."""


@dataclass(frozen=True)
class Brief:
    sources: tuple
    entities: tuple
    terms: tuple
    windows: tuple
    linked: bool
    relation: bool


def eligible(intent):
    """Leave explicit plans, plain totals, numeric analytics and follow-ups to the table planner."""
    q = intent.question
    if intent.by_article or intent.linked_paper or intent.citation_rank or value_request(q):
        return False
    if not re.search(DOC, q) or intent.live or intent.strategy or document_total(q):
        return False
    if re.search(
        r"(?:실패|오류|안\s*됐|안\s*되|안\s*나왔|못했).{0,18}(?:이유|원인|왜)|왜.{0,25}(?:실패|오류|안\s*됐|안\s*되|못했)",
        q,
    ):
        return False
    if (
        intent.rank
        or intent.stat
        or intent.limit_filter
        or intent.annual_share
        or intent.month
        or re.search(
            r"매출|재무|영업이익|순이익|업종별|기업별|회사별|출원\s*(?:수|건)|공동출원|기업규모|종목코드|사업자등록|유사도|피인용|요약\s*말고|제외|빼고|말고|없이|전월|분기|연도별|월별|첫\s*번째|이전\s*결과|방금|그중|앞서|그\s*회사|앞의",
            q,
        )
    ):
        return False
    return intent.narrative or bool(re.search(r"에서.{1,70}(?:기업|업체|기관|회사|관계|찾|연관)", q))


def parse(question, raw):
    obj = json.loads(re.sub(r"^\x60{3}(?:json)?\s*|\s*\x60{3}$", "", raw.strip()))
    if not isinstance(obj, dict):
        raise ValueError("검색 조건은 하나의 객체여야 합니다.")
    if obj.get("mode") == "standard":
        return None
    if obj.get("mode") not in ("review", "relation") or type(obj.get("link", False)) != bool:
        raise ValueError("자료 조사 유형을 확인하세요.")
    sources = tuple(dict.fromkeys(DOMAINS[k] for k in re.findall(DOC, question)))
    if set(sources) != set(obj.get("sources", [])) or not sources:
        raise ValueError("질문에 나온 원문 자료를 모두 포함하세요.")
    names = []
    for pair in obj.get("entities", []):
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or not all(isinstance(v, str) and 1 <= len(v.strip()) <= 70 for v in pair)
        ):
            raise ValueError("기업은 원문과 정식명 쌍으로 지정하세요.")
        raw_name, canonical = map(str.strip, pair)
        if not normal(raw_name) or normal(raw_name) not in normal(question):
            raise ValueError("회사별 첫 표기는 질문의 원문이어야 합니다.")
        if (raw_name, canonical) not in names:
            names.append((raw_name, canonical))
    terms = obj.get("terms", [])
    if not isinstance(terms, list) or not all(
        type(w) == str and 1 <= len(w.strip()) <= 80 and w.strip().casefold() in question.casefold()
        for w in terms
    ):
        raise ValueError("검색어는 질문에 실제로 나온 명사만 지정하세요.")
    # Search only content words. Quoted phrases, including operator words, remain literal.
    controls = (
        r"(?:\d{4}(?:년도?)?|"
        + DOC
        + r"|건수|개수|조회|검색|요약|비교|각각|최신|최근|관련|관련된|연도|연도별|분석|인사이트|내용|기업|회사|종합|기준|앞뒤년도|앞뒤|가장|보고서|리포트)"
    )
    terms = tuple(
        dict.fromkeys(
            w.strip()
            for w in terms
            if not any(normal(w) in map(normal, p) for p in names)
            and (w in Intent(question).quoted or not re.fullmatch(controls, w.strip()))
        )
    )
    if not names and not terms:
        raise ValueError("조회할 주제 또는 기업이 빠졌습니다.")
    if len(terms) > 6 or len(names) > 6:
        raise ValueError("비교 대상 또는 검색어가 너무 많습니다.")
    req = Intent(question)
    if len(req.clauses) > 1 and len({str(req.scope(s)) for s in sources}) > 1:
        return None  # Preserve independently scoped sources on the existing planner.
    windows = req.windows or (tuple(req.interval.get("years", ())),)
    linked = obj.get("link", False)
    if linked and len(sources) != 2:
        raise ValueError("연계 검색에는 두 가지 자료가 필요합니다.")
    if len(windows) * max(1, len(names)) * len(sources) > 10 or any(
        w and w[1] - w[0] > 7 for w in req.windows
    ):
        raise ValueError("자료별 비교 범위를 좁혀 주세요.")
    return Brief(sources, tuple(names), terms, windows, linked, obj["mode"] == "relation")


def content_terms(brief, question, generate, timing):
    """A second semantic pass can remove presentation instructions, never add a term."""
    if not brief or not brief.terms or brief.relation or brief.linked:
        return brief
    protected = set(Intent(question).quoted)
    candidates = [word for word in brief.terms if word not in protected]
    if not candidates or (not brief.entities and len(brief.terms) == 1):
        return brief
    guide = """사용자 질문 속 후보 구절을 역할별로 분류한다. 각 후보를 원래 순서대로 하나씩 분류한 JSON만 반환한다.
candidates 항목에 대해서만 filter 또는 output을 쓴다. subjects, 질문 원문, 자료 유형은 분류 개수에 넣지 않는다.\nfilter는 검색할 문서에 실제로 등장해야 하는 대상·사건·제품·기술 주제다.
output은 문서에서 도출할 판단이나 보고 항목, 내용의 중요도, 작성 방식, 근거 제시, 분량, 요청 건수, 서식이다.
기업이 이미 지정돼 있다면 그 회사의 자료 자체에서 내용을 도출할 수 있다. 불분명하면 filter로 남긴다."""
    guide += (
        f"\nroles 배열은 정확히 {len(candidates)}개다. 후보 순서를 고정하고 각 칸에 filter 또는 output 하나씩만 기입한다. "
        "결과 형식 " + json.dumps({"roles": ["<filter 또는 output>"] * len(candidates)}, ensure_ascii=False)
    )
    payload = {"question": question, "subjects": [a for a, _ in brief.entities], "candidates": candidates}
    timing["router_calls"] += 1
    raw = generate(
        [
            {"role": "system", "content": guide},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        140,
    )
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        obj = None
    roles = obj.get("roles") if isinstance(obj, dict) else None
    if (
        not isinstance(roles, list)
        or len(roles) != len(candidates)
        or any(x not in ("filter", "output") for x in roles)
    ):
        # A malformed classification is not permission to drop a condition. The standard
        # planner receives the full original request and must pass its own schema checks.
        timing["plan_retry"] = "검색어 역할 수가 맞지 않아 원문 전체로 실행계획을 다시 확인했습니다."
        return None
    removed = [w for w, role in zip(candidates, roles) if role == "output"]
    # A requested company attribute belongs to the registry, unless explicitly searched.
    if brief.entities:
        for word in candidates:
            if (
                word not in removed
                and re.fullmatch(
                    r"(?:주요|주력|등록|대표|핵심)?\s*(?:사업|사업분야|업종|제품|산업|기업규모|상장일|설립연도)",
                    word,
                )
                and not re.search(
                    re.escape(word) + r"\s*(?:이|가|을|를|라는)?\s*(?:들어|포함|언급|키워드|검색)", question
                )
            ):
                removed.append(word)
    terms = tuple(w for w in brief.terms if w not in removed)
    if not terms and not brief.entities:
        raise ValueError("문서 검색에 필요한 주제가 없습니다.")
    if removed:
        timing["output_terms"] = removed
    return replace(brief, terms=terms)


def extract(intent, generate, timing):
    if not eligible(intent):
        return None
    prompt = [{"role": "system", "content": PLAN}, {"role": "user", "content": intent.question}]
    for attempt in range(2):
        timing["router_calls"] += 1
        raw = generate(prompt, 300)
        try:
            return content_terms(parse(intent.question, raw), intent.question, generate, timing)
        except (KeyError, ValueError, TypeError) as exc:
            if attempt:
                raise ValueError("자료 조건을 확인하지 못했습니다. " + str(exc)[:140]) from exc
            prompt.extend(
                [
                    {"role": "assistant", "content": raw[:700]},
                    {"role": "user", "content": str(exc)[:160] + " 원래 질문의 조건만 JSON으로 고쳐 주세요."},
                ]
            )
