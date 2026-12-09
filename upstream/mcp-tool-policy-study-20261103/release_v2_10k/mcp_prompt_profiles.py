"""Purpose, sector, and request-shape profiles for complete MCP questions.

Profiles affect only the wording. Tool plans and evidence remain fixed by the
source record. A profile is chosen deterministically per base plan and variant
index so a resumed generation reproduces the same combination.
"""

from __future__ import annotations

from functools import lru_cache as _release_cache

@_release_cache(maxsize=1)
def _release_wording():
    import json
    import os
    from pathlib import Path
    local = Path(__file__).with_name('mcp_prompt_profiles.py.wording.json')
    if local.is_file():
        return json.loads(local.read_bytes())
    package = os.environ.get("MCP_PRIVATE_DATA")
    if package:
        return json.loads((Path(package) / 'work/mcp-tool-policy-study-20261103/release_v2_10k/mcp_prompt_profiles.py.wording.json').read_bytes())
    raise FileNotFoundError("Restore the private dataset or set MCP_PRIVATE_DATA to its checkout.")


import hashlib
import itertools
import random
import re
from typing import Any


MAX_QUESTION_CHARS = 750
GENERATION_SEED = 20261105

PROFILES: tuple[dict[str, Any], ...] = (
    {
        "id": "prior_research", "name": "선행연구",
        "tools_any": {"search_papers", "get_paper", "search_company_patents", "get_patent"},
        "instruction": "연구자가 남은 의문을 먼저 짚고, 요청된 특허·논문 근거를 확인하는 문체. 질문형으로 쓴다.",
    },
    {
        "id": "business_planning", "name": "사업기획",
        "tools_any": {"search_company", "search_company_patents", "aggregate_company_patents", "search_portal_news"},
        "instruction": "사업기획 실무자의 내부 자료 요청처럼 쓴다. 요청에 없는 시장성·수익성 전망은 추가하지 않는다.",
    },
    {
        "id": "industry_study", "name": "산업조사",
        "min_domains": 2,
        "instruction": "기업·특허·논문·뉴스 등 실제 포함된 자료원을 구분해 조사하는 문체. 없는 자료원은 언급하지 않는다.",
    },
    {
        "id": "statistics_reproduction", "name": "통계재현",
        "tools_any": {"aggregate_company_patents", "search_company_patents", "search_papers", "search_portal_news", "search_company"},
        "instruction": "분석 담당자가 수치를 재현하는 의뢰처럼 쓴다. 일치 수, 반환 수, 단순 합, 중복 제거 모집단을 구분한다.",
    },
    {
        "id": "patent_record_review", "name": "특허기록검토",
        "tools_any": {"get_patent"},
        "instruction": "지식재산 기록 검토 요청처럼 쓴다. 상세 필드와 원문 발췌, 누락·잘림 확인을 분명히 한다.",
    },
    {
        "id": "literature_review", "name": "학술문헌검토",
        "tools_any": {"search_papers", "get_paper"},
        "instruction": "문헌 검토 의뢰처럼 쓴다. 검색어·연도 경계·피인용 기준과 반환 결과의 범위를 보존한다.",
    },
    {
        "id": "news_validation", "name": "언론자료검증",
        "tools_any": {"search_portal_news", "get_portal_news"},
        "instruction": "보도 기록 검증 요청처럼 쓴다. 날짜 경계, 정렬, 반환 목록, URL 중복 집계를 구분한다.",
    },
    {
        "id": "data_quality", "name": "데이터품질점검",
        "tools_any": {"search_company_patents", "get_patent", "search_papers", "get_paper", "search_portal_news", "get_portal_news"},
        "instruction": "수집 결과의 품질 점검 요청처럼 쓴다. 원래 계획에 있는 표본 범위·누락·잘림·중복 항목만 확인한다.",
    },
    {
        "id": "evidence_due_diligence", "name": "근거실사",
        "min_domains": 2,
        "instruction": "외부 실사 담당자의 증빙 확인 의뢰처럼 쓴다. 조회 사실과 검색 일치만으로 추정할 수 없는 관계를 구분한다.",
    },
    {
        "id": "meeting_briefing", "name": "회의브리핑",
        "instruction": "내부 회의 전 사실관계 확인을 맡기는 짧고 직접적인 업무 지시로 쓴다.",
    },
)

REQUEST_SHAPES: tuple[tuple[str, str], ...] = (
    ("question_first", "핵심 질문을 먼저 쓰고 필요한 조회 범위를 이어서 제시한다."),
    ("compact_directive", "배경은 한 구절로만 두고 조회와 산출물을 바로 요청한다."),
    ("source_grouped", "요청 결과를 실제 자료원별 짧은 문장이나 세미콜론으로 나눈다."),
    ("verification_checklist", "확인할 항목을 짧은 목록형 문장으로 묶는다. 새 항목을 보태지 않는다."),
    ("numbers_then_records", "수치·집계 기준을 먼저 요청하고, 반환 목록과 상세 필드를 뒤에 둔다."),
    ("briefing_request", "짧은 실무 브리핑 요청으로 쓰되 모든 검색 조건과 결과 항목을 포함한다."),
    ("scope_then_output", "대상과 기간을 먼저 밝힌 뒤 어떤 결과를 원하는지 간결하게 묻는다."),
)

RESULT_SHAPES: tuple[tuple[str, str], ...] = (
    ("source_order", "결과는 입력에 나온 자료원 순서로 요청한다."),
    ("counts_and_rows", _release_wording()['wording_001']),
    ("record_then_detail", "검색 결과와 그중 지정된 상세 기록을 구분해 요청한다."),
    ("field_checklist", "필드·발췌·누락 여부를 요청된 범위 안에서 체크리스트처럼 묶는다."),
    ("compact_table", "비교 가능한 값은 표로, 원문 발췌는 별도 항목으로 요청한다. 비교 작업이 명시된 경우에만 표를 쓴다."),
    ("short_memo", "핵심 수치와 반환 자료를 짧은 메모 형식으로 요청한다."),
)

VOICES: tuple[tuple[str, str], ...] = (
    ("polite_question", "정중한 자연스러운 질문체"),
    ("work_order", "간결한 업무 의뢰체"),
    ("review_request", "검증을 맡기는 직접적인 문체"),
    ("brief_note", "짧은 내부 메모체"),
)

SECTOR_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("에너지·전력", ("수소", "연료전지", "전력", "태양전지", "배터리", "폐열")),
    ("첨단소재·화학", ("그래핀", "탄소소재", "소재", "화장료", "화장품", "화학")),
    ("로봇·기계·제조", ("로봇", "로보틱스", "기계", "제조", "자동화")),
    ("반도체·전자·ICT", ("반도체", "전자파", "센서", "전력변환", "통신", "소프트웨어")),
    ("바이오·의료", ("바이오", "의료", "의약", "항체", "오가노이드", "세포")),
    ("환경·자원", ("환경", "자원", "재활용", "폐기물", "탄소저감")),
    ("모빌리티·운송", ("자동차", "모빌리티", "항공", "운송", "물류")),
)


def _tool_names(record: dict[str, Any]) -> set[str]:
    return {str(node.get("name", "")) for node in record.get("nodes", [])}


def _domains(record: dict[str, Any]) -> set[str]:
    result = set()
    for name in _tool_names(record):
        if name in {"search_company", "aggregate_company_patents", "search_company_patents"}:
            result.add("company_patents")
        elif "patent" in name:
            result.add("patent")
        elif "paper" in name:
            result.add("papers")
        elif "news" in name:
            result.add("news")
    return result


def compatible_profiles(record: dict[str, Any]) -> list[dict[str, Any]]:
    names = _tool_names(record)
    domains = _domains(record)
    selected = []
    for profile in PROFILES:
        if profile.get("tools_any") and not names.intersection(profile["tools_any"]):
            continue
        if profile.get("min_domains", 0) and len(domains) < profile["min_domains"]:
            continue
        selected.append(profile)
    if not selected:
        return [PROFILES[-1]]
    return selected


def infer_sector(record: dict[str, Any]) -> str:
    """Use only topics named in the user-visible inputs or literal arguments."""
    evidence = [str(value) for value in record.get("public_inputs", {}).values() if value is not None]
    for node in record.get("nodes", []):
        arguments = node.get("arguments_spec", {})
        for key in ("query", "term", "keywords", "ipc_prefix"):
            value = arguments.get(key)
            if isinstance(value, str):
                evidence.append(value)
            elif isinstance(value, list):
                evidence.extend(map(str, value))
    text = " ".join(evidence).lower()
    for label, terms in SECTOR_RULES:
        if any(term.lower() in text for term in terms):
            return label
    return "분야 중립"


def infer_field_context(record: dict[str, Any]) -> str:
    """Summarize the tool domains in the fixed plan without leaking tool outputs."""
    domains = _domains(record)
    labels = []
    if "company_patents" in domains:
        labels.append("기업·특허")
    elif "patent" in domains:
        labels.append("특허")
    if "papers" in domains:
        labels.append("논문")
    if "news" in domains:
        labels.append("뉴스")
    return "·".join(labels) or "자료조회"


def _stable_seed(record: dict[str, Any], seed: int) -> int:
    base_id = record.get("base_plan_id", record.get("id", ""))
    value = f"{GENERATION_SEED}:{seed}:{base_id}"
    return int.from_bytes(hashlib.sha256(value.encode("utf-8")).digest()[:8], "big")


def profile_for(record: dict[str, Any], seed: int = GENERATION_SEED) -> dict[str, Any]:
    """Return a deterministic, compatible profile combination for one variant."""
    variant_index = int(record.get("variant_index", 0))
    profiles = compatible_profiles(record)
    combinations = list(itertools.product(profiles, REQUEST_SHAPES, RESULT_SHAPES, VOICES))
    random.Random(_stable_seed(record, seed)).shuffle(combinations)
    profile, shape, result_shape, voice = combinations[variant_index % len(combinations)]
    return {
        "profile_id": profile["id"],
        "name": profile["name"],
        "sector": infer_sector(record),
        "field_context": infer_field_context(record),
        "request_shape_id": shape[0],
        "request_shape": shape[1],
        "result_shape_id": result_shape[0],
        "result_shape": result_shape[1],
        "voice_id": voice[0],
        "voice": voice[1],
        "instruction": profile["instruction"],
        "combo_id": f"{profile['id']}:{shape[0]}:{result_shape[0]}:{voice[0]}",
    }


def make_public_item(
    record: dict[str, Any], formal_requirements: list[str], seed: int = GENERATION_SEED,
) -> dict[str, Any]:
    """Build the per-example instructions given to GPT-OSS."""
    combo = profile_for(record, seed)
    return {
        "id": record["id"],
        "public_inputs": record.get("public_inputs", {}),
        "formal_requirements": formal_requirements,
        "scenario": combo["name"],
        "profile_id": combo["profile_id"],
        "sector_context": combo["sector"],
        "field_context": combo["field_context"],
        "request_shape": combo["request_shape"],
        "result_structure": combo["result_shape"],
        "voice": combo["voice"],
        "style_instruction": (
            f"목적: {combo['instruction']} 표현 구조: {combo['request_shape']} "
            f"결과 배열: {combo['result_shape']} 어투: {combo['voice']} "
            f"조회 분야: {combo['field_context']}. 명시 주제: {combo['sector']}. 입력 근거에 없는 업종·기술명을 질문에 새로 쓰지 않는다."
        ),
        "variant_index": int(record.get("variant_index", 0)),
        "max_question_chars": MAX_QUESTION_CHARS,
    }


SYSTEM = f"""당신은 정형 MCP 조회 계획을 완성형 한국어 사용자 질문으로 바꾸는 GPT-OSS 생성자다.
출력은 정확히 {{"items":[{{"id":"...","question":"..."}}]}}인 JSON 객체 하나이며, 주어진 ID마다 항목 하나를 반환한다. 설명이나 코드펜스는 쓰지 않는다.

질문 작성 규칙:
1. 각 항목의 style_instruction, 목적, 표현 구조, 결과 배열을 반영한다. 도입부만 만들지 말고 조회 조건과 결과 요구까지 포함한 독립적으로 이해되는 완성 질문을 쓴다.
2. formal_requirements의 모든 실질 조건을 보존한다: 대상, 검색어, 회사명, 출원번호, 기간 경계, 정렬, 개수 제한, 인용 조건, 집계 기준, 반환 목록, 상세 필드, 누락·잘림 및 모집단 구분.
3. public_inputs와 formal_requirements에 있는 식별자·날짜·숫자는 정확히 유지한다. 날짜는 YYYY-MM-DD와 ASCII 하이픈(-)을 그대로 복사하고, 시작일은 포함, date_to_exclusive는 반드시 “미만” 또는 <로 표현한다. 숫자는 아라비아 숫자로 표기한다. 앞선 검색 결과에서 얻을 값은 추측하거나 질문에 미리 쓰지 말고 “앞서 확인한 결과”처럼 참조한다.
4. profile은 질문의 목적·문체·요청 구조만 바꾼다. 없는 자료원, 기술, 회사, 조건, 결과 필드, 비교, 평가를 추가하지 않는다. 특허 검토는 상세 특허가 있는 계획에서만, 문헌 검토는 논문 도구가 있는 계획에서만, 뉴스 검증은 뉴스 도구가 있는 계획에서만 적용한다.
5. 수익성·시장성·투자·침해·인과관계 분석을 추가하지 않는다. 회사가 논문을 소유한다고 추정하지 않는다. 고정 스냅샷을 실시간·전역 최신 자료라고 부르지 않는다.
6. 질문 전체는 최대 {MAX_QUESTION_CHARS}자다. 핵심 조건을 지키면서 군더더기를 줄인다. 사용자가 짧게 물어도 조회 계획의 기간·정렬·제한·집계·상세 요구는 빠뜨리지 않는다. 긴 배경 대신 한 문장, 세미콜론, 짧은 항목 구조를 쓴다.
7. 10개 프로필의 목적이 순환하더라도 같은 도입부 템플릿을 반복하지 않는다. 결과 요청의 순서와 질문·목록·검증·브리핑 구조를 해당 style_instruction에 맞춰 바꾼다. ‘선행연구 유형’ 같은 내부 라벨을 질문에 노출하지 않는다.
8. formal_requirements는 나중에 질문 뒤에 덧붙여지지 않으므로 질문 안에서 완결해야 한다."""


def _literal_inputs(record: dict[str, Any]) -> list[str]:
    values: list[str] = []
    for value in record.get("public_inputs", {}).values():
        if isinstance(value, (str, int, float)) and str(value).strip():
            values.append(str(value))
    for node in record.get("nodes", []):
        for key, value in node.get("arguments_spec", {}).items():
            if isinstance(value, dict) and "$ref" in value:
                continue
            if key in {"query", "term", "company_name", "business_number", "applicate_number", "cn", "url_md5", "stock_code", "date_from", "date_to_exclusive", "year_from", "year_to", "limit", "min_citations", "ipc_prefix"}:
                if isinstance(value, (str, int, float)) and str(value).strip():
                    values.append(str(value))
                elif isinstance(value, list):
                    values.extend(str(item) for item in value)
    return list(dict.fromkeys(values))


def _contains_any(text: str, choices: tuple[str, ...]) -> bool:
    return any(choice.lower() in text.lower() for choice in choices)


def _normalize_hyphens(text: str) -> str:
    return text.translate(str.maketrans({"‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "−": "-"}))


def validate_full_question(
    record: dict[str, Any], question: str, formal_requirements: list[str] | None = None,
    *, max_chars: int = MAX_QUESTION_CHARS,
) -> list[str]:
    """Mechanically check key values and per-tool result requirements."""
    issues: list[str] = []
    if not isinstance(question, str) or not question.strip():
        return ["empty_question"]
    if len(question) > max_chars:
        issues.append(f"question_over_{max_chars}_chars")
    if len(question) < 35:
        issues.append("question_too_short")
    if re.search(r"call_\d|search_company|get_patent|search_papers|MCP|정답지|학습셋|prompt_id|formal_requirements", question, re.I):
        issues.append("internal_format_leakage")
    if re.search(r"실시간|전 세계 최신|전역 최신|수익률|주가 예측|침해 분석|청구항 분석", question):
        issues.append("unsupported_or_live_claim")

    normalized_question = _normalize_hyphens(question)
    for value in _literal_inputs(record):
        if _normalize_hyphens(value) not in normalized_question:
            issues.append("missing_literal:" + value[:80])
    allowed_ids = set(re.findall(r"\d{6,}", str(record.get("public_inputs", {}))))
    unexpected_ids = set(re.findall(r"(?<!\d)\d{6,}(?!\d)", question)) - allowed_ids
    if unexpected_ids:
        issues.append("invented_identifier:" + ",".join(sorted(unexpected_ids)))

    q = question.lower()
    for node in record.get("nodes", []):
        name = node.get("name")
        if name == "search_company":
            groups = (("종목코드", "종목 코드"), ("사업자번호", "사업자 번호"), ("업종", "산업분야"))
        elif name == "aggregate_company_patents":
            groups = (("연도별",), ("중복",), ("합계", "총합"), ("차이", "증감"), ("apt",), ("유형 10", "유형10"))
        elif name == "search_company_patents":
            groups = (("특허",), ("표본", "수집", "샘플"), ("일치",), ("반환", "목록", "제공"), ("내림차순", "날짜순"))
        elif name == "get_patent":
            groups = (("특허", "출원번호"), ("제목",), ("등록",), ("ipc",), ("문제",), ("해결",), ("효과",), ("누락",), ("잘림", "잘린"))
        elif name == "search_papers":
            groups = (("논문",), ("피인용",), ("일치", "검색 결과 수", "검색된 건수", "매칭"), ("반환", "목록", "제공"), ("합", "합계"), ("or", "어휘"))
        elif name == "get_paper":
            groups = (("논문",), ("제목",), ("연도",), ("키워드",), ("소속",), ("피인용",), ("초록",))
        elif name == "search_portal_news":
            groups = (("뉴스",), ("일치",), ("반환",), ("내림차순", "날짜순"), ("url",), ("중복",))
        elif name == "get_portal_news":
            groups = (("뉴스",), ("제목",), ("날짜",), ("매체",), ("url",), ("본문", "기사 발췌"))
        else:
            groups = ()
        for choices in groups:
            if not _contains_any(q, choices):
                issues.append(f"missing_result_requirement:{name}:{choices[0]}")

        if name in {"search_company", "search_company_patents", "search_papers", "search_portal_news"}:
            args = node.get("arguments_spec", {})
            limit = args.get("limit")
            if limit is not None:
                n = str(limit)
                compact = re.sub(r"\s+", "", q)
                if name == "search_company":
                    patterns = (f"최대{n}개", f"{n}개까지", f"{n}개이하", f"최대{n}곳", f"{n}개회사")
                elif name == "search_papers":
                    patterns = (f"최대{n}편", f"{n}편까지", f"최대{n}건", f"{n}편이하")
                else:
                    patterns = (f"최대{n}건", f"상위{n}건", f"{n}건까지", f"{n}건이하")
                if not any(pattern in compact for pattern in patterns):
                    issues.append(f"missing_limit_requirement:{name}:{n}")

        if name in {"search_company_patents", "search_portal_news"}:
            args = node.get("arguments_spec", {})
            start = args.get("date_from")
            end = args.get("date_to_exclusive")
            if start:
                start_text = _normalize_hyphens(str(start))
                start_index = normalized_question.find(start_text)
                around = normalized_question[max(0, start_index - 16):start_index + len(start_text) + 24] if start_index >= 0 else ""
                if not any(marker in around for marker in ("이상", "부터", f"{start_text}≤", f"{start_text}<=", f"≥{start_text}", f">={start_text}")):
                    issues.append(f"date_start_inclusive_unclear:{name}")
            if end:
                end_text = _normalize_hyphens(str(end))
                suffix = normalized_question.split(end_text, 1)[-1]
                if not (f"<{end_text}" in normalized_question or "미만" in suffix[:24] or "이전" in suffix[:24] or "직전" in suffix[:24]):
                    issues.append(f"date_end_exclusive_unclear:{name}")

    public_company = record.get("public_inputs", {}).get("company_name")
    if public_company and public_company not in question:
        issues.append("exact_company_name_absent")
    if public_company and re.search(r"Altera|알테라", question) and public_company != "알테라":
        issues.append("invented_company_alias")
    if re.search(r"최근\s*[0-9]+\s*(?:주|달|개월)", question):
        issues.append("invented_relative_time")
    return list(dict.fromkeys(issues))
