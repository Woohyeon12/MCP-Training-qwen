"""Generate full, concise OSS user questions for fixed MCP plans."""

from __future__ import annotations

from functools import lru_cache as _release_cache

@_release_cache(maxsize=1)
def _release_wording():
    import json
    import os
    from pathlib import Path
    local = Path(__file__).with_name('generate_questions.py.wording.json')
    if local.is_file():
        return json.loads(local.read_bytes())
    package = os.environ.get("MCP_PRIVATE_DATA")
    if package:
        return json.loads((Path(package) / 'work/mcp-tool-policy-study-20261103/release_v2_10k/generate_questions.py.wording.json').read_bytes())
    raise FileNotFoundError("Restore the private dataset or set MCP_PRIVATE_DATA to its checkout.")


import argparse
import asyncio
import datetime as dt
import hashlib
import json
import random
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

import httpx

from mcp_prompt_profiles import (
    GENERATION_SEED,
    MAX_QUESTION_CHARS,
    SYSTEM,
    make_public_item,
    profile_for,
    validate_full_question,
)

ROOT = Path(__file__).resolve().parent


def dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def sha(value: Any) -> str:
    return hashlib.sha256(dump(value).encode("utf-8")).hexdigest()


def pointer_label(spec: Any, nodes: list[dict[str, Any]]) -> str:
    if not isinstance(spec, dict) or "$ref" not in spec:
        return str(spec)
    ref = spec["$ref"]
    node = next(n for n in nodes if n["id"] == ref["call_id"])
    pointer = ref["pointer"]
    rank = "두 번째" if "/1/" in pointer else "첫 번째"
    name = node["name"]
    if name == "search_company":
        return "앞서 확인한 회사의 종목코드"
    if name == "search_company_patents":
        field = "제목" if pointer.endswith("title") else "출원번호"
        return f"앞서 검색된 {rank} 특허의 실제 {field}"
    if name == "search_papers":
        field = "제목" if pointer.endswith("title") else "논문 식별자"
        return f"앞서 검색된 {rank} 논문의 실제 {field}"
    if name == "search_portal_news":
        return "앞서 검색된 첫 기사의 URL 식별자"
    return "앞서 조회한 특허 상세의 제목"


def requirements(record: dict[str, Any]) -> list[str]:
    """Render all fixed filters and requested outputs in compact Korean."""
    req: list[str] = []
    for node in record["nodes"]:
        args, name = node["arguments_spec"], node["name"]
        label = lambda key: pointer_label(args[key], record["nodes"])
        if name == "search_company":
            text = (
                f"기업명 {args['company_name']}으로 회사 스냅샷에서 최대 {args['limit']}개 회사를 조회해 "
                "종목코드·사업자번호·업종을 확인."
            )
        elif name == "aggregate_company_patents":
            text = (
                (_release_wording()['wording_001'] + f"{label('stock_code')}" + _release_wording()['wording_002'] + f"{args['year_from']}" + _release_wording()['wording_003'] + f"{args['year_to']}" + _release_wording()['wording_004'])
            )
        elif name == "search_company_patents":
            text = (
                f"종목 {label('stock_code')}의 특허 수집 표본에서 {args['date_from']}≤출원일<{args['date_to_exclusive']}; "
                f"출원일·출원번호 내림차순 최대 {args['limit']}건, 표본 내 전체 일치 수와 반환 목록."
            )
        elif name == "get_patent":
            target = (f"{label('applicate_number')}를 이용해 같은 문서 상세 확인" if isinstance(args['applicate_number'],dict)
                      else f"출원번호 {label('applicate_number')} 문서 상세 확인")
            text = (
                f"{target}: 제목·등록상태·IPC, 기술적 문제/해결수단/주장 효과의 직접 발췌, "
                "본문 누락·잘림 여부."
            )
        elif name == "search_papers":
            query_rule=(f"{label('query')} 문자열을 그대로 논문 검색어로 사용(단어 '특허'나 'CN' 자체를 검색하지 않음)" if isinstance(args['query'],dict)
                        else f"논문 검색어는 정확히 ‘{label('query')}’")
            text = (
                (f'{query_rule}' + _release_wording()['wording_005'] + f"{args['year_from']}" + _release_wording()['wording_003'] + f"{args['year_to']}" + _release_wording()['wording_006'] + f"{args.get('min_citations', 0)}" + _release_wording()['wording_007'] + f"{args['limit']}" + _release_wording()['wording_008'])
            )
        elif name == "get_paper":
            target=(f"{label('cn')}로 그 논문 상세 확인" if isinstance(args['cn'],dict) else f"논문 식별자 {label('cn')}로 상세 확인")
            text = (
                (f'{target}' + _release_wording()['wording_009'])
            )
        elif name == "search_portal_news":
            term = f"검색어 {label('term')}; " if args.get("term") else "추가 검색어 없음; "
            text = (
                (_release_wording()['wording_001'] + f"{label('stock_code')}" + _release_wording()['wording_010'] + f"{args['date_from']}" + _release_wording()['wording_011'] + f"{args['date_to_exclusive']}" + _release_wording()['wording_012'] + f"{args['limit']}" + _release_wording()['wording_013'] + f'{term}' + _release_wording()['wording_014'])
            )
        elif name == "get_portal_news":
            target=(f"{label('url_md5')}로 같은 기사 상세 확인" if isinstance(args['url_md5'],dict) else f"URL 식별자 {label('url_md5')}로 기사 상세 확인")
            text = (
                f"{target}: 제목·날짜·매체·URL과 수집 본문 발췌."
            )
        else:
            raise ValueError(f"unknown_tool:{name}")
        req.append(text)
    if sum(node["name"] == "get_patent" for node in record["nodes"]) >= 2:
        req.append("상세 특허 두 건의 공통 IPC와 각각에만 있는 IPC 비교.")
    if sum(node["name"] == "get_paper" for node in record["nodes"]) >= 2:
        req.append("상세 논문 두 편의 피인용 수 차이(첫 번째-두 번째).")
    return req


def load_plans(plans_dir: Path, source_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for split in ("train", "val", "test"):
        source_path = source_dir / f"{split}.plans.jsonl"
        base_by_id = {row["id"]: row for row in (json.loads(line) for line in source_path.read_text(encoding="utf-8").splitlines() if line.strip())}
        variant_path = plans_dir / f"{split}.plans.jsonl"
        for line in variant_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            variant = json.loads(line)
            base = base_by_id[variant["base_plan_id"]]
            rows.append({**base, **variant})
    return rows


def load_question_files(question_dir: Path) -> dict[str, dict[str, Any]]:
    existing = {}
    for path in question_dir.glob("*.json"):
        try:
            item = json.loads(path.read_text(encoding="utf-8"))
            existing[item["id"]] = item
        except (json.JSONDecodeError, KeyError):
            continue
    return existing


def normalized_question(text: str) -> str:
    text=unicodedata.normalize('NFKC',text).translate(str.maketrans({'‐':'-','‑':'-','‒':'-','–':'-','—':'-','−':'-','“':'"','”':'"','‘':"'",'’':"'"}))
    return re.sub(r'[\s,，。.!?;:·•"\x27]+','',text).strip().casefold()


def check(record: dict[str, Any], item: dict[str, Any], seed: int) -> list[str]:
    question = item.get("question", "")
    issues = validate_full_question(record, question, requirements(record), max_chars=MAX_QUESTION_CHARS)
    # A stored title can contain words such as "실시간" without requesting live
    # retrieval. Mask only exact, supplied text literals for this one check.
    claim_text = question
    supplied_text = [value for value in record.get('public_inputs', {}).values() if isinstance(value, str)]
    for node in record['nodes']:
        supplied_text.extend(value for key, value in node['arguments_spec'].items()
                             if key in ('query', 'term', 'company_name') and isinstance(value, str))
    for value in sorted(set(supplied_text), key=len, reverse=True):
        if len(value) >= 4:
            claim_text = claim_text.replace(value, ' ')
    if not re.search(r'실시간|전 세계 최신|전역 최신|수익률|주가 예측|침해 분석|청구항 분석', claim_text):
        issues = [issue for issue in issues if issue != 'unsupported_or_live_claim']
    compact=re.sub(r'\s+','',question.translate(str.maketrans({'‐':'-','‑':'-','‒':'-','–':'-','—':'-','−':'-'})))
    equivalent=set()
    for node in record['nodes']:
        name=node['name'];a=node['arguments_spec'];n=a.get('limit')
        if n is not None:
            if name=='search_papers':patterns=[f'상위{n}편',f'기본순{n}편',f'최대{n}개의논문',f'최대{n}개논문']
            elif name=='search_company':patterns=[f'최대{n}건',f'상위{n}개회사',f'상위{n}개기업']
            else:patterns=[f'최신{n}건',f'최근{n}건',f'날짜내림차순{n}건',f'출원번호내림차순{n}건']
            if any(s in compact for s in patterns):equivalent.add(f'missing_limit_requirement:{name}:{n}')
        if name in ('search_company_patents','search_portal_news'):
            start=a.get('date_from');end=a.get('date_to_exclusive')
            if start and any(s in compact for s in (str(start)+'≤',str(start)+'<=','≥'+str(start),'>='+str(start))):equivalent.add(f'date_start_inclusive_unclear:{name}')
            if end and '<'+str(end) in compact:equivalent.add(f'date_end_exclusive_unclear:{name}')
    issues=[s for s in issues if s not in equivalent]
    if re.search(r"최근\s*[0-9]+\s*(?:주|달|개월)|수익률|청구항|침해|주가 예측|재무|인력", question):
        issues.append("unsupported_request")
    if re.search(r'CN\s*논문\s*검색|URL\s*해시\s*뉴스\s*검색',question,re.I):
        issues.append('identifier_misread_as_search_operation')
    if any(n['name']=='search_papers' and isinstance(n['arguments_spec'].get('query'),dict) for n in record['nodes']):
        if re.search(r'검색어\s*[‘“\"\x27]특허[’”\"\x27]',question):issues.append('result_title_replaced_with_literal_patent')
    if re.search(r'피인용.{0,24}인\s*특허|특허를\s*OR\s*(?:어휘\s*)?검색',question,re.I):
        issues.append('paper_search_mislabeled_as_patent_search')
    if re.match(r'^\s*APT(?:가|는|의)\s',question):issues.append('relationship_code_mislabeled_as_company')
    if re.search(r'각\s*논문(?:의|마다)\s*스냅샷\s*일치\s*(?:수|건수)',question):
        issues.append('snapshot_match_count_misattributed_per_paper')
    if re.search(r'\b(?:required_items|source_count|graph_family|base_plan_id|profile_id|variant_index)\b|Q-[0-9a-f]{20}',question,re.I):
        issues.append('private_dataset_metadata_in_question')
    return list(dict.fromkeys(issues))


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plans-dir", default="private_10k")
    parser.add_argument("--source-dir", default="private")
    parser.add_argument("--generation-dir", default="generation_10k")
    parser.add_argument("--seed", type=int, default=GENERATION_SEED)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=2200)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--limit", type=int, help="optional cap for an intentionally partial run")
    parser.add_argument("--regenerate-invalid", action="store_true", help="retry semantically rejected or stale questions")
    args = parser.parse_args()

    generation_dir = ROOT / args.generation_dir
    question_dir, raw_dir = generation_dir / "questions", generation_dir / "raw"
    question_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    rows = load_plans(ROOT / args.plans_dir, ROOT / args.source_dir)
    if args.limit is not None:
        rows = rows[: max(0, args.limit)]
    existing = load_question_files(question_dir)
    from review_questions import SYSTEM as REVIEW_SYSTEM
    reviewer_digest=hashlib.sha256(REVIEW_SYSTEM.encode('utf-8')).hexdigest()
    def current_review(row,review):
        prior=existing.get(row['id'])
        if not prior:return False
        return (review.get('question_sha256')==hashlib.sha256(prior['question'].encode('utf-8')).hexdigest()
                and review.get('reviewer_prompt_sha256')==reviewer_digest
                and review.get('requirements_sha256')==hashlib.sha256(json.dumps(requirements(row),ensure_ascii=False,sort_keys=True).encode('utf-8')).hexdigest())
    invalid_ids: set[str] = set()
    if args.regenerate_invalid:
        review_dir = generation_dir / "semantic_reviews"
        for row in rows:
            try:
                review = json.loads((review_dir / f"{row['id']}.json").read_text(encoding="utf-8"))
                if review.get("valid") is False and current_review(row,review):
                    invalid_ids.add(row["id"])
            except (FileNotFoundError, json.JSONDecodeError):
                continue
    stale_ids = set()
    seen_existing = set()
    for row in rows:
        if row["id"] not in existing:
            continue
        prior = existing[row["id"]]
        if prior.get("requirements") != requirements(row) or check(row, prior, args.seed):
            stale_ids.add(row["id"])
        key=normalized_question(prior.get('question',''))
        if key in seen_existing:stale_ids.add(row['id'])
        else:seen_existing.add(key)
    invalid_ids.update(stale_ids)
    used = {
        normalized_question(item.get("question", ""))
        for key, item in existing.items() if key not in invalid_ids
    }
    pending = [row for row in rows if row["id"] not in existing or row["id"] in invalid_ids]
    random.Random(args.seed).shuffle(pending)
    groups = [pending[i : i + args.batch_size] for i in range(0, len(pending), args.batch_size)]
    semaphore = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    stats: dict[str, Any] = {
        "requested": len(rows), "existing": len(rows) - len(pending), "generated": 0,
        "failed": 0, "duplicate_rejections": 0, "attempts": 0,
        "started": dt.datetime.now(dt.timezone.utc).isoformat(), "model": "gpt-oss-120b",
        "temperature": args.temperature, "top_p": 0.95, "reasoning_effort": "low",
        "endpoint": f"127.0.0.1:{args.port}", "max_question_chars": MAX_QUESTION_CHARS,
    }

    def progress() -> None:
        stats["completed_total"] = stats["existing"] + stats["generated"]
        stats["updated"] = dt.datetime.now(dt.timezone.utc).isoformat()
        (generation_dir / "progress.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    feedback: dict[str, list[str]] = {}
    for row in rows:
        try:
            review = json.loads((generation_dir / "semantic_reviews" / f"{row['id']}.json").read_text(encoding="utf-8"))
            if review.get("valid") is False and current_review(row,review): feedback[row['id']] = [str(x) for x in review.get('issues',[])][:12]
        except (FileNotFoundError,json.JSONDecodeError): pass

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(360),
        limits=httpx.Limits(max_connections=args.concurrency, max_keepalive_connections=args.concurrency),
    ) as client:
        async def generate_group(group_index: int, source_rows: list[dict[str, Any]]) -> None:
            async with semaphore:
                remaining = list(source_rows)
                for attempt in range(5):
                    if not remaining:
                        return
                    public = [make_public_item(row, requirements(row), args.seed) for row in remaining]
                    for item in public:
                        if feedback.get(item['id']): item['previous_validation_issues_to_fix'] = feedback[item['id']]
                    prompt = {
                        "items": public,
                        "instruction": (
                            "각 item마다 완성형 질문 하나를 작성한다. 조회 조건은 질문 안에 간결하게 통합한다. "
                            "복잡한 호출 계획을 바꾸지 말고, 배경을 길게 쓰지 않는다. 숫자·식별자·날짜와 결과 기준은 전부 유지한다."
                            " 앞선 결과의 제목은 실제 제목 문자열을 후속 검색어로 그대로 쓰라는 뜻이다. 단어 '특허'를 검색하라는 뜻이 아니다."
                            " CN은 논문 식별자이며 언어·국가·검색어가 아니다. URL 해시도 기사 식별자이며 검색어가 아니다."
                            " APT는 기업명이 아니라 출원인 관계코드다. 조회 후 참조할 값은 질문에 미리 발명하지 않는다."
                            " 목적·업무 맥락은 짧게 반영하고, 같은 자료원 요구를 묶어 문장을 자연스럽게 쓴다."
                            " 검색 전체의 스냅샷 일치 건수와 논문별 피인용 수를 구분한다. 논문마다 검색 일치 건수가 있는 것처럼 표현하지 않는다."
                        ),
                    }
                    body = {
                        "model": "gpt-oss-120b",
                        "messages": [
                            {"role": "system", "content": SYSTEM},
                            {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
                        ],
                        "temperature": args.temperature, "top_p": 0.95,
                        "reasoning_effort": "low", "max_tokens": args.max_tokens,
                        "response_format": {"type": "json_object"},
                    }
                    key = sha([time.time_ns(), group_index, attempt])[:20]
                    receipt: dict[str, Any] = {"request": body, "port": args.port, "started": time.time(), "ids": [r["id"] for r in remaining]}
                    stats["attempts"] += 1
                    progress()
                    try:
                        response = await client.post(f"http://127.0.0.1:{args.port}/v1/chat/completions", json=body)
                        response.raise_for_status()
                        raw = response.json()
                        receipt["response"] = raw
                        choice = raw["choices"][0]
                        if choice.get("finish_reason") != "stop":
                            raise ValueError(f"incomplete_generation:{choice.get('finish_reason')}")
                        parsed = json.loads(choice["message"]["content"])
                        items = parsed["items"]
                        by_id = {item["id"]: item for item in items}
                        if len(by_id) != len(items):
                            raise ValueError("duplicate_model_id")
                        retry_rows = []
                        for row in remaining:
                            try:
                                item = by_id[row["id"]]
                                issues = check(row, item, args.seed)
                                if issues:
                                    feedback[row['id']] = issues[:12]
                                    raise ValueError(";".join(issues))
                                normalized = normalized_question(item["question"])
                                async with lock:
                                    if normalized in used:
                                        stats["duplicate_rejections"] += 1
                                        raise ValueError("duplicate_question")
                                    used.add(normalized)
                                combo = profile_for(row, args.seed)
                                saved = {
                                    "id": row["id"], "base_plan_id": row.get("base_plan_id"),
                                    "variant_index": row.get("variant_index"), "split": row["split"],
                                    "question": item["question"], "scenario": combo["name"],
                                    "profile_id": combo["profile_id"], "sector_context": combo["sector"],
                                    "field_context": combo["field_context"],
                                    "request_shape_id": combo["request_shape_id"],
                                    "result_shape_id": combo["result_shape_id"], "voice_id": combo["voice_id"],
                                    "combo_id": combo["combo_id"], "requirements": requirements(row),
                                    "model": "gpt-oss-120b", "temperature": args.temperature,
                                    "raw_receipt": f"{args.generation_dir}/raw/{key}.json",
                                }
                                path = question_dir / f"{row['id']}.json"
                                path.write_text(json.dumps(saved, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                                stats["generated"] += 1
                            except Exception as exc:
                                retry_rows.append(row)
                                receipt.setdefault("rejected", []).append({"id": row["id"], "reason": str(exc)})
                        remaining = retry_rows
                    except Exception as exc:
                        receipt["error"] = str(exc)
                    finally:
                        receipt["finished"] = time.time()
                        (raw_dir / f"{key}.json").write_text(json.dumps(receipt, ensure_ascii=False) + "\n", encoding="utf-8")
                        progress()
                stats["failed"] += len(remaining)
                if remaining:
                    (generation_dir / "failed_ids.jsonl").open("a", encoding="utf-8").writelines(dump({"id": r["id"], "split": r["split"]}) + "\n" for r in remaining)
                progress()

        await asyncio.gather(*(generate_group(index, group) for index, group in enumerate(groups)))

    stats["finished"] = dt.datetime.now(dt.timezone.utc).isoformat()
    progress()
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
