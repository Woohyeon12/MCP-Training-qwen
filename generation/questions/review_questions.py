"""OSS review of complete questions against independently fixed MCP requirements."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import httpx
from mcp_prompt_profiles import PROFILES

ROOT = Path(__file__).resolve().parent
SYSTEM = """You are a strict consistency reviewer for a Korean MCP user question.
Your scope is QUESTION FIDELITY to formal_requirements, not revalidating the API or fixed plan. API execution, intrinsic filters, output availability and answer arithmetic are checked separately by deterministic code and actual MCP receipts. Treat every formal requirement as supported. Do not reject an output requested in BOTH the question and formal_requirements because you suspect an API field is missing. Reject extra fields, altered conditions, contradictions or ambiguities introduced by the QUESTION relative to those requirements.
The question itself is the only user-visible request. The separate formal_requirements field is audit metadata and is NOT appended to the question.
Judge whether the question alone preserves every substantive target, literal company/query/identifier, date boundary, sort order, limit, citation condition, count population, aggregate, requested returned list and detail field in formal_requirements.
Reject omissions, contradictions, unsupported entities or filters, unsupported output fields, requests for forecasts/market analysis/infringement/causal proof, and claims that papers belong to a company. A concise question is acceptable only if all task conditions remain explicit. Do not repair or rewrite.
Date punctuation may use an equivalent Unicode hyphen, but the calendar dates must match exactly; distinguish an inclusive start date from an exclusive end date. Do not reject a requested short excerpt solely because it is an excerpt or raise copyright/policy objections; assess only whether that requested field is supported by the listed retrieval requirements.
The formal_requirements are known feasible against the executed snapshot and the answer oracle. Judge whether the QUESTION preserves them. The fixed capabilities below are authoritative; do not invent restrictions from argument lists or missing output schemas. aggregate_company_patents intrinsically filters relationship_type='APT' and application_type='10', deduplicates application numbers and returns year_counts and total. These fixed intrinsic filters do not need separate arguments. Sums, first-last differences, citation sums and IPC set comparisons are computed by the verified answer oracle from returned values and need no arithmetic MCP tool. search_papers returns matched_snapshot_count, rows and each returned paper's cited_by_distinct. A requested snapshot match count and returned-page citation sum are supported. search_portal_news supports a separately captured full_window_count_distinct_url for empty term and the exact default date window. get_patent returns field_metadata including captured_chars, source_chars, presented_chars and truncated_by_adapter for each detail field; requested missing/truncation checks are supported. Patent sample search returns the number matching within its selected snapshot, not a full-company inventory. A conditional request for a value when available is valid.
Special binding rules: a title obtained from a preceding result means copy that actual title into the next search query. Reject replacing this dependency with the literal word '특허', an unspecified 'patent keyword', or inventing a new search. CN is a paper identifier, not a language/country/query or a distinct search operation. A URL hash identifies an article, not a search. APT is relationship_type='APT' (applicant relation), not a company name. Distinguish paper search from patent search even if the topic comes from a patent.
Population scope is substantive: the snapshot matched count belongs to the whole search result, while cited_by_distinct belongs to each paper and the citation sum belongs to the returned page. Reject wording such as '각 논문의 스냅샷 일치 수' that assigns the whole-search count to each paper, even if all keywords appear.
Also rate question quality with integers 1..5: naturalness (1 incoherent, 2 awkward or garbled, 3 mechanical but understandable, 4 natural work request, 5 concise authentic request); instruction_clarity (all substantive scope and conditions clear); binding_clarity (source result, rank and field unambiguous; use 5 if no dynamic binding); profile_fit (1 incompatible, 2 weak/conflicting, 3 compatible generic phrasing, 4 clear purpose/tone, 5 strong appropriate expression without added task).
Return exactly one JSON object: {\"items\":[{\"id\":\"...\",\"valid\":true,\"issues\":[],\"quality_scores\":{\"naturalness\":4,\"instruction_clarity\":5,\"binding_clarity\":5,\"profile_fit\":4}}]}. Include each supplied ID exactly once. For invalid items, provide concrete omissions, ambiguity, confusion or conflicts. A usable question requires naturalness>=3, instruction_clarity>=4, binding_clarity>=4, profile_fit>=3. Do not reject a merely different but valid writing style."""


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_questions(question_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(question_dir.glob("*.json")):
        try:
            rows.append(json.loads(path.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            continue
    return rows


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generation-dir", default="generation_10k")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--limit", type=int, help="optional cap for a partial review")
    parser.add_argument('--ids-file',help='optional JSON array of IDs for an early stratified pilot')
    parser.add_argument('--report-name',default='semantic_review_report.json')
    parser.add_argument('--progress-name',default='review_progress.json')
    args = parser.parse_args()
    generation_dir = ROOT / args.generation_dir
    question_dir = generation_dir / "questions"
    review_dir = generation_dir / "semantic_reviews"
    raw_dir = generation_dir / "raw"
    review_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    questions = load_questions(question_dir)
    if args.ids_file:
        chosen=set(json.loads(Path(args.ids_file).read_text(encoding='utf-8')));questions=[q for q in questions if q['id'] in chosen]
    if args.limit is not None:
        questions = questions[: max(0, args.limit)]
    prompt_digest = sha(SYSTEM)
    pending = []
    for question in questions:
        path = review_dir / f"{question['id']}.json"
        digest = sha(question["question"])
        requirements_digest = sha(json.dumps(question["requirements"], ensure_ascii=False, sort_keys=True))
        try:
            prior = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            prior = {}
        if (
            prior.get("question_sha256") != digest
            or prior.get("reviewer_prompt_sha256") != prompt_digest
            or prior.get("requirements_sha256") != requirements_digest
        ):
            pending.append(question)

    stats = {"questions": len(questions), "already_reviewed": len(questions) - len(pending), "reviewed": 0, "failed": 0, "started": time.time()}

    def save_progress() -> None:
        (generation_dir / args.progress_name).write_text(json.dumps({**stats, "updated": time.time()}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    semaphore = asyncio.Semaphore(args.concurrency)
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(360),
        limits=httpx.Limits(max_connections=args.concurrency, max_keepalive_connections=args.concurrency),
    ) as client:
        async def review_batch(batch_index: int, batch: list[dict[str, Any]]) -> None:
            async with semaphore:
                payload = [{k: row[k] for k in ("id", "question", "requirements", "scenario", "profile_id")} for row in batch]
                profile_map={p['id']:p['instruction'] for p in PROFILES}
                for item in payload:
                    item['profile_instruction']=profile_map[item['profile_id']]
                body = {
                    "model": "gpt-oss-120b",
                    "messages": [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": json.dumps({"verified_source_note":"All formal requirements are feasible and were verified by actual tool execution. Review only whether each question faithfully expresses them. Do not infer API restrictions.","items": payload}, ensure_ascii=False)},
                    ],
                    "temperature": 0.0, "reasoning_effort": "low", "max_tokens": 2200,
                    "response_format": {"type": "json_object"},
                }
                for attempt in range(4):
                    receipt: dict[str, Any] = {"request": body, "ids": [row["id"] for row in batch], "started": time.time()}
                    try:
                        response = await client.post(f"http://127.0.0.1:{args.port}/v1/chat/completions", json=body)
                        response.raise_for_status()
                        raw = response.json()
                        receipt["response"] = raw
                        choice = raw["choices"][0]
                        if choice.get("finish_reason") != "stop":
                            raise ValueError(f"incomplete_generation:{choice.get('finish_reason')}")
                        items = json.loads(choice["message"]["content"])["items"]
                        by_id = {item["id"]: item for item in items}
                        if len(by_id) != len(items) or set(by_id) != {row["id"] for row in batch}:
                            raise ValueError("review_id_set_mismatch")
                        receipt_id = hashlib.sha256(json.dumps(receipt, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:20]
                        raw_path = raw_dir / f"review_{receipt_id}.json"
                        raw_path.write_text(json.dumps(receipt, ensure_ascii=False) + "\n", encoding="utf-8")
                        for question in batch:
                            value = by_id[question["id"]]
                            if not isinstance(value.get("valid"), bool) or not isinstance(value.get("issues"), list):
                                raise ValueError("invalid_review_schema")
                            scores=value.get('quality_scores',{})
                            thresholds={'naturalness':3,'instruction_clarity':4,'binding_clarity':4,'profile_fit':3}
                            if set(scores)!=set(thresholds) or any(type(x) is not int or not 1<=x<=5 for x in scores.values()):
                                raise ValueError('invalid_quality_score_schema')
                            for key,floor in thresholds.items():
                                if scores[key]<floor:
                                    value['valid']=False;value['issues'].append(f'quality_below_threshold:{key}:{scores[key]}<{floor}')
                            out = {
                                **value,
                                "question_sha256": sha(question["question"]),
                                "reviewer_prompt_sha256": prompt_digest,
                                "requirements_sha256": sha(json.dumps(question["requirements"], ensure_ascii=False, sort_keys=True)),
                                "reviewer": "gpt-oss-120b",
                                "review_receipt": f"{args.generation_dir}/raw/{raw_path.name}",
                            }
                            (review_dir / f"{question['id']}.json").write_text(json.dumps(out, ensure_ascii=False) + "\n", encoding="utf-8")
                        stats["reviewed"] += len(batch)
                        save_progress()
                        return
                    except Exception as exc:
                        receipt["error"] = str(exc)
                        if attempt == 3:
                            stats["failed"] += len(batch)
                            (generation_dir / "review_failures.jsonl").open("a", encoding="utf-8").writelines(
                                json.dumps({"id": row["id"], "error": str(exc)}, ensure_ascii=False) + "\n" for row in batch
                            )
                            save_progress()

        batches = [pending[i : i + args.batch_size] for i in range(0, len(pending), args.batch_size)]
        await asyncio.gather(*(review_batch(index, batch) for index, batch in enumerate(batches)))

    reviews = []
    for question in questions:
        try:
            reviews.append(json.loads((review_dir / f"{question['id']}.json").read_text(encoding="utf-8")))
        except (FileNotFoundError, json.JSONDecodeError):
            continue
    report = {
        **stats, "reviewed_total": len(reviews), "valid": sum(bool(item.get("valid")) for item in reviews),
        "invalid": [{"id": item["id"], "issues": item.get("issues", [])} for item in reviews if not item.get("valid")],
        "failed_ids": [question["id"] for question in questions if not (review_dir / f"{question['id']}.json").exists()],
        "finished": time.time(), "scope": "OSS semantic consistency review of standalone questions; not gold-answer authorship",
    }
    (generation_dir / args.report_name).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "invalid"}, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
