"""Export standalone questions and fixed MCP actions/answers for a v2 release."""

from __future__ import annotations

import collections
import copy
import datetime as dt
import hashlib
import itertools
import json
from pathlib import Path
from typing import Any

from build_specs import oracle, ptr
from generate_questions import requirements

ROOT = Path(__file__).resolve().parent
SYSTEM = """당신은 제공된 읽기 전용 도구로 사용자 요청의 근거를 수집하는 도구 호출 정책이다. 현재 입력과 이미 관찰한 도구 응답만 이용해 다음 호출을 결정한다. 서로 독립이고 지금 인수가 확정된 필요한 호출은 한 번에 병렬로 내보낸다. 이전 응답의 식별자나 제목이 필요한 호출은 해당 응답을 먼저 받아야 한다. 없는 식별자를 추측하지 않는다. 필요한 조회가 끝나면 빈 tool_calls로 종료한다. 출력은 JSON 객체 {\"tool_calls\":[{\"name\":\"도구명\",\"arguments\":{...}}]}이다. 여기서는 최종 서술 답안을 생성하지 않는다."""


def dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def public_tool_output(output: dict[str, Any]) -> dict[str, Any]:
    value = copy.deepcopy(output)
    if isinstance(value.get("_scope"), dict):
        value["_scope"].pop("benchmark_split", None)
    return value


def messages_for_question(question: dict[str, Any]) -> list[dict[str, str]]:
    # This is a complete standalone request. Audit requirements stay out of user-visible text.
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question["question"]}]


def validate_facts(answer_key: dict[str, Any], outputs: dict[str, Any]) -> None:
    for fact in answer_key["atomic_facts"]:
        if "evidence" in fact:
            assert fact["value"] == ptr(outputs[fact["evidence"][0]["call_id"]], fact["evidence"][0]["pointer"])
        else:
            values = [ptr(outputs[operand["call_id"]], operand["pointer"]) for operand in fact["operands"]]
            actual = sum(values) if fact["operation"] == "sum" else values[0] - values[1]
            assert actual == fact["value"]


def write_line(handle: Any, value: Any) -> None:
    handle.write(dump(value) + "\n")


def main() -> None:
    plans_dir = ROOT / "private_10k"
    generation_dir = ROOT / "generation_10k"
    verification_dir = ROOT / "verification"
    output_dir = ROOT / "export_10k"
    for folder in ("inputs", "actions", "answers", "traces", "report"):
        (output_dir / folder).mkdir(parents=True, exist_ok=True)
    catalog = json.loads((ROOT / "tool_catalog.json").read_text(encoding="utf-8"))
    tools = [{"type": "function", "function": {"name": item["name"], "description": item.get("description") or "", "parameters": item["input_schema"]}} for item in catalog]

    scopes: dict[str, dict[str, set[str]]] = {}
    question_hashes: set[str] = set()
    split_reports = []
    source_validation={'base_plans':0,'verified_call_output_hashes':0,'exact_company_binding_checks':0}
    examples = []
    for split in ("train", "val", "test"):
        source_plans = load_jsonl(ROOT / "private" / f"{split}.plans.jsonl")
        source_by_id = {row["id"]: row for row in source_plans}
        variants = load_jsonl(plans_dir / f"{split}.plans.jsonl")
        plans = [{**source_by_id[variant["base_plan_id"]], **variant} for variant in variants]
        receipts = {row["id"]: row for row in load_jsonl(verification_dir / f"{split}.mcp_receipts.jsonl")}
        for base in source_plans:
            source_validation['base_plans']+=1
            receipt=receipts[base['id']];assert receipt['verified']
            observed={n['call_id']:n['output_sha256'] for n in receipt['calls']}
            assert set(observed)=={n['id'] for n in base['nodes']}
            byid={n['id']:n for n in base['nodes']}
            for node in base['nodes']:
                actual_hash=sha_bytes(json.dumps(node['output'],ensure_ascii=False,sort_keys=True,separators=(',',':')).encode('utf-8'))
                assert actual_hash==node['output_sha256']==observed[node['id']]
                source_validation['verified_call_output_hashes']+=1
                for key,value in node['arguments_spec'].items():
                    if key!='stock_code' or not isinstance(value,dict) or '$ref' not in value:continue
                    binding=value['$ref'];provider=byid[binding['call_id']]
                    if provider['name']!='search_company':continue
                    exact=[r for r in provider['output']['rows'] if r['company_name']==provider['arguments']['company_name']]
                    assert len(exact)==1 and node['arguments'][key]==exact[0]['stock_code']==ptr(provider['output'],binding['pointer'])
                    source_validation['exact_company_binding_checks']+=1
        documents = {name: set() for name in ("company", "patent", "paper", "news")}
        step_count = fact_count = tool_call_count = 0
        source_counts: collections.Counter[int] = collections.Counter()
        graph_counts: collections.Counter[str] = collections.Counter()
        depth_counts: collections.Counter[int] = collections.Counter()
        question_dir = generation_dir / "questions"
        review_dir = generation_dir / "semantic_reviews"
        with (output_dir / "inputs" / f"{split}.jsonl").open("w", encoding="utf-8") as inputs_file, \
             (output_dir / "actions" / f"{split}.jsonl").open("w", encoding="utf-8") as actions_file, \
             (output_dir / "answers" / f"{split}.jsonl").open("w", encoding="utf-8") as answers_file, \
             (output_dir / "traces" / f"{split}.jsonl").open("w", encoding="utf-8") as traces_file:
            for index, record in enumerate(plans, 1):
                question_path = question_dir / f"{record['id']}.json"
                if not question_path.exists():
                    raise RuntimeError(f"OSS question missing:{record['id']}")
                question = json.loads(question_path.read_text(encoding="utf-8"))
                if question.get("requirements") != requirements(record):
                    raise RuntimeError(f"formal_requirements_mismatch:{record['id']}")
                if len(question["question"]) > 750:
                    raise RuntimeError(f"question_over_750_chars:{record['id']}")
                review_path = review_dir / f"{record['id']}.json"
                review = json.loads(review_path.read_text(encoding="utf-8"))
                question_hash = hashlib.sha256(question["question"].encode("utf-8")).hexdigest()
                if review.get("question_sha256") != question_hash:
                    raise RuntimeError(f"stale_semantic_review:{record['id']}")
                if not review.get("valid"):
                    raise RuntimeError(f"semantic_review_failed:{record['id']}:{review.get('issues')}")
                normalized_hash = hashlib.sha256("".join(question["question"].split()).casefold().encode("utf-8")).hexdigest()
                if normalized_hash in question_hashes:
                    raise RuntimeError(f"duplicate_full_question:{record['id']}")
                question_hashes.add(normalized_hash)

                base_id = record.get("base_plan_id", record["id"])
                if base_id not in receipts:
                    raise RuntimeError(f"MCP_receipt_missing:{split}:{base_id}")
                initial = messages_for_question(question)
                visible = dump(initial)
                if any(node["id"] in visible for node in record["nodes"]):
                    raise RuntimeError(f"hidden_call_id_leak:{record['id']}")
                answer_key = oracle(record["nodes"])
                outputs = {node["id"]: node["output"] for node in record["nodes"]}
                validate_facts(answer_key, outputs)
                if record.get("company_group") is not None:
                    documents["company"].add(str(record["company_group"]))
                for link in answer_key["structured"]["evidence_links"]:
                    source = outputs[link["from_call"]]
                    target_node = next(node for node in record["nodes"] if node["id"] == link["to_call"])
                    assert ptr(source, link["from_pointer"]) == link["value"] == target_node["arguments"][link["to_argument"]]

                meta_keys = ("id", "split", "source_count", "graph_family", "max_depth", "max_parallel_width")
                meta = {key: record[key] for key in meta_keys}
                meta.update({key: question[key] for key in ("base_plan_id", "variant_index", "profile_id", "sector_context", "field_context", "request_shape_id", "result_shape_id", "voice_id", "combo_id") if key in question})
                write_line(inputs_file, {
                    **meta, "messages": initial, "tools": tools,
                    "model_input_keys": ["messages", "tools"],
                    "question_authorship": {
                        "model": question["model"], "raw_receipt": question["raw_receipt"],
                        "scope": "complete user task; exact MCP plan and answer fixed independently",
                    },
                })
                write_line(answers_file, {
                    **meta, "reference_answer": answer_key,
                    "acceptable_plan": {
                        "nodes": [{key: node[key] for key in ("id", "name", "arguments_spec", "arguments", "depends_on", "level", "bindings")} for node in record["nodes"]],
                        "equivalence": "Independent calls may be reordered; use dependency-valid execution and result equivalence, not raw string order.",
                    },
                    "evidence_trace_file": f"traces/{split}.jsonl",
                })
                write_line(traces_file, {**meta, "calls": record["nodes"], "mcp_verification": receipts[base_id]})

                for name, node in ((node["name"], node) for node in record["nodes"]):
                    output = node["output"]
                    if name == "search_company":
                        documents["company"].update(row.get("stock_code", "") for row in output.get("rows", []) if row.get("stock_code"))
                    elif name == "aggregate_company_patents":
                        stock_code = record.get("public_inputs", {}).get("stock_code")
                        if stock_code:
                            documents["company"].add(stock_code)
                    elif name == "search_company_patents":
                        documents["patent"].update(row["applicate_number"] for row in output.get("rows", []) if row.get("applicate_number"))
                    elif name == "get_patent" and output.get("found"):
                        documents["patent"].add(output["metadata"]["applicate_number"])
                    elif name == "search_papers":
                        documents["paper"].update(row["cn"] for row in output.get("rows", []) if row.get("cn"))
                    elif name == "get_paper" and output.get("found"):
                        documents["paper"].add(output["row"]["cn"])
                    elif name == "search_portal_news":
                        documents["news"].update(row["url_md5"] for row in output.get("rows", []) if row.get("url_md5"))
                    elif name == "get_portal_news" and output.get("found"):
                        documents["news"].add(output["row"]["url_md5"])

                fact_count += len(answer_key["atomic_facts"])
                tool_call_count += len(record["nodes"])
                source_counts[record["source_count"]] += 1
                graph_counts[record["graph_family"]] += 1
                depth_counts[record["max_depth"]] += 1
                history = list(initial)
                observed: set[str] = set()
                levels = sorted({node["level"] for node in record["nodes"]})
                episode_actions = []
                for step_index, level in enumerate(levels + [None]):
                    nodes = [] if level is None else [node for node in record["nodes"] if node["level"] == level]
                    assert all(set(node["depends_on"]) <= observed for node in nodes)
                    targets = [{"name": node["name"], "arguments": node["arguments"]} for node in nodes]
                    completion = dump({"tool_calls": targets})
                    prompt = dump({"messages": history, "tools": tools}) + "\nassistant_tool_action:\n"
                    action = {
                        "episode_id": record["id"], "split": split, "step_index": step_index,
                        "source_count": record["source_count"], "graph_family": record["graph_family"],
                        "messages": list(history), "tools": tools, "target_tool_calls": targets,
                        "prompt": prompt, "completion": completion,
                        "public_projection": "hide_dataset_split_only/v1",
                        "episode_weight": 1 / (len(levels) + 1),
                        "loss_mask": {"prompt": -100, "completion": "supervise all completion tokens plus EOS", "tool_results": -100, "final_answer": "absent"},
                        "terminal": level is None,
                    }
                    episode_actions.append(action)
                    history_action = {"step": step_index, "target": targets}
                    if nodes:
                        history.append({"role": "assistant", "content": None, "tool_calls": [
                            {"id": node["id"], "type": "function", "function": {"name": node["name"], "arguments": dump(node["arguments"])}}
                            for node in nodes
                        ]})
                        for node in nodes:
                            history.append({
                                "role": "tool", "tool_call_id": node["id"], "name": node["name"],
                                "content": dump(public_tool_output(node["output"])),
                            })
                            observed.add(node["id"])
                    step_count += 1
                for action in episode_actions:
                    write_line(actions_file, action)
                if len(examples) < 16 and not any(example["source_count"] == record["source_count"] and example["graph_family"] == record["graph_family"] for example in examples):
                    examples.append({**meta, "user_input": initial[1]["content"], "actions": [
                        {"step": action["step_index"], "target": action["target_tool_calls"]} for action in episode_actions
                    ], "structured_answer": answer_key["structured"], "narrative_answer": answer_key["narrative"], "authorship": answer_key["authorship"]})
                if index % 1000 == 0:
                    print(json.dumps({"split": split, "completed": index, "total": len(plans)}, ensure_ascii=False), flush=True)

        scopes[split] = documents
        split_reports.append({
            "split": split, "episodes": len(plans), "source_count_distribution": dict(sorted(source_counts.items())),
            "graph_family_distribution": dict(sorted(graph_counts.items())), "action_decisions_including_stop": step_count,
            "tool_calls": tool_call_count, "atomic_facts_validated": fact_count,
            "unique_entities": {key: len(value) for key, value in documents.items()},
            "depth_distribution": dict(sorted(depth_counts.items())),
        })

    overlaps = []
    for first, second in itertools.combinations(scopes, 2):
        for kind in scopes[first]:
            common = scopes[first][kind] & scopes[second][kind]
            overlaps.append({"splits": [first, second], "kind": kind, "overlap_count": len(common)})
            if common:
                raise RuntimeError(f"cross_split_entity_overlap:{first}:{second}:{kind}:{list(common)[:5]}")

    (output_dir / "report" / "review_examples_16.json").write_text(json.dumps(examples, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = {
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(), "passed": True,
        "splits": split_reports, "cross_split_overlaps": overlaps,
        "unique_full_questions": len(question_hashes), "base_plan_count": 1200,
        "scope_limit": "10,000 question variants retain 1,200 verified base plans and their fixed MCP call graphs; wording diversity does not create new answer/tool graphs.",
        "mcp_transport": "all source-plan calls were replayed over stdio in the source release; this export does not execute new live queries.",
        "training_target": "next tool calls and empty-call stop; prompts/tool results excluded from loss; gold answers stored separately",
        "token_length_policy": "No tokenizer-based token-length measurement or truncation, per user instruction. OSS question-generation responses are capped at 2,200 output tokens; questions are capped at 750 characters. Tool results remain intact.",
        "source_validation": source_validation,
    }
    identity_path=ROOT/'source_identity_repair/report.json'
    if identity_path.exists():
        identity=json.loads(identity_path.read_text());report['source_identity_repair']=identity
        (output_dir/'report/source_identity_repair.json').write_text(json.dumps(identity,ensure_ascii=False,indent=2),encoding='utf-8')
    (output_dir / "report" / "dataset_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))

    artifacts = []
    for folder in ("inputs", "actions", "answers", "traces", "report"):
        for path in sorted((output_dir / folder).glob("*")):
            if path.is_file():
                data = path.read_bytes()
                artifacts.append({"path": str(path.relative_to(output_dir)), "bytes": len(data), "sha256": sha_bytes(data)})
    source_paths = [ROOT / name for name in (
        "replay_server.py", "build_specs.py", "expand_question_variants.py", "generate_questions.py", "review_questions.py", "export_dataset.py",
        "sft_data.py", "tool_catalog.json", "mcp_prompt_profiles.py", "run_v2_pipeline.py", "manifest.json", "README_v2.md",
    )]
    manifest = {
        "schema": "ktl_tool_policy_answer_key/v2_question_variants",
        "source_files": [{"path": path.name, "bytes": path.stat().st_size, "sha256": sha_bytes(path.read_bytes())} for path in source_paths],
        "artifacts": artifacts, "report": "report/dataset_audit.json", "training_executed": False,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
