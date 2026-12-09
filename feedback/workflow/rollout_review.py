# 모델이 공개한 결정·도구 호출·관측값과 기준 호출을 비교해 오답 원인을 기록한다. 평가 이력과 학습 이력에서 같은 진단 함수를 쓴다.
"""Explain a closed-loop result using the frozen grader's evidence and actual decisions."""
import argparse
import gzip
import json
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

from shared import RUN, digest, read, write


VERSION = "mcp-rollout-review-v1"


# 응답에서 공개된 계획·업데이트·도구 호출 JSON을 읽는다. 추론 태그와 코드 블록을 걷어낸 뒤 해석할 수 없는 출력은 빈 객체로 처리한다.
def public_note(decision):
    raw = decision.get("raw", decision.get("text", "")).strip()
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
    if raw.startswith("```") and raw.endswith("```"):
        raw = raw.partition("\n")[2][:-3].strip()
    try:
        note = json.loads(raw)
    except ValueError:
        return {}
    if note == []:
        return {"tool_calls": []}
    return note if isinstance(note, dict) else {}


# 호출 인수와 반환 건수·발견 여부를 남겨 문서 본문 전체를 복제하지 않고도 조회 결과를 확인할 수 있게 한다.
def observation(call):
    """Keep the observed result shape without copying document bodies into the review."""
    output = call.get("output")
    item = {"id": call["id"], "tool": call["name"], "arguments": call.get("arguments", {})}
    if isinstance(output, dict):
        if isinstance(output.get("rows"), list):
            item["returned_rows"] = len(output["rows"])
        if isinstance(output.get("found"), bool):
            item["found"] = output["found"]
    return item


# 한 문항에서 확보한 근거, 놓친 호출, 종료 신호, 입력·출력 토큰을 실제 결정 턴과 연결한다.
def diagnose(case, result, context_limit, max_new, blocked_prompt_tokens=None):
    if result["id"] != case["id"]:
        raise ValueError("Trajectory and reference IDs differ")
    decisions = result["decisions"]
    references = {c["id"]: c for c in case["gold_calls"]}
    missing = set(result["missing_gold_ids"])
    observed_at = {c["id"]: 0 for c in case.get("initial_observations", [])}
    observed = []
    for call in result["actual_calls"]:
        match = re.fullmatch(r"policy_(\d+)_(\d+)", call["id"])
        if not match:
            raise ValueError("Unknown closed-loop call ID: " + call["id"])
        turn = int(match[1]) + 1
        observed_at[call["id"]] = turn
        observed.append({"turn": turn, **observation(call)})
    # 동등한 다른 조회 경로도 공식 채점기의 대응표를 따른다.
    covered_at = {r["gold_id"]: observed_at[r["actual_id"]] for r in result["equivalence_audit"]}
    if set(references) - set(covered_at) != missing or set(covered_at) - set(references):
        raise ValueError("Missing references disagree with the grader's equivalence audit")
    attempted = [{"turn": e["round"] + 1, "tool": e["call"]["name"],
                  "arguments": e["call"]["arguments"], "error": e["error"]} for e in result["execution_errors"]]
    notes = [public_note(d) for d in decisions]
    first_note = notes[0] if notes else {}
    plan = first_note.get("plan")
    plan_tools = Counter(t.get("tool") for t in plan if isinstance(t, dict) and isinstance(t.get("tool"), str)) if isinstance(plan, list) else None
    required_tools = Counter(c["name"] for c in references.values())
    # 기준 호출과 동등하다고 채점된 결과 또는 초기 관측이 처음 확보된 턴을 찾는다.
    def satisfied_turn(dep):
        return covered_at.get(dep, observed_at.get(dep))
    omissions = []
    for rid, gold in references.items():
        if rid not in missing:
            continue
        deps = gold.get("dependencies", gold.get("depends_on", []))
        blocked = [dep for dep in deps if satisfied_turn(dep) is None]
        # 선행 근거가 관측된 다음 결정 턴이 이 조회를 처음 실행할 수 있는 시점이다.
        ready = None if blocked else 1 + max((satisfied_turn(dep) for dep in deps), default=0)
        matching = [c for c in observed if c["tool"] == gold["name"]]
        attempted_errors = [c for c in attempted if c["tool"] == gold["name"]]
        exact_errors = [c for c in attempted_errors if c["arguments"] == gold["arguments"]]
        local_req = None
        # 도구가 유일하게 대응할 때만 모델 계획의 요구 ID를 연결한다. 모델 ID와 답지 ID를 임의로 같은 값으로 취급하지 않는다.
        if plan_tools and not case.get("private_interface") and plan_tools[gold["name"]] == required_tools[gold["name"]] == 1:
            local_req = next(t.get("id") for t in plan if isinstance(t, dict) and t.get("tool") == gold["name"])
        false_done = next((d["round"]+1 for d, note in zip(decisions, notes)
                           if local_req and isinstance(note.get("update"), dict) and isinstance(note["update"].get("done"), list)
                           and local_req in note["update"]["done"]), None)
        if blocked:
            condition = "unmet_prerequisite"
        elif exact_errors:
            condition = "matching_call_errored"
        elif matching:
            condition = "same_tool_without_required_evidence"
        elif attempted_errors:
            condition = "same_tool_attempt_errored"
        elif attempted and case.get("private_interface"):
            condition = "unresolved_public_tool_error"
        else:
            condition = "no_observed_call_for_tool"
        omissions.append({"requirement": rid, "tool": gold["name"], "required_arguments": gold["arguments"],
                          "depends_on": deps, "unmet_dependencies": blocked, "first_ready_turn": ready,
                          "initial_plan_tool_count": plan_tools[gold["name"]] if plan_tools is not None and not case.get("private_interface") else None,
                          "reference_tool_count": required_tools[gold["name"]],
                          "model_requirement_by_unique_tool": local_req, "first_reported_done_without_coverage": false_done,
                          "observed_pattern": condition, "same_tool_call_ids": [c["id"] for c in matching],
                          "different_argument_keys": {c["id"]: sorted(k for k in set(c["arguments"]) | set(gold["arguments"])
                              if k not in c["arguments"] or k not in gold["arguments"] or c["arguments"][k] != gold["arguments"][k]) for c in matching},
                          "same_tool_error_turns": [c["turn"] for c in attempted_errors]})
    flags = result["flags"]
    last = decisions[-1] if decisions else {}
    last_note = notes[-1] if notes else {}
    update = last_note.get("update")
    update = update if isinstance(update, dict) else {}
    capped = [d["round"] + 1 for d in decisions if d.get("finish_reason") == "length"]
    # 입력 문맥 초과, 출력 파싱 실패, 답이 잘린 종료, 빈 호출로 인한 조기 종료를 구별한다.
    if "context_overflow_no_truncation" in flags:
        exit_kind = "input_plus_output_reservation_exceeded_context"
    elif "output_parse_failure" in flags:
        exit_kind = "output_limit_and_parse_failure" if last.get("finish_reason") == "length" else "output_parse_failure"
    elif "incomplete_final_response" in flags:
        exit_kind = "output_limit_incomplete_final"
    elif flags:
        exit_kind = flags[0].split(":", 1)[0]
    elif result["stopped"] and missing:
        exit_kind = "explicit_empty_calls_with_missing_evidence" if last_note.get("tool_calls") == [] else "parser_stop_with_missing_evidence"
    elif result["stopped"]:
        exit_kind = "evidence_complete_stop"
    else:
        exit_kind = "unclassified_end"
    turns = []
    for d in decisions:
        prompt, out = d.get("prompt_tokens"), d.get("completion_tokens")
        turns.append({"turn": d["round"] + 1, "input": prompt, "output": out, "finish_reason": d.get("finish_reason"),
                      "free_after_output_reservation": context_limit - prompt - max_new if prompt is not None else None,
                      "free_after_output": context_limit - prompt - out if prompt is not None and out is not None else None})
    blocked_turn = None
    if "context_overflow_no_truncation" in flags:
        blocked_turn = {"turn": (turns[-1]["turn"] if turns else 0) + 1,
                        "input": blocked_prompt_tokens, "minimum_input": context_limit - max_new + 1, "request_sent": False}
    exit_turn = blocked_turn["turn"] if blocked_turn else (turns[-1]["turn"] if turns else None)
    signals = []
    if result["stopped"] and omissions:
        if update.get("remaining") == []:
            signals.append("declared_no_remaining_requirements")
        elif isinstance(update.get("remaining"), list) and update["remaining"]:
            signals.append("declared_remaining_requirements_at_stop")
        if any(m["initial_plan_tool_count"] == 0 for m in omissions):
            signals.append("required_tool_absent_from_initial_plan")
        if not observed and not attempted:
            signals.append("no_tool_executed_in_rollout")
        if exit_turn and any(c["turn"] == exit_turn-1 and (c.get("returned_rows") == 0 or c.get("found") is False) for c in observed):
            signals.append("previous_batch_included_empty_result")
    ready_turns = [m["first_ready_turn"] for m in omissions if m["first_ready_turn"] is not None]
    earliest = min(ready_turns, default=None)
    return {"id": result["id"], "success": result["policy_success"], "premature": result["premature_finish"],
            "missing": omissions, "first_ready_missing": [m["requirement"] for m in omissions if earliest is not None and m["first_ready_turn"] == earliest],
            "observed_calls": observed, "execution_errors": attempted,
            "termination": {"kind": exit_kind, "turn": exit_turn, "observed_signals": signals,
                            "flags": flags, "stopped": result["stopped"], "reported_done": update.get("done"),
                            "reported_remaining": update.get("remaining"), "reported_evidence": update.get("evidence"),
                            "explicit_empty_calls": last_note.get("tool_calls") == [],
                            "strict_plan_error": last.get("strict_plan_error")},
            "context": {"limit": context_limit, "output_limit": max_new, "turns": turns,
                        "output_limit_turns": capped, "blocked_turn": blocked_turn}}


# 문항별 진단을 모아 조기 종료와 오답 원인, 누락 도구, 문맥 사용량 분포를 집계한다.
def summarize(records):
    totals = Counter()
    exits = Counter()
    tools = Counter()
    peaks = {"correct": [], "incorrect": []}
    bins = {name: {"cases": 0, "incorrect": 0, "premature": 0} for name in
            ("<4096", "4096-8191", "8192-16383", "16384+", "unknown_peak")}
    for r in records:
        totals["cases"] += 1
        totals["incorrect"] += int(not r["success"])
        totals["premature"] += int(r["premature"])
        totals["output_limit_cases"] += bool(r["context"]["output_limit_turns"])
        blocked = r["context"]["blocked_turn"]
        totals["context_blocked_cases"] += bool(blocked)
        lengths = [t["input"] for t in r["context"]["turns"] if t["input"] is not None]
        if blocked and blocked["input"] is not None:
            lengths.append(blocked["input"])
        peak_known = bool(lengths) and (not blocked or blocked["input"] is not None)
        if peak_known:
            peaks["correct" if r["success"] else "incorrect"].append(max(lengths))
        bucket = "unknown_peak"
        if peak_known:
            bucket = next((name for upper, name in ((4096,"<4096"),(8192,"4096-8191"),(16384,"8192-16383"))
                           if max(lengths) < upper), "16384+")
        b = bins[bucket]
        b["cases"] += 1
        b["incorrect"] += int(not r["success"])
        b["premature"] += int(r["premature"])
        if not r["success"]:
            exits[r["termination"]["kind"]] += 1
            tools.update(m["tool"] for m in r["missing"])
    quantiles = {}
    for group, values in peaks.items():
        values.sort()
        quantiles[group] = {"n": len(values), "p50": values[(len(values)-1)//2] if values else None,
                            "p95": values[(95*len(values)+99)//100-1] if values else None}
    return {**totals, "wrong_exit_reasons": dict(exits.most_common()), "missing_tool_instances": dict(tools.most_common()),
            "peak_measured_input_tokens": quantiles, "by_peak_input_tokens": bins}


# 후보의 1,500문항 이력을 다시 읽고 오답만 압축 저장한다. 오답·조기 종료 집계가 공식 점수와 같은지 검산한다.
# 평가 원문은 진단 보관소에 둔다. 다섯 후보의 오답 리뷰에는 비식별화한 실행 신호만 사용한다.
def archive_benchmark(trial, panel):
    from benchmark1500 import CASE_SHA
    out = trial / "policy1500"
    predictions = out / "episodes.jsonl.gz"
    proof = read(out / "summary.json")
    config = read(out / "run_config.json")
    binding = read(out / "binding.json")
    sha = digest(predictions)
    if (sha != proof["predictions_sha256"] or config["cases_sha256"] != CASE_SHA or
            config["truncation"] or binding["adapter_sha256"] != proof["adapter_sha256"]):
        raise ValueError("Stored trajectories do not match the frozen evaluation")
    result_file = out / "wrong-review.jsonl.gz"
    summary_file = out / "wrong-review-summary.json"
    reports = []
    with tempfile.NamedTemporaryFile(dir=out, prefix=".wrong-review-", delete=False) as temp:
        tmp = Path(temp.name)
    try:
        with tmp.open("wb") as sink, gzip.GzipFile(fileobj=sink, filename="", mode="wb", mtime=0) as archive, gzip.open(predictions, "rt", encoding="utf-8") as src:
            for case, row in zip(panel, map(json.loads, src), strict=True):
                if row["model"] != binding["model"]:
                    raise ValueError("Trajectory has the wrong model tag")
                report = diagnose(case, row, config["context"], config["args"]["max_new"])
                reports.append(report)
                if not report["success"]:
                    report["dataset"] = case["dataset"]
                    archive.write((json.dumps(report, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
        summary = summarize(reports)
        if (summary["cases"] != proof["summary"]["n"] or summary["incorrect"] != summary["cases"] - proof["summary"]["correct"]
                or summary["premature"] != proof["summary"]["premature"]):
            raise ValueError("Diagnosis changed the official score")
        tmp.replace(result_file)
        write(summary_file, {"protocol": VERSION, "scope": "evaluation_only", "trajectory_sha256": sha,
                             "adapter_sha256": proof["adapter_sha256"], "review_sha256": digest(result_file), **summary})
        return summary
    finally:
        tmp.unlink(missing_ok=True)


# 평가와 임시 가중치 정리가 끝난 후보를 찾아 진단이 없거나 원본 지문이 달라진 것만 다시 분석한다.
def archive_completed(strict=True):
    from benchmark1500 import cases
    panel = None
    for proof_path in sorted(RUN.glob("round-*/trials/*/policy1500/summary.json")):
        if not (proof_path.parent/"temp-weights-released.json").is_file():
            continue
        trial = proof_path.parents[1]
        receipt = proof_path.parent/"wrong-review-summary.json"
        archive = proof_path.parent/"wrong-review.jsonl.gz"
        if receipt.is_file() and archive.is_file():
            prior = read(receipt)
            if (prior.get("protocol") == VERSION and prior.get("trajectory_sha256") == read(proof_path)["predictions_sha256"]
                    and prior.get("review_sha256") == digest(archive)):
                continue
        if panel is None:
            panel = cases()
        try:
            summary = archive_benchmark(trial, panel)
        except (KeyError, OSError, ValueError) as error:
            if strict:
                raise
            print(f"Wrong-answer audit pending for {trial}: {error}", file=sys.stderr, flush=True)
            continue
        print(json.dumps({"trial": str(trial.relative_to(RUN)), **summary}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Audit completed 1,500-case evaluations without model inference")
    parser.add_argument("--completed", action="store_true", required=True)
    parser.parse_args()
    archive_completed()
