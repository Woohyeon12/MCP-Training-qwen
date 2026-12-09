# 작은 기준 이력으로 조기 종료, 선행 조건, 토큰 한도, 도구 오류, 학습 입력의 정답 누출 방지를 확인한다.
import json
import unittest

from rollout_review import diagnose, summarize
from train_replay import train_case


# 기준 호출과 의존관계를 가진 최소 테스트용 요구를 만든다.
def gold(key, name, after=()):
    return {"id": key, "name": name, "arguments": {"id": key}, "depends_on": list(after)}


# 가공한 모델 결정 한 턴을 실제 평가 로그와 같은 필드로 구성한다.
def decision(n, text, calls, reason="stop", prompt=100, output=20):
    return {"round": n, "raw": text, "parsed_calls": calls, "finish_reason": reason,
            "prompt_tokens": prompt, "completion_tokens": output}


# 기준 요구와 결정 이력을 묶어 진단 함수가 읽을 문항과 실행 결과를 만든다.
def sample():
    case = {"id": "q", "gold_calls": [gold("g1", "search"), gold("g2", "detail", ["g1"])]}
    result = {"id": "q", "policy_success": False, "stopped": True, "premature_finish": True,
              "flags": [], "execution_errors": [], "missing_gold_ids": ["g2"],
              "actual_calls": [{"id": "policy_0_0", "name": "search", "arguments": {"q": "a"}, "output": {"rows": [1]}}],
              "equivalence_audit": [{"gold_id": "g1", "actual_id": "policy_0_0"}],
              "decisions": [decision(0, '{"plan":[{"tool":"search"}]}', [{}]),
                            decision(1, '{"update":{"done":["r1"],"remaining":[]},"tool_calls":[]}', [], prompt=180)]}
    return case, result


# 실제 관측과 모델이 보고한 상태가 어긋나는 사례를 진단하는지 확인한다.
class Review(unittest.TestCase):
    # 문맥 여유와 선행 근거가 있어도 필요한 조회 전에 종료한 경우를 식별하는지 확인한다.
    def test_early_stop_with_unused_context_and_available_dependency(self):
        case, result = sample()
        r = diagnose(case, result, 2000, 500)
        self.assertEqual(r["first_ready_missing"], ["g2"])
        self.assertEqual(r["missing"][0]["first_ready_turn"], 2)
        self.assertEqual(r["missing"][0]["initial_plan_tool_count"], 0)
        self.assertEqual(r["termination"]["kind"], "explicit_empty_calls_with_missing_evidence")
        self.assertEqual(r["termination"]["reported_remaining"], [])
        self.assertIn("required_tool_absent_from_initial_plan", r["termination"]["observed_signals"])
        self.assertEqual(r["context"]["turns"][-1]["free_after_output"], 1800)
        self.assertFalse(r["context"]["output_limit_turns"])

    # 병렬 조회, 초기 관측으로 충족된 조건, 끝내 충족하지 못한 조건을 서로 구별한다.
    def test_parallel_and_initial_or_missing_dependencies(self):
        case, result = sample()
        case["gold_calls"] += [gold("g3", "aggregate"), gold("g4", "child", ["g2"]), gold("g5", "other", ["known"])]
        case["initial_observations"] = [{"id": "known"}]
        result["missing_gold_ids"] += ["g3", "g4", "g5"]
        report = diagnose(case, result, 2000, 500)
        self.assertEqual(report["first_ready_missing"], ["g3", "g5"])
        g4 = next(m for m in report["missing"] if m["requirement"] == "g4")
        self.assertEqual(g4["unmet_dependencies"], ["g2"])
        self.assertIsNone(g4["first_ready_turn"])

    # 모델이 붙인 요구 ID가 정답 ID와 달라도 관측하지 않은 완료를 임의로 연결하지 않는지 검사한다.
    def test_model_requirement_ids_are_not_assumed_to_equal_gold_ids(self):
        case, result = sample()
        result["decisions"][0]["raw"] = '{"plan":[{"id":"local7","tool":"detail"}]}'
        result["decisions"][1]["raw"] = '{"update":{"done":["local7"],"remaining":[]},"tool_calls":[]}'
        report = diagnose(case, result, 2000, 500)
        self.assertEqual(report["missing"][0]["first_reported_done_without_coverage"], 2)
        case["gold_calls"].append(gold("another", "detail"))
        result["missing_gold_ids"].append("another")
        self.assertTrue(all(x["first_reported_done_without_coverage"] is None for x in diagnose(case,result,2000,500)["missing"]))

    # 동등한 검색 결과와 실패한 호출 시도를 누락 원인에 올바르게 반영하는지 검사한다.
    def test_equivalent_search_and_failed_attempt(self):
        case, result = sample()
        result["equivalence_audit"].append({"gold_id": "g2", "actual_id": "policy_0_0"})
        result.update(missing_gold_ids=[], policy_success=True, premature_finish=False)
        self.assertEqual(diagnose(case, result, 2000, 500)["missing"], [])
        result["equivalence_audit"].pop()
        result.update(missing_gold_ids=["g2"], policy_success=False, premature_finish=True)
        result["execution_errors"] = [{"round": 1, "call": {"name": "detail", "arguments": {"id": "g2"}}, "error": "unknown_id"}]
        self.assertEqual(diagnose(case, result, 2000, 500)["missing"][0]["observed_pattern"], "matching_call_errored")

    # 전송 전 문맥 초과와 출력 한도에서 잘려 파싱이 실패한 경우를 따로 기록하는지 확인한다.
    def test_blocked_unsent_context_and_parse_cap(self):
        case, result = sample()
        result.update(stopped=False, premature_finish=False, flags=["context_overflow_no_truncation"])
        report = diagnose(case, result, 2000, 500)
        self.assertEqual(report["termination"]["turn"], 3)
        self.assertEqual(report["context"]["blocked_turn"], {"turn": 3, "input": None, "minimum_input": 1501, "request_sent": False})
        self.assertEqual(summarize([report])["by_peak_input_tokens"]["unknown_peak"]["cases"], 1)
        self.assertEqual(diagnose(case, result, 2000, 500, 1700)["context"]["blocked_turn"]["input"], 1700)
        result.update(flags=["output_parse_failure"])
        result["decisions"][-1] = decision(1, '{"tool_calls":', None, "length", 200, 500)
        report = diagnose(case, result, 2000, 500)
        self.assertEqual(report["termination"]["kind"], "output_limit_and_parse_failure")
        self.assertEqual(summarize([report])["context_blocked_cases"], 0)
        self.assertEqual(summarize([report])["output_limit_cases"], 1)

    # 정답 계획이 직접 실행 입력으로 새지 않고 오류로 마스킹한 턴의 호출도 실제 관측으로 확인된 부분만 복원되는지 검사한다.
    def test_train_replay_has_only_public_prefix_and_validated_partial_masked_call(self):
        # 테스트 대화에 넣을 역할과 내용을 실제 메시지 형태로 조립한다.
        def msg(role, data):
            return {"role": role, "content": json.dumps(data)}
        items = [{"role": "system", "content": 'system\n[사용 가능한 MCP 도구]\n[{"name":"lookup"}]'},
                 {"role": "user", "content": "Q"}]
        tasks = [{"id": key, "tool": "lookup", "after": []} for key in ("r1","r2","optional")]
        # 계획·업데이트·도구 호출이 있는 모의 assistant 턴을 구성한다.
        def step(rid, value, plan=None):
            call = {"name": "lookup", "arguments": {"id": value}}
            note = {"update": {"execute": [rid], "evidence": []}, "tool_calls": [call]}
            if plan:
                note["plan"] = plan
            return [msg("assistant", note), msg("tool", {"results": [{"call_id": value, "tool": "lookup",
                                      "arguments": call["arguments"], "output": {"found": True}}]})]
        items += step("r1", "a", tasks) + step("r2", "b")
        items.append(msg("assistant", {"update": {"execute": [], "evidence": [{"requirement": "r1", "call_id": "a"}]}, "tool_calls": []}))
        row = {"id": "q", "messages": items, "supervised_message_indices": [4, 6]}
        case = train_case(row)
        self.assertEqual([m["role"] for m in case["messages"]], ["system","user"])
        self.assertEqual([c["id"] for c in case["gold_calls"]], ["r1","r2"])
        self.assertEqual(case["reference_without_call"], ["optional"])


if __name__ == "__main__":
    unittest.main()
