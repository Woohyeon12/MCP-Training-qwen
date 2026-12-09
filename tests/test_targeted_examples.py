# 오답 집계 경계, 학습 건수, 새 문항의 독립 분기와 도구 근거를 빠르게 검증한다.
import json
import unittest
from types import SimpleNamespace

from failure_curriculum import signals
from targeted_examples import compose, mix_order


class TargetedExamples(unittest.TestCase):
    def test_review_excludes_identifiers_and_raw_arguments(self):
        # 식별자, 문항 원문, 특히 오류 메시지를 그대로 외부 프롬프트로 복사하지 않는다.
        report={"id":"secret-test-id","observed_calls":[{"sensitive":"raw question"}],
                "missing":[{"unmet_dependencies":["secret"],"required_arguments":{"value":"private"},
                            "observed_pattern":"same_tool_without_required_evidence"}],"first_ready_missing":["r1"],
                "context":{"turns":[{"input":5120}],"output_limit_turns":[],"blocked_turn":None},"premature":True,
                "termination":{"kind":"explicit_empty_calls_with_missing_evidence","flags":[],
                               "observed_signals":["previous_batch_included_empty_result","declared_no_remaining_requirements"]}}
        result=signals(report)
        self.assertEqual(set(result["observed"]),{"premature","dependency","empty_branch","arguments"})
        self.assertNotRegex(json.dumps(result),r"secret|private|raw question")
        report["premature"]=False;report["context"]["blocked_turn"]={"input":32000}
        self.assertEqual(signals(report)["observed"],["budget"])

    def test_paired_fit_preserves_all_parent_rows(self):
        previous=[str(i) for i in range(15)]
        order=mix_order(previous,["a","b"],10)
        self.assertEqual([k for k in order if k in previous],previous)
        self.assertEqual([order[4],order[9]],["a","b"])
        self.assertEqual(set(order[:10])&{"a","b"},{"a","b"})
        with self.assertRaises(ValueError):mix_order(previous,["1"],10)

    def test_composed_branches_use_new_observations_and_ids(self):
        # 두 원본이 모두 r1로 시작해도 새 정답 안에서 작업 ID·도구 호출 ID가 충돌하면 안 된다.
        def scenario(name,code):
            out={"rows":[code]}; call={"name":name,"arguments":{"code":code}}
            return {"id":code,"system":{"role":"system","content":"test"},"question":"조회 "+code,
                    "tasks":[{"id":"r1","tool":name,"goal":"목록 조회","after":[]}],
                    "calls":{"r1":(call,out)},"refs":{"r1":["/rows"]},"signatures":{name}}
        a,b=scenario("left","a"),scenario("right","b")
        engine=SimpleNamespace(clean=lambda x:x,backend=SimpleNamespace(TOOLS={n:lambda code:{"rows":[code]} for n in ("left","right")}))
        case=compose(a,b,"그리고",engine)
        m=case["messages"]
        self.assertEqual(json.loads(m[2]["content"])["update"]["execute"],["r1","r2"])
        state=json.loads(m[4]["content"])["update"]
        self.assertEqual(state["remaining"],[])
        self.assertEqual([r["call_id"] for r in state["evidence"]],["t0_0","t0_1"])
        b["calls"]["r1"][1]["rows"]=["wrong"]
        with self.assertRaisesRegex(ValueError,"MCP result"):compose(a,b,"그리고",engine)


if __name__=="__main__":
    unittest.main()
