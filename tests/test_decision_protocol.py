"""검산·통계·보관·고정 패널의 오판 사례를 회귀 검사한다."""
import sys
import unittest
import json
import sqlite3
from pathlib import Path
from unittest.mock import patch

import paired
from contrast_data import graph
from decision_review import review
from curriculum import parallel_write
from locked_panel import fixtures, simulate
from selection import method_gain


class DecisionProtocol(unittest.TestCase):
    def test_matched_intervals_and_edges(self):
        def pair(b,c):
            a={i:("g",i>=b,False,0) for i in range(max(1,b+c))}
            z={i:("g",i<b,False,0) for i in a}
            if not b+c:z=dict(a)
            return paired.table(a,z,a)
        t=pair(47,18)
        self.assertEqual((t["fixed"],t["regressed"],t["net"]),(47,18,29))
        self.assertAlmostEqual(t["matched_odds"],47/18)
        self.assertAlmostEqual(t["odds_ci95"][0],1.49,places=2)
        self.assertEqual(pair(2,0)["odds_state"],"infinite")
        self.assertEqual(pair(0,0)["odds_state"],"undefined")
        self.assertEqual(pair(0,3)["odds_ci95"][0],0.)

    def test_calls_after_coverage_ignore_parallel_order(self):
        case={"gold_calls":[{"id":"x"},{"id":"y"}]}
        r={"actual_calls":[{"id":"policy_1_0"},{"id":"policy_1_1"}],
           "equivalence_audit":[{"gold_id":"x","actual_id":"policy_1_0"},{"gold_id":"y","actual_id":"policy_1_1"}],
           "decisions":[{"round":1,"parsed_calls":[{},{}]},{"round":2,"parsed_calls":[{}]}]}
        self.assertEqual(paired.excess(case,r),1)
        r["equivalence_audit"].pop()
        self.assertEqual(paired.excess(case,r),0)

    def test_unresolved_does_not_become_a_lesson(self):
        e=dict(labels=["dependency"],same_public_state=False,event="e1",turn=2)
        with patch("decision_review.request",side_effect=AssertionError("unwarranted model inference")):
            self.assertEqual(review({"events":[e],"reference":"reference_replay_failed"})["status"],"unresolved")

    def test_invalid_review_is_persisted_and_next_item_can_be_verified(self):
        # 서로 다른 사건의 라벨을 섞는 실제 실패를 재현한다. 긍정 판정·보류 모두 재개 시 덮어쓰지 않는다.
        def sample(key,events):
            return dict(id=key,successes=2,reference="successful_peer",events=[
                dict(event=event,labels=[label],same_public_state=True,turn=i+1) for i,(event,label) in enumerate(events)])
        a=sample("0000001",[("e1","dependency"),("e2","arguments")])
        b=sample("0000002",[("e3","dependency")])
        def fake(route,args,timeout):
            events=json.loads(args["messages"][1]["content"])["events"]
            invalid=events[0]["event"]=="e1"
            answer=dict(event=events[0]["event"],primary="arguments" if invalid else "dependency",secondary="none")
            return {"id":"test","model":"test","choices":[{"finish_reason":"stop","message":{"tool_calls":[
                    {"function":{"name":"review_observed_turn","arguments":json.dumps(answer)}}]}}]}
        with sqlite3.connect(":memory:") as db, patch("curriculum.api",side_effect=fake) as api:
            db.execute("create table units(kind text,id text,payload text,primary key(kind,id))")
            parallel_write(db,"test",[a,b],review)
            scores={k:json.loads(v) for k,v in db.execute("select id,payload from units")}
            self.assertEqual(scores[a["id"]]["status"],"abstained")
            self.assertEqual(scores[a["id"]]["primary"],"abstain")
            self.assertEqual(len(scores[a["id"]]["receipts"][0]["corrections"]),5)
            self.assertEqual(scores[b["id"]]["status"],"verified")
            parallel_write(db,"test",[a,b],review)
            self.assertEqual(api.call_count,6)

    def test_transport_failure_is_not_a_teacher_abstention(self):
        e=dict(labels=["arguments"],same_public_state=True,event="e1",turn=1)
        with patch("decision_review.request",side_effect=OSError("connection closed")),self.assertRaises(OSError):
            review(dict(id="0000003",reference="successful_peer",successes=1,events=[e]))

    def test_gate_keeps_incumbent_if_practical_regresses(self):
        gs={"all1500":{"net":15,"early":[5,5],"post_complete_cases":[2,2]},"practical500":{"net":-1}}
        self.assertFalse(paired.qualifies(gs));gs["practical500"]["net"]=0
        self.assertTrue(paired.qualifies(gs));gs["all1500"]["early"]=[5,6]
        self.assertFalse(method_gain(gs))

    def test_heldout_real_order_and_termination(self):
        from types import SimpleNamespace
        import json
        mock=SimpleNamespace(prepare=lambda h,t:h,append_step=lambda *a:None)
        with patch.dict(sys.modules,{"protocol":mock}):
            panel,db=fixtures()
            self.assertEqual(len(panel),32)
            for c in panel:
                steps=[[a] for a in c["required"]]+[[]]
                make=lambda s:lambda messages:{"text":json.dumps({"tool_calls":next(s)}),"finish_reason":"stop"}
                self.assertTrue(simulate(c,db,make(iter(steps)))["correct"])
                self.assertTrue(simulate(c,db,make(iter([[]])))["early"])
            c=panel[0]; r=simulate(c,db,make(iter([[c["required"][-1]]])))
            self.assertIn("unobserved_identifier",r["flags"])

