"""Regression coverage for first missed turns, conditional completion, and recovery labels."""
import json
import unittest
from unittest.mock import patch

from omission_data import conditional_evidence, repair_view, target_options
from omission_review import earliest_public_error, review_episode
from omission_semantics import evidence_bound, mechanical_rejections, row_context


def action(name):
    return {"name":name,"arguments":{}}


def training_row():
    plan=[{"id":k,"tool":k,"goal":k,"after":[] if k=="list" else ["list"]} for k in ("list","a","b")]
    def note(done,remain,run,evidence):
        return {"update":{"done":done,"remaining":remain,"execute":run,"evidence":evidence},"tool_calls":[action(k) for k in run]}
    def ev(req,cid):
        return {"requirement":req,"call_id":cid,"pointer":"/rows"}
    first=note([],["list","a","b"],["list"],[]);first["plan"]=plan
    second=note(["list"],["a","b"],["a","b"],[ev("list","t0_0")])
    last=note(["list","a","b"],[],[],[ev("a","t1_0"),ev("b","t1_1")])
    messages=[{"role":"system","content":"system"},{"role":"user","content":"question"}]
    positive=[]
    for t,n in enumerate((first,second,last)):
        positive.append(len(messages));messages.append({"role":"assistant","content":json.dumps(n)})
        if n["tool_calls"]:
            records=[{"call_id":f"t{t}_{j}","tool":c["name"],"arguments":{},"output":{"rows":[c["name"]]}}
                     for j,c in enumerate(n["tool_calls"])]
            messages.append({"role":"tool","tool_call_id":f"t{t}","content":json.dumps({"results":records})})
    return {"id":"train","messages":messages,"supervised_message_indices":positive,"masked_assistant_indices":[]}


class OmissionFeedback(unittest.TestCase):
    def test_semantically_reversed_draft_cannot_enter_training(self):
        ctx={"selected_goal":{"goal":"첫 특허의 본문 잘림 여부 확인"},"target_tool":"patent","other_targets_in_same_batch":["다른 특허"]}
        self.assertTrue(mechanical_rejections("첫 특허 본문이 완전한 경우에만 잘림 여부를 판단한다.",ctx))
        self.assertTrue(mechanical_rejections("첫 특허 자료가 불완전하면 다음 조회를 건너뛰고 마무리한다.",ctx))
        self.assertTrue(mechanical_rejections("모든 누락된 산출물을 최초 계획과 연결한다.",ctx))
        self.assertFalse(mechanical_rejections("첫 특허의 본문 잘림 표시는 해당 상세 반환에서 확인하고 미확인 항목은 남긴다.",ctx))

    def test_constrained_teacher_choice_is_bound_to_the_same_target_and_real_observation(self):
        row=training_row();t=target_options(row,"false_completion")[0]
        item={"id":row["id"],"kind":"false_completion","target":t};ctx=row_context(row,item,{"instruction":"근거 대조"})
        def choose(name,prompt,material,schema,check):
            decision={"emphasis":"reopen_target","evidence":"/rows"};check(decision)
            self.assertEqual(schema["properties"]["evidence"]["enum"],["/rows"])
            return decision,{"response_id":"example"}
        with patch("omission_data.cached_oss",side_effect=choose):
            result=evidence_bound(item,row,ctx,{"clause":"일반 문구"},[])
        self.assertIn(t["rid"],result["clause"])
        self.assertEqual(result["semantic_review"]["method"],"evidence_bound_choice")

    def test_incomplete_batch_is_localized_before_terminal_turn(self):
        gold=[{"id":k,"name":k,"arguments":{}} for k in ("a","b","c")]
        plan=[{"id":k,"tool":k} for k in ("a","b")]
        d=[{"raw":json.dumps({"plan":plan,"update":{"execute":["a","b"]}}),"parsed_calls":[action("a")],"prompt_sha256":"one"},
           {"raw":json.dumps({"update":{"done":["b"]}}),"parsed_calls":[],"prompt_sha256":"two"}]
        row={"decisions":d,"missing_gold_ids":["b","c"],"equivalence_audit":[],"premature_finish":True}
        points=[{"turn":1,"ready":{"b","c"},"newly":{"a"},"state":"x","stop":False},
                {"turn":2,"ready":{"b","c"},"newly":set(),"state":"y","stop":True}]
        with patch("decision_review.timeline",return_value=points):
            r=review_episode({"id":"one","question":"q","gold_calls":gold},row,None,
                             lambda c,v,t,opts:{g["id"] for g in opts},"unresolved")
        events={v["requirement"]:v for v in r["events"]}
        self.assertEqual(set(events),{"b","c"})
        self.assertEqual((events["b"]["kind"],events["b"]["first_missed_turn"],events["b"]["false_done_turn"]),
                         ("false_completion",1,2))
        self.assertEqual((events["c"]["kind"],events["c"]["review_turn"]),("plan_omission",1))
        self.assertTrue(all(v["confirmed_omission"] for v in events.values()))
        # Merely choosing a different legal ordering is not a mistake in that earlier turn.
        d[0]["raw"]=json.dumps({"plan":plan,"update":{"execute":["a"]}})
        with patch("decision_review.timeline",return_value=points):
            delayed=review_episode({"id":"one","question":"q","gold_calls":gold},row,None,
                                   lambda c,v,t,opts:{g["id"] for g in opts},"unresolved")
        b=next(e for e in delayed["events"] if e["requirement"]=="b")
        self.assertEqual((b["first_executable_turn"],b["first_missed_turn"],b["review_turn"]),(1,2,2))

    def test_does_not_guess_a_turn_for_an_unreachable_target(self):
        d={"raw":"{}","parsed_calls":[],"prompt_sha256":"x"}
        case={"id":"id","question":"q","gold_calls":[{"id":"x","name":"x","arguments":{}}]}
        row={"decisions":[d],"missing_gold_ids":["x"],"equivalence_audit":[],"premature_finish":True}
        point={"turn":1,"ready":set(),"newly":set(),"state":"x","stop":True}
        with patch("decision_review.timeline",return_value=[point]):
            ev=review_episode(case,row,None,lambda *args:self.fail("dependency not ready"),"unresolved")["events"][0]
        self.assertEqual(ev["kind"],"observed_omission")
        self.assertIsNone(ev["review_turn"])
        self.assertTrue(ev["confirmed_omission"])
        ev.update(false_done_turn=2,review_turn=5,first_missed_turn=5)
        earliest_public_error(ev)
        self.assertEqual((ev["review_turn"],ev["first_missed_turn"]),(2,5))

    def test_original_gold_is_executed_once_and_false_done_is_only_context(self):
        row=training_row();t=target_options(row,"false_completion")[0];rid=t["rid"]
        view,sites=repair_view(row,t)
        masked,=view["masked_assistant_indices"];positive=set(view["supervised_message_indices"])
        notes=lambda i:json.loads(view["messages"][i]["content"])
        self.assertNotIn(masked,positive)
        self.assertIn(rid,notes(masked)["update"]["done"])
        self.assertNotIn(rid,notes(masked)["update"]["execute"])
        recovery=notes(sites["recovered"])
        self.assertEqual(recovery["update"]["execute"],[rid])
        self.assertNotIn(rid,recovery["update"]["done"])
        self.assertIn(rid,notes(sites["verified"])["update"]["done"])
        self.assertTrue(set(sites.values())<=positive)
        references=[record for msg in view["messages"] if msg["role"]=="tool"
                    for record in json.loads(msg["content"])["results"]]
        self.assertCountEqual([r["tool"] for r in references],["list","a","b"])
        self.assertEqual(len({r["call_id"] for r in references}),3)

    def test_conditional_skip_requires_empty_observed_prerequisite(self):
        row=training_row();m=row["messages"];ix=row["supervised_message_indices"][1]
        n=json.loads(m[ix]["content"]);n["update"]["evidence"].append({"requirement":"b","call_id":"t0_0","pointer":"/rows"})
        m[ix]["content"]=json.dumps(n)
        self.assertIsNone(conditional_evidence(row))
        original=json.loads(m[ix-1]["content"]);original["results"][0]["output"]["rows"]=[]
        m[ix-1]["content"]=json.dumps(original)
        waivers=conditional_evidence(row)
        self.assertEqual([(r,p,k) for r,p,k,_ in waivers],[("b","list","/rows")])
