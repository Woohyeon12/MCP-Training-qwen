"""Offline checks. No model, database answers or GPU needed."""
import tempfile
from pathlib import Path
import json
import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import recovery_turns as turns
import recovery_pool as pool
from error_correction import Skip


def dec(n,calls=True,remaining=True):
    answer={"update":{"remaining":["b"] if remaining else [],"done":[],"execute":[],"evidence":[]},
            "tool_calls":[{"name":"fetch","arguments":{}}] if calls else []}
    return {"text":json.dumps(answer),"prompt_sha256":str(n),"finish_reason":"stop",
            "strict_plan_error":None,"parse_error":None,"reused_identical_prompt_response":False}


def finished():
    return {"decisions":[dec(0),dec(1),dec(2,False,False)],"stopped":True,"flags":[],
            "strict_execution_success":True,"execution_errors":[],"premature_finish":False,
            "missing_gold_ids":[],"off_reference_call_ids":["policy_0_0"]}


class RecoveryStudy(unittest.TestCase):
    def test_multiple_sites_no_new_trajectory(self):
        tr={"decisions":[dec(0),dec(1),dec(2),dec(3,False,False)],"premature_finish":True}
        self.assertEqual(list(turns.candidates(tr,1,"wrong_arguments")),
            [(1,"first","wrong_arguments"),(2,"retry","retry_after_error"),(3,"terminal","false_completion")])
        tr["decisions"][-1]=dec(3,False,True)
        self.assertEqual(list(turns.candidates(tr,1,"wrong_arguments"))[-1][2],"remaining_stop")

    def test_leaves_real_stop_to_parent(self):
        tr=finished()
        ids=[]
        def generate(tokens):
            ids.append(tokens)
            return {"text":tr["decisions"][-1]["text"]}
        engine=SimpleNamespace(generate=generate,A=SimpleNamespace(response_cache=[]),
                               TOK=SimpleNamespace(encode=lambda *a,**k:[0]))
        item={"id":"abc","trace":tr,"turn":1,"case":{},"spec":{"suffix":["NEVER USE"]}}
        record={"answer":json.loads(dec(1)["text"])}
        parent={"adapter_sha256":"sha"}
        def evaluate(e,case,cb):
            self.assertEqual(cb([10])["text"],dec(0)["text"])
            self.assertEqual(json.loads(cb([11])["text"]),record["answer"])
            self.assertEqual(cb([12])["text"],dec(2,False,False)["text"])
            return tr
        with patch.object(turns,"evaluate",evaluate):
            proof=turns.rollout(engine,item,record,parent)
        self.assertTrue(proof["ok"])
        self.assertEqual(ids,[[12]])
        self.assertEqual(proof["forced_reference_suffix_calls"],0)
        turns.check_proof(item,record,proof,parent)
        for key,val in (("model","other"),("live_turns",0),("source_sha256","bad"),
                        ("answer_sha256","bad"),("missing",["q"]),("forced_reference_suffix_calls",1)):
            with self.assertRaises(Skip):turns.check_proof(item,record,{**proof,key:val},parent)

    def test_reject_completion_and_cache_errors(self):
        self.assertTrue(turns.continuation_ok(finished(),1))
        for k,v in (("missing_gold_ids",["x"]),("premature_finish",True),("flags",["length"]),
                    ("execution_errors",[{}]),("off_reference_call_ids",["policy_2_0"]),("stopped",False)):
            self.assertFalse(turns.continuation_ok({**finished(),k:v},1))
        for k,v in (("finish_reason","length"),("parse_error","x"),("strict_plan_error","bad"),
                    ("reused_identical_prompt_response",True)):
            r=finished();r["decisions"][-1][k]=v
            self.assertFalse(turns.continuation_ok(r,1))
        r=finished();r["decisions"][-1]=dec(2,False,True)
        self.assertFalse(turns.continuation_ok(r,1))

    def test_cache_is_not_live(self):
        e=SimpleNamespace(A=SimpleNamespace(response_cache=["previous"]))
        with self.assertRaises(Skip):turns.rollout(e,{"turn":0,"trace":finished()},{"answer":{}},{})

    def test_quota_and_redistribution(self):
        def bank(name,n):
            return [{"id":name+str(i),"group":name+str(i),"stage":name,"turn":5,"required":9} for i in range(n)]
        items=bank("first",100)+bank("retry",100)+bank("terminal",100)
        got=pool.choose_actions(items)
        self.assertEqual(Counter(i["stage"] for i in got),dict(first=25,retry=25,terminal=30))
        got=pool.choose_actions(bank("first",100)+bank("retry",7)+bank("terminal",40))
        self.assertEqual(len(got),80)
        self.assertEqual(sum(r["stage"]=="retry" for r in got),7)
        self.assertEqual(len(pool.choose_actions(bank("first",3))),3)

    def test_duplicate_parent_or_id(self):
        row={"id":"a","group":"g","turn":5,"required":8,"stage":"retry"}
        other=[{**row,"id":"alt"},{**row,"group":"x","stage":"terminal"}]
        subset=pool.choose_actions([row,*other,{**row,"id":"g","group":"g"}])
        self.assertEqual(len({x["id"] for x in subset}),len(subset))
        self.assertEqual(len({x["group"] for x in subset}),len(subset))
        self.assertFalse(pool.choose_actions([row],used=["g"]))

    def test_early_stop_with_remaining_is_not_drowned_out(self):
        rows=[{"id":str(i),"group":str(i),"turn":5,"required":10,"stage":"terminal",
               "stop_state":"declared_complete"} for i in range(50)]
        rows.extend({**rows[0],"id":str(i),"group":str(i),"required":5,
                     "stop_state":"declared_remaining"} for i in range(50,56))
        selected=pool.choose_actions(rows,limit=15)
        self.assertEqual(Counter(x["stop_state"] for x in selected),dict(declared_complete=10,declared_remaining=5))

    def test_no_invented_rejection_for_normal_sft(self):
        from sequential_fit import preference_data
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            rows=[{"id":str(i),"kind":"normal" if i<20 else "premature","prefix":[1,2],"chosen":[3],
                   "rejected":[] if i<20 else [4]} for i in range(100)]
            (folder/"pairs.jsonl").write_text("\n".join(map(json.dumps,rows)),encoding="utf8")
            contract={"protocol":"recovery_sft_v1","method":"chosen"}
            data=preference_data(folder,None,None,contract,16)
            self.assertEqual(len(data),100)
            self.assertEqual(data[0]["rejected"],[])
            self.assertEqual(data[20]["chosen"],[3])
            with self.assertRaises(ValueError):
                preference_data(folder,None,None,{**contract,"method":"dpo"},16)
            with self.assertRaises(ValueError):
                preference_data(folder,None,None,{**contract,"protocol":"another_experiment"},16)

    def test_candidate_extraction_leaves_no_teacher_hint_in_prefix(self):
        import adaptive_review as ar
        p=[{"role":"user","content":"두 조회를 확인해 주세요."}]
        failed=json.loads(dec(0)["text"])
        tr={"policy_success":False,"parent_sha256":"alpha","id":"x","decisions":[dec(0),dec(1)]}
        item={"id":"x","case":{"dataset":"training_diagnostic","id":"x"},"turn":0,"trace":tr,
              "prefix":p,"kind":"plan_omission","material":{"turn":1,"visible":p,"failed":failed,
              "completed":[],"task_table":[],"ready_arguments":{"r":{"secret":"HIDDEN_GOLD"}}}}
        info={"id":"x","turn":1,"dependency":1,"detail":{"fields":[]}}
        result=ar.public_failure(item,info,{"adapter_sha256":"alpha"})
        self.assertNotIn("HIDDEN_GOLD",str(result))
        self.assertNotIn("feedback_review",str(p))
        self.assertNotIn("teacher",str(p))

    def test_no_prefix_or_response_substitution(self):
        trace=finished()
        engine=SimpleNamespace(A=SimpleNamespace(response_cache=[]))
        def forged(*args):
            result=finished()
            result["decisions"][0]["prompt_sha256"]="changed"
            return result
        with patch.object(turns,"evaluate",forged),self.assertRaises(Skip):
            turns.rollout(engine,{"turn":1,"id":"a","trace":trace,"case":{}},{"answer":{}},{"adapter_sha256":"sha"})

    def test_local_check_does_not_consume_reference_suffix(self):
        captured=[]
        def runner(e,c,txt):
            captured.extend(txt)
            return {**finished(),"equivalence_audit":[{"gold_id":"r","actual_id":"policy_1_0"}]},[]
        with patch.object(turns,"replay",runner):
            check=turns.check_action(None,{},finished(),1,{"tool_calls":[{}]},
                     {"ready":["r"],"suffix":["DO_NOT_USE"]})
        self.assertNotIn("DO_NOT_USE",captured)
        self.assertFalse("verified" in check)
        self.assertEqual(check["forced_reference_suffix_calls"],0)


if __name__=="__main__":
    unittest.main()
