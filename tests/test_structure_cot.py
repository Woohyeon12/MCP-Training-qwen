import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from shared import data_digest,steps
from error_structure import graph,cell,phase
import editor_feedback as feedback
import cot_text
import local_cot as cot
from structure_panel import distance,opportunities,select
from tests.test_full_qa import source


def fixture():
    item=source();row=item["row"]
    for n,(ix,note) in enumerate(steps(row)):
        note["update"]["done"]=[t["id"] for t in steps(row)[0][1]["plan"]][:n]
        if n==0:note["plan"][1]["goal"]="두 번째 항목의 상세 확인. 상세 확인을 반복한다."
        row["messages"][ix]["content"]=json.dumps(note,ensure_ascii=False,indent=2)
    item["source_sha256"]=data_digest(row)
    spec={"id":item["id"],"source_sha256":item["source_sha256"],"topic":"premature","phase":"late",
          "target":{"requirement":"r3","turn":2}}
    return item,spec


class StructureCoT(unittest.TestCase):
    def test_text_only_edit_has_no_mcp_submission_call_and_freezes_the_full_answer(self):
        item,spec=fixture();old=cot.goal_of(item["row"],spec)[3];requests=[]
        output={"addition":"요청한 순위의 행과 상세 대상을 대조한다.","after_removal":"두 번째 항목의 상세 확인."}
        def api(route,payload,timeout):
            requests.append(payload)
            return {"model":"oss","id":"text-1","usage":{"prompt_tokens":12,"completion_tokens":8},
                    "choices":[{"finish_reason":"stop","message":{"content":json.dumps(output,ensure_ascii=False)}}]}
        with patch("qa_regenerate.api",side_effect=api),patch.object(cot,"evidence_contract",return_value=([],set())):
            rule={"preserve":"원래 순위를 보존하는가?"}
            row=cot_text.write(item,spec,rule,(0,""));cot_text.verify_write(item,spec,rule,row)
            self.assertEqual(row["status"],"approved")
            for slot in (30,31,32,33):
                ops=cot.operations_for(row["edits"],slot)
                changed=cot.apply(item["row"],spec,ops)
                cot_text.frozen_answer(item["row"],changed,spec)
            self.assertEqual(cot.edited_text(old,cot.operations_for(row["edits"],32)),output["after_removal"])
            self.assertIn(output["addition"],cot.edited_text(old,row["edits"]))
            malformed=copy.deepcopy(changed);malformed["messages"][1]["content"]="다른 질문"
            with self.assertRaises(ValueError):cot_text.frozen_answer(item["row"],malformed,spec)
        self.assertNotIn("tools",requests[0]);self.assertNotIn("tool_choice",requests[0])
        self.assertEqual(requests[0]["response_format"]["type"],"json_schema")

    def test_text_deletion_resolves_duplicate_substrings_and_cannot_rewrite_required_numbers(self):
        old="대상 확인. 상세 확인. 상세 확인."
        ops=cot_text.compile_edits(old,{"addition":None,"after_removal":"대상 확인. 상세 확인."})
        self.assertEqual(cot.edited_text(old,ops),"대상 확인. 상세 확인.")
        self.assertEqual(cot_text.compile_edits(old,{"addition":None,"after_removal":None}),[])
        with self.assertRaises(ValueError):cot_text.compile_edits(old,{"addition":None,"after_removal":"새로운 목표"})
        with self.assertRaises(ValueError):
            cot.edited_text("최대 3건 조회",cot_text.compile_edits("최대 3건 조회",{"addition":None,"after_removal":"조회"}))

    def test_missing_group_rule_gets_individual_oss_checks_instead_of_skipping_the_group(self):
        source={"failure":"식별자 연결","matched_review_groups":[{"verified_cases":2}],"observed":[{"wrong":3}]}
        with patch.object(cot,"rule_input",return_value=source):
            rules=cot_text.effective_rules(3,{},{"identifier":None,"repeat":{"preserve":"이미 확보했는가?"}})
        self.assertTrue(rules["identifier"]["individual_evidence_review"])
        self.assertEqual(rules["identifier"]["verified_observations"],source["matched_review_groups"])
        item,spec=fixture();spec["topic"]="identifier"
        out={"addition":"반환 행의 순위와 상세 대상을 대조한다.","after_removal":None}
        def author(system,wire,name,validate,salt,budget,output_schema):
            validate(out);return out,{"response_id":"writer","response_sha256":data_digest(out),"material_sha256":data_digest(wire),
                                      "system_sha256":data_digest(system),"output_schema_sha256":data_digest(output_schema),
                                      "request_sha256":"actual-request","response_format":"json_schema"}
        probe={"expected":{"a":"a","b":"b"},"actual":{"a":"a","b":"b"},"passed":True,"receipt":{"response_id":"independent-probe"}}
        with patch.object(cot_text,"ask",side_effect=author),patch("review_methods.probe_method",return_value=probe) as run:
            row=cot_text.write(item,spec,rules["identifier"],(0,""))
            cot_text.verify_write(item,spec,rules["identifier"],row);run.assert_called_once()
            row["boundary_probe"]=None
            with self.assertRaises(ValueError):cot_text.verify_write(item,spec,rules["identifier"],row)

    def test_depth_width_forks_joins_and_observed_roots(self):
        dag=[("a",[]),("b",["a"]),("c",["a"]),("d",["b","c"])]
        self.assertEqual(graph(dag),{"calls":4,"depth":3,"width":2,"forks":1,"joins":1})
        self.assertEqual(graph(dag,["a"]),{"calls":3,"depth":2,"width":2,"forks":0,"joins":1})
        with self.assertRaises(ValueError):graph([("a",["b"]),("b",["a"])])
        with self.assertRaises(ValueError):graph([("a",["not_observed"])])
        self.assertEqual(phase(3,5),"late")

    def test_targeted_sampling_cannot_turn_a_complex_failure_into_a_short_or_linear_training_case(self):
        long=graph([("a",[]),("b",["a"]),("c",["a"]),("d",["b","c"])])
        simple=graph([("a",[]),("b",["a"])])
        independent=graph([("a",[]),("b",[]),("c",["b"]),("d",["c"])])
        self.assertIsNone(distance(cell(long),cell(simple)));self.assertIsNone(distance(cell(long),cell(independent)))
        targets=[{"cell":cell(long),"topic":"premature","phase":"late","wrong":10,"peer_failures":30}]
        agg={"wrong":10,"n":100,"cells":{cell(long):{"n":20,"wrong":10}},"targets":targets}
        original=fixture()[0]["row"];pool={}
        for key,shape,when in [("KEEP-LONG",long,"late"),("SHORT",simple,"late"),("WRONG-STAGE",long,"first")]:
            r=copy.deepcopy(original);r["id"]=key
            pool[key]=(r,shape,{("premature",when):[{"requirement":"r3","turn":2}]})
        rows,_,coverage=select(agg,pool,100,2,lambda row:None)
        self.assertEqual([r["id"] for r in rows],["KEEP-LONG"])
        self.assertEqual(rows[0]["match"],"exact")
        self.assertEqual(coverage[0]["exact"],1)

    def test_frequent_topic_keeps_its_share_even_with_many_sparse_target_cells(self):
        item=fixture()[0]["row"];s=graph([("a",[]),("b",["a"])])
        keys=[("premature","late"),("identifier","late")]
        tasks={key:[{"requirement":"r3","turn":2}] for key in keys}
        pool={str(i):(item,s,tasks) for i in range(20)}
        p={"wrong":10,"n":1500,"cells":{cell(s):{"n":50,"wrong":10}},
           "targets":[{"cell":cell(s),"topic":k[0],"phase":k[1],"wrong":v,"peer_failures":5}
                      for k,v in zip(keys,[8,2])]}
        selected,_,_=select(p,pool,10,2,lambda row:None)
        self.assertEqual(sum(v["topic"]=="premature" for v in selected),8)
        for i in range(2,20):pool[str(i)]=(item,s,{keys[0]:tasks[keys[0]]})
        selected,_,_=select(p,pool,10,2,lambda row:None)
        self.assertEqual(sum(v["topic"]=="identifier" for v in selected),2)

    def test_edit_slices_leave_executions_updates_questions_and_unrelated_text_byte_exact(self):
        item,spec=fixture();r=item["row"];text=cot.goal_of(r,spec)[3]
        ops=[{"op":"add","anchor":"상세 확인.","text":" 목록의 순위와 상세 근거를 구분한다."},
             {"op":"delete","text":" 상세 확인을 반복한다."}]
        with patch.object(cot,"evidence_contract",return_value=([],set())):cot.protect(r,spec,ops)
        for slot,n in ((30,0),(31,1),(32,1),(33,2)):
            arm=cot.operations_for(ops,slot);self.assertEqual(len(arm),n);edited=cot.apply(r,spec,arm)
            old=copy.deepcopy(r);ix=steps(old)[0][0]
            old["messages"][ix]["content"]=old["messages"][ix]["content"].replace(text,cot.edited_text(text,arm))
            self.assertEqual(edited,old)
        self.assertIs(cot.apply(r,spec,[]),r)
        self.assertIn(("premature","late"),opportunities(r)[1])
        with self.assertRaises(ValueError):cot.edited_text(text,[{"op":"delete","text":"두 번째 "}])
        with self.assertRaises(ValueError):cot.protect(r,spec,[{"op":"add","anchor":"상세 확인.","text":" 98765432를 쓴다."}])
        self.assertEqual(cot.edited_text(text,[{"op":"add","anchor":"$END","text":" 근거를 대조한다."}]),text+" 근거를 대조한다.")
        with self.assertRaisesRegex(ValueError,"추가 조회"):
            cot.protect(r,spec,[{"op":"add","anchor":"$END","text":" (연도별 집계 후 해당 연도에 특허 존재 여부를 별도 조회하여 확인)"}])

    def test_editor_and_judge_share_original_and_only_one_requirement(self):
        item,spec=fixture();msgs=[]
        def fake(system,material,name,validate,salt,budget=8192):
            msgs.append((name,material));result=({"edits":[{"op":"delete","text":" 상세 확인을 반복한다."}],"why":"중복 확인."}
                if name=="edit_original_cot" else {"verdict":"accept","evidence":"두 번째 항목","reason":"원래 조회 순위가 유지된다.",
                                                    "requirement":"r3","extra_action":False})
            validate(result);return result,{"response_id":name}
        with patch.object(cot,"ask",fake):
            answer=cot.edit_one(item,spec,{"delete_when":"반복이 근거를 추가하지 않을 때"},(0,""))
        self.assertEqual(answer["status"],"approved")
        self.assertEqual(msgs[0][1]["original_training_qa"],cot.whole(item["row"]))
        focus=msgs[0][1]["decision_focus"]
        self.assertEqual(focus["verbatim_goal"],cot.goal_of(item["row"],spec)[3])
        self.assertIn(focus["requirement"],focus["execute"])
        self.assertEqual(msgs[1][1]["goals"]["삭제"],"두 번째 항목의 상세 확인.")
        self.assertEqual(len(msgs[1][1]["goals"]),4)
        with self.assertRaisesRegex(ValueError,"없는 호출"):
            cot.validate_judge({**answer["judgment"]["verdict"],"extra_action":True},item["row"],spec)

    def test_review_prescribes_evidence_questions_and_cannot_invent_a_lookup(self):
        rule={"add_when":"요청한 항목의 순위가 반환 행의 식별자와 일치하는가?",
              "delete_when":"같은 대상에 대한 확인이 문구에 반복되는가?",
              "preserve":"해당 행의 식별자와 요청한 대상이 이미 연결되어 있는가?"}
        cot.validate_rule("identifier",rule)
        for bad in ("식별자를 새로 찾기 위해 조회를 추가하는가?","식별자가 없으면 새로운 조회를 추가한다."):
            with self.assertRaises(ValueError):cot.validate_rule("identifier",{**rule,"add_when":bad})

    def test_one_scoped_rule_repair_preserves_the_rejected_record_and_replays_without_a_teacher(self):
        from step_curriculum import Rejected
        scope={"cases":[{"topic":"premature"}]};attempts=[]
        result={"add_when":"요청한 자료와 이미 확보한 근거 사이에 빈 부분이 남는가?",
                "delete_when":"같은 자료에 같은 확인 문구가 반복되는가?","preserve":"이미 확보한 근거가 모든 요구와 대응하는가?"}
        def author(system,material,name,validate,salt,budget):
            attempts.append(system)
            if system==cot.LEARN:raise Rejected(json.dumps(["field feedback"]))
            validate(result);return result,{"response_id":"teacher-test"}
        witness={"passed":True,"actual":{"a":"a","b":"b"},"expected":{"a":"a","b":"b"},"receipt":{"response_id":"probe-test"}}
        with tempfile.TemporaryDirectory() as temp, patch.object(cot,"revision",return_value=Path(temp)), \
                patch.object(cot,"rule_input",return_value={"observed":"same"}),patch.object(cot,"probe_method",return_value=witness), \
                patch.object(cot,"ask",side_effect=author),patch.object(cot,"bind_receipt"):
            self.assertEqual(cot.rules_for(2,scope,create=True),{"premature":result})
            self.assertTrue((Path(temp)/"structure-rule-premature.json").is_file())
            self.assertEqual(cot.rule_file(Path(temp),"premature").name,"structure-recovery-premature.json")
            self.assertEqual(cot.rules_for(2,scope),{"premature":result})
            self.assertEqual(attempts,[cot.LEARN,cot.RECOVER_RULE])

    def test_oss_rejection_is_delivered_verbatim_to_reauthor_and_blind_judge_cannot_see_first_verdict(self):
        item,spec=fixture();rule={"add_when":"요청 순위와 어떤 행이 대응하는가?"};old=cot.goal_of(item["row"],spec)[3]
        first={"status":"approved","edits":[{"op":"add","anchor":"$END","text":"가짜 안내를 덧붙인다."}],
               "source_sha256":item["source_sha256"]}
        first["proposal"]={"edits":first["edits"],"why":"작성자 의견"};seen=[]
        def assess(system,wire,name,validate,salt,budget=None):
            self.assertEqual(system,feedback.AUDIT);self.assertNotIn("proposal",wire);self.assertNotIn("blind_audit",wire)
            ok=wire["goals"]["추가·삭제"]==old
            value={**dict.fromkeys(feedback.CHECKS,True),"natural":ok,"verdict":"accept" if ok else "revise",
                   "quote":"상세 확인","feedback":"원문을 유지한다." if ok else "이어 붙은 안내 문구를 빼고 원래 순위를 보존하세요."}
            validate(value)
            return value,{"response_id":"test-review","material_sha256":data_digest(wire),"system_sha256":data_digest(system),
                          "response_sha256":data_digest(value)}
        def rewrite(item_,spec_,rule_,retry,feedback=None):
            seen.append(feedback);return {**first,"status":"keep","edits":[],"proposal":{"edits":[],"why":"중복을 넣지 않음"},
                                          "editor_feedback":feedback}
        with patch.object(cot,"ask",side_effect=assess),patch.object(cot,"edit_one",side_effect=rewrite):
            done=feedback.automatic_edit(item,spec,rule,first)
            feedback.verify_final(item,spec,rule,done)
        self.assertEqual(seen[0]["origin"],"oss_reviewer")
        self.assertEqual(seen[0]["feedback"],seen[0]["review"]["verdict"]["feedback"])
        self.assertEqual(done["status"],"keep")
        done["editor_feedback"]={"feedback":"manually replaced"}
        with self.assertRaises(ValueError):feedback.verify_final(item,spec,rule,done)
