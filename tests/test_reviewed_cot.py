"""이미 반환된 값, 아직 알 수 없는 값, 실제 학습 라벨을 따로 검사한다."""
import copy
import io
import json
import struct
import unittest
from unittest.mock import patch

import decision_prefix as prefix
import reviewed_cot as reviewed
from qa_build import verify_labeled_decision
from tests.test_full_qa import source


class ReviewedPlanTests(unittest.TestCase):
    def setUp(self):
        self.row=source()["row"]
        self.case={"topic":"identifier","target":{"requirement":"r3","turn":2}}
        tool=self.row["messages"][3]
        data=json.loads(tool["content"])
        data["results"][0]["output"]["rows"]=[{"cn":"FIRST","keyword":"['']"},{"cn":"SECOND","keyword":[]}]
        tool["content"]=json.dumps(data,ensure_ascii=False)
        msg=self.row["messages"][4];note=json.loads(msg["content"])
        note["tool_calls"][0]["arguments"]={"cn":"SECOND"}
        msg["content"]=json.dumps(note,ensure_ascii=False)
        self.plan=prefix.plan_prefix(self.row,self.case)
        self.lesson={"correction":"요청 순위와 그 행의 상세 식별자를 대조한다.","boundary":"요청한 행이 없으면 다른 행으로 대체하지 않는다."}
        self.raw={"addition":"질문에 명시된 순위와 해당 행의 상세 식별자를 연결한다.","remove":"keep","sources":["q1_0","r1"]}
        self.ops=prefix.compile_proposal(self.plan,self.raw)

    def test_post_plan_changes_cannot_reach_writer_or_timing_judge(self):
        alternate=copy.deepcopy(self.row)
        for m in alternate["messages"][3:]:m["content"]="FUTURE_SECRET"
        alt=prefix.plan_prefix(alternate,self.case)
        self.assertEqual(prefix.writer_wire(alt,self.lesson,None),prefix.writer_wire(self.plan,self.lesson,None))
        self.assertEqual(reviewed.audit_wire(alt,self.lesson,self.ops,[]),reviewed.audit_wire(self.plan,self.lesson,self.ops,[]))
        for key in ("FIRST","SECOND","['']","FUTURE_SECRET","tool_calls"):
            self.assertNotIn(key,json.dumps(alt))

    def test_source_paths_types_and_edited_decision_context(self):
        test,expect,i=prefix.probe(self.row,self.case,self.ops)
        state=test["checks"]["actual"]["state"]
        before=prefix.target_state(self.row,self.case)[2]
        self.assertEqual(4,i);self.assertNotEqual(before["prefix_sha256"],state["prefix_sha256"])
        by={f["pointer"]:f for f in state["facts"]}
        self.assertEqual(("string","['']"),(by["/rows/0/keyword"]["type"],by["/rows/0/keyword"]["value"]))
        self.assertEqual(("array",0),(by["/rows/1/keyword"]["type"],by["/rows/1/keyword"]["size"]))
        self.assertTrue(all(f["message"]<i and f["call_id"]=="t1_1" for f in by.values()))
        self.assertEqual({"cn":"SECOND"},test["checks"]["actual"]["options"][expect["actual"]]["arguments"])
        self.assertEqual({"actual","boundary1","boundary2"},set(expect))
        alternate=copy.deepcopy(self.row);alternate["messages"][5]["content"]='{"results":[{"output":"SECRET"}]}'
        self.assertEqual((test,expect,i),prefix.probe(alternate,self.case,self.ops))

    def test_observed_facts_cannot_appear_in_the_first_plan(self):
        for unsafe in ("뉴스는 0건이다.","키워드가 빈 배열로 반환되어 다음 조건을 검토한다.",
                       "현재 4개 요구가 남아 있으므로 해당 조회를 한다.","두 특허의 상세 결과가 제공되지 않아 비교할 수 없다."):
            with self.subTest(unsafe=unsafe),self.assertRaisesRegex(ValueError,"temporal"):
                prefix.plan_language(unsafe)
        prefix.plan_language("뉴스 결과가 0건이면 해당 목록에 의존하는 요구와 별도의 요청을 구별한다.")

    def test_source_and_judge_must_ground_in_public_input(self):
        for refs in (["r3"],["future"],["q1_0","q1_0"]):
            with self.assertRaises(ValueError):prefix.compile_proposal(self.plan,{**self.raw,"sources":refs})
        wire=reviewed.audit_wire(self.plan,self.lesson,self.ops,self.raw["sources"])
        passed={**{k:reviewed.RATINGS[k][0] for k in reviewed.CHECKS},"source":"r3","reason":"대상 행을 식별한다.","quote":"해당 행의 상세 식별자"}
        with self.assertRaises(ValueError):reviewed.read_audit(passed,wire)
        self.assertIsNone(reviewed.read_audit({**passed,"source":"r1"},wire))

    def test_writer_must_cite_real_old_review_and_cannot_learn_unavailable_plan_values(self):
        source={"failure":"식별자 오류","anchor_errors":22,"anchor_error_total":102,"reviews":[{"cycle":1,"review_sha256":"sha",
                "observed_patterns":[{"count":4,"action":"조회 시도","peer_actions":["선행 행을 이용해 충족"]}],
                "previous_review_instructions":[{"file_sha256":"rule","method":"계획에 명시된 식별자 목록과 반드시 일치하는가?",
                                                 "boundary":"선행 목록에서 요청한 항목의 번호를 찾을 수 있는가?"}]}]}
        lesson,excluded=reviewed.direct_review(source)
        self.assertEqual([x["field"] for x in excluded],["method"])
        self.assertEqual([x["field"] for x in lesson["previous_review_questions"]],["boundary"])
        raw={**self.raw,"review_evidence":"c1p1"}
        self.assertEqual(reviewed.compile_reviewed(self.plan,lesson,raw),self.ops)
        with self.assertRaises(ValueError):reviewed.compile_reviewed(self.plan,lesson,{**raw,"review_evidence":"unknown"})
        self.assertEqual(reviewed.cited_lesson(lesson,raw)["selected_observation"]["count"],4)

    def test_training_gate_refuses_missing_evidence_or_masked_labels(self):
        fields=("all_edits_approved","actual_changed","changed_in_fit","prior_review_bound","prefix_audits",
                "actual_decisions_checked","verified_plan_training_labels","verified_target_training_labels")
        audit={**dict.fromkeys(fields,100),"prefix_protocol":reviewed.PROTOCOL,"boundary_checks":200,"evaluation_rows_used_for_training":0}
        reviewed.require_training_audit(audit)
        for k in (*fields,"boundary_checks"):
            with self.assertRaises(ValueError):reviewed.require_training_audit({**audit,k:audit[k]-1})
        old=io.BytesIO(struct.pack("<5i",11,12,13,14,15));meta={"offset":0,"label_spans":[[0,2],[3,5]]}
        spans=[[0,3],[4,6]]
        verify_labeled_decision(old,meta,struct.pack("<6i",11,17,18,13,14,15),spans,2)
        with self.assertRaises(ValueError):verify_labeled_decision(old,meta,struct.pack("<6i",11,17,18,13,14,0),spans,2)

    def test_unavailable_current_review_requires_real_earlier_support(self):
        from pathlib import Path
        import tempfile
        from shared import write
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for c in (1,2):
                log=root/str(c);log.mkdir();(log/"reviews.jsonl.gz").write_bytes(bytes([c]))
                write(log/"review-ready.json",{"verified_counts":{"example":1}})
            kind=reviewed.TOPIC["empty_branch"]
            def aggregate(log,cycle):
                return {"groups":[{"type":kind,"verified_cases":2}] if log.name=="1" else []}
            spec={"cases":[{"topic":"empty_branch"}]}
            with (patch.object(reviewed,"revision",side_effect=lambda c:root/str(c)),
                  patch.object(reviewed,"profile",return_value={"aggregate":{"targets":[],"topics":{"empty_branch":20},"wrong":102}}),
                  patch.object(reviewed,"aggregate",side_effect=aggregate)):
                evidence=reviewed.review_sources(2,spec)["empty_branch"]
                self.assertEqual([(1,2)],[(v["cycle"],v["verified_cases"]) for v in evidence["reviews"]])
                with patch.object(reviewed,"aggregate",return_value={"groups":[]}):
                    with self.assertRaises(ValueError):reviewed.review_sources(2,spec)
