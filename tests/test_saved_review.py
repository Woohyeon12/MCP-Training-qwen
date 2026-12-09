"""작성·내용 심사·행동 검사 사이에서 재개해도 동일한 초안을 사용해야 한다."""
import json
import sqlite3
import tempfile
import unittest
from collections import Counter
from contextlib import closing, nullcontext
from itertools import count
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import reviewed_cot as review
from shared import data_digest
from tests.test_full_qa import source


class SavedReviewTests(unittest.TestCase):
    def setUp(self):
        # 선행 목록 두 번째 행의 식별자를 다음 상세 호출에 전달하는 정상 학습 문항이다.
        row=source()["row"]
        for index,done in zip(row["supervised_message_indices"],([],["r1"],["r1","r3"])):
            message=row["messages"][index]
            note=json.loads(message["content"]);note["update"]["done"]=done
            if index==4:note["tool_calls"][0]["arguments"]={"cn":"SECOND"}
            message["content"]=json.dumps(note,ensure_ascii=False)
        message=row["messages"][3];returns=json.loads(message["content"])
        returns["results"][0]["output"]["rows"]=[{"cn":"FIRST"},{"cn":"SECOND"}]
        message["content"]=json.dumps(returns,ensure_ascii=False)
        self.item={"id":row["id"],"row":row,"source_sha256":data_digest(row)}
        _,options=review.prefix.opportunities(row)
        (topic,phase),targets=next((k,v) for k,v in options.items() if k[0]=="identifier")
        self.case={"topic":topic,"phase":phase,"target":targets[0]}
        self.lesson={"type":"식별자 오류","review_lesson_sha256":"fixture",
                     "observed_errors":{"c1p1":{"count":3}},"execution_contract":"요청한 행의 식별자를 연결한다."}
        self.raw={"addition":"질문에 명시된 순위와 해당 행의 상세 식별자를 연결한다.","remove":"keep",
                  "sources":["q1_0","r1"],"review_evidence":"c1p1"}
        plan=review.prefix.plan_prefix(row,self.case)
        ops=review.compile_reviewed(plan,self.lesson,self.raw)
        self.expected=review.prefix.probe(row,self.case,ops)[1]
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
        self.db_path=Path(temp.name)/"units.sqlite"
        with closing(sqlite3.connect(self.db_path)) as db:
            db.execute("CREATE TABLE units (kind TEXT,id TEXT,payload TEXT,PRIMARY KEY(kind,id))")
        self.calls=Counter();self.wires={};self.salts={}
        self.outcomes={"review_plan_prefix":[],"check_next_decision":[]}

    def teacher(self,system,wire,name,validate,salt,budget,output_schema):
        self.calls[name]+=1
        self.wires.setdefault(name,[]).append(data_digest(wire))
        self.salts.setdefault(name,[]).append(data_digest(salt))
        if name=="write_reviewed_plan":
            out=dict(self.raw)
        elif name=="review_plan_prefix":
            out={**{k:v[0] for k,v in review.RATINGS.items()},"source":"q1_0","quote_id":"e1",
                 "reason":"요청 순위와 올바른 행의 식별자를 대조한다."}
        else:
            out=dict(self.expected)
        outcomes=self.outcomes.get(name)
        if outcomes:
            change=outcomes.pop(0)
            if isinstance(change,BaseException):raise change
            out.update(change)
        try:validate(out)
        except ValueError as error:raise review.Rejected(str(error)) from error
        return out,{"model":review.CFG["teacher_alias"],"response_id":name+str(self.calls[name]),
                    "material_sha256":data_digest(wire),"system_sha256":data_digest(system),
                    "response_sha256":data_digest(out),"request_sha256":data_digest([salt,name]),
                    "output_schema_sha256":data_digest(output_schema)}

    def run_attempt(self,n=1,repair=None):
        # 매번 새 연결을 열어 이전 프로세스의 메모리 없이 재개한다.
        with closing(sqlite3.connect(self.db_path)) as db,patch.object(review,"ask",side_effect=self.teacher):
            return review.produce(self.item,self.case,self.lesson,n,repair,db)

    def test_malformed_judges_retry_only_the_same_stage_and_draft(self):
        self.outcomes["review_plan_prefix"]=[{"quote_id":"e999"}]
        self.outcomes["check_next_decision"]=[{"actual":"unknown"}]
        self.assertEqual(self.run_attempt()["review_pending"],"audit")
        self.assertEqual(self.run_attempt()["review_pending"],"probe")
        result=self.run_attempt()
        self.assertEqual(result["status"],"approved")
        self.assertEqual(result["review_only_rechecks"],{"audit":1,"probe":1})
        self.assertEqual(review.verify_case(self.item,self.case,self.lesson,result),self.case)
        self.assertEqual(self.calls,{"write_reviewed_plan":1,"review_plan_prefix":2,"check_next_decision":2})
        for name in ("review_plan_prefix","check_next_decision"):
            self.assertEqual(len(set(self.wires[name])),1)
            self.assertEqual(len(set(self.salts[name])),2)
        with closing(sqlite3.connect(self.db_path)) as db:
            saved={kind:json.loads(raw) for kind,raw in db.execute("SELECT kind,payload FROM units")}
        sha=result["draft_sha256"]
        self.assertEqual(data_digest(saved[review.DRAFT]),sha)
        self.assertEqual([saved[review.STAGE[k]]["draft_sha256"] for k in ("audit","probe")],[sha,sha])
        self.assertFalse(any(k.startswith(review.RETRIES) for k in saved))
        with self.assertRaises(ValueError):
            review.verify_case(self.item,self.case,self.lesson,{**result,"draft_sha256":"changed"})

    def test_only_valid_content_rejections_request_rewriting(self):
        self.outcomes["review_plan_prefix"]=[{"grounded":review.RATINGS["grounded"][1]}]
        first=self.run_attempt()
        self.assertEqual((first["retry"],first["origin"]),("grounded","content_audit"))
        self.assertEqual(self.run_attempt(),first)
        self.assertEqual(self.calls,{"write_reviewed_plan":1,"review_plan_prefix":1})
        wrong="b" if self.expected["actual"]=="a" else "a"
        self.outcomes["check_next_decision"]=[{"actual":wrong}]
        second=self.run_attempt(2,review.REPAIR["grounded"])
        self.assertEqual((second["retry"],second["origin"]),("behavior","content_probe"))
        self.assertEqual(self.calls["write_reviewed_plan"],2)
        result=self.run_attempt(3,review.REPAIR["behavior"])
        self.assertEqual(result["status"],"approved")
        self.assertEqual(self.calls["write_reviewed_plan"],3)

    def test_unavailable_judge_resumes_saved_draft_and_prevents_context_change(self):
        self.outcomes["review_plan_prefix"]=[TimeoutError("injected timeout")]
        self.assertEqual(self.run_attempt()["cause"],"transport")
        with self.assertRaisesRegex(ValueError,"different source"):
            self.run_attempt(1,review.REPAIR["grounded"])
        self.assertEqual(self.run_attempt()["status"],"approved")
        self.assertEqual(self.calls["write_reviewed_plan"],1)

    def test_review_queue_keeps_item_and_attempt_until_both_judges_finish(self):
        self.outcomes["review_plan_prefix"]=[{"source":"missing"}]
        self.outcomes["check_next_decision"]=[{"boundary1":"invalid"}]
        clock=count(0,100)
        no_wait=SimpleNamespace(monotonic=lambda:next(clock),sleep=lambda seconds:self.fail("unused wait"))
        choices={self.item["id"]:self.case}
        with (patch.object(review,"TARGET",1),patch.object(review,"teacher",return_value=nullcontext()),
              patch.object(review,"time",no_wait),patch.object(review,"revision",return_value=self.db_path.parent),
              patch.object(review.cot_quota,"checked_panel",return_value=choices),
              patch.object(review,"lessons_for",return_value={self.case["topic"]:self.lesson}),
              patch.object(review,"units_db",side_effect=lambda cycle:sqlite3.connect(self.db_path)),
              patch.object(review,"ask",side_effect=self.teacher)):
            entries=review.shared(3,{},[self.item])
            self.assertEqual(review.shared(3,{},[self.item]),entries)
        self.assertEqual(entries[self.item["id"]]["attempt"],1)
        with closing(sqlite3.connect(self.db_path)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM units WHERE kind LIKE ?",(review.RETRIES+"%",)).fetchone()[0],0)
            self.assertEqual(db.execute("SELECT count(*) FROM units WHERE kind=?",(review.APPROVED,)).fetchone()[0],1)
        self.assertEqual(self.calls,{"write_reviewed_plan":1,"review_plan_prefix":2,"check_next_decision":2})

    def test_historical_judge_form_failures_do_not_spend_author_budget(self):
        history=[{"retry":"format","detail":"use cited_sources"},{"retry":"behavior","detail":"invalid JSON"},
                 {"retry":"grounded","origin":"content_audit"},{"retry":"behavior","answers":{"actual":"b"}},
                 {"retry":"format","origin":"writer","detail":"wrong writer output"}]
        self.assertEqual(review.rewrite_count(history),3)

    def test_eighth_failure_recovers_same_training_case_with_actual_semantic_feedback(self):
        self.outcomes["review_plan_prefix"]=[{"faithful":review.RATINGS["faithful"][1],
                                              "grounded":review.RATINGS["grounded"][1],"reason":"이 범위에 새 조회가 추가됨"}]
        self.raw["addition"]="요청에 나온 순위와 선행 목록의 식별자를 연결한다."
        eighth=self.run_attempt(8,review.REPAIR["grounded"])
        prior=[{"origin":"writer","retry":"grounded"} for _ in range(7)]+[eighth]
        with closing(sqlite3.connect(self.db_path)) as db:
            for i,event in enumerate(prior,1):
                review.put(db,review.RETRIES+f"{i:02d}",self.item["id"],event)
            correction=review.content_repair(db,self.item,self.case,prior)
        plan=review.prefix.plan_prefix(self.item["row"],self.case)
        wire=review.writer_input(self.item,self.case,self.lesson,plan,correction)["revision_request"]
        self.assertEqual(wire["reason"],"이 범위에 새 조회가 추가됨")
        self.assertEqual(wire["public_source"],"q1_0")
        self.assertIn(self.raw["addition"],wire["previous_goal"])
        self.assertEqual(wire["failed_checks"],[review.REPAIR["faithful"],review.REPAIR["grounded"]])
        # 재작성자가 반려 문구를 그대로 회신하면 학습용 초안으로 저장하지 않는다.
        self.assertEqual(self.run_attempt(9,correction)["origin"],"writer")
        self.raw["addition"]="질문에서 요청한 행과 선행 목록에서 그 행에 붙은 식별자를 대응시킨다."
        ops=review.compile_reviewed(plan,self.lesson,self.raw)
        self.expected=review.prefix.probe(self.item["row"],self.case,ops)[1]
        with (patch.object(review,"TARGET",1),patch.object(review,"teacher",return_value=nullcontext()),
              patch.object(review,"revision",return_value=self.db_path.parent),
              patch.object(review.cot_quota,"checked_panel",return_value={self.item["id"]:self.case}),
              patch.object(review,"lessons_for",return_value={self.case["topic"]:self.lesson}),
              patch.object(review,"units_db",side_effect=lambda cycle:sqlite3.connect(self.db_path)),
              patch.object(review,"ask",side_effect=self.teacher)):
            entry=review.shared(3,{},[self.item])[self.item["id"]]
        self.assertEqual((entry["attempt"],entry["repair"],entry["target"]),(9,correction,self.case["target"]))
        self.assertEqual(review.verify_case(self.item,self.case,self.lesson,entry),self.case)
        tampered={**correction,"decision":{**correction["decision"],"reason":"다른 피드백"}}
        with self.assertRaises(ValueError):
            review.writer_input(self.item,self.case,self.lesson,plan,tampered)

    def test_behavior_repair_never_passes_future_evidence_or_probe_answers_to_writer(self):
        self.outcomes["check_next_decision"]=[{"actual":"conflict"}]
        rejected=self.run_attempt()
        with closing(sqlite3.connect(self.db_path)) as db:
            correction=review.content_repair(db,self.item,self.case,[rejected])
        plan=review.prefix.plan_prefix(self.item["row"],self.case)
        feedback=review.writer_input(self.item,self.case,self.lesson,plan,correction)["revision_request"]
        self.assertEqual(set(feedback),{"previous_goal","instruction","failed_checks"})
        self.assertEqual(feedback["failed_checks"],[review.REPAIR["behavior"]])
        for secret in ("SECOND","boundary1","actual","conflict"):
            self.assertNotIn(secret,json.dumps(feedback,ensure_ascii=False))
        with self.assertRaisesRegex(ValueError,"passing behavior"):
            review.writer_input(self.item,self.case,self.lesson,plan,{**correction,"decision":self.expected})
