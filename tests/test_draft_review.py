import unittest
from unittest.mock import patch

import draft_review as review
from local_cot import protect
from shared import data_digest
from tests.test_full_qa import source


class DraftReviewTests(unittest.TestCase):
    def setUp(self):
        self.contracts={"target":{"name":"get_paper","inputs":["cn"],"description":"출력 계약: title, abstract를 반환한다."},
                        "parents":{"r1":{"name":"search_papers","inputs":["query"],"description":"출력 계약: rows에는 cn, title이 있다."}}}
        self.material={"question":"첫 논문의 식별자를 사용한다.","original_goal":"첫 논문의 상세 확인",
                       "edited_goal":"첫 논문의 상세 확인. 첫 행의 cn으로 상세를 확인한다.",
                       "public_sources":{"q1":"첫 논문의 식별자를 사용한다.","r1":"논문 목록을 조회한다."}}
        self.good={"finding":"supported","source":"q1","source_quote":"첫 논문의 식별자","draft_quote":"첫 행의 cn","repair":""}
        self.fix={**self.good,"finding":"missing_rule","repair":"첫 행의 cn을 상세 인수에 연결하세요."}

    def test_public_fields_and_future_values(self):
        row=source()["row"]; spec={"target":{"requirement":"r3"}}
        names=review.public_names(self.contracts)
        self.assertTrue({"cn","rows","get_paper"}<=names)
        def guard(text):
            protect(row,spec,[{"op":"add","anchor":"$END","text":text}],schema_names=names)
        with patch("local_cot.evidence_contract",return_value=([],set())):
            guard(" 첫 행의 cn을 확인한다.")
            for text in (" 입력 필드 fabricated_key를 사용한다."," 숨은 식별자 DIKO0078123을 쓴다."," 실제 값은 98765432다."):
                with self.subTest(text=text),self.assertRaises(ValueError):guard(text)

    def test_unusable_reason_and_independent_review_of_the_same_draft(self):
        choices=("supported",*review.ISSUES)
        def validate(v):review.validate_review(v,self.material,choices,self.contracts)
        validate(self.good);validate(self.fix)
        for value in ({**self.fix,"repair":""},{**self.good,"repair":self.fix["repair"]},
                      {**self.fix,"source_quote":"미공개"},{**self.fix,"repair":"첫 행의 DIKO0078123을 사용하세요."},
                      {**self.fix,"repair":"수정할 필요가 없습니다."}):
            with self.subTest(value=value),self.assertRaises(ValueError):validate(value)
        seen=[];outputs=iter((self.fix,self.good,self.good))
        def step(name,system,wire,schema,validator):
            self.assertEqual(wire["edited_goal"],self.material["edited_goal"])
            out=next(outputs);validator(out);seen.append(name);return out
        self.assertEqual(review.assess(step,self.material,self.contracts),self.good)
        self.assertEqual(seen,["current_audit","independent_audit","audit_tiebreak"])

    def test_agreement_and_binding_to_the_next_writer(self):
        outputs=iter((self.fix,self.good,{**self.fix,"finding":"changed_action"}))
        def step(name,system,wire,schema,validator):
            out=next(outputs);validator(out);return out
        self.assertIsNone(review.assess(step,self.material,self.contracts))
        proposal={"addition":"잘못된 초안","remove":"keep","sources":["q1"]}
        correction=review.writer_feedback(proposal,["scope"],self.fix)
        wire={"revision_request":correction,"public_plan":self.material}
        writer={"receipt":{"material_sha256":data_digest(wire),"response_id":"writer-2"}}
        self.assertEqual(review.delivery(2,correction,wire,writer)["review"]["repair"],self.fix["repair"])
        self.assertRaises(ValueError,review.delivery,2,correction,{**wire,"revision_request":None},writer)

    def test_behavior_repair_without_disclosing_answers(self):
        def step(name,system,wire,schema,validator):
            self.assertIn("opposite",wire["failed_checks"])
            self.assertNotIn("gold",wire);self.assertNotIn("foil",wire)
            out={"repair":self.fix["repair"]} if name.startswith("write_") else {"verdict":"apply","note":"출처와 목표가 맞다."}
            validator(out);return out
        out=review.checked_repair(step,self.material,self.contracts,["opposite"],self.good)
        self.assertTrue(out["repair"])
        def reject(name,system,wire,schema,validator):
            out={"repair":self.fix["repair"]} if name.startswith("write_") else {"verdict":"revise","note":"다른 목표를 편집한다."}
            validator(out);return out
        self.assertIsNone(review.checked_repair(reject,self.material,self.contracts,["scope"],self.fix))
        answers=iter(({"actual":"b","opposite":"a"},{"actual":"a","opposite":"b"},{"actual":"b","opposite":"b"}))
        def choose(*args):return next(answers)
        self.assertEqual(review.check_choices(choose,"probe","system",{}, {},lambda v:None,{"actual":"a","opposite":"b"}),
                         {"actual":"b","opposite":"b"})
