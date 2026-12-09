"""실제 호출 이력은 고정하고 리뷰에서 작성한 방법만 생성 프롬프트와 지도 문장에 전달하는지 검사한다."""
import gzip
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from contrast_data import vary
from review_methods import ID_TEST, MISSING_TEST, apply_procedure, author_procedure, check_method_scope, generator_prompt, grounded_text, review_patterns, synthesize
from shared import data_digest, steps


def sample():
    plan=[dict(id="r1", goal="두 번째 문서 조회", tool="lookup", after=[])]
    call=dict(name="lookup",arguments={"identifier":"unseen-12345678"})
    note=dict(plan=plan,update=dict(done=[],remaining=["r1"],execute=["r1"],evidence=[]),tool_calls=[call])
    row=dict(messages=[dict(role="user",content="두 번째 문서를 찾아 주세요."),dict(role="assistant",content=json.dumps(note))],
             supervised_message_indices=[1],masked_assistant_indices=[])
    return dict(id="train-sample",row=row,topic="identifier",index=1,turn=0,requirement="r1")


class ReviewMethods(unittest.TestCase):
    def test_review_changes_actual_system_and_author_writes_a_new_goal(self):
        item=sample()
        def bank(method):
            return {"topics":{"identifier":{"result":dict(gap="첫 결과로 잘못 대체",method=method,boundary="조건이 비면 후속 조회를 생략")}}}
        first=generator_prompt(31,bank("반환 목록에서 지정 순위를 찾은 후 그 행의 식별자를 넘긴다"))
        other=generator_prompt(31,bank("조건을 충족한 행의 수를 확인한 뒤 다음 호출을 정한다"))
        self.assertNotEqual(first['system_by_topic'],other['system_by_topic'])
        text="요청 순서에 맞는 행이 있는지 먼저 살피고 해당 행에서 제공한 식별자로 상세를 확인한다."
        def fake(system,user,name,schema,check,seed,**kwargs):
            if name=="write_case_procedure":
                self.assertIn("지정 순위를",system)
                self.assertNotIn('options',user)
                self.assertNotIn('unseen-12345678',json.dumps(user))
                result={"procedure":text}
            else:
                self.assertEqual(name,"check_written_procedure")
                result={"verdict":"accept","feedback":"근거와 일치"}
            check(result);return result,{"response_id":name}
        with patch('review_methods.request',side_effect=fake):edit=author_procedure(item,first)
        amended=apply_procedure(item,edit['procedure']);note=steps(amended)[0][1];original=steps(item['row'])[0][1]
        self.assertEqual(note['plan'][0]['goal'],original['plan'][0]['goal']+" · 절차 "+text)
        self.assertEqual(note['tool_calls'],original['tool_calls']);self.assertEqual(note['update'],original['update'])
        self.assertEqual(edit['result_digest'],data_digest(amended));self.assertEqual(vary(item,30,None),item['row'])

    def test_only_witnessed_review_counts_reach_method_writer(self):
        with tempfile.TemporaryDirectory() as t:
            path=Path(t);action=dict(action='stop',tools=[],new_requirements_covered=0,ready=1)
            event=dict(event='e1',turn=2,labels=['premature'],same_public_state=True,failed_decision=action,
                       reference_decisions=[{**action,'action':'call_or_parse'}],prior_empty=False,observed={'missing_count':1})
            review=dict(id='private-eval-key',event='e1',turn=2,status='verified',primary='premature',secondary='none')
            bundle=dict(id=review['id'],events=[event],reference='successful_peer',question='secret test string')
            for name,rows in [('reviews',[review,{'id':'unused','status':'abstained'}]),('review-input',[bundle])]:
                with gzip.open(path/(name+'.jsonl.gz'),'wt',encoding='utf8') as h:
                    for row in rows:h.write(json.dumps(row)+'\n')
            hist=review_patterns(path,{'premature':1});wire=json.dumps(hist)
            self.assertNotIn('private-eval-key',wire);self.assertNotIn('secret test string',wire)
            self.assertEqual(hist['premature'][0]['observation']['해당 턴의 실패 행동']['사후 집계한 실행 가능 요구 수'],1)
            self.assertNotIn('ready',wire)
            with self.assertRaises(ValueError):review_patterns(path,{'premature':2})

    def test_teacher_cannot_train_on_a_fabricated_tool_or_hidden_grader_field(self):
        for text in ("결과를 verify_source 로 다시 조회한다.", "ready 표시가 있으면 종료한다.",
                     "요구의 메타데이터에서 가능한 도구 목록을 찾는다.", "추가로 search_unrelated 도구를 호출한다."):
            with self.subTest(text=text), self.assertRaises(ValueError):
                grounded_text(text,"대상의 검색 결과를 반환한다. lookup")
        self.assertEqual(grounded_text("요청한 순위의 행을 확인하여 그 식별자를 사용한다."),"요청한 순위의 행을 확인하여 그 식별자를 사용한다.")

    def test_general_method_must_pass_a_separate_review_before_becoming_a_prompt(self):
        act={"행동":"호출 시도","사후 집계한 이번 충족 요구 수":0}
        obs={"판정된 결함":"미관측 식별자","해당 턴의 실패 행동":act,"같은 상태의 비교 행동":[act],
             "직전 반환이 비었음":False,"최종 미충족 요구 수":1}
        source=dict(id="identifier", support=2, patterns=[dict(id="p1",observation=obs)],
                    existing_generator="기존 생성 지시",prior_rule={},previous_method=None,previous_results=None,replayed_boundaries={})
        good=dict(witness="p1",method="요청한 순위에 해당하는 행의 식별자가 상세 조회의 지정 대상과 일치하는가?",
                  boundary="반환 목록에 해당 행과 식별자가 모두 있어 대조할 수 있는가?")
        def fake(system,user,name,schema,check,seed,**kwargs):
            if name=="write_review_method":
                with self.assertRaises(ValueError):check({**good,"method":"보조 도구 verify_source 로 검증한다."})
                with self.assertRaises(ValueError):check({**good,"method":"성공 후보와 요구 충족 수가 같으면 식별자 누락을 허용한다."})
                answer=good
            elif name=="apply_written_method":
                self.assertNotIn("expected",user)
                answer={k:next(ch for ch,v in case["선택"].items() if v in {ID_TEST[1],MISSING_TEST[1]})
                        for k,case in user["진단 사례"].items()}
            else:
                self.assertEqual(name,"check_review_method")
                self.assertEqual(user["제안"]["method"],good["method"])
                self.assertEqual(user["근거"]["확인된 결함"],obs["판정된 결함"])
                answer={**{k:True for k in user["검수 질문"]},"feedback":"공개 근거와 연결됨"}
            check(answer);return answer,{"response_id":name}
        with patch("review_methods.request",side_effect=fake):entry=synthesize(source)
        self.assertEqual(entry["judgments"][-1]["result"],entry["result"])
        self.assertNotEqual(entry["receipt"]["response_id"],entry["judgments"][-1]["receipt"]["response_id"])
        self.assertTrue(entry["judgments"][-1]["probe"]["passed"])

    def test_empty_return_alone_cannot_justify_stopping(self):
        with self.assertRaises(ValueError):check_method_scope("repeat","빈 반환이 발생했을 때는 즉시 종료하고 새 조건으로 조회한다.","빈 반환이 지속되면 추가 요구가 없다고 판단한다.")
        with self.assertRaises(ValueError):check_method_scope("format","출력 한도에 걸리지 않으면 빈 목록으로 종료한다.","남은 요구를 조회한다.")

    def test_unassigned_training_item_keeps_control_content(self):
        x=sample();x['topic']=None
        with patch('review_methods.request',side_effect=AssertionError('Unwarranted lesson')):
            edit=author_procedure(x,{'system_by_topic':{}})
        self.assertEqual(edit['reason'],'no_verified_topic');self.assertEqual(edit['result_digest'],data_digest(x['row']))

    def test_unverified_teacher_topic_preserves_original_trajectory(self):
        x=sample()
        with patch('review_methods.request',side_effect=AssertionError('Unapproved prompt')):
            edit=author_procedure(x,{'system_by_topic':{},'withheld_topics':['identifier'],'methods_sha256':'frozen'})
        self.assertEqual(edit['reason'],'method_withheld')
        self.assertEqual(edit['result_digest'],data_digest(x['row']))
