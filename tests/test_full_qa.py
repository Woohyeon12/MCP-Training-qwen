"""개발 피드백의 분리, 독립 학습 표본 및 전체 응답·실행 계약을 검증한다."""
import copy
import contextlib
import json
import os
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from shared import data_digest,steps
import qa_regenerate as qa
import qa_panel as panel

def example():
    plan=[dict(id="r1",goal="목록 검색",tool="find_items",after=[]),
          dict(id="r3",goal="두 번째 항목 확인",tool="item_detail",after=["r1"])]
    def msg(role,body):
        return {"role":role,"content":json.dumps(body,ensure_ascii=False)}
    def turn(todo,calls,plan=None):
        return msg("assistant",dict(plan=plan,update={"remaining":todo,"execute":todo[:len(calls)]},tool_calls=calls))
    msgs=[{"role":"system","content":"원래 실행 지시"},{"role":"user","content":"두 번째 항목의 상세를 알려 주세요."},
          turn(["r1","r3"],[{"name":"find_items","arguments":{"limit":2}}],plan),
          msg("tool",{"results":[{"call_id":"t1_1","tool":"find_items","output":{"rows":[{"item_id":"98765432"}]}}]}),
          turn(["r3"],[{"name":"item_detail","arguments":{"item_id":"98765432"}}]),
          msg("tool",{"results":[{"call_id":"t2_1","tool":"item_detail","output":{"rows":[]}}]}),turn([],[])]
    return {"id":"x","row":{"messages":msgs,"supervised_message_indices":[2,4,6],"masked_assistant_indices":[]},
            "index":4,"requirement":"r3","topic":"identifier"}


def source():
    item=example();row=item["row"];row["id"]=item["id"]
    sample={"id":row["id"],"row":row,"source_sha256":data_digest(row)}
    return sample


def fresh_answer(row):
    q=next(m["content"] for m in row["messages"] if m["role"]=="user")
    turns=[s for _,s in steps(row)]
    turns[0]["plan"][0]["goal"]="요청한 순위의 자료를 확보할 목록을 먼저 읽는다."
    turns[0]["plan"][1]["goal"]="선행 결과의 두 번째 행 식별자를 이용해 해당 자료의 상세를 확인한다."
    return {"question":q,"answers":turns}


class RegeneratedQA(unittest.TestCase):
    def test_only_system_prompt_changes_between_conditions(self):
        item = source()
        row = item["row"]
        answer = fresh_answer(row)
        seen = []
        for slot in (30, 31, 32, 33):
            method = "시험용 생성 방법 " + str(slot)
            prompt = {"slot": slot, "system": qa.system_for(method), "method": method}
            def teacher(system, material, name, validate, salt, budget=8192):
                self.assertEqual(material["original_training_qa"], qa.whole(row))
                if name == "regenerate_complete_qa":
                    self.assertEqual(set(material), {"original_training_qa"})
                    seen.append((data_digest(material), data_digest(system)))
                    result = answer
                else:
                    self.assertEqual(material["entire_generated_qa"], answer)
                    result = dict(verdict="accept", reason="요청 순위에 맞게 후속 조회를 수행했다.",
                                  application="control" if slot == 30 else "applied", turn=1,
                                  quote=answer["answers"][0]["plan"][1]["goal"])
                validate(result)
                return result, dict(response_id=name, system_sha256=data_digest(system),
                                    material_sha256=data_digest(material), response_sha256=data_digest(result))
            with patch.object(qa, "ask", side_effect=teacher):
                record = qa.regenerate(item, prompt, (0, ""))
            rebuilt = qa.reconstruct(row, record["answer"], answer["question"])
            self.assertEqual([v for _,v in steps(rebuilt)], answer["answers"])
            self.assertEqual([m for m in rebuilt["messages"] if m["role"] in ("user", "tool")],
                             [m for m in row["messages"] if m["role"] in ("user", "tool")])
        self.assertEqual(len({x[0] for x in seen}), 1)
        self.assertEqual(len({x[1] for x in seen}), 4)
        with self.assertRaises(ValueError):
            qa.material_for({**item, "attempts": ["평가에서 본 특정 오답"]})

    def test_aggregates_remove_answers_ids_tool_names_and_review_free_text(self):
        marker = "PRIVATE-EVAL-verify_source-0159"
        action = {"행동": marker, "조회 구분": [marker], "사후 집계한 이번 충족 요구 수": 0}
        obs = {"판정된 결함": marker, "해당 턴의 실패 행동": action, "같은 상태의 비교 행동": [action],
               "직전 반환이 비었음": True, "최종 미충족 요구 수": 1}
        patterns = {"identifier": [{"observation": obs, "id": marker, "count": 3, "raw_answer": marker}]}
        with patch.object(qa, "read", return_value={"verified_counts":{"identifier":3}}), \
             patch.object(qa, "review_patterns", return_value=patterns):
            result = qa.aggregate(Path("."))
        self.assertNotIn(marker, json.dumps(result,ensure_ascii=False))
        self.assertEqual(result["groups"][0]["verified_cases"], 3)
        with self.assertRaises(ValueError):
            qa.check_method({"steps":["없는 verify_source 도구를 사용한다.", "필요 근거를 확인한다."]})

    def test_heldout_similarity_and_seeded_priority(self):
        original = "요청된 독립 요구 조건에서 선행 목록을 읽어 실제 자료의 제목과 정확한 연도를 요약해 주세요."
        idx = panel.HeldoutIndex({original})
        self.assertTrue(idx.overlaps(original))
        self.assertTrue(idx.overlaps(original + " 부탁합니다."))
        self.assertFalse(idx.overlaps("올해 신규 상장 기업 가운데 매출이 증가한 곳의 목록"))
        pool = {str(i): {} for i in range(200)}
        meta = {k: dict(source_count=int(k)%2+1, graph_family="parallel") for k in pool}
        order = panel.priority(2, pool, meta)
        self.assertEqual(order, panel.priority(2, dict(reversed(list(pool.items()))), meta))
        other = panel.priority(3, {k:v for k,v in pool.items() if k not in order[:100]}, meta)
        self.assertFalse(set(order[:100]) & set(other))
        self.assertEqual(len(other),100)

    def test_unchanged_question_and_judge_quote(self):
        row = source()["row"]; ans = fresh_answer(row)
        with self.assertRaises(ValueError):
            qa.reconstruct(row, {**ans,"question":ans["question"]+"!"}, ans["question"]+"!")
        fake = dict(verdict="accept", reason="평가", application="applied", turn=2, quote="없는 근거 문장")
        with self.assertRaises(ValueError):
            qa.decision_evidence(fake, ans, 33)

    def test_rejects_append_patch_missing_turn_and_changed_gold(self):
        row=source()["row"];orig=[x for _,x in steps(row)];ans=fresh_answer(row)
        def test_edit(update):
            val=copy.deepcopy(ans);update(val)
            with self.assertRaises(ValueError):qa.reconstruct(row,val,ans["question"])
        test_edit(lambda a:a.update(answers=a["answers"][:-1]))
        test_edit(lambda a:a.update(answers=orig))
        test_edit(lambda a:a["answers"][0]["plan"][1].update(goal=orig[0]["plan"][1]["goal"]+" · 근거를 더 확인한다."))
        test_edit(lambda a:a["answers"][0]["plan"][0].update(goal="verify_source 도구를 호출해 근거를 확인한다."))
        test_edit(lambda a:a["answers"][1]["tool_calls"][0]["arguments"].update(item_id="other"))
        test_edit(lambda a:a["answers"][-1]["update"].update(remaining=["r3"]))
        test_edit(lambda a:a.update(operations=[{"op":"add_after"}]))
        test_edit(lambda a:a.update(question="다른 회사의 2024년 문서를 찾는다."))

    def test_whole_answer_keeps_rank_field_and_hides_later_identifier(self):
        item=source();row=item["row"];first=json.loads(row["messages"][2]["content"])
        first["plan"][1].update(goal="두 번째 특허의 상태 조회",tool="get_patent")
        row["messages"][2]["content"]=json.dumps(first)
        results=json.loads(row["messages"][3]["content"])
        results["results"][0]["output"]["rows"]=[{"applicate_number":"secret-1111"},{"applicate_number":"secret-2222"}]
        row["messages"][3]["content"]=json.dumps(results)
        turn=json.loads(row["messages"][4]["content"]);turn["tool_calls"]=[{"name":"get_patent","arguments":{"applicate_number":"secret-2222"}}]
        row["messages"][4]["content"]=json.dumps(turn);ans=fresh_answer(row)
        goal=ans["answers"][0]["plan"][1]
        goal["goal"]="선행 검색의 두 번째 행에서 출원번호를 읽어 상세 조회 대상을 정한다."
        qa.reconstruct(row,ans,ans["question"])
        for wrong in ("식별자 존재 여부를 확인한다.","secret-2222가 두 번째 결과의 출원번호인지 확인한다."):
            goal["goal"]=wrong
            with self.assertRaises(ValueError):qa.reconstruct(row,ans,ans["question"])

    @unittest.skipIf(os.name=="nt","production dataset uses POSIX validation symlinks")
    def test_build_replaces_only_the_selected_row_and_copies_original_bytes(self):
        import qa_build as qb
        from shared import digest,read,write
        from curriculum import archive
        item=source();row=item["row"];ans=fresh_answer(row);untouched=copy.deepcopy(row);untouched["id"]="unchanged"
        untouched["messages"][1]["content"]="별도의 기존 질문이다."
        with tempfile.TemporaryDirectory() as td,contextlib.ExitStack() as stack:
            root=Path(td);src=root/"parent";out=root/"output";log=root/"logs";stage=root/"stage"
            for d in (src/"delivery",src/"data",log,stage):d.mkdir(parents=True)
            unique=(json.dumps(untouched,ensure_ascii=True,separators=(", ",":"))+"\n").encode()
            (src/"delivery/train.messages.jsonl").write_bytes((json.dumps(row)+"\n").encode()+unique)
            (src/"data/train.i32").write_bytes(struct.pack("<4i",1,2,71,72))
            metas=[dict(id=k,offset=i*2,length=2,label_spans=[[0,1]],masked_token_spans=[],completion_tokens=1,tool_call_tokens=1) for i,k in enumerate([row["id"],untouched["id"]])]
            write(src/"data/train.index.json",metas)
            for f in ("data/val.i32","data/val.index.json","delivery/val.messages.jsonl"):(src/f).touch()
            write(src/"data/READY.json",{"splits":{"train":{"source_sha256":digest(src/"delivery/train.messages.jsonl"),"tokens_sha256":digest(src/"data/train.i32"),"index_sha256":digest(src/"data/train.index.json")}}})
            write(root/"identity.json",{"id":"fixture"});write(log/"review-ready.json",{"train_examples":2})
            stack.enter_context(patch("transition_retry.fitted_count",return_value=2))
            changed=qa.reconstruct(row,ans,ans["question"]);version="c02-decision-31"
            archive(log/(version+"-ledger.jsonl.gz"),[{"id":row["id"],"source_sha256":data_digest(row),"answer":ans,"result_digest":data_digest(changed)}])
            for key,val in {"TARGET":1,"RUN":root,"SOURCE":src,"CFG":{"values":{"train_examples":[2]}},
                  "order_of":lambda parent:[row["id"],untouched["id"]],"forbidden":lambda parent:(set(),set()),"revision":lambda cycle:log,
                  "workspace":lambda cycle:stage,"dataset":lambda name:src if name=="parent" else out,"verify":lambda *args:{"checked":True},
                  "validate_trace":lambda eng,record:None,"load_engine":lambda tmp:SimpleNamespace(TOK=None),
                  "encoder":lambda:lambda tok,v:([8,9,10],[[0,1],[1,2],[2,3]],[],2)}.items():stack.enter_context(patch.object(qb,key,val))
            qb.build(2,"parent",version,31)
            self.assertEqual((out/"delivery/train.messages.jsonl").read_bytes().splitlines(keepends=True)[1],unique)
            self.assertEqual((out/"data/train.i32").read_bytes(),struct.pack("<5i",8,9,10,71,72))
            self.assertEqual(read(out/"data/train-order.json"),[row["id"],untouched["id"]])
            self.assertEqual(read(log/(version+"-audit.json"))["unchanged_in_fit"],1)


if __name__=="__main__":unittest.main()
