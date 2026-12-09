"""리뷰 단일 편집과 작성용 few-shot이 훈련 원본 및 독립 심사에 섞이지 않는지 검증한다."""
import copy
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import review_patch as edit
import qa_regenerate
from qa_regenerate import ask
from shared import data_digest
from tests.test_full_qa import source
from review_grounding import ancestors, carried_period, compact_observation, comparison, scope_probe, target_reading, training_period, validate_clause


class AlphaReviewEvidenceTest(unittest.TestCase):
    def test_written_contract_uses_only_the_original_system_tool_definitions(self):
        fake=[{"name":"search","description":"matched_selected_count and rows","parameters":{"properties":{"query":{}}}},
              {"name":"detail","description":"Requires an identifier","parameters":{"properties":{"key":{}},"required":["key"]}},
              {"name":"unused","description":"An unrelated tool","parameters":{"properties":{}}}]
        row={"messages":[{"role":"system","content":"[사용 가능한 MCP 도구]\n"+json.dumps(fake)},
                         {"role":"user","content":"[사용 가능한 MCP 도구] 다른 설명"},
                         {"role":"assistant","content":"plan"},{"role":"tool","content":"secret_future_value"}]}
        plan={"first_plan_message":2,"planned_requirement":"r2",
              "sources":{"r1":{"tool":"search","after":[]},"r2":{"tool":"detail","after":["r1"]}}}
        exposed=edit.public_contracts(row,plan)
        self.assertEqual(exposed["target"]["required"],["key"])
        self.assertEqual(exposed["parents"]["r1"]["description"],fake[0]["description"])
        self.assertNotIn("unused",str(exposed));self.assertNotIn("secret_future_value",str(exposed))

    def test_reject_changed_cardinality_and_substitution_of_raw_url(self):
        patents={"description":"matched_selected_count and rows","required":["stock_code"]}
        news={"description":"Read one article","required":["url_md5"]}
        with self.assertRaises(ValueError):
            edit.validate_contract_wording("각 특허의 표본 일치 건수를 확보한다.",patents)
        edit.validate_contract_wording("각 특허의 제목과 목록의 표본 일치 건수를 확인한다.",patents)
        edit.validate_contract_wording("각 특허의 표본 일치 건수가 아닌 목록 전체의 수를 확인한다.",patents)
        with self.assertRaises(ValueError):
            edit.validate_contract_wording("첫 번째 항목의 URL 값을 사용한다.",news)
        with self.assertRaises(ValueError):
            edit.validate_contract_wording("url_md5 대신 원본 URL을 전달한다.",news)
        edit.validate_contract_wording("첫 행의 url_md5를 상세 호출에 전달한다.",news)
        edit.validate_contract_wording("원문 URL을 사용하지 않고 첫 행의 식별자를 전달한다.",news)
        edit.validate_contract_wording("URL을 표시하고 원문 발췌를 확인한다.",news)

    def test_format_cannot_create_an_empty_secondary_diagnosis(self):
        from alpha_review import diagnosis_options
        self.assertEqual(diagnosis_options({"ready_stop"}),["unresolved","ready_stop"])
        self.assertEqual(diagnosis_options({"ready_stop","empty_independent"}),
                         ["unresolved","empty_independent","empty_independent+ready_stop"])

    def observations(self):
        return [{"id":tag,"tool":"aggregate_company_patents","arguments":{"stock_code":tag,"year_from":2021,"year_to":2022},
                 "output":{"year_counts":[{"year":2021,"distinct_applications":a},{"year":2022,"distinct_applications":b}]}}
                for tag,a,b in (("A",8,5),("B",0,1))]

    def test_values_and_requested_metric_survive_review_projection(self):
        obs=self.observations()
        self.assertEqual(compact_observation(obs[0])["year_counts"],obs[0]["output"]["year_counts"])
        self.assertEqual(comparison("증가폭이 큰 쪽",obs)["choice"],"B")
        self.assertEqual(comparison("기간 합계를 연도 수로 나눈 연평균이 큰 쪽",obs)["choice"],"A")
        self.assertIsNone(comparison("자료를 검토",obs))
        self.assertFalse(carried_period({"date_from":"2021-01-01","date_to_exclusive":"2023-01-01"},
                                      {"date_from":"2021-01-01"},obs))
        self.assertTrue(carried_period({"date_from":"2021-01-01","date_to_exclusive":"2023-01-01"},{},obs))

    def test_transitive_prerequisite_and_explicit_zero(self):
        graph={"a":{},"b":{"dependencies":["a"]},"c":{"dependencies":["b"]}}
        self.assertEqual(ancestors("c",graph),{"a","b"})
        self.assertEqual(compact_observation({"id":"q","name":"search","output":{"rows":[]}})["returned_rows"],0)

    def test_explicit_shared_and_separate_time_scopes(self):
        obs=self.observations()
        call={"name":"search_company_patents","arguments":{"stock_code":"A","date_from":"2021-01-01","date_to_exclusive":"2023-01-01"}}
        self.assertIsNone(training_period("최근 자료",call,obs))
        alt,mode,*_=training_period("같은 기간 최근 특허 두 건",call,obs)
        self.assertEqual((alt,mode),({"stock_code":"A"},"explicitly_shared"))
        paper={"name":"search_papers","arguments":{"query":"연구","year_from":2010,"year_to":2026}}
        alt,mode,*_=training_period("논문은 별도 기간에 조회",paper,obs)
        self.assertEqual((alt["year_from"],alt["year_to"],mode),(2021,2022,"child_specific"))

    def test_shuffled_causal_probe(self):
        wire,answers=scope_probe("ready_stop",{"instruction_delta":"준비된 미완료 요구를 실행한다."},data_digest)
        for pos,state in wire["situations"].items():
            action=wire["actions"][answers[pos]]
            self.assertEqual("실행한다" in action,"빠져" in state)

    def test_reject_correct_advice_for_a_different_requirement(self):
        focus={"relation":"argument_source","requirement":"r7","target_tool":"search_portal_news","parents":["r1","r6"],"field":"stock_code"}
        with self.assertRaises(ValueError):
            validate_clause("마지막 연도의 건수를 확인해 특허를 몇 건 조회할지 결정한다.",["r7","r1"],focus)
        validate_clause("기업 조회에서 받은 종목코드를 해당 뉴스 검색의 인수로 전달한다.",["r7","r1"],focus)
        validate_clause("기업 조회에서 받은 종목코드를 해당 뉴스 검색의 인수로 전달한다.",["r1"],focus)
        scope={**focus,"relation":"scope_carry","period_scope":"explicitly_shared","target_tool":"search_company_patents"}
        with self.assertRaises(ValueError):
            validate_clause("최근 특허에 앞선 기간을 그대로 유지하지 않고 동일한 전체 기간을 사용한다.",["r7","r1"],scope)
        plan={"planned_requirement":"r7","sources":{"r1":{"kind":"planned_requirement","text":"기업 확인"},
              "r7":{"kind":"planned_requirement","text":"기사 목록 검색"},"q":{"kind":"user_request","text":"요청"}}}
        wire,answer=target_reading(plan,"r7의 기사 조회",data_digest)
        self.assertNotIn("r7",str(wire))
        self.assertEqual(wire["candidate_goals"][answer],"기사 목록 검색")


def sample():
    item = source()
    row = item["row"]
    for i,done in zip(row["supervised_message_indices"],([],["r1"],["r1","r3"])):
        t = json.loads(row["messages"][i]["content"])
        t["update"]["done"] = done
        if i == 4:
            t["tool_calls"][0]["arguments"] = {"cn":"PAPER_B"}
        row["messages"][i]["content"] = json.dumps(t,ensure_ascii=False)
    ret = json.loads(row["messages"][3]["content"])
    ret["results"][0]["output"]["rows"] = [{"cn":"PAPER_A","url_md5":"NEWS_A"},{"cn":"PAPER_B","url_md5":"NEWS_B"}]
    row["messages"][3]["content"] = json.dumps(ret,ensure_ascii=False)
    item["source_sha256"] = data_digest(row)
    _,opts = edit.prefix.opportunities(row)
    (topic,phase),targets = next((k,v) for k,v in opts.items() if k[0]=="identifier")
    case = dict(topic=topic,phase=phase,target=targets[0],id=item["id"],source_sha256=item["source_sha256"])
    pattern=dict(topic=topic,shape_group="short_serial",observed_difference="선행 결과에서 요청 대상의 출처를 확인하지 못했다.",
                 reviewed_cases=2,distinct_workflows=2,stage_counts={"middle":2},reference_counts={"successful_peer":2},
                 same_state_comparisons=[dict(failed="새 요구 미충족",reference=["새 요구 충족"],previous_result_empty=False,cases=2)],
                 decision_loads=[dict(ready=1,with_prerequisite=1,with_multiple_prerequisites=0,cases=2)],
                 observed_relationships=[dict(observation="후속 행동이 다른 자료의 근거를 사용했다.",cases=2)],
                 prior_review_checks=[dict(role="점검",text="요청 대상과 선행 근거가 대응하는가?",source_cycle=1,source_sha256="private-provenance")],
                 stratum={"cases":10,"attempts":50,"successful_attempts":45,"all_correct_cases":7},
                 depth_range=[2,2],width_range=[1,1],with_join=0,same_failure_by_structure={},relation_types=["foreign_field"])
    material=edit.generator_input(edit.rule_input("current",pattern))
    patch_rule={"step":2,"after_steps":[1],"operation":"add_after","instruction_delta":"선행 목록에서 요청한 행의 번호를 상세 인수와 구별해 연결하도록 작성한다.",
                "direction_summary":"요청한 행의 상세 인수와 다른 자료의 식별자를 구별한다.","generalized_review":"단순한 요청에서 대상과 출처의 연결을 놓쳤다.",
                "applies_when":"단일 요청에서 앞선 결과에 의존할 때 적용한다.","preserve_when":"대상과 근거의 연결이 분명하면 원문을 유지한다."}
    rules = {"bank":{"patterns":{"current":pattern}},"compiled":{"current":{"status":"accepted",
             "instruction":patch_rule,"generator_system":edit.apply_prompt_edit(patch_rule,material)[0],
             "receipt":{"response_id":"compiler"}}}}
    raw = dict(addition="요청한 두 번째 항목의 번호는 선행 목록의 해당 행에서 대조한다.",
               remove="keep",sources=["q1_0","r1"],review_evidence="current")

    return item,case,rules,raw


class ReviewPatchTests(unittest.TestCase):
    def test_examples_are_valid_and_preserve_the_original_graph(self):
        for e in edit.EXAMPLES:
            material,raw=e["input"],e["output"]
            original="\n".join(s["instruction"] for s in material["original_generator"])
            actual,changed=edit.apply_prompt_edit(raw,material)
            self.assertEqual(actual!=original,raw["operation"]!="keep")
            self.assertIn(changed,actual)
            with self.assertRaises(ValueError):
                edit.apply_prompt_edit({**raw,"after_steps":[99]},material)
        from reviewed_cot import WRITE
        original=edit.original_steps()
        self.assertEqual("\n".join(s["instruction"] for s in original),WRITE)
        self.assertEqual([s["after_steps"] for s in original],[[],[1],[1],[2,3],[4]])
        item=edit.EXAMPLES[1]
        with self.assertRaises(ValueError):
            edit.apply_prompt_edit({**item["output"],"instruction_delta":"실패한 실행과 성공한 비교 실행의 완료 근거를 별도로 서술한다."},item["input"])

    def test_scope_is_enforced_before_model_approval(self):
        item,case,rules,raw = sample()
        system,wire,_ = edit.authoring(item,case,"current",rules,None)
        w = edit.select_target(item,case,rules["bank"])[2]["witness"]
        self.assertEqual(rules["compiled"]["current"]["generator_system"],system)
        self.assertNotIn("example.identifier",json.dumps(wire))
        self.assertNotIn("PAPER_B",json.dumps(wire))
        for change in ({"sources":["absent"]},{"review_evidence":"wrong"},
                       {"addition":"논문 검색에서 피인용 수 정렬을 확인한다."}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                edit.edits({**raw,**change},wire,w)
        self.assertEqual(edit.duplicate_spans("논문 상세(제목·연도·키워드·초록) 확보"),{})
        ops = edit.edits(raw,wire,w)
        changed = edit.apply(item["row"],case,ops)
        edit.cot_text.frozen_answer(item["row"],changed,case)
        actual,keys,blind,bkeys = edit.probe(item,case,ops,w,"current")
        options = actual["checks"]["actual"]["options"]
        self.assertEqual(options[keys["actual"]]["arguments"]["cn"],"PAPER_B")
        self.assertEqual({v["arguments"]["cn"] for v in options.values()},{"PAPER_B","NEWS_A"})
        self.assertEqual(set(blind),{"changed_clause","options"})
        self.assertNotIn("PAPER_B",json.dumps(blind))
        self.assertIn("cn",blind["options"][bkeys["clause"]])
        # 이 차이가 없는 기존 학습 문항에는 해당 리뷰를 적용할 수 없다.
        wrong = copy.deepcopy(rules["bank"])
        wrong["patterns"]["current"]["shape_group"]="deep_parallel"
        self.assertIsNone(edit.select_target(item,case,wrong))
        for s in ("특허를 다시 얻도록 작성한다.","선행 행의 cn과 url_md5를 구분하도록 작성한다."):
            general=rules["compiled"]["current"]["instruction"]
            with self.assertRaises(ValueError):
                edit.apply_prompt_edit({**general,"instruction_delta":s},edit.generator_input(edit.rule_input("current",rules["bank"]["patterns"]["current"])))

    def test_unchanged_source_and_reproducible_receipts(self):
        item,case,rules,raw = sample()
        keep = edit.check_case(item,case,{"bank":{"patterns":{}},"compiled":{}})
        self.assertEqual((keep["status"],keep["edits"],keep["history"]),("keep",[],[]))
        _,wire,_ = edit.authoring(item,case,"current",rules,None)
        w = edit.select_target(item,case,rules["bank"])[2]["witness"]
        ops = edit.edits(raw,wire,w)
        _,correct,_,blind = edit.probe(item,case,ops,w,"current")
        answers = dict(patch_writer=raw,patch_audit=dict(scope="pass",faithful="pass",grounded="pass",reason="대상과 출처가 일치한다."),
                       patch_probe=correct,patch_clause=blind)
        called = []
        def api(system,wire,name,validate,salt,budget,output_schema,examples=()):
            called.append((name,len(examples)))
            v = answers[name]
            validate(v)
            from shared import CFG
            return v,dict(model=CFG["teacher_alias"],response_id=name,material_sha256=data_digest(wire),
                          system_sha256=data_digest(system),response_sha256=data_digest(v),request_sha256=data_digest(salt),
                          output_schema_sha256=data_digest(output_schema),
                          **({"examples_sha256":data_digest(examples)} if examples else {}))
        with sqlite3.connect(":memory:") as db,patch.object(edit,"ask",side_effect=api):
            db.execute("CREATE TABLE units(kind TEXT,id TEXT,payload TEXT,PRIMARY KEY(kind,id))")
            out = edit.check_case(item,case,rules,True,db)
            self.assertEqual(edit.check_case(item,case,rules,True,db),out)
            self.assertEqual(edit.check_case(item,case,rules,archived=out),out)
            self.assertEqual(called,[("patch_writer",0),("patch_audit",0),("patch_probe",0),("patch_clause",0)])
            self.assertEqual(out["status"],"approved")
            corrupt = copy.deepcopy(out)
            corrupt["history"][0]["writer"]["output"]["sources"]=["out_of_scope"]
            with self.assertRaises(ValueError):
                edit.check_case(item,case,rules,archived=corrupt)

    def test_actual_chat_messages_and_historical_routing(self):
        calls = []
        def api(route,payload,timeout):
            calls.append(payload)
            return {"model":"oss","id":"test","usage":{"prompt_tokens":1,"completion_tokens":1},
                    "choices":[{"finish_reason":"stop","message":{"content":'{"ok":true}'}}]}
        with patch.object(qa_regenerate,"api",side_effect=api):
            _,receipt=ask("review_to_generator",{"input":"actual"},"response",lambda x:None,42,examples=edit.EXAMPLES)
            ask("case_writer",{"input":"training"},"response",lambda x:None,42)
        self.assertEqual([m["role"] for m in calls[0]["messages"]],["system","user","assistant","user","assistant","user","assistant","user"])
        self.assertEqual(len(calls[1]["messages"]),2)
        self.assertEqual(receipt["examples_sha256"],data_digest(edit.EXAMPLES))
        with tempfile.TemporaryDirectory() as path:
            log=Path(path)
            self.assertTrue(edit.new_authoring(log))
            (log/"prefix-cot-review-inputs.json").touch()
            self.assertFalse(edit.new_authoring(log))

    def test_complex_graph_with_one_ready_decision_does_not_force_a_parallel_check(self):
        material=copy.deepcopy(edit.EXAMPLES[2]["input"]);draft=copy.deepcopy(edit.EXAMPLES[2]["output"])
        draft["instruction_delta"]="남은 요구와 완료 근거를 대조하도록 작성한다."
        material["witness"]["decision_loads"]=[{"ready":2}]
        with self.assertRaises(ValueError):
            edit.apply_prompt_edit(draft,material)
        material["witness"]["decision_loads"]=[{"ready":1}]
        edit.apply_prompt_edit(draft,material)
        for spelling in ("“종료 불가”를 명시한다", "‘종료 불가’라는 판단을 추가한다", "조기 종료 금지 문구와 함께 기록한다"):
            with self.subTest(spelling=spelling),self.assertRaises(ValueError):
                edit.apply_prompt_edit({**draft,"instruction_delta":"남은 독립 분기의 완료 근거를 대조하고 "+spelling+"."},material)

    def test_prompt_rule_and_preservation_have_different_owners(self):
        _,_,rules,_ = sample()
        w = rules["bank"]["patterns"]["current"]
        wire = edit.rule_input("current",w)
        self.assertEqual(wire["same_state_comparisons"][0]["cases"],2)
        self.assertEqual(wire["prior_review_checks"],[{"role":"점검","text":"요청 대상과 선행 근거가 대응하는가?"}])
        self.assertNotIn("private-provenance",json.dumps(wire))
        method=rules["compiled"]["current"]["instruction"]
        material=edit.generator_input(wire)
        with self.assertRaises(ValueError):
            edit.apply_prompt_edit({**method,"instruction_delta":"실행기가 값을 거부했는지 검토한다."},material)
        def reply(db,name,system,material,schema,validate):
            raw=method if name=="compile_review_scope" else {"verdict":"accept","reason":"지정된 생성 단계에 해당 출처 대조만 추가했다."}
            validate(raw)
            from shared import CFG
            return {"output":raw,"receipt":dict(model=CFG["teacher_alias"],response_id=name,
                material_sha256=data_digest(material),system_sha256=data_digest(system),response_sha256=data_digest(raw),
                request_sha256=data_digest(name),output_schema_sha256=data_digest(schema),
                **({"examples_sha256":data_digest(edit.EXAMPLES)} if name=="compile_review_scope" else {}))}
        with patch.object(edit,"model_step",side_effect=reply):
            out=edit.compile_rule("current",w,db=True)
        self.assertEqual(out["instruction"],method)
        self.assertEqual(edit.compile_rule("current",w,saved=out),out)
        self.assertEqual(out["generator_system"],rules["compiled"]["current"]["generator_system"])
        self.assertEqual(out["receipt"]["examples_sha256"],data_digest(edit.EXAMPLES))
        self.assertNotIn("examples_sha256",out["history"][0]["judge"]["receipt"])

    def test_same_generalized_review_transfers_to_another_field(self):
        item,case,rules,_=sample()
        row=copy.deepcopy(item["row"])
        for i in (3,4):
            row["messages"][i]["content"]=row["messages"][i]["content"].replace('"cn"','"applicate_number"').replace('"url_md5"','"stock_code"')
        alternative={**item,"row":row,"source_sha256":data_digest(row)}
        decision=edit.select_target(alternative,case,rules["bank"])
        self.assertEqual(decision[1],"current")
        self.assertEqual(decision[2]["witness"],{"relation":"foreign_field","field":"applicate_number","wrong_field":"stock_code"})
        self.assertEqual(edit.authoring(item,case,"current",rules,None)[0],edit.authoring(alternative,case,"current",rules,None)[0])
        singleton=copy.deepcopy(rules["bank"]);singleton["patterns"]["current"]["reviewed_cases"]=1
        self.assertIsNone(edit.select_target(item,case,singleton))

    def test_insufficient_edits_are_excluded_without_counting_unchanged_rows(self):
        import cot_quota, shared
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            version="c03-decision-33"
            shared.write(folder/(version+"-audit.json"),{"editing_protocol":edit.VERSION,"quota_protocol":cot_quota.PROTOCOL,
                         "case_dispositions_verified":100,"all_edits_approved":84,"actual_changed":84})
            with patch.object(cot_quota,"active",return_value=True),patch.object(cot_quota,"revision",return_value=folder):
                self.assertTrue(cot_quota.exclude_partial(3,33,version))
                self.assertTrue(cot_quota.excluded(3,33))


if __name__=="__main__":
    unittest.main()
