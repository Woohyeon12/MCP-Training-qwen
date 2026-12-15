"""Regression tests for scoring, frozen ledgers, matched treatments and concurrent reviews."""
import copy
import importlib.util
import json
import sqlite3
import tempfile
import threading
import time
import unittest
from contextlib import ExitStack, closing
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import decision_review
import locked_panel
import policy_decisions as decisions
import qa_build
import qa_regenerate
import review_patch as edit
import reviewed_cot
import shared
import step_curriculum
from curriculum import archive
from tests.review_fixture import sample


def pinned_parser():
    from benchmark1500 import ORIGINAL
    path=ORIGINAL/"policy_parse.py"
    if not path.is_file():
        root = Path(__file__).resolve().parents[1]
        path = root / "generation/trajectory/policy_parse.py"
        if not path.is_file():
            path = root.parents[2] / "mcp-trajectory-qlora-20261110/policy_parse.py"
    spec=importlib.util.spec_from_file_location("original_decision_parser",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.parsed_calls


class PipelineRepairs(unittest.TestCase):
    def test_complete_decisions_only(self):
        legacy=pinned_parser()
        tool={"name":"look","arguments":{"k":"v"}}
        for text in (""," \n","<think>분석</think>",'{"plan":','{"plan":[],"update":{"tool_calls":[]}',
                     '{"tool_calls":null}','{"tool_calls":[{}]}','[[]]','{"update":{}}',
                     '{"tool_calls":[],"tool_calls":[]}',"<tool_call></tool_call>",'<think>unfinished'):
            with self.subTest(raw=text),self.assertRaises((TypeError,ValueError,AttributeError)):
                decisions.parse(text,[],legacy)
        for text in ('[]','{"update":{},"tool_calls":[]}',"자료가 없어 확인할 수 없습니다.",
                     "<think>생각</think> 확인했습니다.","<answer>조회 완료</answer>",chr(96)*3+"json\n[]\n"+chr(96)*3):
            self.assertEqual(decisions.parse(text,[],legacy),[])
        self.assertEqual(decisions.parse(json.dumps([tool]),[],legacy),[tool])
        native="<tool_call><function=look><parameter=k>v</parameter></function></tool_call>"
        self.assertEqual(decisions.parse(native,[],legacy),[tool])
        self.assertEqual(decisions.parse(native*2,[],legacy),[tool,tool])

    def test_replay_discards_calls_after_first_invalid_turn(self):
        tool={"name":"look","arguments":{}}
        row={"id":"previously-passed","stopped":True,"flags":[],"execution_errors":[],
             "decisions":[{"round":0,"raw":'{"plan":{"tool_calls":[]}',"parsed_calls":[],
                           "prompt_sha256":"a"},{"round":1,"raw":"[]","parsed_calls":[],"prompt_sha256":"b"}],
             "actual_calls":[{"id":"policy_0_0",**tool}],"policy_success":True,"strict_execution_success":True}
        new,why=decisions.regrade({"tools":[]},row,pinned_parser(),lambda c,r:{"policy_success":r["stopped"] and not r["flags"]})
        self.assertEqual((why["kind"],len(new["decisions"]),new["actual_calls"]),("malformed_json",1,[]))
        self.assertFalse(new["policy_success"] or new["strict_execution_success"] or new["premature_finish"])
        self.assertTrue(row["policy_success"])

    def test_functional_order_and_parallel_batches(self):
        panel,_=locked_panel.fixtures()
        def grade(case,batches):
            return locked_panel.grade_decisions(case,[{"calls":batch,"finish":"stop"} for batch in [*batches,[]]])
        structural=0
        for case in panel:
            required=case["required"]
            serial=grade(case,[[c] for c in required])
            self.assertTrue(serial["correct"])
            structural+=serial["structural_correct"]
            stages=locked_panel.STAGES[case["family"]]
            self.assertTrue(grade(case,[[required[i] for i in reversed(stage)] for stage in stages])["structural_correct"])
        self.assertEqual(structural,8)
        case=panel[2];a,b,detail=case["required"]
        self.assertIn("dependency_order",grade(case,[[a],[detail],[b]])["flags"])
        self.assertIn("dependency_order",grade(case,[[a,b,detail]])["flags"])
        self.assertIn("outside_requested_scope",grade(case,[[a,b],[detail],[panel[0]["required"][1]]])["flags"])
        self.assertIn("duplicate_requested_call",grade(case,[[a,b],[detail,detail]])["flags"])

    def test_argument_error_and_order_define_observed_state(self):
        case={"gold_calls":[]}
        def timeline(args,fail=False):
            calls=[{"name":"search","arguments":arg} for arg in args]
            r={"equivalence_audit":[],"actual_calls":[],"execution_errors":[],
               "decisions":[{"round":0,"parsed_calls":calls,"finish_reason":"stop"},
                            {"round":1,"parsed_calls":[],"finish_reason":"stop"}]}
            for i,c in enumerate(calls):
                if fail:r["execution_errors"].append({"round":0,"call":c,"error":"ValueError('invalid input')"})
                else:r["actual_calls"].append({"id":"policy_0_"+str(i),**c,"output":{"rows":[]}})
            return [t["state"] for t in decision_review.timeline(case,r)]
        a={"query":"A","limit":3};b={"query":"B","limit":3}
        self.assertNotEqual(timeline([a])[1],timeline([b])[1])
        self.assertEqual(timeline([a])[1],timeline([dict(reversed(list(a.items())))])[1])
        initial,failed=timeline([a],True)
        self.assertNotEqual(initial,failed)
        self.assertNotEqual(timeline([a,b])[1],timeline([b,a])[1])
        self.assertNotEqual(timeline([a])[1],timeline([a,a])[1])

    def test_100_independent_paired_treatments(self):
        rows={str(i):{"id":str(i),"arm_design":edit.PAIRED,"status":"approved","variants":{
            k:{"edits":[{"op":k,"text":k+str(i)}]} for k in ("add","delete")}} for i in range(100)}
        mixed=edit.mixed_add_ids(rows)
        totals={}
        for slot in (30,31,32,33):
            arm=[edit.arm_edits(r,slot,mixed) for r in rows.values()]
            totals[slot]=Counter(op["op"] for ops in arm for op in ops)
            self.assertEqual(sum(map(bool,arm)),0 if slot==30 else 100)
        self.assertEqual(totals,{30:{},31:{"add":100},32:{"delete":100},33:{"add":50,"delete":50}})
        for row in list(rows.values())[:40]:row["status"]="withheld"
        self.assertEqual([sum(bool(edit.arm_edits(r,s,mixed)) for r in rows.values()) for s in (31,32,33)],[60]*3)
        self.assertEqual(mixed,edit.mixed_add_ids(dict(reversed(list(rows.items())))))

    def test_independent_pair_replays_both_receipt_chains(self):
        item,base,rules,raw=sample()
        selected,key,contrast=edit.select_target(item,base,rules["bank"])
        ix,note,pos,old=__import__("local_cot").goal_of(item["row"],selected)
        note["plan"][pos]["goal"]=old.rstrip(". ")+". "+old.rstrip(". ")+"."
        item["row"]["messages"][ix]["content"]=json.dumps(note,ensure_ascii=False)
        base["source_sha256"]=item["source_sha256"]=shared.data_digest(item["row"])
        def step(db,stage,system,wire,schema,validate):
            if stage=="patch_writer":
                proposal=dict(raw)
                if wire["independent_condition"]=="delete":
                    proposal.update(addition="",remove=next(k for k in wire["deletion_options"] if k.startswith("d")))
                value=proposal
            elif stage=="patch_audit":
                value=dict(scope="pass",faithful="pass",grounded="pass",reason="원문과 대조했다.")
                if wire["operation"]=="delete":value["retained_quote"]=wire["edited"].strip()
            elif stage=="patch_probe":
                value={}
                for name in wire["checks"]:
                    flip=int(shared.data_digest([edit.VERSION,item["id"],key,name])[:8],16)%2
                    value[name]="b" if flip else "a"
            else:
                flip=int(shared.data_digest([edit.VERSION,item["id"],key,"clause"])[:8],16)%2
                value={"clause":"b" if flip else "a"}
            validate(value)
            return {"output":value,"receipt":{"response_id":shared.data_digest([stage,wire])}}
        with patch.object(edit,"model_step",side_effect=step),patch.object(edit,"checked_reply"),patch.object(edit,"put"):
            pair=edit.checked_pair(item,base,rules,True)
            self.assertEqual(pair["status"],"approved")
            self.assertEqual(edit.checked_pair(item,base,rules,archived=pair),pair)
            self.assertNotEqual(pair["variants"]["add"]["history"][0]["writer"]["receipt"],
                                pair["variants"]["delete"]["history"][0]["writer"]["receipt"])
            corrupt=copy.deepcopy(pair);corrupt["variants"]["delete"]=pair["variants"]["add"]
            with self.assertRaises((ValueError,KeyError)):edit.checked_pair(item,base,rules,archived=corrupt)

    def test_existing_and_new_3shot_archives_use_real_verifier(self):
        item,base,_,_=sample()
        rules={"bank":{"patterns":{}},"compiled":{}}
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);items=[];cases=[]
            for i in range(100):
                record=copy.deepcopy(item);record["id"]=record["row"]["id"]=str(i)
                record["source_sha256"]=shared.data_digest(record["row"])
                items.append(record);cases.append({**base,"id":str(i),"source_sha256":record["source_sha256"]})
            spec=dict(cases=cases,panel_sha256=shared.data_digest(cases),profile_sha256="profile")
            src=p/"full-qa-sources.jsonl.gz";archive(src,items)
            shared.write(p/"scenarios.json",{"archived_sources_sha256":shared.digest(src)})
            for paired in (False,True):
                if paired:spec["arm_design"]=edit.PAIRED
                check=edit.checked_pair if paired else edit.check_case
                records=[check(r,b,rules) for r,b in zip(items,cases)]
                archive(p/edit.DECISIONS,records)
                ledger=[dict(id=r["id"],source_sha256=r["source_sha256"],decision_target=d["target"],ops=[],
                             result_digest=r["source_sha256"]) for r,d in zip(items,records)]
                version="c01-decision-30";archive(p/(version+"-ledger.jsonl.gz"),ledger)
                prompt=edit.prompt_record(30,spec,rules)
                if not paired:prompt.pop("authoring_protocol")
                shared.write(p/"prompt-30.json",prompt)
                with patch.object(edit,"panel",return_value=spec),patch.object(edit,"rules_for",return_value=rules):
                    proof=step_curriculum.verify_archives(p,version,30)
                    self.assertEqual(qa_build.verify(p,version,30),proof)
                    self.assertEqual((proof["authoring_protocol"],proof["selected_originals"]),(edit.STRUCTURE,100))
                    if paired:self.build_control(p,version,items,cases)
                    shared.write(p/"prompt-30.json",{**prompt,"authoring_protocol":"wrong"})
                    with self.assertRaises(ValueError):qa_regenerate.verify(p,version,30)

    def build_control(self,folder,version,items,cases):
        # Isolate the tokenizer and GPU service. The unchanged control has no rows to retokenize.
        base=folder/"parent";(base/"data").mkdir(parents=True);(base/"delivery").mkdir()
        source=base/"delivery/train.messages.jsonl"
        source.write_text("".join(json.dumps(i["row"])+"\n" for i in items),encoding="utf8")
        tokens=base/"data/train.i32";tokens.write_bytes(b"\0"*4*len(items))
        index=base/"data/train.index.json"
        shared.write(index,[dict(id=i["id"],offset=n,length=1,label_spans=[[0,1]],completion_tokens=1,tool_call_tokens=1)
                            for n,i in enumerate(items)])
        shared.write(base/"data/READY.json",{"splits":{"train":{"source_sha256":shared.digest(source),
                     "tokens_sha256":shared.digest(tokens),"index_sha256":shared.digest(index)}}})
        for f in ("data/val.i32","data/val.index.json","delivery/val.messages.jsonl"):(base/f).touch()
        shared.write(folder/"structure-cot-panel.json",{"cases":cases})
        shared.write(folder/"identity.json",{"id":"fixture"})
        order=[i["id"] for i in items]
        with ExitStack() as stack:
            for key,value in {"revision":lambda c:folder,"dataset":lambda v:base if v=="original" else folder/v,
                              "order_of":lambda v:order,"workspace":lambda c:folder,"encoder":lambda:None,
                              "load_engine":lambda p:None,"RUN":folder,"SOURCE":base}.items():
                stack.enter_context(patch.object(qa_build,key,value))
            stack.enter_context(patch("transition_retry.fitted_count",return_value=len(items)))
            qa_build.build(1,"original",version,30)
        audit=shared.read(folder/(version+"-audit.json"))
        self.assertEqual((audit["arm_design"],audit["unchanged_in_fit"],audit["changed_in_fit"]),(edit.PAIRED,100,0))
        self.assertEqual((audit["messages_sha256"],audit["tokens_sha256"]),(shared.digest(source),shared.digest(tokens)))

    def test_same_request_two_workers_one_authoritative_receipt(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"test.sqlite"
            with closing(sqlite3.connect(p)) as db, db:
                db.execute("CREATE TABLE units(kind TEXT,id TEXT,payload TEXT,PRIMARY KEY(kind,id))")
            calls=[]
            def ask(*args,**kwargs):
                calls.append(1);time.sleep(.03)
                return {"ok":True},{"response_id":str(len(calls))}
            start=threading.Barrier(2)
            def worker(i):
                with closing(sqlite3.connect(p)) as db, db:
                    start.wait(timeout=5)
                    return edit.model_step(db,"test","judge",{"value":1},{},lambda x:None)
            with patch.object(edit,"ask",side_effect=ask),patch.object(edit,"checked_reply"),ThreadPoolExecutor(2) as pool:
                first,second=pool.map(worker,[1,2])
            self.assertEqual(first,second);self.assertEqual(len(calls),1)
            with closing(sqlite3.connect(p)) as db, db:
                for value in ({"id":"one"},{"id":"two"}):
                    self.assertEqual(shared.first_model_receipt(db,"model","x",value),{"id":"one"})
                shared.put(db,"gold","x",{"id":"one"})
                with self.assertRaises(ValueError):shared.put(db,"gold","x",{"id":"two"})
