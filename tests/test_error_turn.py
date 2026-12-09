"""No requests, model calls or production writes. Exercises failure attribution and public-state isolation."""
import json
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from unittest.mock import patch

from error_correction import Skip, bind, derive, locate, validate_answer
from error_mining import classify, evaluate
from test_omission_feedback import training_row
from shared import data_digest, steps


def fixture():
    row=training_row()
    case={"dataset":"training_diagnostic","id":"train","messages":row["messages"][:2],
          "question":"목록과 세부 조회","gold_calls":[{"id":k,"name":k,"arguments":{}}
          for k in ("list","a","b")]}
    first,second,last=[n for _,n in steps(row)]
    trace={"id":"train","policy_success":False,"premature_finish":True,"off_reference_call_ids":[],
           "flags":[],"execution_errors":[],"missing_gold_ids":["a","b"],"decisions":[{},{}],
           "actual_calls":[{"id":"policy_0_0","name":"list","arguments":{},"output":{"rows":["list"]}}]}
    return row,case,trace,first,second,last


def fake_evaluate(case):
    return prepare_messages([{"role":"user","content":case["id"]}],[])[0]["content"],generate([])


class TestErrorTurn(unittest.TestCase):
    def test_only_real_failures(self):
        row,case,tr,*_=fixture()
        self.assertEqual(classify(tr),("premature",True))
        self.assertFalse(classify(dict(tr,policy_success=True))[1])
        self.assertFalse(classify(dict(tr,flags=["context_overflow_no_truncation"]))[1])
        self.assertFalse(classify(dict(tr,flags=["output_parse_failure"],premature_finish=False))[1])
        with self.assertRaises(Skip):
            bind(None,row,dict(tr,parent_sha256="a",row_sha256=data_digest(row),policy_success=True),
                 {"adapter_sha256":"a"})

    def test_false_completion_and_missing_plan_have_different_targets(self):
        _,case,tr,first,_,last=fixture()
        self.assertEqual(locate(tr,case,[first,last]),(1,"false_completion"))
        short=deepcopy(first)
        short["plan"].pop()
        self.assertEqual(locate(tr,case,[short,last]),(0,"plan_omission"))
        tr.update(flags=["unobserved_identifier:cn"],execution_errors=[{"round":1}])
        self.assertEqual(locate(tr,case,[first,last]),(1,"unobserved_id"))

    def test_a_later_failed_call_does_not_overwrite_an_earlier_observed_error(self):
        _,case,tr,first,second,last=fixture()
        tr.update(flags=["unobserved_identifier:cn"],off_reference_call_ids=["policy_1_1"],
                  execution_errors=[{"round":2}],missing_gold_ids=["b"])
        self.assertEqual(locate(tr,case,[first,second,last]),(1,"wrong_arguments"))

    def test_current_ready_batch_only_and_no_future_labels(self):
        row,case,tr,first,second,last=fixture()
        protocol=types.SimpleNamespace(call_key=lambda c:json.dumps([c["name"],c["arguments"]],sort_keys=True))
        with patch.dict("sys.modules",protocol=protocol):
            spec=derive(row,case,tr,[first,last],1,"false_completion")
            self.assertEqual(spec["ready"],["a","b"])
            self.assertEqual(spec["update"]["done"],["list"])
            item={"spec":spec,"turn":1,"material":{"failed":last}}
            validate_answer(item,second)
            for field in ("execute","remaining","evidence"):
                bad=deepcopy(second)
                bad["update"][field]=[]
                with self.assertRaises(Skip):
                    validate_answer(item,bad)
            bad=deepcopy(second)
            bad["tool_calls"][0]["arguments"]["cn"]="invented"
            with self.assertRaises(Skip):
                validate_answer(item,bad)
            early=deepcopy(first)
            early["plan"].pop()
            spec=derive(row,case,tr,[early,last],0,"plan_omission")
            self.assertEqual(spec["ready"],["list"])
            self.assertEqual(spec["update"]["evidence"],[])

    def test_thread_context_is_private_and_test_cases_are_blocked(self):
        engine=types.SimpleNamespace(backend=types.SimpleNamespace(SPLIT="train"),evaluate=fake_evaluate)
        def run(x):
            case={"id":x,"dataset":"training_diagnostic","messages":[{"content":x}]}
            return evaluate(engine,case,lambda ids:x)
        with ThreadPoolExecutor(max_workers=8) as workers:
            self.assertEqual(list(workers.map(run,range(80))),[(x,x) for x in range(80)])
        with self.assertRaises(ValueError):
            evaluate(engine,{"dataset":"generated1000"})
        engine.backend.SPLIT="test"
        with self.assertRaises(ValueError):
            run(0)


if __name__=="__main__":
    unittest.main()
