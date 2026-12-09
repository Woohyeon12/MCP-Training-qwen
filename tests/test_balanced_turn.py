"""Unit checks only. No inference or access to held-out answers."""
import json
import types
import unittest
from unittest.mock import patch
from collections import Counter
from balanced_select import categorize,TYPES,LEVELS
from balanced_quota import allocate,counts
from balanced_teacher import verify_distribution,grounded
from common import data_digest
from error_correction import Skip


class BalancedTurn(unittest.TestCase):
    def rows(self):
        return [{"id":str([i,d,f]),"turn":d,"depth":d,"dependency":d,"family":f,
                 "approved":False,"source":"original"}
                for i in range(8) for d in LEVELS for f in TYPES]

    def test_equally_feasible(self):
        picked=allocate(self.rows())
        r=verify_distribution(picked)
        self.assertTrue(all(v==[5]*5 for v in r["matrix"].values()))
        self.assertEqual([i["id"] for i in picked],[i["id"] for i in allocate(list(reversed(self.rows())))])

    def test_missing_cells_and_overdraw(self):
        rows=[x for x in self.rows() if (x["depth"],x["family"])!=(1,"entity")]
        picked=allocate(rows)
        verify_distribution(picked)
        # No surplus at one turn can replace a missing level in the final 100.
        rows=[x for x in rows if x["depth"]!=1]
        with self.assertRaises(Skip):verify_distribution(allocate(rows))
        with self.assertRaises(Skip):verify_distribution(allocate(rows,relax=True))

    def test_late_failure_counted_once(self):
        setup={"turn":5,"spec":{"ready":["b"],"calls":[{"name":"get_paper","arguments":{"cn":"X"}}]},
               "material":{"failed":{"tool_calls":[{"name":"get_paper","arguments":{"cn":"Y"}}]}},
               "kind":"wrong_arguments",
               "case":{"gold_calls":[{"id":"a","dependencies":[]},{"id":"b","dependencies":["a"]}]}}
        with patch.dict("sys.modules",protocol=types.SimpleNamespace(call_key=lambda c:json.dumps([c["name"],c["arguments"]],sort_keys=True))):
            f,t,info=categorize(setup)
            self.assertEqual((f,t,info["dependency"]),("document",6,2))
            setup["kind"]="premature";setup["material"]["failed"]["tool_calls"]=[]
            self.assertEqual(categorize(setup)[:2],("omission",6))

    def test_explicit_default_is_not_a_document_error(self):
        setup={"turn":1,"spec":{"ready":["b"],"calls":[{"name":"lookup","arguments":{"limit":2}}]},
               "material":{"failed":{"tool_calls":[{"name":"lookup","arguments":{"limit":1,"term":""}}]}},
               "kind":"wrong_arguments","case":{"gold_calls":[{"id":"b","dependencies":[]}]}}
        def key(c):return json.dumps([c["name"],{"term":"",**c["arguments"]}],sort_keys=True)
        with patch.dict("sys.modules",protocol=types.SimpleNamespace(call_key=key)):
            self.assertEqual(categorize(setup)[:2],("filter",2))

    def test_numeric_comparison_evidence_and_mask(self):
        source={"year_counts":[{"year":2021,"distinct_applications":13},{"year":2024,"distinct_applications":3}]}
        data={"ready_arguments":{"r2":{"date_from":"2026-02-01","limit":3,"stock_code":"123456"}}}
        item={"material":data,"turn":1,"case":{"question":"마지막 연도와 첫해를 비교하세요"},
              "spec":{"sources":[("r1","t0_0",source)],"update":{"evidence":[{"call_id":"t0_0","pointer":"/year_counts","requirement":"r1"}]}}}
        info={"family":"filter","detail":{"material":data_digest(data)}}
        grounded(item,info,{"design":"filter-2"})
        self.assertEqual(len(data["new_observed_evidence"]),2)
        self.assertNotEqual(data["ready_arguments"]["r2"]["date_from"],"2026-02-01")
        self.assertNotEqual(data["ready_arguments"]["r2"]["limit"],3)


if __name__=="__main__":unittest.main()
