import json
import os
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import shared
import transition_retry as retry
from paired import GATE


def model(cycle, slot, n=1000, epochs=2):
    return {"round":cycle, "slot":slot, "n":1500, "dataset_version":"original", "adapter_sha256":f"hash-{cycle}-{slot}",
            "parameters":{"train_examples":n,"epochs":epochs,"learning_rate":2e-5}}


def gate(previous, challenger, net, early=0):
    return {"reference":retry.reference(previous),"challenger":retry.reference(challenger),"gate":GATE,
            "groups":{"all1500":{"n":1500,"net":net,"early":[10,10+early],"post_complete_cases":[1,1]},
                      "practical500":{"n":500,"net":0}},"qualified":net>=15 and early<=0}


class TestTransition(unittest.TestCase):
    def test_cross_runtime_exact_counts_and_float_precision(self):
        old={"lookup":{"fixed":11,"odds_ci95":[0.2,None],"exact_mcnemar_p":0.03569813817739457}}
        other={"lookup":dict(old["lookup"],exact_mcnemar_p=0.035698138177394576)}
        self.assertTrue(retry.same_comparison(old,other))
        other["lookup"]["fixed"]=12
        self.assertFalse(retry.same_comparison(old,other))

    def test_actual_fit_matches_incumbent_on_stall_or_early_regression(self):
        old=model(1,1);new=model(2,5,1500,4)
        for net,early in ((-22,0),(14,0),(16,1)):
            anchor,mode=retry.choose(old,new,gate(old,new,net,early))
            self.assertEqual((anchor["parameters"],mode),(old["parameters"],"retry_incumbent"))
        self.assertEqual(retry.choose(old,new,gate(old,new,15)),(new,"promoted_parameters"))
        modified=gate(old,new,0);modified["qualified"]=True
        with self.assertRaises(ValueError):retry.choose(old,new,modified)

    def test_fit_size_and_resume_are_bound_to_the_same_decision(self):
        old=model(1,1);new=model(2,5,1500,4)
        with tempfile.TemporaryDirectory() as tmp, patch.object(retry,"revision",side_effect=lambda n:Path(tmp)/str(n)), \
             patch.object(retry,"metrics",side_effect=lambda k:old if k["round"]==1 else new):
            shared.write(Path(tmp)/"1/decision.json",{"winner":old})
            shared.write(Path(tmp)/"2/parameter-vs-incumbent.json",gate(old,new,-2))
            saved=retry.fit_plan(2)
            self.assertEqual(saved["retry_of_cycle"],1)
            self.assertEqual(retry.fitted_count(2),1000)
            self.assertEqual(retry.fit_plan(2),saved)
            shared.write(Path(tmp)/"2/parameter-vs-incumbent.json",gate(old,new,18))
            with self.assertRaises(ValueError):retry.fit_plan(2)

    def test_only_witnessed_aggregates_leave_development(self):
        old=model(1,1); arms=[model(1,s) for s in (30,31,32,33)]
        keys=["PRIVATE-ID-A","PRIVATE-ID-B","PRIVATE-ID-C"]
        outcomes={1:[True,True,False],30:[True,False,True],31:[False,False,True],
                  32:[True,True,False],33:[False,True,True]}
        def compact(c,s,sha):return {k:("group",v,False,0) for k,v in zip(keys,outcomes[s])}
        def rows(m,panel,prompts):return [(k,{"key":k,"tool":"PRIVATE-TOOL"}) for k in keys]
        def divergence(case,bad,peers):
            return {"labels":["premature","PRIVATE-TOOL"],"same_public_state":True,
                    "peer_progress":bad["key"]==keys[0],"prior_empty":False,"action":"stop"}
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as ctx:
            root=Path(tmp);shared.write(root/"1/decision.json",{"tested":arms,"winner":old})
            shared.write(root/"provenance/policy1500/initial-prompt-sha.json",{})
            plan={"mode":"retry_incumbent","fit_anchor":retry.reference(old),"previous_decision_sha256":"proof"}
            for k,val in dict(RUN=root,fit_plan=lambda c:plan,metrics=lambda x:old,compact=compact,verified_rows=rows,
                              revision=lambda n:root/str(n),cases=lambda:[{"id":k} for k in keys],divergence=divergence).items():
                ctx.enter_context(patch.object(retry,k,val))
            retry.previous_regressions.cache_clear()
            agg=retry.previous_regressions(2)
            self.assertEqual(agg["unique_regressions"],2)
            a=agg["arms"][0]
            self.assertEqual((a["fixed_vs_winner"],a["regressed_vs_winner"],a["without_comparable_step"]),(1,2,1))
            self.assertEqual(a["observed"][0]["types"],["premature"])
            self.assertNotIn("PRIVATE",json.dumps(agg))
            self.assertEqual(retry.previous_regressions(2,replay=True),agg)
        retry.previous_regressions.cache_clear()

    def test_inherited_lock_checks_inode_and_disables_child_inheritance(self):
        from cycle import controller_lock
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"lock"
            with p.open("a") as f:
                fd=os.dup(f.fileno())
                with patch.dict(os.environ,{"KTL_TRANSITION_TEST_FD":str(fd)}):
                    with controller_lock(p,"TEST") as new:
                        self.assertEqual(new.fileno(),fd)
                        self.assertFalse(os.get_inheritable(fd))
