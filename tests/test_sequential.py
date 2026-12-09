"""Campaign-specific regressions and a CPU replay check against the signed KTL training material."""
import argparse
import json
import tempfile
import unittest
from pathlib import Path

from sequential_fit import campaign_driver, preference_loss
from sequential_trials import comparison_key, configurations, confirmed, feedback_order, matched_panel, pair_text
from test_omission_feedback import training_row


class SequentialCampaign(unittest.TestCase):
    def test_final_panel_is_the_original_1500_only(self):
        from benchmark1500 import group
        panel=[{"id":str(i),"dataset":"curated500" if i<500 else "generated1000",
                "track":"end_to_end" if i<300 else "continuation" if i<400 else "behavior" if i<500 else "policy"}
               for i in range(1500)]
        long_ids={str(i) for i in range(168)}
        old={c["id"]:{"group":group(c),"long":c["id"] in long_ids,"ok":c["id"]!="1",
                      "early":False,"extra":0,"missing":int(c["id"]=="1")} for c in panel}
        new={**old,"1":dict(old["1"],ok=True,missing=0),"333":dict(old["333"],ok=False,early=True,missing=1)}
        scores=matched_panel(panel,long_ids,old,new)
        self.assertEqual(scores["all1500"]["correct"],[1499,1499])
        self.assertEqual(scores["long168"]["missing"],[1,0])
        self.assertEqual(scores["continuation"]["regressed"],1)
        self.assertEqual(scores["end_to_end"]["fixed"],1)
        with self.assertRaises(ValueError):
            matched_panel(panel,long_ids,old,{**new,"external":old["1"]})
        with self.assertRaises(ValueError):
            matched_panel(panel,long_ids,old,{**new,"333":dict(new["333"],long=True)})
        with self.assertRaises(ValueError):
            matched_panel(panel[:300],long_ids,old,new)

    def test_ten_rounds_have_three_real_comparisons_and_matched_controls(self):
        for family in ("feedback_lr","normal_mix","decision_pair"):
            for choice in range(3):
                arms=configurations({"family":family,"option":choice},2e-6,1)
                self.assertEqual(len(arms),3)
                self.assertEqual(len({tuple(a.items()) for a in arms}),3)
                self.assertTrue(all(a["n"]==100 and a["epochs"]==1 for a in arms))
                if family=="decision_pair":
                    self.assertEqual((arms[0]["method"],arms[1]["method"]),("chosen","dpo"))
                    self.assertEqual((arms[0]["lr"],arms[0]["seed"]),(arms[1]["lr"],arms[1]["seed"]))
                    self.assertEqual(comparison_key(arms[1]),comparison_key(arms[2]))

    def test_replaying_an_identical_trial_is_not_independent_confirmation(self):
        arm=configurations({"family":"feedback_lr","option":0},2e-6,1)[1]
        one={"net":15,"delta_long":-2,"parent":"alpha","data":"one","config":arm}
        self.assertFalse(confirmed(one,[one]))
        self.assertFalse(confirmed(one,[{**one,"parent":"other","data":"two"}]))
        self.assertTrue(confirmed(one,[{**one,"config":{**arm,"seed":43}}]))
        self.assertFalse(confirmed(one,[{**one,"data":"two","delta_long":0}]))

    def test_mixture_is_nested_and_balances_feedback_kinds(self):
        idx=[{"id":str(i),"kind":str(i%2),"target":{"n":7 if i%4<2 else 4}} for i in range(100)]
        a=feedback_order(idx)
        self.assertEqual(a,feedback_order(idx[::-1]))
        self.assertEqual(set(a[:50]) & set(a[:75]),set(a[:50]))
        self.assertEqual(len(set(a)),100)

    def test_decision_pair_changes_only_the_next_message(self):
        row=training_row()
        for terminal in (True,False):
            ix,chosen,reject,_=pair_text(row,{"target":{"rid":"a"}},terminal)
            self.assertEqual(row["messages"][ix]["content"],chosen)
            correct=json.loads(chosen);wrong=json.loads(reject)
            self.assertEqual(bool(correct["tool_calls"]),not terminal)
            self.assertEqual(bool(wrong["tool_calls"]),terminal)
            self.assertFalse(wrong["update"]["remaining"])

    def test_dpo_reference_and_gradient_direction(self):
        import math
        import torch
        chosen=torch.tensor(-12.,requires_grad=True)
        rejected=torch.tensor(-7.,requires_grad=True)
        loss=preference_loss(chosen,rejected,-12.,-7.,0.1)
        self.assertAlmostEqual(float(loss.detach()),math.log(2),places=6)
        loss.backward()
        self.assertLess(float(chosen.grad),0)
        self.assertGreater(float(rejected.grad),0)


def real_replay():
    from common import RUN,digest,read
    from feedback100 import PINNED_DRIVER,driver_text
    from omission_review import BASE
    from sequential_data import ORIGINAL
    from sequential_trials import preference_bundle,verified_bundle,mixed_bundle
    from omission_data import source_pool
    path=BASE/"provenance/ktl_train.py"
    assert digest(path)==PINNED_DRIVER
    original=driver_text(path.read_text())
    for name in ("weighted","chosen","dpo"):
        generated=campaign_driver(original,name)
        assert "random_state=CONTRACT['seed']" in generated and "set_seed(CONTRACT['seed'])" in generated
    with tempfile.TemporaryDirectory(dir=RUN) as tmp:
        area=Path(tmp)
        base=ORIGINAL/"feedback100"
        pairs=preference_bundle(area,base)
        proof=verified_bundle(pairs)
        assert proof["premature_stop"]==proof["repeat_after_completion"]==50
        used=set(p["id"] for p in read(base/"data/train.index.json"))
        allowed,_=source_pool()
        normals={uid:row for uid,row in allowed.items() if uid not in used}
        normal_ids=list(normals)[:50]
        # These rows exercise serialization only. Production separately verifies the parent's actual rollouts.
        for n in (75,50):
            p=verified_bundle(mixed_bundle(area,base,n,{u:normals[u] for u in normal_ids}))
            assert (p["feedback"],p["normal"])==(n,100-n)
        print("Signed driver, 100 counterfactual train MCP decisions, and two 100-row mixed bundles verified",flush=True)


if __name__=="__main__":
    import sys
    if "--real-replay" in sys.argv:
        real_replay()
    else:
        unittest.main()
