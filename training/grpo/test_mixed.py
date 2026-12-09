"""CPU-only checks; no fabricated log probabilities or synthetic episodes enter any run."""
import unittest
from collections import Counter
import math
from rules import credit, add_rules, PENALTY
from fit import workload, update


def fake(k=None,good=False):
    f={"target":[0],"arguments":[1],"stop":[2]}
    scores,fields=add_rules({"stop":1.} if good else {"stop":-1.},f,[k] if k else [],good)
    return dict(fields=fields,scores=scores)


class Checks(unittest.TestCase):
    def test_no_unsafe_improvement(self):
        # No positive credit for an early empty call or another invalid response.
        for k in PENALTY:
            out=credit([fake(k),fake(None),fake(k)])
            self.assertEqual(out,[{},{},{}])
            self.assertFalse(any(v>0 for v in add_rules(
                {"target":1.,"arguments":1.},{"target":[0]},[k],True)[0].values()))

    def test_rule_weights_reach_advantages(self):
        for k in PENALTY:
            bad,good=fake(k),fake(good=True)
            w=credit([bad,good,bad,good])
            self.assertAlmostEqual(w[0][k],-PENALTY[k])
            self.assertAlmostEqual(w[1][k],PENALTY[k])
            self.assertAlmostEqual(sum(x[k] for x in w),0.)
            self.assertNotIn(k,credit([bad,bad,bad,bad])[0])

    def test_multiple_faults(self):
        s,_=add_rules({"stop":1},{"target":[1]},["duplicate","forbidden","duplicate"],False)
        self.assertEqual(s,{"duplicate":-2,"forbidden":-1})

    def test_global_update(self):
        import torch
        torch.set_num_threads(1)
        torch.manual_seed(42)
        data,groups=[],[]
        for i in range(200):
            k=list(PENALTY)[i%3] if i%2==0 else "stop"
            data.append(dict(id=i,pivot=0,prompt=[1],role="control" if i%2 else "error",kind=k,
                             check=dict(kind=k,audit={"fault":k},options=[0,1],prompt=[1])))
            g=[]
            for j in range(4):
                a=fake(k) if i%2==0 and j<2 else fake(good=True)
                g.append(dict(id=i,turn=0,seed=i*32+j,
                              sample=dict(prompt=[1],action=[1 if j<2 else 0]*3,behavior=[-math.log(2)]*3),**a))
            groups.append(g)
        with self.assertRaises(ValueError):
            workload(data[:-1],groups[:-1])
        jobs=workload(data,groups)
        p=torch.nn.Parameter(torch.zeros(2))
        opt=torch.optim.SGD([p],lr=.1)
        steps=[]
        opt.register_step_post_hook(lambda *args:steps.append(1))
        def forward(model,job,device):
            return p.log_softmax(-1)[job["data"]["action"]] if job["task"]=="field" else p
        stats=update(None,opt,[p],jobs,lambda *a,**k:None,device="cpu",run_forward=forward)
        self.assertEqual(len(steps),1)
        self.assertEqual(stats["control_contrast"],100)
        self.assertEqual(stats["error_contrast"],100)
        self.assertGreater(p[0].item(),p[1].item())
        self.assertTrue(math.isfinite(stats["grad_norm"]) and stats["grad_norm"]>0)


if __name__=="__main__":
    unittest.main()
