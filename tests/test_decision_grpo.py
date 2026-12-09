"""CPU regression tests, including exact two-choice GRPO and frozen-reference KL."""
import importlib.util
import json
import math
import sys
import types
import unittest

if sys.platform=="win32":
    sys.modules.setdefault("fcntl",types.SimpleNamespace(LOCK_EX=2))
import decision_grpo as fit
from decision_data import branch, switch, done_switch
from decision_rewards import credit, claims, expected_weight, gate, local_scores, token_fields
from decision_run import select
from tests.test_process_grpo import path
from process_rewards import reward


class CharTok:
    def encode(self,text,**kw):
        return list(map(ord,text))
    def __call__(self,text,**kw):
        return dict(input_ids=self.encode(text),offset_mapping=[(i,i+1) for i in range(len(text))])


def trace(seq,**kw):
    c,r,cover,plan = path(seq,**kw)
    r["equivalence_audit"]=[{"actual_id":a["id"]} for a in r["actual_calls"]]
    for d in r["decisions"]:
        d["text"]=d["raw"]
    return c,r,reward(c,r,cover,plan)


class DecisionTests(unittest.TestCase):
    def test_later_failure_does_not_erase_good_step(self):
        c,r,s=trace(["a","b",""])
        self.assertFalse(s["completed"])
        self.assertEqual(local_scores(c,r,s,1)["arguments"],1.)
        self.assertEqual(local_scores(c,r,s,2)["stop"],-1.)

    def test_done_before_evidence_is_not_normal_stop(self):
        c,r,s=trace(["ac",""],pretend=True)
        self.assertEqual(claims(c,r)[-1],["b"])
        v=local_scores(c,r,s,1)
        self.assertEqual((v["completion"],v["stop"]),(-1.,-1.))
        pos=done_switch(CharTok(),[1,4],r["decisions"][-1],["b"])
        self.assertNotEqual(*pos["options"])

    def test_only_previous_observation(self):
        c,r,s=trace(["ac","b",""])
        self.assertEqual(claims(c,r),[[],[],[]])
        self.assertEqual(local_scores(c,r,s,2)["stop"],1.)
        r["equivalence_audit"]=[]
        self.assertFalse(any(claims(c,r)))  # More than one source can cover the same task.
        r["off_reference_call_ids"]=["policy_1_0"]
        self.assertEqual(claims(c,r)[2],["b"])
        r["off_reference_call_ids"]=[]
        n=json.loads(r["decisions"][1]["raw"])
        n["update"]["evidence"][0]["call_id"]="t1_0"
        r["decisions"][1]["raw"]=json.dumps(n)
        self.assertIn("a",claims(c,r)[1])

    def test_invalid_pointer_and_empty_parent_waiver(self):
        c,r,s=trace(["a",""],pretend=True)
        n=json.loads(r["decisions"][1]["raw"])
        n["update"]["evidence"].append(dict(requirement="b",call_id="t0_0",pointer="/rows"))
        r["decisions"][1]["raw"]=json.dumps(n)
        self.assertIn("b",claims(c,r)[1])
        r["actual_calls"][0]["output"]["rows"]=[]
        self.assertNotIn("b",claims(c,r)[1])
        r["actual_calls"][0]["output"]["rows"]=[1]
        self.assertIn("b",claims(c,r)[1])

    def test_duplicate_does_not_receive_positive_continuation(self):
        c,r,s=trace(["ac","a","b",""])
        v=local_scores(c,r,s,1)
        self.assertLess(v["arguments"],0)
        self.assertNotIn("stop",v)
        c,r,s=trace(["ac","b","b",""])
        self.assertLess(local_scores(c,r,s,2)["stop"],0)

    def test_tokens_and_zero_variance(self):
        _,r,_=trace(["ac","b",""])
        t=CharTok()
        text=r["decisions"][1]["text"]
        unp=token_fields(t,text,t.encode(text)+[0])
        self.assertEqual(set(unp),{"target","arguments","completion","stop","format"})
        self.assertEqual(token_fields(t,text,[1]),{})
        d=dict(scores={"stop":-1.,"arguments":1.},fields=unp)
        self.assertFalse(any(credit([d]*4)))
        other=dict(scores={"stop":1.,"arguments":1.},fields=unp)
        adv=credit([d,d,other,other])
        self.assertEqual([x["stop"] for x in adv],[-.25,-.25,.25,.25])
        self.assertTrue(all("arguments" not in x for x in adv))

    def test_symmetric_and_ties(self):
        self.assertEqual(expected_weight(0),0)
        self.assertEqual(expected_weight(1),0)
        self.assertAlmostEqual(expected_weight(.3),expected_weight(.7))
        self.assertAlmostEqual(expected_weight(.5),(8*math.sqrt(3)/4+3)/16)
        with self.assertRaises(ValueError):
            branch(CharTok(),[1],"yes","yes","stop")
        _,r,_=trace(["ac","b",""])
        v=switch(CharTok(),[2],r["decisions"][1],False)
        w=switch(CharTok(),[2],r["decisions"][2],True)
        self.assertEqual(v["options"],w["options"][::-1])

    def test_gate_rejects_delta_without_retention(self):
        def row(arm,loss=13,after=1399,end=72,false=59):
            table=dict(all1500=dict(n=1500,correct=[1398,after],fixed=loss+after-1398,regressed=loss,
                       early=[73,end],post_complete_cases=[7,7]),long168=dict(n=168,missing=[30,29]))
            scores=[dict(n=1500,false_done=v,extra=210,unreadable=62) for v in (60,false)]
            return dict(arm=arm,n=1500,comparison=table,additional=scores,gate=gate(table,scores))
        self.assertTrue(row("B")["gate"]["eligible"])
        self.assertFalse(row("B",loss=14)["gate"]["eligible"])
        self.assertEqual(select([row("B",loss=15),row("C",end=75),row("D",false=60)]),"A")
        self.assertEqual(select([row("B"),row("C",after=1401),row("D",false=60)]),"C")
        with self.assertRaises(ValueError):
            select([row("B")])


@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch runtime")
class Gradient(unittest.TestCase):
    def test_conditional_gradient_direction_and_no_reference_gradient(self):
        import torch
        old=torch.tensor([.2,.3],requires_grad=True)
        cur=old.detach().clone().requires_grad_(True)
        fit.branch_loss(cur,old).backward()
        self.assertLess(cur.grad[0],0)
        self.assertGreater(cur.grad[1],0)
        self.assertIsNone(old.grad)

    def test_exact_kl_preserves_both_alternatives(self):
        import torch
        ref=torch.tensor([[0.,3.,1.]],requires_grad=True)
        self.assertEqual(float(fit.forward_kl(ref,ref).detach()),0.)
        cur=torch.tensor([[1.,1.,1.]],requires_grad=True)
        fit.forward_kl(cur,ref).backward()
        self.assertLess(cur.grad[0,1],0)
        self.assertGreater(cur.grad[0,0],0)
        self.assertIsNone(ref.grad)

    def test_masked_advantage(self):
        import torch
        y=torch.tensor([-.3,-.7,-.4],requires_grad=True)
        d=dict(sample={"behavior":y.tolist()},fields={"stop":[0],"completion":[2]})
        loss,clip,n=fit.local_loss(y,y.detach(),d,{"stop":.25,"completion":-.25},{"stop":1,"completion":1})
        loss.backward()
        self.assertEqual((clip,n),(0,2))
        self.assertLess(y.grad[0],0)
        self.assertGreater(y.grad[2],0)
        self.assertEqual(y.grad[1],0)
