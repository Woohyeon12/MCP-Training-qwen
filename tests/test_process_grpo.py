"""CPU tests for MCP process credit, action-token alignment, gradients and safe resume."""
import importlib.util
import json
import unittest
from types import SimpleNamespace

from process_rewards import HP, graph, reward, advantages
from process_rollout import unpack_sample
from process_grpo import token_logps, clipped_loss, update, active_groups


def task():
    plan = [{"id":"a","tool":"list","after":[]},{"id":"b","tool":"detail","after":["a"]},
            {"id":"c","tool":"other","after":[]}]
    calls = [{"id":p["id"],"name":p["tool"],"arguments":{"x":i},"dependencies":p["after"]}
             for i,p in enumerate(plan)]
    return {"dataset":"training_diagnostic","id":"demo","question":"test","gold_calls":calls},plan


def path(batches, *, seen=None, pretend=False):
    case,plan = task()
    gold = {g["id"]:g for g in case["gold_calls"]}
    actual, decisions, done, off = [], [], [], []
    previous = []
    for t, names in enumerate(batches):
        run = [k for k in names]
        calls, next_obs = [], []
        if pretend and t == len(batches)-1:
            done = list(gold)
        for j,k in enumerate(run):
            g = gold[k]
            call = {"name":g["name"], "arguments":g["arguments"]}
            calls.append(call)
            actual.append(dict(call,id=f"policy_{t}_{j}",output={"val":1}))
            next_obs.append({"requirement":k,"call_id":f"t{t}_{j}","pointer":"/val"})
        note = dict(update={"done":list(done),"remaining":sorted(set(gold)-set(done)),
                 "execute":run,"evidence":previous},tool_calls=calls)
        if not t:
            note["plan"] = plan if seen is None else seen
        decisions.append(dict(raw=json.dumps(note), round=t, parsed_calls=calls, finish_reason="stop",
                              reused_identical_prompt_response=False, strict_plan_error=None))
        previous = next_obs
        done.extend([k for k in run if k not in done])
    ok = {a["name"] for a in actual} == {g["name"] for g in gold.values()} and not batches[-1]
    output = dict(id="demo", decisions=decisions, stopped=not batches[-1], actual_calls=actual, execution_errors=[],
                  flags=[], off_reference_call_ids=off, policy_success=ok, strict_execution_success=ok, premature_finish=not ok)
    def cover(g,a,q):
        return g["name"] == a["name"] and g["arguments"] == a["arguments"], "normalized_arguments"
    return case, output, cover, plan


def score(batches, **kwargs):
    return reward(*path(batches, **kwargs))


class ProcessReward(unittest.TestCase):
    def test_causal_order_and_parallelism(self):
        clean = score(["ac","b",""])
        serial = score(["a","b","c",""])
        bad = score(["ab","c",""])
        self.assertGreater(clean["total"], serial["total"])
        self.assertTrue(serial["completed"])
        self.assertTrue(bad["policy"])
        self.assertFalse(bad["completed"])
        self.assertIn("dependency_order", bad["events"][0]["components"])
        self.assertEqual(clean["terminal"],1.)
        self.assertLess(bad["total"],0)

    def test_false_done_and_skip(self):
        early = score(["ac",""], pretend=True)
        self.assertTrue(early["early"])
        self.assertIn("false_completion", early["events"][1]["components"])
        self.assertLess(early["total"],0)

    def test_duplicate_cannot_farm_reward(self):
        repeat = score(["ac","a","b",""])
        self.assertLess(repeat["total"], score(["ac","b",""])["total"])
        self.assertIn("duplicate",repeat["events"][1]["components"])
        self.assertEqual(repeat["events"][1]["new"],[])

    def test_wrong_arguments_cannot_earn_progress(self):
        args = path(["ac","b",""])
        args[1]["actual_calls"][0]["arguments"] = {"x":99}
        res = reward(*args)
        self.assertEqual(res["events"][0]["new"],["c"])
        self.assertLess(res["total"],0)

    def test_recovery_only_for_failed_task_on_later_turn(self):
        args = path(["a","ac","b",""])
        first = args[1]["decisions"][0]["parsed_calls"][0]
        first["arguments"] = {"x":99}
        args[1]["actual_calls"][0]["arguments"] = first["arguments"]
        scored = reward(*args)
        self.assertIn("recovered",scored["events"][1]["components"])
        self.assertNotIn("recovered",scored["events"][2]["components"])
        self.assertLess(scored["total"],score(["ac","b",""])["total"])

    def test_invalid_observation_does_not_support_done(self):
        args = path(["ac","b",""])
        d = args[1]["decisions"][1]
        obj = json.loads(d["raw"])
        obj["update"]["evidence"][0]["pointer"] = "/absent"
        d["raw"] = json.dumps(obj)
        scored = reward(*args)
        self.assertIn("false_completion",scored["events"][1]["components"])
        self.assertLess(scored["terminal"],1.)

    def test_invalid_stop_and_invalid_plan(self):
        args = path(["ac","b",""])
        args[1]["decisions"][-1].update(raw="",parse_error="empty")
        self.assertEqual(reward(*args)["terminal"],-1)
        self.assertFalse(score(["ac","b",""],seen=[])["completed"])
        self.assertFalse(graph([{"id":"a","tool":"x","after":["a"]}])[0])
        self.assertFalse(graph([{"id":"a","tool":"x","after":["c"]}])[0])

    def test_renamed_ids_keep_graph(self):
        _,plan=task()
        new = [dict(n, id=n["id"].upper(),after=[a.upper() for a in n["after"]]) for n in reversed(plan)]
        self.assertEqual(graph(new)[1],graph(plan)[1])

    def test_exclude_eval_and_cached_outputs(self):
        args = path(["ac","b",""])
        args[0]["dataset"] = "generated1000"
        with self.assertRaises(ValueError):
            reward(*args)
        args = path(["ac","b",""])
        args[1]["decisions"][0]["reused_identical_prompt_response"] = True
        with self.assertRaises(ValueError):
            reward(*args)

    def test_group_relative_credit_and_ties(self):
        clean = score(["ac","b",""])
        fail = score(["ac",""])
        self.assertTrue(all(abs(x)<1e-8 for row in advantages([clean]*4) for x in row))
        credit = advantages([clean,clean,fail,fail])
        self.assertGreater(credit[0][-1],0)
        self.assertLess(credit[2][-1],0)
        self.assertNotEqual(credit[0][0],credit[0][-1])
        self.assertEqual(list(map(len,credit)),[3,3,2,2])
        with self.assertRaises(ValueError):
            advantages([clean,fail])

    def test_future_credit_only(self):
        def rewards(a,b):
            return {"events":[{"process":a},{"process":b}],"total":a+b+1,"terminal":1}
        a,b = rewards(.2,.05),rewards(.1,.05)
        credit = advantages([a,a,b,b])
        self.assertGreater(credit[0][0],0)
        self.assertEqual(credit[0][1],0)

    def test_sample_contract_including_end_token(self):
        choice = {"prompt_token_ids":[1,2],"text":"ok","token_ids":[5,6,0],"finish_reason":"stop",
                  "logprobs":{"token_logprobs":[-.1,-.2,-.3]}}
        resp = {"choices":[choice],"usage":{"prompt_tokens":2,"completion_tokens":3}}
        self.assertEqual(unpack_sample(resp,[1,2])[1]["action"],[5,6,0])
        with self.assertRaises(ValueError):
            unpack_sample(resp,[1,3])
        choice["logprobs"]["token_logprobs"].pop()
        with self.assertRaises(ValueError):
            unpack_sample(resp,[1,2])

    def test_duplicate_seed_or_different_prompt_rejected(self):
        group = [dict(id="q",seed=i,turns=[{"prompt":[1],"action":[2],"behavior":[-.1]}],
                      score={"events":[{"process":0}],"total":1,"terminal":1}) for i in range(4)]
        self.assertEqual(active_groups([group]),[])
        group[0]["turns"][0]["prompt"] = [9]
        with self.assertRaises(ValueError):
            active_groups([group])
        group[0]["turns"][0]["prompt"] = [1]
        group[1]["seed"] = 0
        with self.assertRaises(ValueError):
            active_groups([group])


@unittest.skipUnless(importlib.util.find_spec("torch"),"Training environment only")
class PolicyGradient(unittest.TestCase):
    def setUp(self):
        import torch
        torch.manual_seed(4)
        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding=torch.nn.Embedding(7,5)
                self.head=torch.nn.Linear(5,7,bias=False)
            def model(self,input_ids,**kwargs):
                return SimpleNamespace(last_hidden_state=self.embedding(input_ids))
            def get_output_embeddings(self):
                return self.head
            def get_base_model(self):
                return self
        self.net=Net()

    def test_causal_positions_and_gradients(self):
        import torch
        turn={"prompt":[0,1,2],"action":[4,5]}
        got=token_logps(self.net,turn,.7,"cpu")
        expected=torch.log_softmax(self.net.head(self.net.embedding(torch.tensor([2,4])))/.7,-1)
        torch.testing.assert_close(got,expected[[0,1],[4,5]])
        (-got.sum()).backward()
        self.assertTrue((self.net.embedding.weight.grad[:2] == 0).all())
        self.assertGreater(float(self.net.embedding.weight.grad[2].norm()),0.)

    def test_ppo_clips_advantage_and_stops_reference_gradient(self):
        import torch
        x = torch.tensor([-.1,-3.], requires_grad=True)
        ref = x.detach().clone().requires_grad_(True)
        old = torch.tensor([-1.,-3.],requires_grad=True)
        loss,kl,clip = clipped_loss(x,old,ref,1.)
        self.assertTrue(clip.tolist() == [True,False])
        self.assertTrue((kl == 0).all())
        loss.sum().backward()
        self.assertIsNone(ref.grad)
        self.assertIsNone(old.grad)
        self.assertEqual(float(x.grad[0]),0.)
        self.assertLess(float(x.grad[1]),0.)

    def test_real_optimizer_step_favors_rewarded_action(self):
        import torch
        net=self.net
        p=list(net.parameters())
        opt=torch.optim.AdamW(p, lr=.01,weight_decay=0.)
        group=[]
        for action, advantage in [(3,1.),(4,-1.),(3,1.),(4,-1.)]:
            t={"prompt":[0,1],"action":[action],"advantage":advantage}
            lp=token_logps(net,t,.7,"cpu").detach()
            t.update(behavior=lp.tolist(),reference=lp)
            group.append({"turns":[t]})
        metrics=update(net,[group],opt,p,device="cpu")
        self.assertGreater(metrics["grad_norm"],0)
        self.assertEqual(metrics["sampled_tokens"],4)
        for row in group:
            t=row["turns"][0]
            delta=token_logps(net,t,.7,"cpu").detach()-t["reference"]
            self.assertGreater(float(delta*t["advantage"]),0.)

    def test_unrelated_behavior_distribution_stops_before_optimizer(self):
        import torch
        net=self.net
        params=list(net.parameters())
        old=[p.detach().clone() for p in params]
        opt=torch.optim.AdamW(params,lr=.01)
        t={"prompt":[0,1],"action":[3],"advantage":1.,"behavior":[-20.],"reference":torch.tensor([-2.])}
        with self.assertRaisesRegex(ValueError,"policies diverged"):
            update(net,[[{"turns":[t]}]],opt,params,device="cpu")
        for p,snapshot in zip(params,old):
            torch.testing.assert_close(p,snapshot)
