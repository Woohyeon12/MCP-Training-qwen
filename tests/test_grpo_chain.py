"""No GPU, model, snapshots or writes outside the temporary test folder."""
import json
import os
import sqlite3
import sys
import tempfile
import types
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest import mock

if sys.platform=="win32":
    sys.modules.setdefault("fcntl",types.SimpleNamespace(LOCK_EX=2))
import grpo_chain as chain
import grpo_retry as retry
import grpo_mining as mining
from common import digest, write
import docker_run


class Chain(unittest.TestCase):
    def test_new_questions_only(self):
        old=dict(id="previous",family="ancestor",text="q",actions="a")
        seen=mining.Distinct([old])
        candidate=dict(id="train",family="par",text="new",actions="new-a")
        for key in old:
            self.assertFalse(seen.add({**candidate,key:old[key]}))
        self.assertFalse(seen.add({**candidate,"id":"ancestor"}))
        self.assertTrue(seen.add(candidate))
        self.assertFalse(seen.add(candidate))
        self.assertEqual({mining.source_partition(str(i)) for i in range(500)},set(range(1,11)))

    def test_limits_and_cached_do_not_count(self):
        dec={"finish_reason":"stop","reused_identical_prompt_response":False}
        trace=dict(id="train",flags=[],decisions=[dec],policy_success=False)
        self.assertEqual(mining.outcome(trace,"train"),"failure")
        self.assertEqual(mining.outcome({**trace,"policy_success":True},"train"),"success")
        self.assertEqual(mining.outcome({**trace,"flags":["context_overflow_no_truncation"]},"train"),"limit")
        dec["finish_reason"]="length"
        self.assertEqual(mining.outcome(trace,"train"),"limit")
        dec["reused_identical_prompt_response"]=True
        with self.assertRaises(ValueError):mining.outcome(trace,"train")

    def test_resumed_mining_same_source_no_padding(self):
        db=sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("CREATE TABLE attempts(seq INTEGER PRIMARY KEY,uid TEXT UNIQUE,source TEXT,origin TEXT,tag TEXT,payload BLOB,sha TEXT)")
        uid_seen=[]
        def diagnose(engine,row,parent):
            self.assertEqual(parent,{"adapter_sha256":"current"})
            uid_seen.append(row["id"])
            return ("success",None,None) if row["id"]=="0" else ("premature",b"test","digest")
        def source(n):
            return (({"id":str(i)},"original") for i in range(n))
        with mock.patch.object(mining,"serving_parent",return_value=nullcontext()), \
             mock.patch.object(mining,"diagnose",side_effect=diagnose),mock.patch.object(mining,"status"):
            with self.assertRaisesRegex(ValueError,"refusing padding"):
                mining.screen(None,db,source(100),{"adapter_sha256":"current"})
            mining.screen(None,db,source(101),{"adapter_sha256":"current"})
            mining.screen(None,db,source(101),{"adapter_sha256":"current"})
        self.assertEqual(len(uid_seen),101)
        self.assertEqual(db.execute("SELECT count(payload) FROM attempts").fetchone()[0],100)

    def test_prefix_heldout(self):
        row={"id":"new","source_train_ids":["held"],"messages":[{"role":"user","content":"abc"}]}
        held=mining.HeldoutIndex(["abc"])
        self.assertFalse(mining.admissible(row,{"held"},mining.HeldoutIndex([])))
        self.assertFalse(mining.admissible(row,set(),held))
        self.assertTrue(mining.admissible(row,set(),mining.HeldoutIndex([])))

    def test_ten_cycles_use_latest_and_preserve_kl_anchor(self):
        model={"adapter_sha256":"seed"}
        anchor={"parent_sha256":"sft"}
        seen=set()
        def batch(index,ids,parent,ref,opt,steps,engine,records):
            self.assertEqual(ref,anchor)
            self.assertEqual(len(ids),10)
            self.assertFalse(seen.intersection(ids))
            self.assertEqual(len(seen)//10,0 if parent=={"adapter_sha256":"seed"} else parent["idx"])
            self.assertEqual(steps,index-1)
            self.assertEqual(opt,None if index==1 else index-1)
            seen.update(ids)
            return {"after":{"idx":len(seen)//10,"adapter_sha256":str(len(seen))},
                    "optimizer":index,"steps":steps+1,"active":5}
        with mock.patch.object(chain,"train_or_resume",side_effect=batch),mock.patch.object(chain,"binding"), \
             mock.patch.object(chain,"release"),mock.patch.object(chain,"status"):
            for n in range(10):
                ids=[f"{n}/{j}" for j in range(100)]
                chosen=dict(ids=ids,errors=100,controls=0,reviewed_parent=model["adapter_sha256"])
                records=dict.fromkeys(ids)
                model,steps,active=chain.fit(None,model,anchor,chosen,records)
                self.assertEqual((steps,active),(10,50))
                with self.assertRaises(ValueError):chain.fit(None,model,anchor,chosen,records)
                with self.assertRaises(ValueError):chain.fit(None,model,anchor,{**chosen,"controls":20,"errors":80},records)
        self.assertEqual(len(seen),1000)

    def test_missing_or_modified_predecessor_cannot_run(self):
        with tempfile.TemporaryDirectory() as tmp,mock.patch.object(chain,"initial_parent",return_value={"name":"alpha"}):
            p=Path(tmp)
            with self.assertRaises(FileNotFoundError):chain.verified_report(p)
            ids=list(range(100))
            write(p/"selection.json",{"ids":ids})
            write(p/"experiment.json",{"x":1})
            def model(n):
                path=p/f"round-{n:02d}/trials/01"
                return dict(trial=str(path),adapter=str(path/"fit/final_adapter"),adapter_sha256=str(n))
            for n in range(1,11):
                write(Path(model(n)["trial"])/"finished.json",dict(before=model(n-1),after=model(n),steps=n,
                      initial_steps=n-1,ids=ids[10*(n-1):10*n],experiment=digest(p/"experiment.json")))
            report=dict(candidate=model(10),steps=10,cases_sha256=chain.bench.CASE_SHA,baseline={"name":"alpha"},
                        comparison={"all1500":{"n":1500}},promoted=False)
            path=p/"comparison-1500.json"
            write(path,report)
            write(p/"complete.json",dict(n=1500,comparison_sha256=digest(path),candidate="10"))
            self.assertEqual(chain.verified_report(p),report)
            write(path,{**report,"steps":0})
            with self.assertRaises(ValueError):chain.verified_report(p)

    def test_only_chain_weights_can_be_retired(self):
        with self.assertRaises(ValueError):chain.retire(0,{"adapter":"/unowned"})
        with self.assertRaises(ValueError):chain.start_model(11)

    def test_docker_device_and_mount(self):
        cfg=docker_run.CONFIG
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            fake_storage=root
            (root/"runs/search-01").mkdir(parents=True)
            (root/"runs/search-01/identity.json").touch()
            with mock.patch.object(docker_run,"ROOT",root),mock.patch.object(docker_run,"prepare_kernel_cache"), \
                 mock.patch.object(docker_run,"output",side_effect=[cfg["gpu_uuids"][0],cfg["docker_image"],""]), \
                 mock.patch.object(docker_run,"mount_args",side_effect=lambda p,readonly=False:[str(p)+str(readonly)]), \
                 mock.patch.object(docker_run,"Path",side_effect=lambda s:fake_storage if str(s)=="/root/swh_works" else Path(s)), \
                 mock.patch.object(docker_run.subprocess,"run") as start:
                docker_run.start(grpo_chain=True)
                args=start.call_args.args[0]
                self.assertEqual(args[args.index("--gpus")+1],"device="+cfg["gpu_uuids"][0])
                self.assertIn("KTL_GRPO_CHAIN=1",args)
                self.assertIn("ops/grpo_chain.py",args)
                self.assertIn(str(root/"runs/alpha-grpo-retry-10")+"False",args)
                self.assertNotIn(str(root/"runs/alpha-process-grpo-100")+"False",args)



class PrefixRetry(unittest.TestCase):
    def draw(self,n,sign):
        return dict(id="u",seed=n,sign=sign,turns=[dict(prompt=[4,8],action=[n],behavior=[-.5])],
                    event=dict(process=.16 if sign>0 else -.15))

    def test_tier_and_sign_safety(self):
        rows=[self.draw(i,-1) for i in range(16)]
        for n,extra in [(0,4),(4,4),(8,8),(16,0)]:
            self.assertEqual(retry.need(rows[:n]),extra)
        self.assertEqual(retry.active_groups([retry.group(rows)]),[])
        for n in (1,2,3):
            mixed=[self.draw(i,1 if i<n else -1) for i in range(4)]
            self.assertEqual(retry.need(mixed),0)
            trained=retry.active_groups([retry.group(mixed)])
            self.assertEqual(len(trained),1)
            self.assertTrue(all(r["turns"][0]["advantage"]*r["sign"]>0 for r in trained[0]))
        self.assertFalse(retry.contrast([self.draw(i,x) for i,x in enumerate([-1,0,0,1])]))

    def test_strict_improvement(self):
        for delta in (-1,0,1):
            panel=dict(n=1500,correct=[1398,1398+delta],net=delta,fixed=10+delta,regressed=10)
            self.assertEqual(chain.choose("alpha","new",panel),"new" if delta>0 else "alpha")
            with self.assertRaises(ValueError):chain.choose("alpha","new",{**panel,"n":1499})
            with self.assertRaises(ValueError):chain.choose("alpha","new",{**panel,"net":delta-1})

    def test_wrong_argument_before_last_stop(self):
        a={"name":"list","arguments":{"limit":3}}
        b={"name":"detail","arguments":{"code":"B","limit":3}}
        case={"gold_calls":[dict(a,id="l"),dict(b,id="d",dependencies=["l"])]}
        plan=[dict(id="l",tool="list",after=[]),dict(id="d",tool="detail",after=["l"])]
        bad=dict(b,arguments={"code":"A","limit":3})
        decisions=[dict(prompt_sha256=str(i),parsed_calls=calls,text=json.dumps(
            {"plan":plan,"update":{}})) for i,calls in enumerate([[a],[bad],[]])]
        trace=dict(missing_gold_ids=["d"],off_reference_call_ids=["policy_1_0"],decisions=decisions,stopped=True)
        events=[dict(components={},new=["l"]),dict(components={"wrong_arguments_or_extra":-.15},new=[]),
                dict(components={"false_completion":-.2},new=[])]
        point=retry.locate(case,trace,dict(events=events))
        self.assertEqual((point["turn"],point["reason"],point["fields"]),(1,"wrong_arguments",["code"]))
        decisions[0]["text"]=json.dumps({"plan":plan[:1]})
        self.assertEqual(retry.locate(case,trace,dict(events=events))["reason"],"plan_omission")

    def test_only_pivot_tokens_used_prefix_replayed(self):
        ds=[dict(text="prefix",finish_reason="stop",prompt_sha256=str(i),completion_tokens=1,prompt_tokens=1,
                 parsed_calls=[{}]) for i in range(3)]
        case=dict(id="u")
        point=dict(turn=1,prompt="1",token_digest=retry.data_digest([1]))
        result=dict(decisions=ds,actual_calls=[],execution_errors=[])
        score=dict(completed=True,early=False,policy=True,flags=[],events=[dict(components={},new=["g"])]*3)
        engine=types.SimpleNamespace(grade_policy=types.SimpleNamespace(__globals__={"coverage":None}))
        def run(engine,case,generate):
            self.assertEqual(generate([0])["text"],"prefix")
            generate([1])
            generate([2])
            return result
        with mock.patch.object(retry,"evaluate",side_effect=run),mock.patch.object(retry,"reward",return_value=score), \
             mock.patch.object(retry,"request",side_effect=lambda ids,s:({},dict(prompt=ids,action=[s],behavior=[-.2]))) as req:
            path=retry.sample(engine,(case,[],"sha",result,point),"actor",120)
            self.assertEqual(req.call_count,2)
            self.assertEqual([t["action"] for t in path["turns"]],[[120]])
            self.assertEqual(path["sign"],1)
            score["completed"]=False
            self.assertEqual(retry.verdict(case,result,score,point),(0,"later_failure"))
            ds[-1]["finish_reason"]="length"
            self.assertEqual(retry.verdict(case,result,score,point),(0,"budget"))
            point["token_digest"]="changed"
            with self.assertRaises(ValueError):retry.sample(engine,(case,[],"sha",result,point),"actor",120)

    def test_adaptive_batch_archive_resume_and_real_training_reader(self):
        from process_grpo import load_batch
        ids=[f"u{x}" for x in range(10)]
        point=dict(turn=2,prompt="a",token_digest=retry.data_digest([4,8]))
        records={u:(u,None,None,None,point) for u in ids}
        def sample(engine,rec,sha,seed):
            j=ids.index(rec[0])
            k=(seed-retry.schedule(1,j,0))//32
            sign=1 if k==[0,4,8,999][j%4] else -1
            return dict(self.draw(seed,sign),id=rec[0],policy_sha256=sha,pivot=2,prompt_sha256="a",
                        why="test",early=False,completed=sign>0)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(retry,"RUN",Path(tmp)), \
             mock.patch.object(retry,"serving_parent",return_value=nullcontext()),mock.patch.object(retry,"status"), \
             mock.patch.object(retry,"sample",side_effect=sample) as sm:
            trial=Path(tmp)
            write(trial/"selection.json",{})
            write(trial/"experiment.json",{})
            def execute():
                return retry.collect_retry(None,records,{"adapter_sha256":"actor"},1,trial,ids)
            a=execute()
            self.assertEqual(a["paths"],2*(4+8+16+16)+4+8)
            self.assertEqual((a["active"],a["deferred"]),(8,["u3","u7"]))
            self.assertEqual(a,execute())
            self.assertEqual(sm.call_count,a["paths"])
            data=load_batch(trial,dict(ids=ids,policy=dict(parent_sha256="actor"),rollout_sha256=a["sha256"]))
            self.assertEqual(len(data),8)
            self.assertEqual(sum(len(x["turns"]) for g in data for x in g),32)

    def test_tied_cycle_preserves_external_alpha(self):
        ids=[f"a{i}" for i in range(100)]
        a={"adapter_sha256":"sft"}
        with mock.patch.object(chain,"train_or_resume",return_value=dict(after=a,optimizer=None,steps=0,active=0)), \
             mock.patch.object(chain,"release") as release,mock.patch.object(chain,"status"):
            res=chain.fit(None,a,{},dict(ids=ids,errors=100,controls=0,reviewed_parent="sft"),dict.fromkeys(ids))
            self.assertEqual(res,(a,0,0))
            release.assert_not_called()


if __name__=="__main__":
    unittest.main()
