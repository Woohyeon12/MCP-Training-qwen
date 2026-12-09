"""A/B/C experiment on GPU 2. A and B are signed immutable results. Only C is trained."""
import argparse
import fcntl
import json
import os
import tempfile
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
from contextlib import closing
from pathlib import Path

import benchmark1500 as bench
from balanced_mining import run_batch
from common import CFG,ROOT,RUN,FOLLOWUP_MODE,data_digest,digest,read,utc,write
from data import question
from error_correction import require,train_compare,Skip
from error_mining import status,ledger,evaluate
from error_turn_run import HP
from feedback100 import PINNED_DRIVER
from machine import verify_docker_gpu
from omission_review import BASE
from omission_run import link_frozen
from recovery_pool import SOURCE_HASH,seed,isolate,scan,choose_actions
from recovery_review import generate,recover_item,rows
from recovery_turns import TARGETS,VERSION,publish_recovery,rollout
from sequential_data import ORIGINAL,initial_parent
from sequential_trials import artifact,compact,matched_panel,serving_parent
from shared import freeze,steps
from train_replay import load_engine,train_case

B=ROOT/"runs/alpha-error-turn-100"


def check_baselines(parent):
    old=read(B/"comparison-1500.json")
    require(read(B/"complete.json")["comparison_sha256"]==digest(B/"comparison-1500.json")
            and old["baseline"]==parent and old["training"]==HP and old["cases_sha256"]==bench.CASE_SHA,
            "B needs the same parent, training configuration and evaluation")
    for model in (parent,old["candidate"]):
        summary=read(Path(model["trial"])/"policy1500/summary.json")
        require(summary["summary"]["n"]==1500 and summary["summary"]["cases_sha256"]==bench.CASE_SHA,
                "incomplete baseline")
        compact(model)
    return old


def holdout(engine,pool,label,sha):
    """Sealed study-only comparison. No answer, score or question is supplied to the teacher."""
    spec=read(RUN/"holdout.json")
    folder=RUN/"holdout"
    receipt=folder/(label+".json")
    data=read(receipt) if receipt.exists() else {"adapter":sha,"panel":data_digest(spec),"rows":{}}
    require(data["adapter"]==sha and data["panel"]==data_digest(spec)
            and len(set(spec["ids"]))==spec["n"]==100,"different validation panel")
    def predict(uid):
        require(data_digest(pool[uid])==spec["row_digests"][uid],"reserved row changed")
        r=evaluate(engine,train_case(pool[uid]))
        require(r["id"]==uid and not any(d["reused_identical_prompt_response"] for d in r["decisions"]),
                "holdout cache mismatch")
        return {"correct":bool(r["policy_success"]),"early":r["premature_finish"],
                "missing":bool(r["missing_gold_ids"]),"required":r["required_calls"],"trace":data_digest(r)}
    status("reserved_validation",model=label,done=len(data["rows"]),n=100)
    with ThreadPoolExecutor(max_workers=CFG["evaluation_serving"]["workers"]) as workers:
        futures={workers.submit(predict,i):i for i in spec["ids"] if i not in data["rows"]}
        for f in as_completed(futures):
            data["rows"][futures[f]]=f.result()
            write(receipt,data)
            if len(data["rows"])%10==0:status("reserved_validation",model=label,done=len(data["rows"]),n=100)
    require(data["rows"].keys()==set(spec["ids"]),"missing validation IDs")


def prove(engine,db,pool,parent):
    """Keep failed autonomous attempts for auditing, never recycle them as positive labels."""
    known={r[0] for r in db.execute("SELECT uid FROM autonomous")}
    targets=rows(db)
    pending=[r for r in targets if r["info"]["id"] not in known]
    status("autonomous_rollout",total=len(targets),done=len(known))
    def save(uid,record):
        with db:
            db.execute("INSERT INTO autonomous VALUES(?,?,?)",(uid,int(record["ok"]),json.dumps(record,ensure_ascii=False)))
        n,ok=db.execute("SELECT count(*),sum(ok) FROM autonomous").fetchone()
        status("autonomous_rollout",total=len(targets),done=n,passed=ok)
    with ThreadPoolExecutor(max_workers=CFG["evaluation_serving"]["workers"]) as workers:
        futures={}
        for record in pending:
            uid=record["info"]["id"]
            item=recover_item(engine,db,pool,parent,record)
            futures[workers.submit(rollout,engine,item,record["answer"],parent)]=uid
        for f in as_completed(futures):
            save(futures[f],f.result())


def passing(db):
    good={uid for uid, in db.execute("SELECT uid FROM autonomous WHERE ok=1")}
    return [r["info"] for r in rows(db) if r["info"]["id"] in good]


def refill(engine,db,pool,parent,allowed,batch):
    """Use disjoint unprobed long train questions only. Never relax a safety, provenance or validity check."""
    held=set(read(RUN/"holdout.json")["ids"])
    from qa_panel import HeldoutIndex
    idx=HeldoutIndex({question(pool[u]) for u in held})
    used={u for u, in db.execute("SELECT uid FROM episodes")}
    fresh=[]
    for uid,row in pool.items():
        if uid in held or uid in used or row.get("balanced_source") or idx.overlaps(question(row)):continue
        calls=[len(note["tool_calls"]) for _,note in steps(row)]
        if sum(calls)>=7 and len(calls)>=5:
            fresh.append(uid)
    manifest=RUN/f"refill-{batch:02d}.json"
    picked=read(manifest) if manifest.exists() else sorted(fresh,key=lambda u:data_digest([batch,42,u]))[:96]
    if not picked:return False
    require(not held.intersection(picked) and all(i in pool and not idx.overlaps(question(pool[i])) for i in picked),
            "refill contains a validation question")
    freeze(manifest,picked)
    run_batch(engine,db,pool,parent,picked,"original")
    allowed.update(picked)
    return True


def publish(engine,db,pool,parent,selected,controls):
    chosen=selected+controls
    mapping={i["id"]:i for i in chosen}
    require(len(mapping)==len({x["group"] for x in chosen})==len({question(pool[i]) for i in mapping})==100,
            "duplicate question or source family")
    require(not set(mapping).intersection(read(RUN/"holdout.json")["ids"]),"validation ID leaked")
    counts=dict(Counter(x["stage"] for x in chosen))
    actions={r["info"]["id"]:r for r in rows(db)}
    def obtain(info):
        uid=info["id"]
        rec=actions[uid]
        require(rec["info"]==info,"different intervention")
        proof=json.loads(db.execute("SELECT result FROM autonomous WHERE uid=? AND ok=1",(uid,)).fetchone()[0])
        return recover_item(engine,db,pool,parent,rec),rec["answer"],proof
    order=sorted(mapping,key=lambda u:data_digest(["turn-shuffle",42,u]))
    sel=freeze(RUN/"selection.json",{"targets":mapping,"counts":counts,"order":order,
        "targets_requested":TARGETS,"generator":digest(RUN/"teacher/prompt.json"),
        "delta":{k:counts.get(k,0)-v for k,v in TARGETS.items()},"heldout":digest(RUN/"holdout.json"),
        "source_split":"train","protocol":VERSION,"reviewed_alpha":parent["adapter_sha256"]})
    status("rechecking_100",counts=counts)
    publish_recovery(engine,db,pool,parent,sel,obtain)


def build(engine,db,pool,parent):
    db.execute("CREATE TABLE IF NOT EXISTS autonomous(uid TEXT PRIMARY KEY,ok INTEGER,result TEXT)")
    status("isolating_split")
    allowed=isolate(db,pool) if not (RUN/"allowed.json").exists() else set(read(RUN/"allowed.json")["ids"])
    freeze(RUN/"allowed.json",{"ids":sorted(allowed)})
    # Previously accepted refills are rechecked against the same reserved questions on resume.
    for manifest in RUN.glob("refill-*.json"):
        from qa_panel import HeldoutIndex
        held=set(read(RUN/"holdout.json")["ids"])
        idx=HeldoutIndex({question(pool[u]) for u in held})
        for uid in read(manifest):
            require(uid in pool and uid not in held and not idx.overlaps(question(pool[uid])),"unsafe refill")
            allowed.add(uid)
    # Finite passes. A shortage produces an explicit diagnosis, not another identical GPU restart.
    for batch in range(1,5):
        options,controls=scan(engine,db,pool,parent,allowed)
        require(len(controls)==20,"insufficient validated normal histories")
        previous={k for k, in db.execute("SELECT uid FROM approval")}
        remaining=len({x["id"] for x in options}-previous)
        passed=choose_actions(passing(db))
        done=RUN/f"pass-{batch:02d}.json"
        if done.is_file():
            if read(done).get("enough"):break
            continue
        limit=128 if batch==1 else max(40,2*(80-len(passed)))
        if remaining or (RUN/f"teacher/route-{batch:02d}.json").exists():
            generate(engine,db,pool,parent,options,controls,batch,limit)
        status("loading_alpha",batch=batch)
        with serving_parent(parent,1,80):
            prove(engine,db,pool,parent)
            passed=choose_actions(passing(db))
            distribution=Counter(i["stage"] for i in passed)
            # One reserve pass for a scarce intervention. A shortage no longer forces exact marginal quotas.
            enough=(len(passed)==80 and (batch>=2 or all(distribution[k]>=TARGETS[k] for k in ("first","retry","terminal"))))
            if enough:
                holdout(engine,pool,"A",parent["adapter_sha256"])
            elif batch<4 and remaining<=limit:
                refill(engine,db,pool,parent,allowed,batch)
        freeze(done,{"batch":batch,"autonomous":len(passing(db)),"unique_selected":len(passed),"enough":enough,
                     "counts":dict(Counter(i["stage"] for i in passed))})
        if enough:break
    if len(passed)!=80:
        status("insufficient_verified_turns",verified=len(passed),target=80,training_started=False)
        return False
    if not (RUN/"holdout/A.json").exists() or len(read(RUN/"holdout/A.json")["rows"])<100:
        with serving_parent(parent,1,80):holdout(engine,pool,"A",parent["adapter_sha256"])
    publish(engine,db,pool,parent,passed,controls)
    return True


def finalize(parent,b):
    current=read(RUN/"comparison-1500.json")
    require(current["baseline"]==b["baseline"]==parent and current["training"]==b["training"]==HP
            and current["cases_sha256"]==b["cases_sha256"]==bench.CASE_SHA,"not a paired comparison")
    panel=bench.cases();long=set(read(ORIGINAL/"design.json")["long_ids"])
    bc=matched_panel(panel,long,compact(b["candidate"]),compact(current["candidate"]))
    a,c=[read(RUN/f"holdout/{k}.json") for k in ("A","C")]
    require(a["panel"]==c["panel"]==data_digest(read(RUN/"holdout.json"))
            and a["adapter"]==parent["adapter_sha256"] and c["adapter"]==current["candidate"]["adapter_sha256"]
            and a["rows"].keys()==c["rows"].keys() and len(a["rows"])==100,"mismatched holdout")
    reserved={k:[sum(r[k] for r in m["rows"].values()) for m in (a,c)] for k in ("correct","early","missing")}
    comp=current["comparison"]
    criteria={"net_positive":comp["all1500"]["net"]>0,
              "no_extra_early":comp["all1500"]["early"][1]<=comp["all1500"]["early"][0],
              "long_missing_improved":comp["long168"]["missing"][1]<comp["long168"]["missing"][0],
              "no_reserved_loss":reserved["correct"][1]>=reserved["correct"][0]}
    report=freeze(RUN/"comparison-abc.json",{"A":"original alpha","B":"first error only","C":VERSION,
         "training":HP,"seed":42,"cases_sha256":bench.CASE_SHA,"A_vs_B":b["comparison"],"A_vs_C":comp,
         "B_vs_C":bc,"reserved100_A_vs_C":reserved,"counts":read(RUN/"selection.json")["counts"],
         "checks":criteria,"passed_all":all(criteria.values()),"promoted":False})
    freeze(RUN/"next-feedback.json",{"run":VERSION,"checks":criteria,"next_review":"train_failures_only",
          "aggregate_only":{k:comp[k] for k in ("all1500","long168","practical500","generated")},
          "automatic_promotion":False})
    status("recovery_complete",counts=report["counts"],alpha_vs_new=comp["all1500"],
           reserved=reserved,passed_all=report["passed_all"],promoted=False)


def run():
    if FOLLOWUP_MODE!="recovery" or RUN!=ROOT/"runs/alpha-recovery-turn-100":
        raise RuntimeError("Use the recovery container")
    verify_docker_gpu()
    RUN.mkdir(parents=True,exist_ok=True)
    if (RUN/"comparison-abc.json").is_file() and (RUN/"next-feedback.json").is_file():return
    with (BASE/"controller.lock").open("rb") as lock,closing(ledger()) as db:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        os.environ["SEARCH_LOCK_FD"]=str(lock.fileno())
        for file in ("ktl_train.py","policy1500"):link_frozen(RUN/"provenance"/file,BASE/"provenance"/file)
        parent=initial_parent()
        require(digest(RUN/"provenance/ktl_train.py")==PINNED_DRIVER and digest(artifact(parent))==parent["adapter_sha256"],
                "changed alpha or trainer")
        status("checking_recovery_inputs")
        b=check_baselines(parent)
        pool=seed(db,parent)
        freeze(RUN/"experiment.json",{"protocol":VERSION,"parent":parent,"cases_sha256":bench.CASE_SHA,
               "training":HP,"seed":42,"gpu":2,"objective":"chosen","source":SOURCE_HASH,
               "targets":TARGETS,"teacher":CFG["teacher_model"],"auto_promote":False,
               "original_prompt":True,"reference_suffix":False,"B":b["candidate"]})
        with tempfile.TemporaryDirectory(dir=RUN) as tmp:
            engine=load_engine(Path(tmp),save_episode_files=False)
            engine.A.port=bench.PORT
            engine.backend.data()
            require(not engine.A.response_cache and engine.backend.SPLIT=="train","invalid frozen MCP binding")
            if not (RUN/"cohort/audit.json").is_file() and not build(engine,db,pool,parent):return
            def side_check():
                sha=digest(RUN/"round-01/trials/01/fit/final_adapter/adapter_model.safetensors")
                holdout(engine,pool,"C",sha)
                status("evaluation_1500",adapter_sha256=sha)
            if not (RUN/"complete.json").exists():
                train_compare(parent,HP,recovery=True,during_serving=side_check)
            finalize(parent,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",action="store_true",required=True)
    parser.parse_args()
    try:run()
    except Exception as exc:
        if FOLLOWUP_MODE=="recovery":
            write(RUN/"last-error.json",{"time":utc(),"error":str(exc),"traceback":traceback.format_exc()})
        raise
