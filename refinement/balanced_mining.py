"""Read-only reuse of actual alpha trajectories. New decisions come only from the same served adapter."""
import gzip
import json
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing

import benchmark1500 as bench
from common import CFG, ROOT, RUN, data_digest, digest, read
from curriculum import packed
from data import question
from error_mining import classify, evaluate, status, unpack
from shared import freeze, steps
from train_replay import train_case

PREVIOUS=ROOT/"runs/alpha-error-turn-100"


def seed_train_episodes(db,pool,parent,reference=None):
    """Read only original train inputs and alpha outputs. Rebuild diagnoses; never import teacher approvals."""
    from adaptive_review import REFERENCE
    root=reference or REFERENCE
    source=root/"mining.sqlite"
    check=read(root/"mining-contract.json")
    if (check["parent"]!=parent["adapter_sha256"] or check["engine"]!=bench.EVAL_SHA
            or check["max_tokens"]!=CFG["max_new_tokens"] or digest(root/"split.json")!=digest(RUN/"split.json")):
        raise ValueError("Not the same alpha training split")
    manifest=RUN/"rollout-source.json"
    if manifest.exists():
        if read(manifest)["sha256"]!=digest(source):
            raise ValueError("Archived rollout ledger changed")
        return
    count=0
    with closing(sqlite3.connect(source.as_uri()+"?mode=ro&immutable=1",uri=True)) as prev,db:
        for row in prev.execute("""SELECT e.uid,e.seq,e.success,e.usable,e.tag,e.trace,e.sha,
                                  s.origin,s.raw,s.reference FROM episodes e JOIN sources s USING(uid)
                                  WHERE s.origin!='previous' ORDER BY seq"""):
            uid,_,success,_,_,blob,sha,origin,raw,reference=row
            if origin not in ("original","archived","composed_train"):
                raise ValueError("Unrecognized alpha training source")
            if raw is not None:
                pool[uid]=unpack(raw,reference)
            trace=unpack(blob,sha)
            if (pool[uid]["id"]!=trace["id"] or trace["id"]!=uid or trace["parent_sha256"]!=parent["adapter_sha256"]
                    or data_digest(pool[uid])!=reference or reference!=trace["row_sha256"]
                    or bool(success)!=trace["policy_success"]):
                raise ValueError("Stale train replay")
            db.execute("INSERT OR IGNORE INTO episodes VALUES(?,?,?,?,?,?,?)",row[:7])
            db.execute("INSERT OR IGNORE INTO sources VALUES(?,?,?,?)",(uid,origin,raw,reference))
            if db.execute("SELECT sha FROM episodes WHERE uid=?",(uid,)).fetchone()!=(sha,):
                raise ValueError("Conflicting source episode")
            count+=1
    if not (RUN/"sampling.json").exists():
        freeze(RUN/"sampling.json",read(root/"sampling.json"))
    freeze(manifest,{"sha256":digest(source),"additional_episodes":count,"teacher_approvals_imported":0})


def initialize(db,pool,parent):
    prior=read(PREVIOUS/"mining-contract.json")
    if (prior["parent"]!=parent["adapter_sha256"] or prior["source"]!=digest(RUN/"split.json")
            or prior["engine"]!=bench.EVAL_SHA or prior["max_tokens"]!=CFG["max_new_tokens"]):
        raise ValueError("Cannot reuse an incompatible parent rollout")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS sources(uid TEXT PRIMARY KEY, origin TEXT NOT NULL, raw BLOB, reference TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS diagnosis(uid TEXT PRIMARY KEY, family TEXT, turn INTEGER, detail TEXT, valid INTEGER, reason TEXT);
        CREATE TABLE IF NOT EXISTS approval(uid TEXT PRIMARY KEY, payload TEXT, valid INTEGER);
    """)
    if not db.execute("SELECT 1 FROM sources WHERE origin='previous' LIMIT 1").fetchone():
        with closing(sqlite3.connect("file:"+str(PREVIOUS/"mining.sqlite")+"?mode=ro&immutable=1",uri=True)) as prev, db:
            for values in prev.execute("SELECT * FROM episodes ORDER BY seq"):
                uid=values[0]
                if uid not in pool or values[1]<0:raise ValueError("Unbound prior episode")
                trace=unpack(*values[-2:])
                if (trace["id"]!=uid or trace["row_sha256"]!=data_digest(pool[uid])
                        or trace["parent_sha256"]!=parent["adapter_sha256"]):
                    raise ValueError("Parent decision fingerprint mismatch")
                db.execute("INSERT INTO episodes VALUES(?,?,?,?,?,?,?)",values)
                db.execute("INSERT INTO sources VALUES(?,?,?,?)",(uid,"previous",None,trace["row_sha256"]))
    if db.execute("SELECT count(*) FROM sources WHERE origin='previous'").fetchone()[0]!=1130:
        raise ValueError("Incomplete original alpha ledger")
    for uid,blob,sha in db.execute("SELECT uid,raw,reference FROM sources WHERE raw IS NOT NULL"):
        pool[uid]=unpack(blob,sha)
    freeze(RUN/"mining-contract.json",{**prior,"previous":digest(PREVIOUS/"mining.sqlite"),
            "source_pool":digest(RUN/"split.json"),"reuse":"recorded real parent decisions only"})


def summarize(db,phase,**extra):
    seen,failed=db.execute("SELECT COUNT(*),sum(1-success) FROM episodes").fetchone()
    kinds=Counter();turns=Counter()
    for family,t,n in db.execute("SELECT family,turn,count(*) FROM diagnosis WHERE valid=1 GROUP BY family,turn"):
        kinds[family]+=n
        turns[str(t)]+=n
    status(phase,seen=seen,new=seen-1130,failures=failed,verified=sum(kinds.values()),types=dict(kinds),
           turns=dict(turns),approved=db.execute("SELECT count(*) FROM approval WHERE valid=1").fetchone()[0],**extra)


def run_batch(engine,db,pool,parent,order,origin,progress=None):
    """One independent inference history per training question, committed before any downstream use."""
    existing={u for u, in db.execute("SELECT uid FROM episodes")}
    todo=[uid for uid in dict.fromkeys(order) if uid not in existing]
    first=db.execute("SELECT COALESCE(max(seq),-1)+1 FROM episodes").fetchone()[0]
    count=0
    def solve(uid):
        row=pool[uid]
        case=train_case(row)
        if engine.backend.SPLIT!="train" or not case["gold_calls"]:
            raise ValueError("Only verified training sources can be executed")
        tr=evaluate(engine,case)
        if tr["id"]!=uid or any(d["reused_identical_prompt_response"] for d in tr["decisions"]):
            raise ValueError("Unexpected cached prediction")
        tr.update(parent_sha256=parent["adapter_sha256"],row_sha256=data_digest(row))
        return tr
    queue=iter(enumerate(todo,first));pending={}
    workers=CFG["evaluation_serving"]["workers"]
    summarize(db,"mining",source=origin,batch=len(todo),batch_done=0)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        while True:
            while len(pending)<workers:
                item=next(queue,None)
                if item is None:break
                pending[executor.submit(solve,item[1])]=item
            if not pending:break
            for future in wait(pending,return_when=FIRST_COMPLETED).done:
                seq,uid=pending.pop(future)
                tr=future.result()
                tag,usable=classify(tr)
                raw=None if origin=="original" else gzip.compress(packed(pool[uid]).encode(),compresslevel=2)
                with db:
                    db.execute("INSERT INTO sources VALUES(?,?,?,?)",(uid,origin,raw,tr["row_sha256"]))
                    db.execute("INSERT INTO episodes VALUES(?,?,?,?,?,?,?)",
                               (uid,seq,int(tr["policy_success"]),int(usable),tag,
                                gzip.compress(packed(tr).encode(),compresslevel=2),data_digest(tr)))
                if progress and not tr["policy_success"]:progress(uid,tr)
                count+=1
                summarize(db,"mining",source=origin,batch=len(todo),batch_done=count)
    return count


def warmup(engine,db,pool,parent):
    """Probe wide parallel, early follow-up and long document branches in the remaining original pool."""
    prior={x[0] for x in db.execute("SELECT uid FROM sources WHERE origin='previous'")}
    groups=defaultdict(list)
    for uid,row in pool.items():
        if uid in prior or uid not in pool or row.get("balanced_source"):continue
        notes=[x for _,x in steps(row)]
        actions=[a["name"] for v in notes for a in v["tool_calls"]]
        if len(notes[0]["tool_calls"])>=6:
            k="wide"
        elif "get_portal_news" in actions or "get_paper" in actions and len(notes)>=6:
            k="late"
        elif len(notes)>2 and len(notes[1]["tool_calls"])>=3:
            k="second"
        elif len(notes)>=4 and actions.count("get_patent")>=2 and len(notes[0]["tool_calls"])==1:
            k="sibling"
        else:continue
        groups[k].append(uid)
    order=[]
    for name,ids in sorted(groups.items()):
        order.extend(sorted(ids,key=lambda u:data_digest([42,"balanced",u]))[:52])
    first=freeze(RUN/"original-probe.json",{"ids":sorted(order,key=lambda u:data_digest([42,u]))})
    run_batch(engine,db,pool,parent,first["ids"],"original")
