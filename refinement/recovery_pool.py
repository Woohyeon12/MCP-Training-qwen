"""Construct recovery candidates from the frozen train split. Holdout is sealed before OSS sees anything."""
import json
from collections import Counter,defaultdict

from balanced_mining import initialize,seed_train_episodes
from common import ROOT,RUN,REVIEW_ROOT,data_digest,digest,read,write
from data import question
from error_correction import Skip,require
from error_mining import eligible,status,unpack
from omission_review import BASE
from qa_panel import HeldoutIndex,forbidden
from recovery_turns import TARGETS,inspect_failure,normal_pair,trace_for
from shared import freeze,steps

# Only original training questions and recorded student rollouts are imported, never past teacher labels.
SOURCE_RUN=REVIEW_ROOT/"cycle-04"
SOURCE_HASH="5dfd04c6731de0435060d194216fb60620f07435e8fafd7c2e62a824e30fbc34"


def seed(db,parent):
    require(digest(SOURCE_RUN/"mining.sqlite")==SOURCE_HASH,"archived alpha ledger changed")
    pool=eligible()
    initialize(db,pool,parent)
    seed_train_episodes(db,pool,parent,SOURCE_RUN)
    return pool


def isolate(db,pool):
    """Reserve unseen questions outside alpha training, prior rollouts, source parents and evaluation."""
    held_ids,held_questions=forbidden("original")
    held=HeldoutIndex(held_questions)
    ids={r[0] for r in db.execute("SELECT uid FROM episodes")}
    used=ids | set(read(BASE/"data/train-order.json")[:1000])
    for uid in ids:
        row=pool[uid]
        used.update(row.get("source_train_ids",[]))
        used.add(row.get("parent_uid",uid))
    for folder in REVIEW_ROOT.glob("cycle-*"):
        sel=folder/"selection.json"
        if sel.exists():
            used.update(read(sel)["order"])
    seen=HeldoutIndex({question(pool[i]) for i in used if i in pool})
    remaining=[i for i in pool if i not in used and i not in held_ids and not pool[i].get("balanced_source")]
    remaining.sort(key=lambda i:data_digest([42,"unseen",i]))
    reserved=[]
    for uid in remaining:
        if len(reserved)==100:break
        q=question(pool[uid])
        if not seen.overlaps(q) and not held.overlaps(q):
            reserved.append(uid)
    require(len(reserved)==100,"insufficient untouched source questions")
    freeze(RUN/"holdout.json",{"ids":reserved,"n":len(reserved),"split":"train_reserved",
            "source":SOURCE_HASH,"row_digests":{k:data_digest(pool[k]) for k in reserved}})
    index=HeldoutIndex(held_questions | {question(pool[k]) for k in reserved})
    seen_ids=held_ids | set(reserved)
    return {uid for uid in ids if uid not in seen_ids and pool[uid].get("parent_uid") not in seen_ids
            and not seen_ids.intersection(pool[uid].get("source_train_ids",[]))
            and not index.overlaps(question(pool[uid]))}


def scan(engine,db,pool,parent,allowed):
    """Keep every replayable turn. UID is a deduplication boundary only when constructing the batch."""
    scan_key=data_digest([digest(ROOT/"refinement"/(name+".py")) for name in
                          ("balanced_select","recovery_turns","error_correction","recovery_pool")])
    db.execute("CREATE TABLE IF NOT EXISTS recovery_scan(uid TEXT PRIMARY KEY,version TEXT NOT NULL,result TEXT NOT NULL)")
    done={k for k, in db.execute("SELECT uid FROM recovery_scan WHERE version=?",(scan_key,))}
    errors=Counter(); options=[]; controls=[]
    normals=[]
    for uid,success,blob,sha in db.execute("SELECT uid,success,trace,sha FROM episodes ORDER BY seq"):
        if uid not in allowed:continue
        if success:
            tr=unpack(blob,sha)
            if tr["strict_execution_success"] and not tr["off_reference_call_ids"] and len(tr["decisions"])>=2:
                normals.append((uid,tr["required_calls"]))
            continue
        if uid in done:
            rec=json.loads(db.execute("SELECT result FROM recovery_scan WHERE uid=? AND version=?",(uid,scan_key)).fetchone()[0])
        else:
            reasons=Counter()
            found=[]
            try:
                for info,_ in inspect_failure(engine,pool[uid],unpack(blob,sha),parent,reasons=reasons):
                    found.append(info)
            except (Skip,KeyError,IndexError,TypeError) as exc:
                reasons["source | "+str(exc)[:100]]+=1
            rec={"choices":found,"reasons":dict(reasons)}
            with db:
                db.execute("INSERT OR REPLACE INTO recovery_scan VALUES(?,?,?)",(uid,scan_key,json.dumps(rec,ensure_ascii=False)))
            done.add(uid)
            if len(done)%20==0:
                status("locating_turns",checked=len(done),opportunities=len(options))
        options.extend(rec["choices"]);errors.update(rec["reasons"])
    # Include both proper stopping and continuing. No sampled error or question variant may be a control.
    blocked={x["group"] for x in options}
    normals.sort(key=lambda x:(x[1]<7,data_digest(["normal",42,x[0]])))
    for uid,n in normals:
        if len(controls)==TARGETS["normal"]:break
        group=pool[uid].get("parent_uid",uid)
        if group in blocked:continue
        stop=len(controls)%2==0
        try:normal_pair(engine,pool[uid],trace_for(db,uid),parent,stop)
        except (Skip,KeyError,TypeError,IndexError):continue
        controls.append({"id":uid,"group":group,"stage":"normal","stop":stop,"required":n})
        blocked.add(group)
    counts={k:len({x["id"] for x in options if x["stage"]==k}) for k in TARGETS if k!="normal"}
    counts["normal"]=len(controls)
    report={"episodes":len(allowed),"distinct_failures":len({x["id"] for x in options}),
            "turn_options":len(options),"available_by_stage":counts,"excluded_reasons":dict(errors),
            "late_stop_states":dict(Counter(x["stop_state"] for x in options if x["stage"]=="terminal"))}
    write(RUN/"candidate-summary.json",report)
    return options,controls


def weighted(items,targets,limit,*,previous=(),used=()):
    """Weighted round-robin with scarcity-aware tie breaks, then redistribute unavailable slots."""
    previous=set(previous)
    used=set(used)
    ranks=defaultdict(list)
    for r in items:
        if r["stage"] in targets:ranks[r["stage"]].append(r)
    # Keep scarce mid-course and terminal opportunities for the relevant stage.
    flexibility=Counter(r["id"] for r in items if r["stage"] in targets)
    for label,rows in ranks.items():
        rows.sort(key=lambda x:(x["turn"]<4 if label=="terminal" else False,
            x.get("priority",0),x["required"]<7,x["id"] in previous,flexibility[x["id"]],
            data_digest([42,x["id"],x["turn"]])))
        if label=="terminal":
            # 먼저 후반 종료를 뽑되, 남은 일을 적고도 멈춘 소수 유형이 긴 문항에 밀리지 않게 한다.
            for late in (True,False):
                group=[r for r in rows if (r["turn"]>=4)==late]
                known=[r for r in group if r.get("stop_state")=="declared_remaining"]
                other=[r for r in group if r.get("stop_state")!="declared_remaining"]
                merged=[]
                while known or other:
                    merged.extend(other[:2]);del other[:2]
                    if known:merged.append(known.pop(0))
                if late:ordered=merged
                else:ordered.extend(merged)
            ranks[label]=ordered
    result=[]; picked=Counter()
    while len(result)<limit:
        for rows in ranks.values():
            while rows and (rows[0]["id"] in used or rows[0]["group"] in used):
                rows.pop(0)
        left=[k for k,v in ranks.items() if v and targets[k]>0]
        if not left:break
        k=min(left,key=lambda name:(picked[name]/targets[name],len(ranks[name])/targets[name],name))
        row=ranks[k].pop(0)
        used.update((row["id"],row["group"]))
        result.append(row);picked[k]+=1
    return result


def choose_actions(items,limit=80,**kwargs):
    return weighted(items,{k:v for k,v in TARGETS.items() if k!="normal"},limit,**kwargs)
