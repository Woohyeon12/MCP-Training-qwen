"""Adaptive sampling on unlabelled train questions only. One finite pass per fresh ID."""
import json
from collections import Counter
from balanced_quota import choose,counts,options
from balanced_select import TYPES,LEVELS
from balanced_mining import run_batch,summarize
from balanced_tasks import Sources,Unavailable
from common import RUN,write,read,data_digest,digest
from shared import freeze

DESIGNS=[f+"-"+str(d) for f in TYPES for d in LEVELS
         if not (d==1 and f in ("document","entity") or d==5 and f=="entity")]


def plan(db,pool,available,turn):
    """Try all task families first. Probe scarce levels thereafter, rewarding actual observed yield."""
    existing=Counter()
    yieldmap=Counter()
    results=Counter()
    for uid,f,t,valid in db.execute("""SELECT s.uid,d.family,d.turn,d.valid FROM sources s
                                 LEFT JOIN diagnosis d USING(uid) WHERE origin='composed_train'"""):
        design=pool[uid]["design"]
        existing[design]+=1
        if valid:
            yieldmap[design]+=1
            results[design,f,min(5,t)]+=1
    matrix=counts(available)["matrix"]
    anchor=counts(choose(db,pool,120))
    lack_f={f:30-anchor["family"].get(f,0) for f in TYPES}
    lack_d={d:24-anchor["depth"].get(str(d),0) for d in LEVELS}
    policy=RUN/"sampling-order.json"
    if policy.is_file():
        data=read(policy)
        if data["from_round"]<=turn<=data["to_round"]:
            return list(data["designs"])
    order=[]
    use=Counter()
    for _ in range(48):
        def score(design):
            f,level=design.split("-");dep=int(level)
            n=existing[design];todo=use[design]
            if n+todo<6:return 100-(n+todo),data_digest([turn,design,42])
            benefit=sum((lack_f[a]/30+lack_d[b]/24)*results[design,a,b] for a in TYPES for b in LEVELS)
            value=(benefit+1.5*(lack_f[f]/30+lack_d[dep]/24)+0.8)/(n+5)
            return (value+0.02*max(0,6-matrix[f][dep-1]))/(1+todo*0.42),data_digest([42,turn,design])
        choice=max(DESIGNS,key=score)
        order.append(choice);use[choice]+=1
    return order


def supplement(engine,db,pool,parent,check):
    # Train-only MCP program construction. Every actual model output is obtained with the same runtime prompt.
    summarize(db,"preparing_balanced_pool")
    src=Sources(engine,pool)
    log=RUN/"sampling.json"
    rec=read(log) if log.exists() else {"cursor":{},"rounds":[]}
    while True:
        available=options(db,pool)
        baseline=choose(db,pool,100)
        reserve=choose(db,pool,120)
        n=db.execute("SELECT count(*) FROM sources WHERE origin='composed_train'").fetchone()[0]
        # Abundant reserves reduce model reloads after strict OSS checks. Reject infeasible marginals loudly.
        if len(reserve)==120 or len(baseline)==100 and (len(reserve)>=114 or n>=960):
            write(RUN/"ready-for-oss.json",{"distribution":counts(baseline),"reserve":counts(reserve),
                  "available":counts(available),"episodes":db.execute("SELECT count(*) FROM episodes").fetchone()[0]})
            summarize(db,"ready_for_oss",balanced=len(baseline),reserve=len(reserve))
            return
        if n>=2400:
            raise RuntimeError("More targeted training probes required to reach both exact quotas")
        iteration=len(rec["rounds"])+1
        summary=counts(available)
        write(RUN/"quota-status.json",{"available":summary,"feasible":counts(baseline),"reserve":counts(reserve)})
        order=plan(db,pool,available,iteration)
        batch=[]
        for label in order:
            for j in range(110):
                idx=rec["cursor"].get(label,0)
                rec["cursor"][label]=idx+1
                try:
                    if label.split("-")[0] in TYPES:row=src.probe(label,idx)
                    elif label.split("-")[0] in ("gate","pair"):
                        from balanced_gate import build
                        row=build(src,label,idx)
                    else:
                        from balanced_extra import probe
                        row=probe(src,label,idx)
                except Unavailable:continue
                if row["id"] in pool:continue
                pool[row["id"]]=row
                batch.append(row["id"])
                break
        if not batch:raise ValueError("No new non-overlapping training question")
        rec["rounds"].append({"round":iteration,"ids":batch,"designs":dict(Counter(pool[u]["design"] for u in batch)),
               "before":len(available),"feasible":len(baseline)})
        write(log,rec)
        run_batch(engine,db,pool,parent,batch,"composed_train",check)
