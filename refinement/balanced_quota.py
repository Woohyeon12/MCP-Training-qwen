"""Integer allocation of training interventions with independently constrained marginals."""
import json
from collections import Counter,defaultdict,deque

from balanced_select import TYPES,LEVELS
from common import data_digest
from data import question


def options(db,pool,approved=False):
    rows=db.execute("""SELECT d.uid,d.family,d.turn,d.detail,s.origin,a.valid FROM diagnosis d
                       JOIN sources s USING(uid) LEFT JOIN approval a USING(uid)
                       WHERE d.valid=1 AND COALESCE(a.valid,1)=1 ORDER BY d.uid""")
    result=[]
    for uid,f,t,raw,src,ok in rows:
        if approved and not ok:continue
        if f not in TYPES or t<1:raise ValueError("unknown diagnosis")
        info=json.loads(raw)
        row=pool[uid]
        # Preserve one public decision per question. Keep alternate wordings of a single parent together.
        group=row.get("parent_uid",uid)
        result.append({"id":uid,"group":group,"family":f,"turn":t,"depth":min(t,5),
                       "dependency":info["dependency"],"source":src,"detail":info,"approved":bool(ok)})
    return result


def allocate(candidates,n=100,relax=False):
    """A min-cost flow over family x turn. Convex cell cost rewards spread in each row and column."""
    if n%20:raise ValueError("Target must support four equal types and five levels")
    adj=defaultdict(list)
    def edge(a,b,cap,cost):
        x=[b,cap,cost,None]; y=[a,0,-cost,x];x[3]=y
        adj[a].append(x);adj[b].append(y)
        return x
    target_f=n//4
    target_d=n//5
    for f in TYPES:
        edge("start",f,target_f,0)
        if relax:
            for i in range(n-target_f):edge("start",f,1,200000*(2*i+1))
    for d in LEVELS:
        edge(d,"end",target_d,0)
        if relax:
            for i in range(n-target_d):edge(d,"end",1,200000*(2*i+1))
    buckets=defaultdict(list)
    for item in candidates:
        buckets[item["family"],item["depth"]].append(item)
    edges=[]
    for (f,d),group in sorted(buckets.items()):
        ordered=sorted(group,key=lambda a:(not a["approved"],a["turn"]!=a["dependency"],
                         a["source"] not in ("original","previous","archived"),data_digest([42,a["id"]])))
        for i,item in enumerate(ordered[:n]):
            # At equal marginal coverage, retain actual OSS-verified turns, then prefer dispersed cells.
            cost=i*30+8*(item["turn"]!=item["dependency"])+3*(item["source"] not in ("original","previous","archived"))
            if item["approved"]:cost-=5000
            edges.append((item,edge(f,d,1,cost)))
    for _ in range(n):
        dist={"start":0};via={};queue=deque(["start"]);queued={"start"}
        while queue:
            a=queue.popleft();queued.discard(a)
            for e in adj[a]:
                b,cap,w,_=e
                if cap and dist.get(b,10**12)>dist[a]+w:
                    dist[b]=dist[a]+w;via[b]=(a,e)
                    if b not in queued:queue.append(b);queued.add(b)
        if "end" not in via:break
        v="end"
        while v!="start":
            v,link=via[v]
            link[1]-=1;link[3][1]+=1
    return [x for x,e in edges if e[1]==0]


def choose(db,pool,n=100,approved=False,relax=False):
    rows=options(db,pool,approved)
    # Archive variants and the donor cannot both contribute to the 100. Reallocate on collisions.
    excluded=set()
    while True:
        picked=allocate([a for a in rows if a["id"] not in excluded],n,relax)
        seen=set();dups=set()
        for a in sorted(picked,key=lambda r:(not r['approved'],r['source']=="archived",r["id"])):
            keys={"p/"+a["group"],"q/"+question(pool[a["id"]])}
            if seen&keys:dups.add(a["id"])
            else:seen.update(keys)
        if not dups:return picked
        excluded.update(dups)


def counts(rows):
    result={k:dict(Counter(str(r[k]) for r in rows)) for k in ("family","depth","turn","dependency","source")}
    result["matrix"]={f:[sum(1 for r in rows if r["family"]==f and r["depth"]==d) for d in LEVELS] for f in TYPES}
    result["n"]=len(rows)
    return result
