"""오답 집계와 같은 구조·판단 기회를 가진 원본 학습 행을 선택한다. 호출은 추가·축소하지 않는다."""
from collections import Counter, defaultdict
import json
import tempfile
from pathlib import Path

from shared import CFG, HOME, RUN, SOURCE, data_digest, dataset, digest, freeze, read, records, steps, workspace
from curriculum import archive
from data import question
from decision_review import revision
from error_structure import EDITABLE, PROTOCOL, cell, graph, phase, profile
from qa_panel import HeldoutIndex, TARGET, forbidden, order_of, stream
from transition_retry import fitted_count


def opportunities(row):
    turns=steps(row)
    if not turns or not turns[0][1].get("plan"):return None,{}
    plan={t["id"]:t for t in turns[0][1]["plan"]}
    shape=graph([(k,t["after"]) for k,t in plan.items()])
    options=defaultdict(list); observed={}; last_empty=set()
    names=Counter(t["tool"] for t in plan.values());children=Counter(p for t in plan.values() for p in t["after"])
    for pos,(ix,t) in enumerate(turns,1):
        calls=t["tool_calls"]
        if not calls:continue
        when=phase(len(t["update"]["done"]),len(plan));now_empty=set()
        returned=json.loads(row["messages"][ix+1]["content"])["results"]
        for rid,call,obs in zip(t["update"]["execute"],calls,returned,strict=True):
            task=plan[rid];deps=task["after"];args=call["arguments"]
            offered=set()
            if pos>1:offered.add("premature")
            if deps:offered.add("dependency")
            if last_empty and (not set(deps)&last_empty or any(plan[k]["tool"]==task["tool"] for k in last_empty)):
                offered.add("empty_branch")
            if any(k in args for k in ("limit","year_from","year_to","date_from","date_to_exclusive","min_citations","term","ipc_prefix")):
                offered.add("arguments")
            if names[task["tool"]]>1:offered.add("repeat")
            for dep in deps:
                if any(isinstance(rec,dict) and any(field in rec and rec[field]==value for field,value in args.items()
                         if field in ("cn","stock_code","applicate_number","url_md5","business_number","biz_no"))
                       for rec in observed.get(dep,[])):
                    offered.add("identifier")
            for topic in sorted(offered):
                options[(topic,when)].append({"requirement":rid,"turn":pos,"parents":len(deps),
                          "parallel_batch":len(calls),"from_fork":any(children[p]>1 for p in deps)})
            output=obs["output"];observed[rid]=(output.get("rows") or []) if isinstance(output,dict) else []
            if isinstance(output,dict) and (output.get("rows")==[] or output.get("found") is False):now_empty.add(rid)
        last_empty=now_empty
    return shape,dict(options)


def distance(a,b):
    """이웃 층도 긴 작업, 직렬 깊이, 병렬 여부와 분기·합류 존재가 모두 같아야 한다."""
    if a==b:return 0
    x=a.split("/");y=b.split("/")
    def band(v):return (v[0]!="0-3",v[1]!="0-2",v[2]!="0-1",v[3]!="0",v[4])
    if band(x)!=band(y):return None
    return sum(i!=j for i,j in zip(x,y))


def select(aggregate, pool, limit, cycle, validate):
    # 유형별 배정은 전체 오답 수에 비례한다. 해당 유형 안에서 오답률·반복 실패가 높은 구조부터 고른다.
    candidates={};weights={};used=Counter();used_topic=Counter();mass=Counter();selected=[];seen=set();rejected=Counter()
    supported=defaultdict(set);availability={}
    prior=aggregate["wrong"]/aggregate["n"]
    for t in aggregate["targets"]:
        if t["topic"] not in EDITABLE or t["phase"]=="unknown":continue
        key=(t["cell"],t["topic"],t["phase"]);cnt=t["wrong"];m=aggregate["cells"][t["cell"]]
        mass[t["topic"]]+=cnt
        weights[key]=cnt*((m["wrong"]+12*prior)/(m["n"]+12))*(1+t["peer_failures"]/(5*cnt))
        candidates[key]=[]
        for uid,(row,shape,opts) in pool.items():
            available=opts.get((t["topic"],t["phase"]),[])
            if not available:continue
            gap=distance(t["cell"],cell(shape))
            if gap is None:continue
            task=min(available,key=lambda e:(not(e.get("from_fork") or e.get("parents",0)>1) if shape["forks"] or shape["joins"] else False,
                                             data_digest([CFG["seed"],cycle,uid,key,e])))
            candidates[key].append((gap,data_digest([CFG["seed"],cycle,key,uid]),uid,task))
            supported[t["topic"]].add(uid)
        availability[key]={"observed_wrong":cnt,"exact":sum(x[0]==0 for x in candidates[key]),
                           "neighbor":sum(x[0]>0 for x in candidates[key])}
    # 여러 유형을 충족하는 문항은 대체 가능한 문항이 적은 유형에 우선 남겨 둔다.
    scarcity={k:min(1,limit*count/max(1,sum(mass.values()))/max(1,len(supported[k]))) for k,count in mass.items()}
    shares={k:limit*count/sum(mass.values()) for k,count in mass.items()}
    quotas={k:int(v) for k,v in shares.items()}
    for k in sorted(shares,key=lambda k:(-(shares[k]-quotas[k]),k))[:limit-sum(quotas.values())]:
        quotas[k]+=1
    for key,queue in candidates.items():
        queue.sort(key=lambda x:(x[0],sum(w for k,w in scarcity.items() if k!=key[1] and x[2] in supported[k]),x[1]),reverse=True)
    while len(selected)<limit:
        for key,queue in candidates.items():
            while queue and queue[-1][2] in seen:queue.pop()
        available=[key for key,queue in candidates.items() if queue]
        if not available:break
        topics={k[1] for k in available}
        needed={t:quotas[t]-used_topic[t] for t in topics if used_topic[t]<quotas[t]}
        tight=[t for t,need in needed.items() if len(supported[t]-seen)<=need+1]
        if tight:
            topic=min(tight,key=lambda t:(len(supported[t]-seen)/needed[t],t))
        else:
            topic=min(needed or topics,key=lambda k:((used_topic[k]+1)/mass[k],len(supported[k]),k))
        key=min((k for k in available if k[1]==topic),key=lambda k:((used[k]+1)/weights[k],k))
        gap,_,uid,task=candidates[key].pop();row,shape,_=pool[uid];seen.add(uid)
        try:validate(row)
        except ValueError as exc:
            if str(exc)!="New gold trace failed the real train-split MCP replay":raise
            rejected["gold_replay"]+=1;continue
        selected.append({"id":uid,"source_sha256":data_digest(row),"question_sha256":data_digest(question(row)),
                         "shape":shape,"target_cell":key[0],"topic":key[1],"phase":key[2],
                         "match":"exact" if gap==0 else "neighbor","target":task})
        used[key]+=1
        used_topic[topic]+=1
    coverage=[{"cell":k[0],"topic":k[1],"phase":k[2],**v,"selected":used[k]} for k,v in sorted(availability.items())]
    return selected,dict(rejected),coverage


def panel(cycle):
    spec=read(revision(cycle)/"structure-cot-panel.json")
    if (spec["protocol"]!=PROTOCOL or spec["cycle"]!=cycle or len(spec["cases"])>TARGET
            or len({v["id"] for v in spec["cases"]})!=len(spec["cases"])
            or data_digest(spec["cases"])!=spec["panel_sha256"]):
        raise ValueError("Invalid targeted training panel")
    return spec


def ensure_sources(cycle,parent):
    import fcntl  # Only the Linux training worker locks this panel.

    stage=workspace(cycle);stage.mkdir(exist_ok=True,parents=True)
    with (stage/"structure-panel.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return prepare_sources(cycle,parent)


def prepare_sources(cycle,parent):
    from targeted_examples import validate_trace
    from train_replay import load_engine
    log=revision(cycle);stage=workspace(cycle);stage.mkdir(exist_ok=True,parents=True)
    baseline=dataset(parent);order=order_of(parent);n=fitted_count(cycle);prefix=set(order[:n])
    official=read(baseline/"data/READY.json")["splits"]["train"]["source_sha256"]
    if digest(baseline/"delivery/train.messages.jsonl")!=official:raise ValueError("Training source changed")
    report=profile(cycle);path=log/"structure-cot-panel.json";source=log/"full-qa-sources.jsonl.gz"
    if not path.exists():
        held_ids,questions=forbidden(parent);hold=HeldoutIndex(questions)
        prior=revision(cycle-1)/"structure-cot-panel.json"
        prior_ids={s["id"] for s in read(prior)["cases"]} if prior.is_file() else set()
        all_q=Counter();pool={}
        for row in records(baseline):
            q=question(row);all_q[q]+=1;key=row["id"]
            if (key not in prefix or key in held_ids or key in prior_ids or row.get("masked_assistant_indices")
                    or sum(m["role"]=="user" for m in row["messages"])!=1 or hold.overlaps(q)):
                continue
            shape,opts=opportunities(row)
            if opts:pool[key]=(row,shape,opts)
        pool={k:v for k,v in pool.items() if all_q[question(v[0])]==1}
        with tempfile.TemporaryDirectory(dir=stage) as t:
            engine=load_engine(Path(t))
            selected,rejected,coverage=select(report["aggregate"],pool,TARGET,cycle,lambda row:validate_trace(engine,row))
            import reviewed_cot, review_patch
            focused=reviewed_cot.active(cycle) and review_patch.new_authoring(log)
            if focused:
                selected=review_patch.certify_panel(cycle,selected,pool,lambda row:validate_trace(engine,row))
        freeze(path,{"protocol":PROTOCOL,"cycle":cycle,"parent":parent,"fitted_subset":n,"max_cases":TARGET,
                     "parent_sha256":official,"fit_ids_sha256":data_digest(order[:n]),
                     "profile_sha256":report["aggregate_sha256"],"heldout_question_overlap":0,
                     "eligible_original_rows":len(pool),"exclusions":rejected,"selector":"error-type-quota-v2",
                     **({"review_selection_sha256":digest(log/"review-patch-selection.json"),
                         "arm_design":review_patch.PAIRED} if focused else {}),
                     "coverage":coverage,"cases":selected,
                     "panel_sha256":data_digest(selected)})
    spec=panel(cycle)
    if (spec["parent"]!=parent or spec["parent_sha256"]!=official or spec["fit_ids_sha256"]!=data_digest(order[:n])
            or spec["profile_sha256"]!=report["aggregate_sha256"]):raise ValueError("Targeting lineage changed")
    ids={v["id"] for v in spec["cases"]};matched={r["id"]:r for r in records(baseline) if r["id"] in ids}
    if set(matched)!=ids or not ids<=prefix:raise ValueError("Outside the original fitted cohort")
    bundle=[]
    for chosen in spec["cases"]:
        row=matched[chosen["id"]];shape,opts=opportunities(row)
        if (data_digest(row)!=chosen["source_sha256"] or shape!=chosen["shape"]
                or chosen["target"] not in opts.get((chosen["topic"],chosen["phase"]),[])):
            raise ValueError("Selected original does not exhibit the target decision")
        bundle.append({"id":row["id"],"row":row,"source_sha256":data_digest(row)})
    for dest in (stage/"decision-cases.jsonl.gz",source):
        if not dest.exists():archive(dest,bundle)
        if stream(dest)!=bundle:raise ValueError("Changed original training examples")
    freeze(log/"scenarios.json",{"authoring_protocol":PROTOCOL,"parent":parent,"target":len(bundle),
           "fitted_subset":n,"panel_sha256":spec["panel_sha256"],"bundle_sha256":digest(stage/"decision-cases.jsonl.gz"),
           "archived_sources_sha256":digest(source),"cases":spec["cases"]})
    return spec
