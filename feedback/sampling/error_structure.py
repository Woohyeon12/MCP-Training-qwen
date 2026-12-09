"""동일 평가 문항의 호출 그래프, 정오, 관측된 실패 지점을 집계한다. 개별 평가는 학습에 전달하지 않는다."""
from collections import Counter, defaultdict

from shared import HOME, RUN, data_digest, digest, freeze, logdir, read
from benchmark1500 import CASE_SHA, GROUPS, cases, group
from common import round_dir, trial_dir
from decision_review import divergence, revision
from paired import compact, episode_path, verified_rows
from transition_retry import fit_plan, metrics, reference

PROTOCOL = "structure_targeted_cot_v1"
ARMS = {30:"원본 대조",31:"추가",32:"삭제",33:"추가·삭제"}
EDITABLE = ("premature","empty_branch","identifier","dependency","arguments","repeat")


def enabled(cycle):
    f=HOME/"structure-cot-schedule.json"
    return f.is_file() and read(f)["protocol"]==PROTOCOL and cycle in read(f)["cycles"]


def graph(nodes, initial=()):
    """완료된 이력은 제외하고 층별 실행 폭, 분기점 수와 합류점 수를 계산한다."""
    done=set(initial)
    pending={k:set(deps) for k,deps in nodes if k not in done}
    if len({k for k,_ in nodes})!=len(nodes) or any(not deps <= pending.keys()|done for deps in pending.values()):
        raise ValueError("Duplicate or unknown dependency in the frozen graph")
    children=Counter(p for deps in pending.values() for p in deps if p in pending)
    n=len(pending); joins=sum(len(deps-done)>1 for deps in pending.values());widths=[]
    while pending:
        ready={k for k,deps in pending.items() if deps<=done}
        if not ready:raise ValueError("Cycle in the frozen graph")
        widths.append(len(ready));done.update(ready)
        for k in ready:del pending[k]
    return {"calls":n,"depth":len(widths),"width":max(widths,default=0),
            "forks":sum(c>1 for c in children.values()),"joins":joins}


def cell(shape):
    n,d,w=shape["calls"],shape["depth"],shape["width"]
    return "/".join(("0-3" if n<4 else "4-6" if n<7 else "7+",
                     "0-2" if d<3 else "3" if d==3 else "4+",
                     "0-1" if w<2 else "2" if w==2 else "3+",
                     str(min(2,shape["forks"])),str(int(shape["joins"]>0))))


def topology(s):
    if not s["calls"]:return "no_call"
    if s["forks"] and s["joins"]:return "fork_and_join"
    if s["forks"]:return "fork"
    if s["joins"]:return "join"
    if s["width"]==1:return "serial"
    return "parallel" if s["depth"]==1 else "independent_chains"


def phase(done, total):
    return "first" if done==0 else "middle" if done*2<max(total,1) else "late"


def classify(case, row, peers):
    event=divergence(case,row,peers)
    labels=set(event["labels"]);same=event["same_public_state"] and event["peer_progress"]
    if "empty_branch" in labels and row["premature_finish"]:kind="empty_branch"
    elif "identifier" in labels:kind="identifier"
    elif "repeat" in labels:kind="repeat"
    elif "premature" in labels and row["premature_finish"]:kind="premature"
    elif same and "dependency" in labels:kind="dependency"
    elif same and "arguments" in labels:kind="arguments"
    elif "format" in labels:kind="format"
    elif "budget" in labels:kind="budget"
    else:kind="unattributed"
    where=phase(event["already_covered"],len(case["gold_calls"])) if "already_covered" in event else "unknown"
    return kind,where,bool(same)


def profile(cycle, replay=False):
    """승자 한 명의 1,500건이 분모다. 다른 다섯 모델은 같은 문항의 반복 실패와 행동 대조에 쓴다."""
    anchor=metrics(fit_plan(cycle)["fit_anchor"])
    slots=read(logdir(cycle)/"parameters.json")["slots"]
    peers=[read(trial_dir(round_dir(cycle),s)/"metrics.json") for s in slots]
    if len(set(slots))!=5 or any(m["n"]!=1500 for m in peers):raise ValueError("Partial candidate panel")
    lineage={"protocol":PROTOCOL,"cycle":cycle,"cases_sha256":CASE_SHA,"anchor":reference(anchor),
             "models":[{"ref":reference(m),"episodes_sha256":read(episode_path(m)/"summary.json")["predictions_sha256"]}
                       for m in [anchor,*peers]]}
    path=revision(cycle)/"error-structure.json"
    if path.is_file() and not replay:
        saved=read(path)
        if saved["lineage"]!=lineage or saved["aggregate_sha256"]!=data_digest(saved["aggregate"]):
            raise ValueError("Error profile belongs to a different run")
        return saved
    panel={x["id"]:x for x in cases()};prompts=read(RUN/"provenance/policy1500/initial-prompt-sha.json")
    raw={k:r for k,r in verified_rows(anchor,panel,prompts) if not r["policy_success"]}
    witnesses=defaultdict(list);persistent=Counter()
    for m in peers:
        for k,row in verified_rows(m,panel,prompts):
            if k in raw:
                if not row["policy_success"]:persistent[k]+=1
                elif len(witnesses[k])<2:witnesses[k].append(row)
    margins=defaultdict(lambda:defaultdict(Counter));cells=defaultdict(Counter)
    failures=defaultdict(Counter);topics=Counter();phases=Counter();evidence=Counter()
    for k,case in panel.items():
        nodes=[(g["id"],g.get("dependencies",g.get("depends_on",[]))) for g in case["gold_calls"]]
        shape=graph(nodes,[g["id"] for g in case.get("initial_observations",[])])
        bucket=cell(shape);wrong=int(k in raw)
        for field,value in {**shape,"track":group(case),"topology":topology(shape)}.items():
            margins[field][str(value)].update(n=1,wrong=wrong)
        cells[bucket].update(n=1,wrong=wrong)
        if wrong:
            typ,when,matched=classify(case,raw[k],witnesses[k])
            topics[typ]+=1;phases[when]+=1;evidence["same_state_progress" if matched else "no_progress_witness"]+=1
            failures[(bucket,typ,when)].update(wrong=1,peer_failures=persistent[k],witnessed=int(matched))
    total=1500-len(raw)
    if total!=anchor["correct"] or any(sum(v["n"] for v in m.values())!=1500 or
            sum(v["wrong"] for v in m.values())!=len(raw) for m in margins.values()):
        raise ValueError("Official and structural outcome counts differ")
    data={"n":1500,"correct":total,"wrong":len(raw),"margins":{k:dict(sorted(v.items())) for k,v in margins.items()},
          "cells":dict(sorted(cells.items())),"topics":dict(topics),"phase":dict(phases),"witness":dict(evidence),
          "targets":[{"cell":b,"topic":t,"phase":w,**dict(v)} for (b,t,w),v in sorted(failures.items())]}
    return freeze(path,{"lineage":lineage,"aggregate_sha256":data_digest(data),"aggregate":data})


def compare_shapes(cycle, baseline, candidate):
    """학습 후보의 회복·회귀를 같은 문항, 같은 DAG로 측정한다."""
    old,new=[compact(m["round"],m["slot"],m["adapter_sha256"]) for m in (baseline,candidate)]
    targeted={v["target_cell"] for v in read(revision(cycle)/"structure-cot-panel.json")["cases"]}
    strata=defaultdict(Counter)
    for q in cases():
        k=q["id"];g=graph([(r["id"],r.get("dependencies",r.get("depends_on",[]))) for r in q["gold_calls"]],
                          [v["id"] for v in q.get("initial_observations",[])])
        tags=["all","calls>=4" if g["calls"]>=4 else "calls<4","depth>=3" if g["depth"]>=3 else "depth<3",
              "width>=2" if g["width"]>=2 else "width<2","fork" if g["forks"] else "no_fork",cell(g)]
        if cell(g) in targeted:tags.append("targeted")
        for tag in tags:
            strata[tag].update(n=1,before=int(old[k][1]),after=int(new[k][1]),
                               fixed=int(not old[k][1] and new[k][1]),regressed=int(old[k][1] and not new[k][1]),
                               early_before=int(old[k][2]),early_after=int(new[k][2]))
    if strata["all"]["n"]!=1500 or strata["all"]["after"]!=candidate["correct"]:raise ValueError("Incomplete comparison")
    return freeze(revision(cycle)/f"slot-{candidate['slot']}-by-structure.json",
                  {"baseline":reference(baseline),"candidate":reference(candidate),"strata":dict(strata)})


if __name__=="__main__":
    import argparse
    import json
    parser=argparse.ArgumentParser()
    parser.add_argument("cycle",type=int,choices=(2,3))
    parser.add_argument("--replay",action="store_true")
    a=parser.parse_args();print(json.dumps(profile(a.cycle,a.replay),ensure_ascii=False))
