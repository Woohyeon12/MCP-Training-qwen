"""Gate feedback-only parameter trials on a completed baseline and carry the winning alpha forward."""
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

from common import CAMPAIGN, FEEDBACK_CYCLE, ROOT, RUN, data_digest, digest, feedback_area, read, utc, write
from paired import GATE, excess
from qa_panel import stream
from retention import owned_path, seal_adapter
from shared import freeze

LIMIT = 3
PILOT = 2  # Historical alpha feedback pilot already occupies round-01/trials/02.


def settings():
    base={"train_examples":100,"epochs":1,"learning_rate":1e-5}
    return {2:base,3:{**base,"learning_rate":5e-6},4:{**base,"learning_rate":2e-5},
            5:{**base,"epochs":2},6:{**base,"train_examples":50},7:{**base,"train_examples":150}}


def design():
    return {"protocol":"alpha_feedback_gate_v1","max_cycles":LIMIT,"pilot_slot":PILOT,
            "settings":{str(k):v for k,v in settings().items()},"tune_if":"paired_gained > paired_lost",
            "promotion":GATE,"selection":["highest_correct","lowest_premature","highest_strict","lowest_slot"],
            "panel":1500,"seed":42,"gpu":2,"effective_batch":8,"same_parent_within_cycle":True}


def cycle_log(cycle):
    if cycle not in range(1,LIMIT+1):raise ValueError("Unknown feedback cycle")
    return CAMPAIGN/f"cycle-{cycle:02d}"


def decision(cycle):
    record=read(cycle_log(cycle)/"decision.json")
    if (record["cycle"]!=cycle or record["design"]!=data_digest(design()) or
            record["receipt"]!=data_digest({k:v for k,v in record.items() if k!="receipt"})):
        raise ValueError("Feedback cycle decision changed")
    return record


def previous_decision(cycle):
    return decision(cycle-1)


def campaign_status(cycle,stage,**fields):
    write(CAMPAIGN/"state.json",{"cycle":cycle,"max_cycles":LIMIT,"stage":stage,"utc":utc(),**fields})


def run_campaign():
    """One process owns the GPU lock. Each cycle imports its own review/data context in a fresh worker."""
    if read(CAMPAIGN/"design.json")!=design():raise ValueError("Different active feedback campaign")
    for cycle in range(1,LIMIT+1):
        done=cycle_log(cycle)/"retention.json"
        if done.is_file():
            record=decision(cycle)
            if read(done)["decision"]!=record["receipt"]:raise ValueError("Unbound cycle completion")
            continue
        campaign_status(cycle,"starting_cycle",slot=PILOT)
        env={**os.environ,"KTL_FEEDBACK_CYCLE":str(cycle)}
        subprocess.run([sys.executable,"-B","-u",str(ROOT/"ops/three_shot_run.py"),"--feedback-cycle-worker"],
                       cwd=ROOT,env=env,pass_fds=(int(env["SEARCH_LOCK_FD"]),),check=True)
        record=decision(cycle)
        if read(done)["decision"]!=record["receipt"]:raise ValueError("Worker stopped before cycle completion")
    last=decision(LIMIT);winner=last["winner"]
    verify_weights(winner)
    freeze(CAMPAIGN/"champion.json",{"winner":winner,"cycles":LIMIT,"decision":last["receipt"]})
    campaign_status(LIMIT,"completed",winner=winner)


def reference(trial, sha):
    return {"trial":str(trial),"sha":sha}


def verify_weights(ref):
    trial=Path(ref["trial"])
    manifest=read(trial/"fit/adapter-manifest.json")
    if (read(trial/"metrics.json")["adapter_sha256"]!=ref["sha"] or
        manifest["adapter_model.safetensors"]["sha256"]!=ref["sha"] or
        seal_adapter(trial/"fit/final_adapter")!=manifest):
        raise ValueError("Winning alpha weights are missing or have changed")


def review_labels(auth):
    """Only aggregate changes by verified mechanism. Evaluation IDs stay inside the scorer."""
    from review_evidence import shape_group
    source={x["id"]:shape_group(x["shape"]) for x in stream(auth/"alpha-review-input.jsonl.gz")}
    labels={}
    for row in stream(auth/"alpha-oss-reviews.jsonl.gz"):
        key=row["id"];ans=row["answer"]
        names={ans["primary"],*(v for v in ans["secondary"] if v!="ready_stop")}
        labels[key]=["alpha."+source[key]+"."+v for v in sorted(names)]
    if set(labels)!=set(source):raise ValueError("Incomplete parent error reviews for paired outcomes")
    return labels


def observe(case, before, after, labels, lessons, counts):
    uid=case["id"]
    if (uid in labels)==bool(before["policy_success"]):raise ValueError("Parent error and rescored output disagree")
    for key in labels.get(uid,[]):
        lessons[key]["recovered" if after["policy_success"] else "persistent"]+=1
    counts["post_before"]+=int(excess(case,before)>0)
    counts["post_after"]+=int(excess(case,after)>0)


def save_effect(trial, result, lessons, counts):
    old,new=result["baseline"],result["treatment"];p=result["paired"]
    if old["n"]!=1500 or new["n"]!=1500 or p["all"]["n"]!=1500:raise ValueError("Incomplete feedback comparison")
    gain,loss=p["all"]["gained"],p["all"]["lost"]
    if new["correct"]-old["correct"]!=gain-loss:raise ValueError("Paired and total change differ")
    practical=sum(p[g]["gained"]-p[g]["lost"] for g in ("practical_lookup","practical_behavior_proxy"))
    evidence={"net":gain-loss,"gained":gain,"lost":loss,"practical_net":practical,
              "early_delta":new["premature"]-old["premature"],"post_delta":counts["post_after"]-counts["post_before"],
              "correct":new["correct"],"premature":new["premature"],"strict_correct":new["strict_correct"],
              "by_lesson":{k:dict(v) for k,v in lessons.items()},"comparison":digest(trial/"comparison.json")}
    return freeze(trial/"feedback-effect.json",evidence)


def promotion_ok(e):
    return (e["net"]>=GATE["minimum_net_of_1500"] and e["practical_net"]>=GATE["minimum_practical_net"]
            and e["early_delta"]<=GATE["max_additional_early"] and e["post_delta"]<=GATE["max_additional_post_complete_cases"])


def ranking(c):
    return (-c["effect"]["correct"],c["effect"]["premature"],-c["effect"]["strict_correct"],c["slot"])


def chosen(parent, candidates):
    expected=set(settings()) if candidates[0]["effect"]["net"]>0 else {PILOT}
    if candidates[0]["slot"]!=PILOT or len(candidates)!=len(expected) or {c["slot"] for c in candidates}!=expected:
        raise ValueError("Trials do not match the measured pilot branch")
    eligible=[c for c in candidates if promotion_ok(c["effect"])]
    best=min(eligible,key=ranking) if eligible else None
    # If no candidate earned promotion, use the most informative evaluated outcome for the next review only.
    evidence=best or min(candidates,key=ranking)
    return (best["model"] if best else parent),evidence


def load_candidate(trial, hp, parent, slot):
    result=read(trial/"comparison.json");effect=read(trial/"feedback-effect.json")
    contract=read(trial/"feedback-contract.json");audit=result["dataset_audit"]
    if (result["original_adapter"]!=parent["sha"] or contract["parent_sha256"]!=parent["sha"] or
        contract["parameters"]!=hp or effect["comparison"]!=digest(trial/"comparison.json") or
        audit["n"]!=hp["train_examples"] or audit["evaluation_examples_fitted"]!=0 or
        result["new_adapter"]!=read(trial/"metrics.json")["adapter_sha256"] or
        result["new_adapter"]!=read(trial/"policy1500/summary.json")["adapter_sha256"] or
        result["new_predictions"]!=digest(trial/"policy1500/episodes.jsonl.gz")):
        raise ValueError("Unbound candidate result or training from a different parent/cohort")
    return {"slot":slot,"parameters":hp,"model":reference(trial,result["new_adapter"]),"effect":effect}


def run_cycle(execute):
    from alpha_review import ensure_source
    from three_shot_data import AUTH,accepted_path
    cycle=FEEDBACK_CYCLE;folder=cycle_log(cycle)
    if (folder/"decision.json").is_file():
        return retire(cycle,decision(cycle))
    src=ensure_source();parent=reference(Path(src["trial"]),src["adapter_sha256"])
    if cycle>1 and parent!=previous_decision(cycle)["winner"]:raise ValueError("Wrong starting alpha")
    verify_weights(parent)
    tested=[]
    for slot,hp in settings().items():
        trial=RUN/f"round-{cycle:02d}"/"trials"/f"{slot:02d}"
        campaign_status(cycle,"pilot" if slot==PILOT else "tuning",slot=slot,parameters=hp,
                        gate_net=tested[0]["effect"]["net"] if tested else None,parent=parent)
        if not (trial/"feedback-effect.json").is_file():execute(slot,hp)
        tested.append(load_candidate(trial,hp,parent,slot))
        if slot==PILOT and tested[0]["effect"]["net"]<=0:break
    winner,informative=chosen(parent,tested)
    verify_weights(winner)
    rules=read(AUTH/"review-to-generator.json")
    n=informative["parameters"]["train_examples"]
    applied=Counter(x["decision"]["review_id"] for x in stream(accepted_path(n)))
    effects=informative["effect"];lessons={}
    for k,v in rules["compiled"].items():
        counts=effects["by_lesson"].get(k,{})
        lessons[k]={"recovered":counts.get("recovered",0),"persistent":counts.get("persistent",0),
                    "fitted_examples":applied[k],"previous_instruction":(v.get("instruction") or {}).get("instruction_delta","")}
    sizes=sorted({c["parameters"]["train_examples"] for c in tested})
    consumed={x["id"] for x in stream(accepted_path(max(sizes)))}
    prior=set(previous_decision(cycle)["used_training_ids"]) if cycle>1 else set()
    if len(consumed)!=max(sizes) or prior & consumed:raise ValueError("A feedback version reused earlier training IDs")
    record={"cycle":cycle,"design":data_digest(design()),"parent":parent,"winner":winner,"promoted":winner!=parent,
            "gate_net":tested[0]["effect"]["net"],"feedback_source":informative["model"],
            "feedback_gained":effects["gained"],"feedback_lost":effects["lost"],"lessons":lessons,
            "used_training_ids":sorted(prior|consumed),"cohorts":{str(s):digest(accepted_path(s)) for s in sizes},
            "tested":[{**c,"effect":{k:v for k,v in c["effect"].items() if k!="by_lesson"}} for c in tested]}
    record["receipt"]=data_digest(record);freeze(folder/"decision.json",record)
    retire(cycle,record)


def retire(cycle,record):
    """Remove only sealed campaign weights and reproducible token bundles after committing the selection."""
    folder=cycle_log(cycle);winner=record["winner"];verify_weights(winner)
    allowed={str(RUN/f"round-{i:02d}"/"trials"/f"{s:02d}") for i in range(1,cycle+1) for s in settings()}
    from feedback100 import validate_bundle
    from three_shot_data import accepted_path
    cleanup=folder/"retention-plan.json"
    if cleanup.exists():
        plan=read(cleanup)
        if plan["decision"]!=record["receipt"]:raise ValueError("Different retirement decision")
    else:
        plan={"decision":record["receipt"],"directories":{}}
        for ref in [record["parent"],*(c["model"] for c in record["tested"])]:
            if ref==winner or ref["trial"] not in allowed:continue
            trial=owned_path(RUN,Path(ref["trial"]));path=owned_path(RUN,trial/"fit/final_adapter")
            verify_weights(ref)
            plan["directories"][str(path.relative_to(RUN))]={k:v["sha256"] for k,v in read(trial/"fit/adapter-manifest.json").items()}
        for size,sha in record["cohorts"].items():
            n=int(size);bundle=owned_path(RUN,feedback_area(cycle)/f"feedback{n}")
            if digest(accepted_path(n))!=sha:raise ValueError("Missing reconstruction ledger")
            validate_bundle(bundle,accepted_path(n),count=n)
            names=("audit.json","train.messages.jsonl","data/train.i32","data/train.index.json","data/READY.json")
            plan["directories"][str(bundle.relative_to(RUN))]={name:digest(owned_path(RUN,bundle/name)) for name in names}
        freeze(cleanup,plan)
    safe_names={str((Path(p)/"fit/final_adapter").relative_to(RUN)) for p in allowed
                if p!=winner["trial"] and p in {r["trial"] for r in [record["parent"],*(c["model"] for c in record["tested"])]}}
    safe_names.update(str((feedback_area(cycle)/f"feedback{s}").relative_to(RUN)) for s in record["cohorts"])
    if set(plan["directories"])!=safe_names:raise ValueError("Retirement scope changed")
    if not shutil.rmtree.avoids_symlink_attacks:raise ValueError("Secure directory cleanup unavailable")
    for rel,manifest in plan["directories"].items():
        path=owned_path(RUN,RUN/rel)
        if not path.exists():continue
        for f in path.rglob("*"):
            key=f.relative_to(path).as_posix()
            if f.is_symlink() or not (f.is_dir() and key=="data" or
                    f.is_file() and key in manifest and digest(f)==manifest[key]):
                raise ValueError("Unexpected file in a retired experiment directory")
        shutil.rmtree(path)
    freeze(folder/"retention.json",{"decision":record["receipt"],"plan":digest(cleanup),"retained":winner})
