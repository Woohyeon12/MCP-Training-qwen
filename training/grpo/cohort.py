"""Mine once from the alpha's *train* archive. Rerun each selected state on the train MCP snapshot."""
from collections import Counter, defaultdict
from pathlib import Path
import json, tempfile, sys, os
from common import ROOT, RUN, read, digest, data_digest, write, utc
from decision_data import (archive_rows, branch, db_read, dump, load, switch, tokens, verify, packed,
                           RECOVERY, claims, done_switch)
from error_correction import Skip, replay
from error_mining import eligible, status
from grpo_mining import admissible, Distinct, fingerprint, outcome
from grpo_retry import locate
from omission_review import BASE
from process_rewards import reward, require
from qa_panel import HeldoutIndex, forbidden
from rollout_review import public_note
from shared import freeze, steps
from data import question
from train_replay import train_case, load_engine
from rules import grade, grader, PENALTY, VERSION, SHA

# Targets are soft only for genuinely scarce errors. Never relabel a control or duplicate a question.
QUOTAS = dict(forbidden=8, duplicate=20, dependency=24, premature_stop=16, false_completion=4,
              plan_omission=8, wrong_arguments=15, execution_error=5)
require(sum(QUOTAS.values())==100,"Unexpected target")
CONTROL = dict(long_stop=15,long_continue=15,short_stop=35,short_continue=35)


def classify(engine, row, tr):
    case = train_case(row)
    verdict = grade(case,tr,engine.grade_policy)
    if verdict["passed"]:
        raise Skip("already_correct")
    if verdict["issues"]:
        first = min(verdict["issues"],key=lambda x:(x["round"],list(PENALTY).index(x["type"])))
        return first["type"],first["round"]
    plan = steps(row)[0][1]["plan"]
    base = reward(case,tr,engine.grade_policy.__globals__["coverage"],plan)
    point = locate(case,tr,base)
    if point["reason"] not in QUOTAS:
        raise Skip("other_reason")
    return point["reason"],point["turn"]


def contrast(engine,case,clean,hist,typ):
    """Test an isolated counterfactual at a *verified* clean prefix. These are
    two-token conditional policies, never represented as live sampled logprobs.
    """
    ds=clean["decisions"]
    if typ=="duplicate":
        # Immediately after all work is complete: correct stop vs replay of a successful query.
        choices=[(len(ds)-1, [grader.signature(clean["actual_calls"][-1])])]
    else:
        choices=[]
        for t,d in enumerate(ds[:-1]):
            orig=d["parsed_calls"] or []
            if typ=="forbidden":
                for j,c in enumerate(orig):
                    field=grader.ID_KEYS.get(c["name"])
                    if field and c["arguments"].get(field):
                        changed={**c,"arguments":{**c["arguments"],field:""}}
                        choices.append((t,orig[:j]+[changed]+orig[j+1:]))
            elif typ=="dependency":
                now={x["id"] for x in case["gold_calls"] if any(
                      grader.signature(x)==grader.signature(c) for c in orig)}
                for g in case["gold_calls"]:
                    if set(grader.deps(g)) & now and g["name"] not in {c["name"] for c in orig}:
                        choices.append((t,[grader.signature(g)]))
    for t,calls in choices[:8]:
        d=ds[t]
        note=public_note(d)
        positive=packed(note)
        negative=packed({**note,"tool_calls":calls})
        # Re-execute through exactly the requested turn; a synthetic delimiter may follow.
        try:
            other,_=replay(engine,case,[x["text"] for x in ds[:t]]+[negative,'{"tool_calls":[]}'])
        except Skip:
            continue
        if len(other["decisions"])<=t or other["decisions"][t].get("parse_error"):
            continue
        result=grade(case,other,engine.grade_policy)
        checks=[e for e in result["issues"] if e["round"]==t]
        if not any(e["type"]==typ for e in checks) or result["passed"]:
            continue
        if other["decisions"][t]["prompt_sha256"]!=d["prompt_sha256"]:
            raise ValueError("Counterfactual prefix mismatch")
        pos=branch(engine.TOK,tokens(engine,hist[t],d),positive,negative,typ)
        pos["audit"]=dict(turn=t,source="validated_train_counterfactual",fault=typ,
                          clean_sha=data_digest(positive),negative_sha=data_digest(negative),
                          issues=checks,actual_prompt_sha256=d["prompt_sha256"])
        return pos
    raise Skip("no_verified_"+typ+"_contrast")


def materialize(engine, parent, row, tr, kind, t, ok, original):
    case,plan,events,h,gold,hgold=verify(engine,row,tr,parent,ok)
    v=grade(case,tr,engine.grade_policy)
    require(v["passed"]==ok, "Unexpected label after verification")
    clean,good_h=(tr,h) if ok else (gold,hgold)
    if not grade(case,clean,engine.grade_policy)["strict"]:
        raise Skip("bad_reference_v3")
    if ok:
        t = len(h)-(1 if kind.endswith("_stop") else 2)
        if t<0 or (not kind.endswith("_stop") and not events["events"][t]["new"]):
            raise Skip("nonproductive_control")
    d=tr["decisions"][t]
    prompt=tokens(engine,h[t],d)
    if ok:
        check=switch(engine.TOK,prompt,d,kind.endswith("_stop"))
    elif kind in PENALTY:
        check=contrast(engine,case,clean,good_h,kind)
    elif kind=="false_completion" and claims(case,tr)[t]:
        check=done_switch(engine.TOK,prompt,d,claims(case,tr)[t])
    elif kind=="premature_stop" and not d["parsed_calls"]:
        check=switch(engine.TOK,prompt,d,False)
    else:
        # A verified adjacent choice backs up a tied rollout group. The original
        # wrong-argument or plan pivot is still resampled on the actual alpha prefix.
        j=-2 if int(data_digest(row["id"])[:8],16)%2==0 else -1
        valid=clean["decisions"][j]
        check=switch(engine.TOK,tokens(engine,good_h[j],valid),valid,j==-1)
    return dict(id=row["id"],kind=kind,role="control" if ok else "error",pivot=t,
        original_alpha_train=row["id"] in original,long=len(case["gold_calls"])>=7,
        n_calls=len(case["gold_calls"]),source_sha256=data_digest(row),trace_sha256=data_digest(tr),
        prompt=prompt,prompt_sha256=d["prompt_sha256"],case=case,plan=plan,check=check,
        violations=[e for e in v["issues"] if e["round"]==t],
        prefix=[{k:p[k] for k in ("text","prompt_tokens","completion_tokens","finish_reason")}
                for p in tr["decisions"][:t]])


def contract(parent):
    return dict(protocol=VERSION,alpha=parent["adapter_sha256"],split="train",scorer=SHA,
                cohort=digest(Path(__file__)),rules=digest(Path(__file__).with_name("rules.py")),
                targets=QUOTAS,control_target=CONTROL,archive=str(RECOVERY/"mining.sqlite"))


def check_data(data):
    require(len(data)==200 and len({x["id"] for x in data})==len({x["case"]["question"] for x in data})==200
            and Counter(x["role"] for x in data)==dict(error=100,control=100)
            and all(x["case"]["dataset"]=="training_diagnostic" and len(x["prefix"])==x["pivot"]
                    and x["check"]["options"][0]!=x["check"]["options"][1] for x in data),
            "Invalid train-only 200-question batch")
    require(set(PENALTY)<={x["kind"] for x in data} and
            all(x["check"]["audit"]["fault"]==x["kind"] for x in data if x["kind"] in PENALTY),
            "Insufficient validated v3 cases")
    return data

def prepare(engine,parent):
    require(RUN.name=="alpha-grpo-v3-200" and engine.backend.SPLIT=="train" and not engine.A.response_cache and
            read(RECOVERY/"experiment.json")["parent"]==parent, "Wrong parent/train engine")
    sel=RUN/"selection.json"
    dest=RUN/"states.json.gz"
    freeze(RUN/"selection-contract.json",contract(parent))
    if sel.exists():
        info=read(sel)
        require(info["sha256"]==digest(dest) and info["contract"]==digest(RUN/"selection-contract.json"),
                "State source changed")
        return check_data(load(dest))
    status("indexing_train_only",target=200)
    pool=eligible()
    original=set(read(BASE/"data/train-order.json")[:1000])
    reserve=read(RECOVERY/"holdout.json")
    banned,texts=forbidden("original")
    banned.update(reserve["ids"])
    # Corrected wording joins the deny-list; only public prompt text is needed.
    new_text={json.loads(line)["messages"][-1]["content"] for line in
              (Path(grader.__file__).parent/"data/inference_inputs.jsonl").read_text(encoding="utf8").splitlines()}
    held=HeldoutIndex(texts|new_text|{question(pool[k]) for k in reserve["ids"]})
    seen=Distinct()
    groups=defaultdict(list)
    drop=Counter()
    candidates=defaultdict(list)
    for row,tr,_,_ in archive_rows(pool,False):
        if not admissible(row,banned,held) or outcome(tr,row["id"])!="failure":
            continue
        try:
            kind,t=classify(engine,row,tr)
        except Skip as e:
            drop[str(e)]+=1
            continue
        candidates[kind].append((row,tr,t))
    def priority(item):
        row,tr,t=item
        return data_digest([42,row["id"]])
    for k,v in candidates.items():
        v.sort(key=priority,reverse=True)
    def take(k):
        while candidates[k]:
            row,tr,t=candidates[k].pop()
            if row["id"] in seen.ids:
                continue
            try:
                x=materialize(engine,parent,row,tr,k,t,False,original)
            except Skip as e:
                drop[str(e)]+=1
                continue
            if seen.add(fingerprint(row)):
                groups[k].append(x)
                return True
        return False
    before={k:len(v) for k,v in candidates.items()}
    for k,n in QUOTAS.items():
        while len(groups[k])<n and take(k):
            pass
        status("checking_real_errors",eligible=before,verified={k:len(v) for k,v in groups.items()},excluded=drop)
    while sum(map(len,groups.values()))<100:
        if not any(take(k) for k in sorted(QUOTAS,key=lambda k:len(groups[k])/QUOTAS[k])):
            raise ValueError("Too few verified real train failures")
    errors=[x for v in groups.values() for x in v]
    # Prefer questions the incumbent actually trained on, then use distinct verified train questions.
    # Keep correct calls and correct stops equally represented at both lengths.
    available={True:[],False:[]}
    for row,tr,_,_ in archive_rows(pool,True):
        if row["id"] not in pool or row["id"] in banned or row["id"] in seen.ids:
            continue
        available[tr["required_calls"]>=7].append((row,tr))
    kept=Counter()
    controls=[]
    for long,rows in available.items():
        rows.sort(key=lambda a:(a[0]["id"] not in original,data_digest([42,a[0]["id"]])))
        prefix="long_" if long else "short_"
        for row,tr in rows:
            k=min((prefix+"continue",prefix+"stop"),key=lambda a:kept[a])
            if kept[k]>=CONTROL[k]:
                break
            if not admissible(row,banned,held) or outcome(tr,row["id"])!="success":
                continue
            if not grade(train_case(row),tr,engine.grade_policy)["passed"]:
                continue
            try:
                x=materialize(engine,parent,row,tr,k,0,True,original)
            except Skip as e:
                drop[str(e)]+=1
                continue
            if seen.add(fingerprint(row)):
                kept[k]+=1
                controls.append(x)
                if len(controls)%10==0:
                    status("checking_retention",controls=len(controls),errors=len(errors),strata=dict(kept))
    require(dict(kept)==CONTROL, "Insufficient clean controls "+str(kept))
    key=lambda x:data_digest([42,x["id"]])
    data=check_data([x for pair in zip(sorted(errors,key=key),sorted(controls,key=key),strict=True) for x in pair])
    dump(dest,data)
    summary=dict(alpha=parent["adapter_sha256"],protocol=VERSION,sha256=digest(dest),contract=digest(RUN/"selection-contract.json"),
        unique_questions=len(data),unique_action_sets=len(seen.actions),heldout_overlap=0,split="train",
        actual_alpha_errors=len(errors),correct_controls=len(controls),original_controls=sum(x["original_alpha_train"] for x in controls),
        error_types=dict(Counter(x["kind"] for x in errors)),control_types=dict(kept),
        validated_counterfactuals=dict(Counter(x["check"]["kind"] for x in data if "audit" in x["check"])),
        available_errors=before,excluded=dict(drop),long_errors=sum(x["long"] for x in errors),
        records=[{k:x[k] for k in ("id","role","kind","pivot","original_alpha_train","n_calls","source_sha256",
                   "trace_sha256","prompt_sha256","violations")} for x in data])
    freeze(sel,summary)
    status("train_batch_verified",**{k:v for k,v in summary.items() if k not in ("records","excluded")})
    return data
