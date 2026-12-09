"""Matched feedback, replay and preference trials. Keep complete per-item comparisons and only winning weights."""
import contextlib
import gzip
import json
import shutil
import struct
import tempfile
from collections import Counter,defaultdict
from copy import deepcopy
from pathlib import Path

import benchmark1500 as bench
from common import CFG, ROOT, RUN, atomic_text, data_digest, digest, read, utc, write
from curriculum import packed
from experiment import command
from feedback100 import fit_prepared, validate_bundle
from machine import cuda_idle, environment
from omission_data import conditional_evidence, source_pool
from omission_review import PROTOCOL
from paired import excess, qualifies, table
from retention import owned_path, seal_adapter
from sequential_data import INITIAL_SHA, LOWER, ORIGINAL, predictions, previous_cycles
from shared import SOURCE, freeze, steps


def notify(area,phase,**fields):
    write(RUN/"control.json",{"updated":utc(),"cycle":int(area.name.split("-")[-1]),"of":10,"stage":phase,**fields})


def artifact(parent):
    return Path(parent["adapter"])/"adapter_model.safetensors"


@contextlib.contextmanager
def serving_parent(parent,cycle,slot,*,sampled_logprobs=False):
    """Make an owned export for an external parent without writing under its historical trial."""
    parent_trial=Path(parent["trial"])
    sha=parent["adapter_sha256"]
    if digest(artifact(parent))!=sha:
        raise ValueError("The requested parent no longer matches its weights")
    trial=RUN/f"round-{cycle:02d}"/"trials"/f"{slot:02d}"
    out=trial/"policy1500"
    out.mkdir(parents=True,exist_ok=True)
    link=trial/"fit"
    if not link.exists():
        link.symlink_to(parent_trial/"fit",target_is_directory=True)
    if link.resolve(strict=True)!=(parent_trial/"fit").resolve(strict=True):
        raise ValueError("Temporary serving directory belongs to another parent")
    job=bench.bind_job(trial,sha)
    if not (job/"verified.json").exists():
        cuda_idle([2])
        argv=[CFG["train_python"],"-B","-u",str(ROOT/"src/benchmark1500.py"),"--export",str(trial),"--sha",sha]
        if command(argv,ROOT/"runtime/policy-export/work",environment(CFG["gpu_uuids"],"policy-export"),out/"export.log").wait():
            raise RuntimeError("Parent export failed: "+str(out/"export.log"))
    if read(job/"verified.json")!=read(job/"owner.json"):
        raise ValueError("Unverified parent export")
    with bench.serving(job,out,**({"sampled_logprobs":True} if sampled_logprobs else {})):
        yield
    if job==bench.job_for(trial) and read(job/"owner.json")["adapter_sha256"]==sha:
        shutil.rmtree(job)


def select_normal(area, parent, feedback_ids, count):
    """Only use train examples the actual stage parent completed, including the final stop."""
    from train_replay import execute,load_engine
    from rollout_review import VERSION as rollout_version
    pool,_=source_pool()
    pool={uid:r for uid,r in pool.items() if uid not in feedback_ids}
    cache=RUN/"normal-rollouts"/parent["adapter_sha256"]
    cache.mkdir(parents=True,exist_ok=True)
    meta=freeze(cache/"binding.json",{"sha":parent["adapter_sha256"],"source":digest(SOURCE/"delivery/train.messages.jsonl"),
               "rollout":rollout_version,"max_new":3072})
    bins=defaultdict(list)
    for uid,row in pool.items():
        work=steps(row)
        n=sum(len(note["tool_calls"]) for _,note in work)
        bins[(bool(conditional_evidence(row)),n>=7,row.get("graph_family",""),len(work)>=5)].append(uid)
    candidates=[]
    for key,ids in bins.items():
        ids.sort(key=lambda u:data_digest(["normal",u]))
        candidates.extend((k/len(ids),data_digest([key,uid]),uid) for k,uid in enumerate(ids))
    order=[uid for _,_,uid in sorted(candidates)]
    def receipt(uid):
        return cache/(data_digest(uid)+".json")
    def good(uid):
        path=receipt(uid)
        if not path.exists():
            return False
        obs=read(path)
        if obs["id"]!=uid or obs["source"]!=data_digest(pool[uid]) or obs["binding"]!=data_digest(meta):
            raise ValueError("Stale training rollout")
        return obs["success"]
    selection=area/"normal-selection.json"
    if selection.is_file():
        chosen=read(selection)
        if len(set(chosen))!=count or not all(uid in pool and good(uid) for uid in chosen):
            raise ValueError("A recorded normal training example lost its parent rollout")
        return {uid:pool[uid] for uid in chosen}
    chosen=[u for u in order if good(u)][:count]
    if len(chosen)<count:
        with serving_parent(parent,int(area.name[-2:]),80),tempfile.TemporaryDirectory(dir=RUN) as tmp:
            engine=load_engine(Path(tmp),save_episode_files=False)
            engine.A.port=bench.PORT
            generate=engine.generate
            for uid in order:
                if receipt(uid).exists():
                    continue
                result=execute(engine,pool[uid],generate)
                ok=bool(result["success"] and not result["premature"] and not result["execution_errors"] and not result["context"]["blocked_turn"])
                freeze(receipt(uid),{"id":uid,"source":data_digest(pool[uid]),"binding":data_digest(meta),"success":ok,"trace":result})
                if ok:
                    chosen.append(uid)
                if len(chosen)>=count:
                    break
    if len(chosen)!=count:
        raise ValueError("Insufficient verified successful train rollouts")
    chosen=freeze(area/"normal-selection.json",chosen)
    return {uid:pool[uid] for uid in chosen}


def finish_bundle(folder,index,tokens,messages,extra):
    d=folder/"data"
    write(d/"train.index.json",index)
    write(d/"READY.json",{"max_length":read(SOURCE/"data/READY.json")["max_length"],"splits":{"train":{
        "n":len(index),"tokens":tokens,"index_sha256":digest(d/"train.index.json"),"tokens_sha256":digest(d/"train.i32")}}})
    ids=[r["id"] for r in index]
    if len(index)!=100 or len(set(ids))!=100:
        raise ValueError("Incomplete or duplicate training data")
    return freeze(folder/"audit.json",{"n":len(ids),"ids_sha256":data_digest(ids),"ready_sha256":digest(d/"READY.json"),
                  "messages_sha256":digest(messages),"supervised_tokens":sum(b-a for r in index for a,b in r["label_spans"]),**extra})


def verified_bundle(folder):
    proof=read(folder/"audit.json")
    ready=read(folder/"data/READY.json")
    meta=ready["splits"]["train"]
    idx=read(folder/"data/train.index.json")
    if (digest(folder/"data/READY.json")!=proof["ready_sha256"] or proof["n"]!=100 or meta["n"]!=100
        or digest(folder/"data/train.index.json")!=meta["index_sha256"] or digest(folder/"data/train.i32")!=meta["tokens_sha256"]
        or proof["ids_sha256"]!=data_digest([r["id"] for r in idx]) or len({r["id"] for r in idx})!=100):
        raise ValueError("Training bundle failed its manifest check")
    if "pairs_sha256" in proof and digest(folder/"pairs.jsonl")!=proof["pairs_sha256"]:
        raise ValueError("Preference pairs changed")
    return proof


def feedback_order(records):
    groups=defaultdict(list)
    for r in records:
        groups[r["kind"],r["target"]["n"]>=7].append(r["id"])
    ordered=[]
    for key,ids in groups.items():
        ids.sort(key=lambda u:data_digest(["mix",u]))
        ordered.extend(((i+0.5)/len(ids),data_digest([key,uid]),uid) for i,uid in enumerate(ids))
    return [u for _,_,u in sorted(ordered)]


def mixed_bundle(area,base,nfeedback,normals):
    if nfeedback==100:
        return base
    dest=area/"batches"/f"mix-{nfeedback:03d}"
    if dest.exists():
        verified_bundle(dest)
        return dest
    from units import encoder,load_tokenizer
    enc=encoder();tok=load_tokenizer()
    idx=read(base/"data/train.index.json")
    selected=set(feedback_order(idx)[:nfeedback])
    normal_ids=list(normals)[:100-nfeedback]
    if selected & set(normal_ids):
        raise ValueError("An original is used twice in the mixed batch")
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        folder=Path(tmp)/"ready"
        d=folder/"data";d.mkdir(parents=True)
        entries=[];offset=0
        with (base/"data/train.i32").open("rb") as src,(base/"train.messages.jsonl").open("rb") as msgs, (d/"train.i32").open("wb") as tx,(folder/"train.messages.jsonl").open("wb") as out:
            for r,line in zip(idx,msgs,strict=True):
                if r["id"] not in selected:continue
                src.seek(r["offset"]*4);v=src.read(r["length"]*4)
                if len(v)!=r["length"]*4 or json.loads(line)["id"]!=r["id"]:
                    raise ValueError("Feedback message/index mismatch")
                entries.append({**r,"offset":offset});offset+=r["length"];tx.write(v);out.write(line)
            for uid in normal_ids:
                row=normals[uid]
                ids,spans,bad,_=enc(tok,row)
                if not spans or bad or row["masked_assistant_indices"]:
                    raise ValueError("Unverified normal training supervision")
                entries.append({"id":uid,"offset":offset,"length":len(ids),"kind":"normal","label_spans":spans,"feedback_spans":[]})
                offset+=len(ids);tx.write(struct.pack(f"<{len(ids)}i",*ids));out.write((packed(row)+"\n").encode())
        finish_bundle(folder,entries,offset,folder/"train.messages.jsonl",{"feedback":nfeedback,"normal":len(normal_ids)})
        folder.rename(dest)
    return dest


def pair_text(row,meta,terminal,first_call=False):
    """A premature stop leaves a proven target unqueried; the alternative to a valid stop repeats a completed call."""
    work=steps(row);messages=row["messages"]
    if terminal:
        ix,note=work[-1]
        previous=next(n for _,n in reversed(work[:-1]) if n["tool_calls"])
        if note["tool_calls"] or note["update"]["remaining"]:raise ValueError("Invalid positive stop")
        neg=deepcopy(note)
        neg["tool_calls"]=[previous["tool_calls"][0]]
        neg["update"]["execute"]=[previous["update"]["execute"][0]]
        kind="repeat_after_completion"
    else:
        rid=meta["target"]["rid"]
        if first_call:
            ix,note=next((i,n) for i,n in work if n["tool_calls"])
            rid=note["update"]["execute"][0]
        else:
            ix,note=next((i,n) for i,n in work if rid in n["update"]["execute"])
        if rid not in note["update"]["remaining"] or not note["tool_calls"]:raise ValueError("No missing target at the selected state")
        neg=deepcopy(note)
        neg["tool_calls"]=[]
        neg["update"]["done"]=list(dict.fromkeys(note["update"]["done"]+note["update"]["remaining"]))
        neg["update"]["remaining"]=[];neg["update"]["execute"]=[]
        kind="premature_stop_with_uncovered_target"
    return ix,messages[ix]["content"],packed(neg),kind


def check_counterfactual(engine,row,ix,negative,terminal):
    from train_replay import train_case
    case=train_case(row)
    replies=[m["content"] for m in row["messages"][:ix] if m["role"]=="assistant"]+[negative]
    if terminal:
        replies.append(row["messages"][ix]["content"])
    it=iter(replies)
    def answer(ids):
        text=next(it)
        return {"text":text,"finish_reason":"stop","prompt_tokens":len(ids),
                "completion_tokens":len(engine.TOK.encode(text,add_special_tokens=False))}
    engine.prepare_messages=lambda history,tools:[case["messages"][0],*history]
    engine.generate=answer
    raw=engine.evaluate(case)
    verified=bool(raw["policy_success"] and excess(case,raw)>0) if terminal else bool(raw["premature_finish"] and raw["missing_gold_ids"])
    return verified and raw["stopped"] and not raw["execution_errors"]


def preference_bundle(area,base):
    dest=area/"batches"/"decisions"
    if dest.exists():
        verified_bundle(dest)
        return dest
    from train_replay import load_engine
    idx=read(base/"data/train.index.json")
    order=feedback_order(idx)
    terminal_ids=set(order[::2])
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        engine=load_engine(Path(tmp)/"replay",save_episode_files=False)
        tok=engine.TOK
        folder=Path(tmp)/"ready";d=folder/"data";d.mkdir(parents=True)
        entries=[];offset=0
        with (base/"train.messages.jsonl").open(encoding="utf8") as src,(folder/"pairs.jsonl").open("w",encoding="utf8") as pairs,(d/"train.i32").open("wb") as tx:
            for rec,row in zip(idx,map(json.loads,src),strict=True):
                if row["id"]!=rec["id"]:raise ValueError("Unbound decision source")
                ix,chosen,negative,kind=pair_text(row,rec,row["id"] in terminal_ids)
                terminal=row["id"] in terminal_ids
                if not check_counterfactual(engine,row,ix,negative,terminal):
                    if terminal:raise ValueError("Completed-state extra call failed its replay")
                    ix,chosen,negative,kind=pair_text(row,rec,False,first_call=True)
                    if not check_counterfactual(engine,row,ix,negative,False):
                        raise ValueError("Unproven negative action in a decision pair")
                history=row["messages"][:ix]
                def encode(messages,prompt):
                    text=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=prompt,enable_thinking=False)
                    return tok.encode(text,add_special_tokens=False)
                prefix=encode(history,True)
                tails=[]
                for content in (chosen,negative):
                    full=encode([*history,{"role":"assistant","content":content}],False)
                    if full[:len(prefix)]!=prefix or len(full)>32768 or len(full)-len(prefix)>3072:
                        raise ValueError("Decision completion is not aligned with its visible prompt")
                    tails.append(full[len(prefix):])
                if not all(tails) or tails[0]==tails[1]:raise ValueError("Indistinguishable preference pair")
                value={"id":row["id"],"prefix":prefix,"chosen":tails[0],"rejected":tails[1],"kind":kind,
                       "source_sha256":data_digest(row),"turn":ix,"chosen_text":chosen,"rejected_text":negative}
                pairs.write(packed(value)+"\n")
                ids=prefix+tails[0];span=[len(prefix),len(ids)]
                entries.append({"id":row["id"],"offset":offset,"length":len(ids),"label_spans":[span],"feedback_spans":[span]})
                offset+=len(ids);tx.write(struct.pack(f"<{len(ids)}i",*ids))
        finish_bundle(folder,entries,offset,folder/"pairs.jsonl",{"pairs_sha256":digest(folder/"pairs.jsonl"),
                      "supported_by_replayed_mcp":100,"premature_stop":50,"repeat_after_completion":50})
        folder.rename(dest)
    return dest


def compact(model):
    """Signed per-question results, with the historical 168-case stratum checked before comparison."""
    from omission_review import initial_coverage
    from curriculum import archive
    from qa_panel import stream
    path=Path(model["trial"])/"policy1500"
    sha=model["adapter_sha256"]
    ledger=path/"episodes.jsonl.gz"
    summary=read(path/"summary.json")
    if summary["adapter_sha256"]!=sha or digest(ledger)!=summary["predictions_sha256"]:
        raise ValueError("Invalid model evaluation signature")
    dest=RUN/"scores"/(sha+"-"+summary["predictions_sha256"][:12]+".jsonl.gz")
    if not dest.exists():
        indexed=predictions(model["trial"])
        fixed=read(ORIGINAL/"design.json")
        long=set(fixed["long_ids"])
        output=[]
        for c in bench.cases():
            uid=c["id"];r=indexed[uid];covered=initial_coverage(c,r)
            required={g["id"] for g in c["gold_calls"]}-covered
            if (sorted(covered)!=fixed["initial_coverage"][uid] or (len(required)>=7)!=(uid in long)
                    or not set(r["missing_gold_ids"])<=required):
                raise ValueError("Required work differs for matched evaluation")
            output.append({"id":uid,"group":bench.group(c),"ok":bool(r["policy_success"]),"early":r["premature_finish"],
                           "extra":excess(c,r),"long":uid in long,"missing":len(r["missing_gold_ids"])})
        if len(output)!=1500 or len(long)!=168:raise ValueError("Invalid fixed denominator")
        archive(dest,output)
        freeze(dest.with_suffix(".signature.json"),{"sha256":digest(dest),"predictions":summary["predictions_sha256"]})
    if read(dest.with_suffix(".signature.json"))!={"sha256":digest(dest),"predictions":summary["predictions_sha256"]}:
        raise ValueError("Compact score ledger mismatch")
    return {x["id"]:x for x in stream(dest)}


def compare(parent,new):
    before=compact(parent);after=compact(new)
    if before.keys()!=after.keys() or len(before)!=1500:
        raise ValueError("Unmatched question IDs")
    def values(rows):
        return {u:(r["group"],r["ok"],r["early"],r["extra"]) for u,r in rows.items()}
    left,right=values(before),values(after)
    groups={"all1500":table(left,right,left),"practical500":table(left,right,[u for u,r in before.items() if r["group"]!="generated"])}
    total=groups["all1500"];practical=groups["practical500"]
    def misses(rows):
        long=[v for v in rows.values() if v["long"]]
        if len(long)!=168:raise ValueError("Wrong long-case denominator")
        return sum(v["missing"]>0 for v in long)
    old_missing,new_missing=misses(before),misses(after)
    metrics={"correct":sum(v["ok"] for v in after.values()),"net":total["net"],"fixed":total["fixed"],"regressed":total["regressed"],
             "early":total["early"][1],"practical_net":practical["net"],"delta_early":total["early"][1]-total["early"][0],
             "long_omitted":new_missing,"delta_long":new_missing-old_missing,
             "delta_extra":total["post_complete_cases"][1]-total["post_complete_cases"][0],
             "eligible":qualifies(groups) and new_missing<old_missing}
    return metrics,groups


def configurations(method,prior_lr,cycle):
    family,option=method["family"],method["option"]
    first_seed=44 if cycle==10 else 42
    def arm(objective,lr,seed,feedback=100,beta=None):
        return {"method":objective,"lr":lr,"seed":seed,"feedback":feedback,"beta":beta,"epochs":1,"n":100}
    if family=="feedback_lr":
        high,low=[(1e-5,2e-6),(2e-6,1e-6),(4e-6,2e-6)][option]
        return [arm("weighted",high,first_seed),arm("weighted",low,first_seed),arm("weighted",low,43)]
    if family=="normal_mix":
        ratios=[(100,75,50),(90,65,50),(100,85,65)][option]
        return [arm("weighted",prior_lr,first_seed,n) for n in ratios]
    beta=(0.1,0.05,0.2)[option]
    return [arm("chosen",prior_lr,first_seed),arm("dpo",prior_lr,first_seed,beta=beta),arm("dpo",prior_lr,43,beta=beta)]


def comparison_key(arm):
    return {k:v for k,v in arm.items() if k!="seed"}


def confirmed(attempt,history):
    for peer in history:
        if ("net" not in peer or peer["parent"]!=attempt["parent"] or peer["net"]<=0 or peer["delta_long"]>=0
                or comparison_key(peer["config"])!=comparison_key(attempt["config"])):
            continue
        if peer["config"]["seed"]!=attempt["config"]["seed"]:
            return True
        left,right=peer.get("source_membership"),attempt.get("source_membership")
        if left and right and left!=right:
            groups=[read(RUN/"registered-cohorts"/(key+".json")) for key in (left,right)]
            if not all(data_digest(g)==key for g,key in zip(groups,(left,right),strict=True)):
                raise ValueError("Training membership changed")
            if set(groups[0]).isdisjoint(groups[1]):
                return True
    return False


def unique_key(arm,proof,parent):
    return data_digest({"arm":arm,"data":proof["ready_sha256"],"pairs":proof.get("pairs_sha256"),
            "parent":parent["adapter_sha256"],"scorer":bench.PROTOCOL,"eval_cases":bench.CASE_SHA,
            "trainer":digest(ROOT/"src/sequential_fit.py"),"driver":digest(ROOT/"refinement/feedback100.py"),
            "loss":digest(ROOT/"src/feedback_trainer.py"),"image":CFG["docker_image"]})


def run_trial(area,slot,arm,folder,parent):
    from time import sleep
    proof=verified_bundle(folder)
    key=unique_key(arm,proof,parent)
    trial=area/"trials"/f"{slot:02d}"
    trial.mkdir(parents=True,exist_ok=True)
    ids=sorted(v["id"] for v in read(folder/"data/train.index.json"))
    membership=data_digest(ids)
    freeze(RUN/"registered-cohorts"/(membership+".json"),ids)
    record={"key":key,"slot":slot,"config":arm,"parent":parent["adapter_sha256"],"data":proof["ready_sha256"]}
    # Older in-flight trials already have an immutable condition record. A different
    # seed can still confirm them; a new same-seed source requires an explicit ID check.
    if not (trial/"condition.json").exists() or "source_membership" in read(trial/"condition.json"):
        record["source_membership"]=membership
    freeze(trial/"condition.json",record)
    cache=RUN/"registered-trials"/(key+".json")
    if cache.exists():
        saved=read(cache)
        previous=read(Path(saved["model"]["trial"])/"scored.json")
        if saved!=previous or saved["key"]!=key:
            raise ValueError("Previous trial does not match its registered condition")
        return {**saved,"slot":slot,"reused":True}
    if (trial/"unmeasured.json").exists():
        return read(trial/"unmeasured.json")
    hp={"learning_rate":arm["lr"],"epochs":arm["epochs"],"train_examples":100}
    for attempt in range(2):
        try:
            notify(area,"training",slot=slot,config=arm)
            _,sha=fit_prepared(trial,hp,folder,proof,parent,Path(parent["trial"]),"sequential_feedback_v1",
                     training_seed=arm["seed"],method=arm["method"],beta=arm["beta"])
            model={"trial":str(trial),"adapter":str(trial/"fit/final_adapter"),"adapter_sha256":sha}
            notify(area,"evaluating_1500",slot=slot,sha=sha,config=arm)
            result=bench.validate(trial,sha,command)
            comparison,groups=compare(parent,model)
            if comparison["correct"]!=result["correct"]:
                raise ValueError("Frozen and replayed accuracy disagree")
            freeze(trial/"paired.json",groups)
            scored=freeze(trial/"scored.json",{**record,"model":model,**comparison})
            freeze(cache,scored)
            return scored
        except (RuntimeError,TimeoutError,OSError) as exc:
            logfile=trial/"fit/train.log"
            tail=""
            if logfile.exists():
                with logfile.open("rb") as logs:
                    logs.seek(max(0,logfile.stat().st_size-10000))
                    tail=logs.read().decode(errors="replace")
            oom="out of memory" in tail.lower() or "OutOfMemoryError" in tail
            if arm["method"]=="dpo" and oom:
                return freeze(trial/"unmeasured.json",{**record,"failed":"DPO_OOM_on_single_GPU","error":str(exc)})
            if attempt==1:
                return freeze(trial/"unmeasured.json",{**record,"failed":type(exc).__name__,"error":str(exc)})
            write(trial/"retry.json",{"error":str(exc),"utc":utc(),"reuses_verified_outputs":True})
            sleep(5)


def run_round(area,parent,folder,cycle):
    # Start each round in a fresh interpreter. Imported tokenizers and replay backends must
    # not retain another round's mutable state or model service.
    freeze(area/"round-input.json",{"cycle":cycle,"parent":parent,"folder":str(folder)})
    args=[CFG["teacher_python"],"-B","-u",str(Path(__file__).resolve()),"--round",str(cycle)]
    if command(args,ROOT,environment(CFG["gpu_uuids"],"round-worker"),area/"worker.log").wait():
        raise RuntimeError("Sequential round worker failed: "+str(area/"worker.log"))


def worker_round(area,parent,folder,cycle):
    previous=previous_cycles(cycle)
    lr=previous[-1]["next_lr"] if previous else 2e-6
    method=read(area/"method.json")
    arms=configurations(method,lr,cycle)
    freeze(area/"arms.json",arms)
    past=[a for d in previous for a in d["attempts"]]
    batches={}
    if method["family"]=="normal_mix":
        notify(area,"checking_parent_on_normal_train_examples")
        ids={v["id"] for v in read(folder/"data/train.index.json")}
        normals=select_normal(area,parent,ids,100-min(a["feedback"] for a in arms))
        for arm in arms:
            n=arm["feedback"];batches[n]=mixed_bundle(area,folder,n,normals)
    elif method["family"]=="decision_pair":
        notify(area,"checking_preference_pairs")
        batches[100]=preference_bundle(area,folder)
    else:
        batches[100]=folder
    results=[run_trial(area,i,a,batches[a["feedback"]],parent) for i,a in enumerate(arms,1)]
    ranked=sorted((r for r in results if "net" in r),key=lambda r:(-r["net"],r["long_omitted"],r["early"],r["slot"]))
    def publishable(r):
        return r["eligible"] and artifact(r["model"]).is_file() and confirmed(r,[*past,*results])
    winners=[r for r in ranked if publishable(r)]
    if len(winners)>1 and all(winners[0][k]==winners[1][k] for k in ("net","long_omitted","early")):
        winners=[]
    winner=winners[0] if winners else None
    next_parent=winner["model"] if winner else parent
    peer=next((r["model"] for r in sorted(ranked,key=lambda r:(-r["regressed"],r["slot"]))
               if r["model"]["adapter_sha256"]!=next_parent["adapter_sha256"]),None)
    summary=[{k:v for k,v in r.items() if k!="model"} for r in results]
    freeze(area/"decision.json",{"cycle":cycle,"parent":parent,"retained":next_parent,"review_peer":peer,
        "family":method["family"],"option":method["option"],"focus":method["focus"],"reason":method["reason"],
        "next_lr":winner["config"]["lr"] if winner else lr,"promoted":bool(winner),"attempts":summary})


def update_register(cycle):
    history=previous_cycles(cycle+1)
    all_attempts=[{**a,"cycle":d["cycle"],"family":d["family"],"focus":d["focus"]} for d in history for a in d["attempts"]]
    atomic_text(RUN/"attempts.jsonl","".join(packed(r)+"\n" for r in all_attempts))
    write(RUN/"history.json",{"rounds_complete":cycle,"rounds_planned":10,"attempts":len(all_attempts),
        "measured":sum("net" in a for a in all_attempts),"unique_measured":len({a["key"] for a in all_attempts if "net" in a}),
        "retained_alpha":history[-1]["retained"],"latest_method":history[-1]["family"]})


def cleanup_round(area,retained):
    """Only delete verified, run-owned trial weights. Keep prompts, receipts, scores and replay source IDs."""
    for decision in sorted(RUN.glob("round-*/decision.json")):
        for scored in sorted(decision.parent.glob("trials/0[123]/scored.json")):
            rec=read(scored);model=rec["model"]
            if model["adapter_sha256"] in (INITIAL_SHA,retained["adapter_sha256"]):continue
            folder=owned_path(RUN,scored.parent/"fit/final_adapter")
            if not folder.exists():continue
            if str(folder)!=model["adapter"] or read(scored.parent/"fit/adapter-manifest.json")!=seal_adapter(folder):
                raise ValueError("Refusing to retire unverified candidate weights")
            freeze(scored.parent/"retired.json",{"sha":model["adapter_sha256"],"score_sha256":digest(scored)})
            shutil.rmtree(folder)
    # Keep approvals, original IDs, loss masks, and data hashes. Raw teacher text survives in the signed approval ledger.
    for folder in [area/"cohort/feedback100",*sorted((area/"batches").glob("*"))]:
        if not (folder/"audit.json").is_file() or (folder/"compacted.json").exists():continue
        receipt=folder/"compaction-manifest.json"
        if receipt.is_file():
            saved=read(receipt)
        else:
            proof=verified_bundle(folder)
            names=["data/train.i32","train.messages.jsonl","pairs.jsonl"]
            existing={n:digest(owned_path(RUN,folder/n)) for n in names if (folder/n).is_file()}
            saved=freeze(receipt,{"files":existing,"audit":data_digest(proof)})
        if saved["audit"]!=data_digest(read(folder/"audit.json")):raise ValueError("Changed compaction audit")
        for n,checksum in saved["files"].items():
            if n not in {"data/train.i32","train.messages.jsonl","pairs.jsonl"}:raise ValueError("Unknown token artifact")
            path=owned_path(RUN,folder/n)
            if path.exists():
                if digest(path)!=checksum:raise ValueError("Refusing to retire unbound data")
                path.unlink()
        freeze(folder/"compacted.json",{"audit":saved["audit"]})


def matched_panel(panel,long_ids,baseline,candidate):
    """같은 1,500개 ID와 고정된 장문항 168개만 집계한다. 각 하위 집합의 분모도 고정한다."""
    groups={c["id"]:bench.group(c) for c in panel}
    if (len(panel)!=1500 or Counter(groups.values())!=bench.GROUPS or
            len(long_ids)!=168 or not long_ids<=groups.keys()):
        raise ValueError("Invalid 1,500-case manifest")
    def values(rows):
        if rows.keys()!=groups.keys() or any(row["group"]!=groups[k] or row["long"]!=(k in long_ids)
                                            for k,row in rows.items()):
            raise ValueError("Mismatched 1,500-case ledger")
        return {k:(v["group"],v["ok"],v["early"],v["extra"]) for k,v in rows.items()}
    before,after=values(baseline),values(candidate)
    subsets={"all1500":list(groups),"practical500":[k for k,g in groups.items() if g!="generated"],
             "long168":sorted(long_ids),"short1332":[k for k in groups if k not in long_ids]}
    for group in bench.GROUPS:
        subsets[group]=[k for k,g in groups.items() if g==group]
    for track in ("end_to_end","continuation"):
        subsets[track]=[c["id"] for c in panel if c["track"]==track]
    if (len(subsets["end_to_end"]),len(subsets["continuation"]))!=(300,100):
        raise ValueError("Practical lookup split changed")
    report={}
    for name,ids in subsets.items():
        t=table(before,after,ids)
        report[name]={"n":len(ids),"correct":[t["both_correct"]+t["regressed"],t["both_correct"]+t["fixed"]],
                      "fixed":t["fixed"],"regressed":t["regressed"],"net":t["net"],"early":t["early"],
                      "missing":[sum(m[k]["missing"]>0 for k in ids) for m in (baseline,candidate)],
                      "post_complete_cases":t["post_complete_cases"],"exact_mcnemar_p":t["exact_mcnemar_p"]}
    return report


def final_comparison(start,parent):
    """다시 추론하지 않고 기존 평가 기록으로만 비교한다. 최고 점수와 실제 승격은 구분한다."""
    history=read(RUN/"history.json")
    panel=bench.cases()
    long_ids=set(read(ORIGINAL/"design.json")["long_ids"])
    if start["adapter_sha256"]!=INITIAL_SHA or history["retained_alpha"]!=parent:
        raise ValueError("Unexpected campaign lineage")
    baseline=compact(start)
    measured=[]
    for line in (RUN/"attempts.jsonl").read_text(encoding="utf-8").splitlines():
        row=json.loads(line)
        if "net" not in row:
            continue
        rec=read(RUN/"registered-trials"/(row["key"]+".json"))
        if any(row[k]!=rec[k] for k in ("key","parent","correct","config","data")):
            raise ValueError("Changed trial record")
        groups=matched_panel(panel,long_ids,baseline,compact(rec["model"]))
        if groups["all1500"]["correct"][1]!=row["correct"]:
            raise ValueError("Trial score disagrees with signed predictions")
        measured.append({"cycle":row["cycle"],"slot":row["slot"],"family":row["family"],"config":row["config"],
                         "adapter":rec["model"]["adapter_sha256"],"vs_start":groups})
    if len(measured)!=history["measured"]:
        raise ValueError("Incomplete score history")
    retained=baseline if start["adapter_sha256"]==parent["adapter_sha256"] else compact(parent)
    groups=matched_panel(panel,long_ids,baseline,retained)
    return {"rounds":10,"planned_conditions":30,"measured_conditions":len(measured),
            "unmeasured_conditions":30-len(measured),"unique_measured":history["unique_measured"],
            "evaluation":"development_1500_only","cases_sha256":bench.CASE_SHA,"external_cases":0,
            "start":{"adapter":start["adapter_sha256"],"n":1500,"correct":groups["all1500"]["correct"][0]},
            "development_champion":{"adapter":parent["adapter_sha256"],"n":1500,"correct":groups["all1500"]["correct"][1]},
            "paired_final":groups,"trials":measured,"recommended_adapter":parent,"service_deployment":False}


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--round",required=True,type=int,choices=range(1,11))
    cycle=parser.parse_args().round
    area=RUN/f"round-{cycle:02d}"
    spec=read(area/"round-input.json")
    if spec["cycle"]!=cycle or Path(spec["folder"])!=area/"cohort/feedback100":
        raise ValueError("Mismatched round specification")
    worker_round(area,spec["parent"],Path(spec["folder"]),cycle)
