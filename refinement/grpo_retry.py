"""Replay a failed train prefix, branch at one decision, and score the executed continuations."""
import gzip
import hashlib
import json
import sqlite3
import tempfile
import time
import urllib.error
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing, ExitStack
from pathlib import Path

import benchmark1500 as bench
from common import CFG, GRPO_CYCLE, RUN, data_digest, digest
from error_correction import Skip
from error_mining import evaluate, status, unpack
from process_grpo import active_groups
from process_rewards import HP, graph, require, reward
from process_rollout import unpack_sample
from rollout_review import public_note
from sequential_trials import serving_parent
from shared import freeze

PROTOCOL = "train-prefix-retry-v2"
TIERS = (4, 8, 16)
FAULTS = {"wrong_arguments_or_extra", "execution_error", "dependency_order",
          "false_completion", "format", "duplicate"}


def plan_shortfall(case, decision):
    declared, _ = graph(public_note(decision).get("plan"))
    return (Counter(g["name"] for g in case["gold_calls"])
            - Counter(n["tool"] for n in declared.values()))


def locate(case, trace, score):
    """Prefer an uncorrected action over the later stop flag. Never search from a future answer."""
    gold = {g["id"]:g for g in case["gold_calls"]}
    missing = set(trace["missing_gold_ids"])
    need = {gold[k]["name"] for k in missing}
    decisions = trace["decisions"]
    def at(i, reason, fields=()):
        return dict(turn=i, reason=reason, fields=sorted(fields), prompt=decisions[i]["prompt_sha256"])
    if need.intersection(plan_shortfall(case, decisions[0])):
        return at(0, "plan_omission")
    off = set(trace["off_reference_call_ids"])
    earned = set()
    declared, _ = graph(public_note(decisions[0]).get("plan"))
    done = set()
    for i, (d, event) in enumerate(zip(decisions,score["events"],strict=True)):
        faults = FAULTS.intersection(event["components"])
        calls = d.get("parsed_calls") or []
        if d.get("parse_error"):
            return at(i, "invalid_json")
        if "execution_error" in faults and any(c["name"] in need for c in calls):
            return at(i, "execution_error")
        for j,c in enumerate(calls):
            if f"policy_{i}_{j}" not in off or c["name"] not in need:
                continue
            # Match only missing work whose prerequisites were already visible on this turn.
            options = [gold[k]["arguments"] for k in sorted(missing)
                       if gold[k]["name"]==c["name"] and set(gold[k].get("dependencies",[]))<=earned]
            args = c["arguments"]
            if options and isinstance(args,dict):
                diffs = [sorted(k for k in a.keys()|args.keys() if k not in args or k not in a or a[k]!=args[k])
                         for a in options]
                return at(i, "wrong_arguments", min(diffs,key=lambda x:(len(x),x)))
        if "dependency_order" in faults and any(c["name"] in need for c in calls):
            return at(i, "dependency_order")
        update = public_note(d).get("update")
        marked = update.get("done") if isinstance(update,dict) else None
        if isinstance(marked,list) and all(isinstance(x,str) for x in marked):
            if "false_completion" in faults and any(declared.get(x,{}).get("tool") in need
                                                    for x in set(marked)-done):
                return at(i, "false_completion")
            done.update(marked)
        if not calls and missing and trace["stopped"]:
            return at(i, "premature_stop")
        earned.update(event["new"])
    if not missing:
        for i,e in enumerate(score["events"]):
            flags = FAULTS.intersection(e["components"])
            if flags:
                return at(i,sorted(flags)[0])
    raise Skip("No attributable failed decision")


def evidence_point(engine,case,trace,plan,inputs):
    try:
        result = reward(case,trace,engine.grade_policy.__globals__["coverage"],plan)
        point = locate(case,trace,result)
    except (TypeError,KeyError,IndexError,ValueError) as exc:
        raise Skip("Unverified failure turn") from exc
    t = point["turn"]
    # Rebuild from the actor's own history. No reference text appears in the policy input.
    text = engine.prompt_text(engine.TOK,inputs[t])
    ids = engine.TOK.encode(text,add_special_tokens=False)
    if (hashlib.sha256(text.encode()).hexdigest()!=point["prompt"]
            or len(ids)!=trace["decisions"][t]["prompt_tokens"]):
        raise Skip("Prompt mismatch")
    point["token_digest"] = data_digest(ids)
    return point


def verdict(case,result,score,point):
    """Credit a clean repair only after completion. A later failure is not a negative at this turn."""
    t = point["turn"]
    decision,event = result["decisions"][t],score["events"][t]
    if any(d["finish_reason"]!="stop" for d in result["decisions"]) or "context_overflow_no_truncation" in score["flags"]:
        return 0,"budget"
    faults = FAULTS.intersection(event["components"])
    if not t and plan_shortfall(case,decision):
        faults.add("plan_omission")
    if decision.get("parse_error"):
        faults.add("invalid_json")
    if not decision.get("parsed_calls") and event["covered"] < event["required"]:
        faults.add("premature_stop")
    if score["completed"]:
        if faults or any(FAULTS.intersection(e["components"]) for e in score["events"][t+1:]):
            return 0,"recovered_or_ambiguous"
        if event["new"] or (not decision.get("parsed_calls") and event["covered"]==event["required"]):
            return 1,"verified_repair"
        return 0,"no_progress"
    if faults:
        return -1,"+".join(sorted(faults))
    return 0,"later_failure"


def request(ids,seed):
    payload = dict(model="ktl-method-eval",prompt=ids,max_tokens=HP["max_new"],
                   temperature=HP["temperature"],top_p=1.,n=1,seed=seed,logprobs=1,
                   return_token_ids=True,add_special_tokens=False)
    for attempt in range(3):
        try:
            return unpack_sample(bench.query_api("completions",payload),ids)
        except urllib.error.HTTPError as exc:
            raise RuntimeError("Rollout server error "+str(exc.code)+": "+exc.read(500).decode(errors="replace")) from exc
        except (TimeoutError,OSError):
            if attempt==2:
                raise
            time.sleep(2)


def sample(engine,record,sha,seed):
    case,plan,_,trace,point = record
    t,original = point["turn"],trace["decisions"]
    saved = []
    def generate(ids):
        i = len(saved)
        if i<t:
            d = original[i]
            saved.append(None)
            return {k:d[k] for k in ("text","prompt_tokens","completion_tokens","finish_reason")}
        if i==t:
            require(data_digest(ids)==point["token_digest"], "Changed decision prefix")
        response,tokens = request(ids,seed+i-t)
        saved.append(tokens if i==t else None)
        return response
    result = evaluate(engine,case,generate=generate)
    ds = result["decisions"]
    require(len(saved)==len(ds)>t and [d["prompt_sha256"] for d in ds[:t+1]]==
            [d["prompt_sha256"] for d in original[:t+1]] and all(
            ds[i]["text"]==original[i]["text"] for i in range(t)), "Different replayed state")
    score = reward(case,result,engine.grade_policy.__globals__["coverage"],plan)
    sign,why = verdict(case,result,score,point)
    event = score["events"][t]
    # Keep the executed suffix as scoring evidence. Only the pivot's sampled tokens enter the loss.
    return dict(id=case["id"],seed=seed,policy_sha256=sha,turns=[saved[t]],sign=sign,why=why,
                pivot=t,prompt_sha256=point["prompt"],completed=score["completed"],early=score["early"],
                policy=score["policy"],event=event,flags=score["flags"],suffix=len(ds)-t,
                observation_sha256=data_digest([result["actual_calls"],result["execution_errors"]]))


def contrast(draws):
    pos = [d for d in draws if d["sign"]==1]
    neg = [d for d in draws if d["sign"]==-1]
    if not pos or not neg or len(pos)+len(neg)<4:
        return []
    n = min(len(pos),max(2,4-len(neg)))
    return pos[:n]+neg[:4-n]


def group(draws):
    chosen = contrast(draws)
    rows = []
    for d in chosen or draws[:4]:
        sign = d["sign"] if chosen else 0
        # Limit the process component so every failure stays negative after centering.
        process = max(-.10,min(.10,d["event"]["process"])) if sign else 0.
        score = dict(terminal=sign,total=sign+process,events=[dict(process=process)])
        rows.append({**d,"score":score,"deferred":not chosen})
    return rows


def schedule(index,uid_index,attempt):
    # Disjoint streams for each cycle, batch, question and branch. Reserve 32 turns per branch.
    return HP["seed"]+((((GRPO_CYCLE*10+index)*10+uid_index)*16)+attempt)*32


def need(draws):
    if len(draws)>=TIERS[0] and contrast(draws):
        return 0
    return next((n-len(draws) for n in TIERS if len(draws)<n),0)

def collect_retry(engine,records,parent,index,trial,ids):
    """Commit each actual draw. Resume only the outstanding requests for each tier."""
    sha = parent["adapter_sha256"]
    contract = freeze(trial/"sampling.json",dict(protocol=PROTOCOL,tiers=list(TIERS),index=index,
        policy=sha,ids=ids,selection=digest(RUN/"selection.json"),experiment=digest(RUN/"experiment.json"),
        pivots={u:records[u][4] for u in ids}))
    archive = trial/"rollouts.json.gz"
    dbfile = trial/"pending.sqlite"
    if not archive.exists():
        with ExitStack() as stack:
            db = stack.enter_context(closing(sqlite3.connect(dbfile)))
            db.executescript("""CREATE TABLE IF NOT EXISTS paths(seed INTEGER PRIMARY KEY,sha TEXT,record BLOB);
                              CREATE TABLE IF NOT EXISTS binding(sha TEXT PRIMARY KEY);""")
            with db:
                db.execute("INSERT OR IGNORE INTO binding VALUES(?)",(data_digest(contract),))
            require(db.execute("SELECT * FROM binding").fetchall()==[(data_digest(contract),)], "Mixed retry jobs")
            done = {s:unpack(blob,h) for s,h,blob in db.execute("SELECT seed,sha,record FROM paths")}
            pool = None
            by_uid = {u:[] for u in ids}
            for tier in TIERS:
                pending = []
                target = {}
                for j,u in enumerate(ids):
                    if contrast(by_uid[u]):
                        continue
                    target[u] = [schedule(index,j,k) for k in range(tier)]
                    pending.extend((u,s) for s in target[u] if s not in done)
                if pending and pool is None:
                    status("loading_rollout_policy",batch=index,n=len(done),policy=sha)
                    stack.enter_context(serving_parent(parent,index,80,sampled_logprobs=True))
                    pool = stack.enter_context(ThreadPoolExecutor(max_workers=CFG["evaluation_serving"]["workers"]))
                jobs = {pool.submit(sample,engine,records[u],sha,s):(u,s) for u,s in pending}
                total = len(done)+len(jobs)
                for f in as_completed(jobs):
                    u,s = jobs[f]
                    path = f.result()
                    require(path["id"]==u and path["seed"]==s and path["policy_sha256"]==sha,"Misbound retry")
                    blob = gzip.compress(json.dumps(path,separators=(",",":"),allow_nan=False).encode(),compresslevel=2)
                    with db:
                        db.execute("INSERT INTO paths VALUES(?,?,?)",(s,data_digest(path),blob))
                    done[s] = path
                    status("sampling",batch=index,n=len(done),total=total,tier=tier,
                           repairs=sum(d["sign"]==1 for d in done.values()),failures=sum(d["sign"]==-1 for d in done.values()))
                for u,seeds in target.items():
                    by_uid[u]=[done[s] for s in seeds]
                    require(all(d["id"]==u and d["seed"]==s and d["policy_sha256"]==sha
                                and d["pivot"]==records[u][4]["turn"] and data_digest(d["turns"][0]["prompt"])==
                                records[u][4]["token_digest"] for s,d in zip(seeds,by_uid[u],strict=True)),
                            "Retry binding or prefix mismatch")
            require(sum(map(len,by_uid.values()))==len(done),"Unrecognized saved attempts")
            groups = [group(by_uid[u]) for u in ids]
            # Store outcomes even for all-failed questions whose four tied samples receive no gradients.
            audit = {u:[{k:v for k,v in d.items() if k!="turns"} for d in by_uid[u]] for u in ids}
            freeze(trial/"attempts.json",audit)
            with tempfile.NamedTemporaryFile(dir=trial,delete=False) as dest:
                dest.write(gzip.compress(json.dumps(groups,separators=(",",":"),allow_nan=False).encode(),compresslevel=3))
            Path(dest.name).replace(archive)
    from common import read
    audit = read(trial/"attempts.json")
    with gzip.open(archive,"rt",encoding="utf-8") as stream:
        groups = json.load(stream)
    require(len(groups)==len(ids)==len(set(ids))==HP["questions_per_batch"] and set(audit)==set(ids),
            "Incomplete retry batch")
    for j,(u,g) in enumerate(zip(ids,groups,strict=True)):
        draws = audit[u]
        require(len(draws) in TIERS and not need(draws) and all(
                d["id"]==u and d["policy_sha256"]==sha and d["seed"]==schedule(index,j,k)
                and d["prompt_sha256"]==records[u][4]["prompt"] for k,d in enumerate(draws)),
                "Invalid attempt ledger")
        require([{k:v for k,v in r.items() if k!="turns"} for r in g]==group(draws) and all(
            len(r["turns"])==1 and data_digest(r["turns"][0]["prompt"])==records[u][4]["token_digest"] for r in g),
            "Selected actions do not match attempted decisions")
    active = active_groups(groups)
    require(all(d["sign"]*d["turns"][0]["advantage"]>0 for g in active for d in g)
            and len(active)==sum(bool(contrast(a)) for a in audit.values()),"Unsafe relative credit")
    paths = [r for draws in audit.values() for r in draws]
    summary = freeze(trial/"rollout-summary.json",dict(paths=len(paths),groups=len(groups),active=len(active),
        tied=len(groups)-len(active),sha256=digest(archive),attempts_sha256=digest(trial/"attempts.json"),
        deferred=[u for u in ids if not contrast(audit[u])],outcomes=dict(Counter(r["why"] for r in paths)),
        completed=sum(r["completed"] for r in paths),early=sum(r["early"] for r in paths),
        train_decisions=len(active)*4,tiers=dict(Counter(str(len(d)) for d in audit.values()))))
    if dbfile.is_file() and not dbfile.is_symlink():
        dbfile.unlink()
    return summary
