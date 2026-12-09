"""Reverify real train mistakes, adjacent stop states and clean alpha anchors offline."""
import gzip
import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

from common import ROOT, RUN, data_digest, digest, read
from decision_rewards import LIMIT, VERSION, claims, token_fields
from error_correction import Skip, replay
from error_mining import eligible, unpack, status
from grpo_mining import admissible, Distinct, fingerprint, outcome
from grpo_retry import locate
from omission_data import conditional_evidence
from process_rewards import HP, reward, require
from process_rollout import RECOVERY
from qa_panel import HeldoutIndex, forbidden
from data import question
from rollout_review import public_note
from shared import freeze, steps
from train_replay import train_case

PRIOR = ROOT/"runs/alpha-grpo-retry-10"
TYPES = ("premature_stop","false_completion")


def packed(obj):
    return json.dumps(obj,ensure_ascii=False,separators=(",",":"),allow_nan=False)


def dump(path,obj):
    tmp = path.with_suffix(".part")
    tmp.write_bytes(gzip.compress(packed(obj).encode(),compresslevel=3,mtime=0))
    tmp.replace(path)


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def db_read(path):
    require(path.is_file() and all(not Path(str(path)+s).exists() for s in ("-wal","-journal")),
            "Expected closed mining archive")
    return closing(sqlite3.connect(path.as_uri()+"?mode=ro&immutable=1",uri=True))


def failures(parent, *, downstream=False):
    """Prior outcomes may identify a state; no stale rollout probability is reused."""
    for cycle in range(1,6):
        base = PRIOR/f"grpo-cycle-{cycle:02d}"
        choice = read(base/"selection.json")
        require(choice["reviewed_parent"]==parent["adapter_sha256"] and
                read(base/"experiment.json")["parent"]==parent, "Different source model")
        if (base/"sealed.json").exists():
            require(read(base/"sealed.json")["selection_sha256"]==digest(base/"selection.json"), "Changed selection")
        else:
            require(read(base/"round-01/trials/01/sampling.json")["selection"]==digest(base/"selection.json"),
                    "No sampling receipt")
        with db_read(base/"mining.sqlite") as db:
            for uid in choice["ids"]:
                point = choice["pivots"][uid]
                if (point["reason"] not in TYPES if not downstream else point["reason"]!="wrong_arguments"):
                    continue
                blob,sha = db.execute("SELECT payload,sha FROM attempts WHERE uid=?",(uid,)).fetchone()
                expr = unpack(blob,sha)
                row,trace = expr["row"],expr["trace"]
                require(data_digest(trace)==choice["trace_sha256"][uid] and
                        data_digest(row)==choice["source_sha256"][uid], "History changed")
                if downstream:
                    # The original first-failure label hid later false done claims.
                    # Require BOTH the observed unsupported claim AND a missing task
                    # of that tool type, never just an incorrect argument.
                    case = train_case(row)
                    missing = {g["name"] for g in case["gold_calls"] if g["id"] in trace["missing_gold_ids"]}
                    plan = {v["id"]:v["tool"] for v in public_note(trace["decisions"][0]).get("plan",[])}
                    turns = [t for t,bad in enumerate(claims(case,trace)) if t>point["turn"] and
                             any(plan.get(k) in missing for k in bad)]
                    if not turns:
                        continue
                    point = {**point,"later_done":turns[0]}
                yield row,trace,point,base.name


def archive_rows(pool,success):
    """Alpha's immutable *train* rollouts; never touch evaluation predictions here."""
    with db_read(RECOVERY/"mining.sqlite") as db:
        for uid,raw,ref,blob,sha in db.execute(
            "SELECT uid,raw,reference,trace,sha FROM sources JOIN episodes USING(uid) WHERE success=? ORDER BY seq",
            (int(success),)):
            if raw is None and uid not in pool:
                continue
            row = unpack(raw,ref) if raw else pool[uid]
            require(row["id"]==uid and data_digest(row)==ref, "Unbound archived question")
            yield row,unpack(blob,sha),None,"alpha_train_archive"


def tokens(engine,visible,decision):
    text = engine.prompt_text(engine.TOK,visible)
    ids = engine.TOK.encode(text,add_special_tokens=False)
    require(hashlib.sha256(text.encode()).hexdigest()==decision["prompt_sha256"]
            and len(ids)==decision["prompt_tokens"] and len(ids)+HP["max_new"]<=HP["context"],"Changed prefix")
    return ids


def branch(tok,prompt,positive,negative,kind):
    """Two admissible token alternatives only. Never optimize a fabricated tool call or its arguments."""
    yes,no = [tok.encode(s,add_special_tokens=False) for s in (positive,negative)]
    k = next((i for i,(a,b) in enumerate(zip(yes,no)) if a!=b),None)
    require(k is not None and len(prompt)+k<HP["context"] and yes[k]!=no[k],"Unusable branch")
    return dict(prompt=prompt+yes[:k],options=[yes[k],no[k]],kind=kind,boundary=k)


def switch(tok,prompt,decision,can_stop):
    text = decision["text"]
    note = public_note(decision)
    # If the model already named a next task, focus on issuing the call. Otherwise
    # focus on the earlier execute decision. No future tool argument is supplied.
    if note["update"]["execute"] or can_stop:
        key = '"tool_calls"'
        base = text[:text.rindex(key)]+key+":"
        cont,stop = base+'[{"name":',base+'[]}'
    else:
        key = '"execute"'
        base = text[:text.index(key)]+key+":"
        cont,stop = base+'["',base+'[],"evidence":'
    return branch(tok,prompt,stop if can_stop else cont,cont if can_stop else stop,
                  "stop" if can_stop else ("issue_call" if key=='"tool_calls"' else "execute"))


def done_switch(tok,prompt,decision,unsupported):
    done = public_note(decision)["update"]["done"]
    revised = [k for k in done if k not in unsupported]
    require(len(revised)<len(done),"No disproven done ID")
    text = decision["text"]
    base = text[:text.index('"done"')]+'"done":'
    options = [base+packed(v)+',"remaining":' for v in (revised,done)]
    return branch(tok,prompt,*options,"unsupported_done")


def verify(engine,row,tr,alpha,success):
    uid = row["id"]
    require(tr["id"]==uid and tr["parent_sha256"]==alpha["adapter_sha256"]
            and tr["row_sha256"]==data_digest(row),"Wrong train provenance")
    if outcome(tr,uid)!=("success" if success else "failure"):
        raise Skip("budget_or_status")
    case = train_case(row)
    work = steps(row)
    plan = work[0][1]["plan"]
    if case["reference_without_call"]:
        allowed = conditional_evidence(row)
        if not allowed or {x[0] for x in allowed}!=set(case["reference_without_call"]):
            raise Skip("waiver")
    real,h = replay(engine,case,[d["text"] for d in tr["decisions"]])
    require(all(real[k]==tr[k] for k in ("policy_success","actual_calls","missing_gold_ids","execution_errors",
            "premature_finish","flags")) and [d["prompt_sha256"] for d in real["decisions"]]==
            [d["prompt_sha256"] for d in tr["decisions"]],"Alpha rollout did not replay")
    cover = engine.grade_policy.__globals__["coverage"]
    scored = reward(case,real,cover,plan)
    if success:
        if (not real["strict_execution_success"] or real["off_reference_call_ids"] or not scored["completed"]
                or any(claims(case,real)) or any(e["components"].get("format") or
                e["components"].get("duplicate") or e["components"].get("false_completion") for e in scored["events"])):
            raise Skip("not_clean")
        return case,plan,scored,h,None,None
    gold,hgold = replay(engine,case,[row["messages"][i]["content"] for i,_ in work])
    grade = reward(case,gold,cover,plan)
    if not gold["strict_execution_success"] or not grade["completed"]:
        raise Skip("unreachable")
    return case,plan,scored,h,gold,hgold


def correction(engine,row,tr,parent,point,origin):
    case,plan,score,h,gold,hgold = verify(engine,row,tr,parent,False)
    actual = locate(case,tr,score)
    if point:
        require(all(actual[k]==point[k] for k in ("turn","reason","prompt")), "Alpha error attribution changed")
    later = point.get("later_done") if point else None
    typ,t = ("false_completion",later) if later is not None else (actual["reason"],actual["turn"])
    if typ not in TYPES or not tr["missing_gold_ids"]:
        raise Skip("other_cause")
    d = tr["decisions"][t]
    prefix = tokens(engine,h[t],d)
    if point and later is None:
        require(data_digest(prefix)==point["token_digest"],"Altered actor prompt")
    bad = claims(case,tr)[t]
    declared = {v["id"]:v["tool"] for v in public_note(tr["decisions"][0]).get("plan",[])}
    missing_tools = {g["name"] for g in case["gold_calls"] if g["id"] in tr["missing_gold_ids"]}
    bad = [k for k in bad if declared.get(k) in missing_tools]
    prior_earned = set().union(*(set(e["new"]) for e in score["events"][:t]))
    if not any(g["id"] not in prior_earned and set(g.get("dependencies",[]))<=prior_earned for g in case["gold_calls"]):
        raise Skip("no_ready_work")
    if typ=="premature_stop":
        if d["parsed_calls"]!=[] or not public_note(d)["update"]["remaining"]:
            raise Skip("ambiguous_stop")
        check = switch(engine.TOK,prefix,d,False)
    else:
        if not bad:
            raise Skip("unconfirmed_done")
        check = done_switch(engine.TOK,prefix,d,bad)
    # A bad request may have caused the later unsupported completion. Sample at the
    # earliest such request; check the completion separately on its actual prefix.
    earlier = []
    if typ=="false_completion":
        for i,prior in enumerate(tr["decisions"][:t]):
            u = public_note(prior).get("update",{})
            if set(u.get("execute",[])) & set(bad) and set(score["events"][i]["components"]) & {
                    "wrong_arguments_or_extra","dependency_order","execution_error","duplicate"}:
                earlier.append(i)
    if later is not None and actual["turn"] not in earlier:
        raise Skip("unrelated_query")
    pivot = actual["turn"] if later is not None else min(earlier or [t])
    if later is not None:
        require(data_digest(tokens(engine,h[pivot],tr["decisions"][pivot]))==point["token_digest"],
                "Changed earlier query prefix")
    item = dict(id=row["id"],kind=typ,origin=origin,turn=t,pivot=pivot,unsupported=bad,
                correction=check,source_sha256=data_digest(row),trace_sha256=data_digest(tr),
                prompt=tokens(engine,h[pivot],tr["decisions"][pivot]),case=case,plan=plan,
                prefix=[{k:d[k] for k in ("text","prompt_tokens","completion_tokens","finish_reason")}
                        for d in tr["decisions"][:pivot]])
    # A paired unit is a clean, consecutive prefix and its observed result for this
    # same training question. It need not inherit a broken plan from the failed run.
    a,b = gold["decisions"][-2:]
    gscore = reward(case,gold,engine.grade_policy.__globals__["coverage"],plan)
    if (a["parsed_calls"] and not b["parsed_calls"] and not any(claims(case,gold))
            and gscore["events"][-2]["new"] and all(not set(e["components"]) &
            {"false_completion","format","execution_error","dependency_order","duplicate","wrong_arguments_or_extra"}
            for e in gscore["events"])):
        item["pair"] = [switch(engine.TOK,tokens(engine,m,d),d,stop)
                        for m,d,stop in zip(hgold[-2:],(a,b),(False,True),strict=True)]
        item["pair_info"] = dict(turns=[a["round"],b["round"]],source="verified_train_replay",
                                 new=gscore["events"][-2]["new"],before=a["prompt_sha256"],after=b["prompt_sha256"])
    return item


def control(engine,row,tr,alpha,stop):
    case,_,score,h,_,_ = verify(engine,row,tr,alpha,True)
    t = len(h)-(1 if stop else 2)
    if t<0 or (not stop and not score["events"][t]["new"]):
        raise Skip("no_control")
    d = tr["decisions"][t]
    prompt = tokens(engine,h[t],d)
    action = engine.TOK.encode(d["text"],add_special_tokens=False)
    fields = token_fields(engine.TOK,d["text"],action)
    pos = sorted(set(k for axis,p in fields.items() for k in
                     (p if axis=="stop" else [p[0],p[len(p)//2],p[-1]])))
    if not pos or not fields.get("stop") or len(prompt)+len(action)>HP["context"]:
        raise Skip("unmapped_tokens")
    return dict(id=row["id"],kind="stop" if stop else "continue",prompt=prompt,action=action,positions=pos,
                turn=t,source_sha256=data_digest(row),trace_sha256=data_digest(tr),long=len(case["gold_calls"])>=7)


def prepare(engine,parent):
    require(engine.backend.SPLIT=="train" and not engine.A.response_cache and
            read(RECOVERY/"experiment.json")["parent"]==parent,"Unbound train split")
    dest = RUN/"states.json.gz"
    receipt = RUN/"selection.json"
    if receipt.exists():
        old = read(receipt)
        require(old["alpha"]==parent["adapter_sha256"] and old["sha256"]==digest(dest)
                and old["protocol"]==VERSION and old["experiment"]==digest(RUN/"experiment.json"),"Stale states")
        return load(dest)
    pool = eligible()
    reserve = read(RECOVERY/"holdout.json")
    banned,texts = forbidden("original")
    banned.update(reserve["ids"])
    held = HeldoutIndex(texts | {question(pool[k]) for k in reserve["ids"]})
    seen = Distinct()
    groups = {k:[] for k in TYPES}
    dropped = Counter()
    for stream in (failures(parent),failures(parent,downstream=True),archive_rows(pool,False)):
        for row,tr,point,origin in stream:
            if all(len(groups[k])>=LIMIT[k] for k in TYPES):
                break
            if point and "later_done" not in point and len(groups[point["reason"]])>=LIMIT[point["reason"]]:
                continue
            if not admissible(row,banned,held) or row["id"] in seen.ids:
                continue
            try:
                item = correction(engine,row,tr,parent,point,origin)
            except Skip as e:
                dropped[str(e)]+=1
                continue
            kind = item["kind"]
            if len(groups[kind])<LIMIT[kind] and seen.add(fingerprint(row)):
                groups[kind].append(item)
        if all(len(groups[k])==LIMIT[k] for k in TYPES):
            break
    # The archive is sorted hard-first. Use separate streams so the first 30
    # correct rollouts cannot all be long cases. Each block sees both lengths,
    # and within either length the stop/continue counts are exactly balanced.
    controls = []
    def by_length(long):
        for row,tr,_,_ in archive_rows(pool,True):
            if (tr["required_calls"]>=7)==long:
                yield row,tr
    streams={v:by_length(v) for v in (False,True)}
    try:
        for j in range(LIMIT["controls"]):
            long = j%3==1
            for row,tr in streams[long]:
                if not admissible(row,banned,held) or row["id"] in seen.ids:
                    continue
                try:
                    x = control(engine,row,tr,parent,j%2==0)
                except Skip as e:
                    dropped[str(e)]+=1
                    continue
                require(x["long"]==long,"Inconsistent train length")
                if seen.add(fingerprint(row)):
                    controls.append(x)
                    break
    finally:
        for stream in streams.values():
            stream.close()
    def key(x):
        return data_digest([42,x["id"]])
    for group in groups.values():
        group.sort(key=key)
    errors = [x for b in range(10) for k,n in zip(TYPES,(3,2)) for x in groups[k][b*n:b*n+n]]
    paired = sorted([x for x in errors if x.get("pair")],key=lambda x:(x["kind"]!="premature_stop",key(x)))[:20]
    pairs = [dict(id=x["id"],checks=x["pair"],**x["pair_info"]) for x in paired]
    for item in errors:
        item.pop("pair",None)
        item.pop("pair_info",None)
    counts = {k:len(g) for k,g in groups.items()} | dict(paired=len(pairs),controls=len(controls))
    status("verified_train_states",counts=counts,excluded=dict(dropped))
    require(counts==LIMIT and len({x["id"] for x in errors+controls})==80, f"Insufficient verified states: {counts}")
    strata = Counter(("long_" if x["long"] else "short_")+x["kind"] for x in controls)
    require(strata==dict(long_continue=5,long_stop=5,short_stop=10,short_continue=10),"Unbalanced preservation set")
    data = dict(errors=errors,pairs=pairs,controls=controls)
    dump(dest,data)
    freeze(receipt,dict(protocol=VERSION,alpha=parent["adapter_sha256"],experiment=digest(RUN/"experiment.json"),
           counts=counts,control_strata=dict(strata),unique_questions=len(errors)+len(controls),split="train",sha256=digest(dest),
           overlap_heldout=0,overlap_eval=0,excluded=dict(dropped),earlier_queries=sum(x["turn"]!=x["pivot"] for x in errors),
           paired_ids=[x["id"] for x in pairs],pair_source="adjacent_verified_train_states",
           records=[{k:v for k,v in x.items() if k in ("id","kind","turn","pivot","origin","trace_sha256","source_sha256")}
                    for x in errors+controls]))
    return data
