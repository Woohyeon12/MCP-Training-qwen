"""One treatment on the exact 1,000 examples fitted by round 1 slot 01."""
import json
import hashlib
import math
import struct
import tempfile
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import review_patch as edit
from common import CFG, ROOT, RUN, FEEDBACK_AREA, FEEDBACK_CYCLE, FOLLOWUP_MODE, data_digest, digest, read, utc, write
from curriculum import archive, packed
from data import question
from local_cot import apply
from qa_build import verify_labeled_decision
from qa_panel import HeldoutIndex, forbidden, stream
from review_evidence import shape_group
from reviewed_cot import saved_unit
from shared import SOURCE, freeze, put, records, units_db
from structure_panel import opportunities
from targeted_examples import validate_trace
from units import encoder

BASE = ROOT/"runs/search-01"
ALPHA_ONLY = FOLLOWUP_MODE=="alpha"
TASK = FEEDBACK_AREA if ALPHA_ONLY else ROOT/"runs/three-shot-cot-100"
AUTH = TASK/"authoring"
if ALPHA_ONLY:
    ref=AUTH/"alpha-source.json"
    if FEEDBACK_CYCLE>1:
        from feedback_cycle import previous_decision
        ANCHOR=Path(previous_decision(FEEDBACK_CYCLE)["winner"]["trial"])
    else:
        ANCHOR=Path(read(ref)["trial"]) if ref.is_file() else Path(read(BASE/"curriculum/champion.json")["adapter"]).parents[1]
else:
    ANCHOR=BASE/"round-01/trials/01"
N, TARGET = 1000, 100


def status(stage, **values):
    payload={"stage":stage,"utc":utc(),**values}
    write(TASK/"status.json",payload)
    print(utc(),stage,json.dumps(values,ensure_ascii=False),flush=True)


def prime():
    """Reconstruct the generalized review from the completed search, outside the follow-up run."""
    from review_evidence import review_bank
    if ALPHA_ONLY:
        from alpha_review import REVIEW_VERSION
        src=read(AUTH/"alpha-source.json");bank=read(AUTH/"source-review-bank.json")
        if (bank.get("review_protocol")!=REVIEW_VERSION or ANCHOR!=Path(src["trial"]) or
                (FEEDBACK_CYCLE==1 and ANCHOR!=BASE/f"round-{src['round']:02}"/"trials"/f"{src['slot']:02}") or
                bank["parameter_adapters"]!=[src["adapter_sha256"]] or bank["reviewed"]!=src["wrong"] or
                bank["reviews_sha256"]!=digest(AUTH/"alpha-oss-reviews.jsonl.gz") or
                src["adapter_sha256"]!=read(ANCHOR/"metrics.json")["adapter_sha256"]):
            raise ValueError("The approved alpha and its own error reviews are required")
    else:
        if RUN!=BASE:raise ValueError("Read historical reviews with the original run configuration")
        bank=review_bank(3)
        freeze(AUTH/"source-review-bank.json",bank)
    baseline=read(ANCHOR/"metrics.json")
    cfg=read(ANCHOR/"fit/run_config.json")
    prompt_sample=read(ROOT/"results/review-to-generator-3shot-20261203.json")
    if (prompt_sample["protocol"]!=edit.VERSION or prompt_sample["compiler_system"]!=edit.COMPILE
            or prompt_sample["examples_sha256"]!=data_digest(edit.EXAMPLES)):
        raise ValueError("The compiler and demonstrations differ from the reviewed three-shot prompt")
    freeze(TASK/"identity.json",dict(id=TASK.name+"-v1",reference=baseline["adapter_sha256"],
           parameters=baseline["parameters"],base_world_size=cfg["world_size"],effective_batch=8,
           seed=cfg["training_arguments"]["seed"],original_index=(cfg["data"]["splits"]["train"]["index_sha256"]
                if FEEDBACK_CYCLE==1 else read(RUN/"identity.json")["original_index"]),
           source_sha256=read(SOURCE/"data/READY.json")["splits"]["train"]["source_sha256"],
           original_order=digest(BASE/"data/train-order.json"),reviews_sha256=digest(AUTH/"source-review-bank.json"),
           compiler_sha256=data_digest(edit.COMPILE),examples_sha256=data_digest(edit.EXAMPLES),
           training_source=N,changed_required=TARGET,teacher=CFG["teacher_alias"]))


def originals():
    ident=read(TASK/"identity.json")
    if digest(BASE/"data/train-order.json")!=ident["original_order"]:raise ValueError("Selected IDs changed")
    order=read(BASE/"data/train-order.json")[:N]
    index={r["id"]:r for r in read(SOURCE/"data/train.index.json")}
    original_index=(json.dumps([index[k] for k in order],ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode()
    import hashlib
    if hashlib.sha256(original_index).hexdigest()!=ident["original_index"]:raise ValueError("Not the anchor's actual fitted subset")
    if digest(SOURCE/"delivery/train.messages.jsonl")!=ident["source_sha256"]:raise ValueError("Source transcript changed")
    ids=set(order);rows={r["id"]:r for r in records(SOURCE) if r["id"] in ids}
    if len(ids)!=N or rows.keys()!=ids:raise ValueError("Incomplete anchor cohort")
    return order,index,rows


def prompt_rules(create):
    ident=read(TASK/"identity.json");path=AUTH/"review-to-generator.json"
    if digest(AUTH/"source-review-bank.json")!=ident["reviews_sha256"]:raise ValueError("Review source changed")
    bank=read(AUTH/"source-review-bank.json")
    patterns={k:v for k,v in bank["patterns"].items() if edit.supported_pattern(v) and
              sum(v["reference_counts"].values())==v["reviewed_cases"]}
    if create and not path.exists():
        # Enable WAL and create the registry once before concurrent workers open it.
        with closing(units_db(1)) as db:
            db.execute("SELECT 1").fetchone()
        def compile_one(k):
            with closing(units_db(1)) as db:return edit.compile_rule(k,patterns[k],db)
        keys=sorted(patterns)
        status("compiling_three_shot_reviews",patterns=len(keys))
        with ThreadPoolExecutor(max_workers=4) as pool:
            compiled=dict(zip(keys,pool.map(compile_one,keys),strict=True))
        freeze(path,dict(protocol=edit.VERSION,bank=bank,compiled=compiled,compiler=edit.COMPILE,
                         examples=edit.EXAMPLES,judge=edit.RULE_JUDGE))
    rules=read(path)
    if (rules["protocol"]!=edit.VERSION or rules["bank"]!=bank or rules["examples"]!=edit.EXAMPLES or
            rules["compiler"]!=edit.COMPILE or rules["judge"]!=edit.RULE_JUDGE or set(rules["compiled"])!=set(patterns)):
        raise ValueError("Changed three-shot review or compiled instructions")
    for k,v in rules["compiled"].items():
        if edit.compile_rule(k,patterns[k],saved=v)!=v:raise ValueError("Compiler receipt mismatch")
    if not edit.eligible_bank(rules)["patterns"]:raise ValueError("No review-driven change approved")
    return rules


def candidates(order,rows,rules):
    """Use test questions only in the duplicate filter. Selection uses independent training originals."""
    ids,held_questions=forbidden("original");held=HeldoutIndex(held_questions)
    questions=Counter(question(r) for r in rows.values())
    bank=edit.eligible_bank(rules);groups=defaultdict(list);excluded=Counter()
    lookup=defaultdict(list)
    for key,pattern in bank["patterns"].items():
        lookup[pattern["shape_group"],pattern["topic"]].append(key)
    excluded_ids=set()
    if ALPHA_ONLY and FEEDBACK_CYCLE>1:
        from feedback_cycle import previous_decision
        excluded_ids=set(previous_decision(FEEDBACK_CYCLE)["used_training_ids"])
    for uid in order:
        if uid in excluded_ids:
            excluded["previous_feedback_cohort"]+=1
            continue
        row=rows[uid];q=question(row)
        if uid in ids or questions[q]!=1 or held.overlaps(q):
            excluded["overlap_or_duplicate"]+=1;continue
        if row["masked_assistant_indices"] or sum(m["role"]=="user" for m in row["messages"])!=1:
            excluded["masked_or_multiuser"]+=1;continue
        shape,options=opportunities(row)
        if not options:continue
        sh=data_digest(row);item={"id":uid,"row":row,"source_sha256":sh}
        for (topic,phase),targets in options.items():
            for key in sorted(lookup.get((shape_group(shape),topic),())):
                target=min(targets,key=lambda t:data_digest([42,uid,key,t]))
                base=dict(id=uid,source_sha256=sh,shape=shape,phase=phase,topic=topic,target=target)
                if bank["patterns"][key].get("verified_lesson"):base["review_id"]=key
                selected=edit.select_target(item,base,bank)
                if selected is None:continue
                base,k,_=selected
                if k!=key:raise ValueError("Different generalized review")
                groups[key].append(base)
    weights={k:math.sqrt(bank["patterns"][k]["reviewed_cases"]) for k in groups}
    selection={}
    if ALPHA_ONLY and FEEDBACK_CYCLE>1:
        from feedback_selector import ORIGINAL,selection_weights
        from common import feedback_area
        last=feedback_area(FEEDBACK_CYCLE-1)/"authoring/transitions/selection-prompt.json"
        old_prompt=read(last)["prompt"] if last.is_file() else ORIGINAL
        prior_order,_=rank_reserves(groups,weights)
        weights=selection_weights(groups,rules,AUTH,old_prompt)
        selection={"prompt_sha256":digest(AUTH/"transitions/selection-prompt.json"),"weights":weights,
                   "default_top100":[c["id"] for c in prior_order[:100]]}
    ranked,used=rank_reserves(groups,weights)
    if selection:
        selection["revised_top100"]=[c["id"] for c in ranked[:100]]
        selection["changed_top100_members"]=len(set(selection["revised_top100"])-set(selection["default_top100"]))
    freeze(AUTH/"reserve-order.json",{"cases":ranked,"eligible_unique":len({b["id"] for b in ranked}),
           "strata":dict(used),"exclusions":dict(excluded),"seed":42,"rule_sha256":digest(AUTH/"review-to-generator.json"),
           **({"feedback_selection":selection} if selection else {})})
    return ranked


def rank_reserves(pool,weights):
    """Offer each distinct training original once before trying another supervised decision on it."""
    groups={k:list(v) for k,v in pool.items()}
    for k in groups:groups[k].sort(key=lambda b:data_digest([42,k,b["id"],b["target"]]),reverse=True)
    ranked=[];used=Counter();seen=set()
    while any(groups.values()):
        k=min((k for k in groups if groups[k]),key=lambda k:((used[k]+.5)/weights[k],k))
        case=groups[k].pop();marker=(case["id"],k,case["target"]["requirement"])
        if marker in seen:continue
        seen.add(marker);used[k]+=1;ranked.append(case)
    # Give every eligible original one opportunity before revisiting a different target on that original.
    occurrence=Counter();layers=defaultdict(list)
    for b in ranked:
        layers[occurrence[b["id"]]].append(b);occurrence[b["id"]]+=1
    ranked=[b for i in sorted(layers) for b in layers[i]]
    return ranked,used


def supervised_edit(engine,encode,original_tokens,item,meta,base,decision):
    case={**base,"target":decision["target"]}
    updated=apply(item["row"],case,decision["edits"])
    edit.cot_text.frozen_answer(item["row"],updated,case)
    validate_trace(engine,updated)
    ids,spans,masked,call_tokens=encode(engine.TOK,updated)
    if masked or len(spans)!=len(updated["supervised_message_indices"]) or len(ids)>32768:
        raise ValueError("Invalid length or edited label mask")
    payload=struct.pack(f"<{len(ids)}i",*ids)
    verify_labeled_decision(original_tokens,meta,payload,spans,decision["target"]["turn"])
    return updated,payload,spans,call_tokens


def feedback_case(item, base, previous, rules):
    """Rejudge the exact last usable draft before asking the teacher to rewrite a training example."""
    current={**base,"feedback_protocol":edit.draft_review.PROTOCOL}
    if previous is None:return current
    decision=previous["decision"]
    if any(h.get("writer",{}).get("output",{}).get("addition") or
           h.get("writer",{}).get("output",{}).get("remove","keep")!="keep" for h in decision.get("history",[])):
        drafts=[]
        edit.check_case(item,base,rules,archived=decision,kind=previous["kind"],capture_drafts=drafts)
        if drafts:current["carried_writer"]=drafts[-1]
    return current


def accepted_path(count):
    if count not in (50,100,150):raise ValueError("Unsupported feedback cohort size")
    return AUTH/("accepted.jsonl.gz" if count==100 else f"accepted-{count}.jsonl.gz")


def author(engine, target=TARGET):
    if target not in (100,150):raise ValueError("Only reviewed full cohorts can be authored")
    rules=prompt_rules(True); order,index,rows=originals()
    reserves=candidates(order,rows,rules); encode=encoder()
    audit_focus={"target_choice","scope_carry","argument_source"}
    needed={p["verified_lesson"] for p in rules["bank"]["patterns"].values()
            if p.get("verified_lesson") in audit_focus and p["reviewed_cases"]>=2}
    offered={rules["bank"]["patterns"][b["review_id"]]["verified_lesson"] for b in reserves if b.get("review_id")}
    if needed-offered:raise ValueError(f"No verified training opportunity for corrected diagnosis: {sorted(needed-offered)}")
    path=accepted_path(target)
    if path.is_file():
        if len(stream(path))!=target:raise ValueError("Incomplete accepted ledger")
        return
    approved={};counts=Counter();i=0;rules_sha=data_digest(rules)
    packet_kind=("one-treatment."+edit.CLAUSE_PROTOCOL if rules["bank"].get("review_protocol") else "one-treatment")
    structured=ALPHA_ONLY and bool(rules["bank"].get("review_protocol"))
    new_kind=packet_kind+"."+edit.draft_review.PROTOCOL
    progress=Counter(); accepted_relations=Counter()
    def evaluate(base):
        uid=base["id"];item={"id":uid,"row":rows[uid],"source_sha256":base["source_sha256"]}
        key=data_digest([base,rules_sha])
        with closing(units_db(1)) as db:
            output_kind=packet_kind
            saved=saved_unit(db,packet_kind,key)
            if rules["bank"].get("review_protocol"):
                scoped={**base,"source_scope":"original_request"}
                previous=saved_unit(db,packet_kind,data_digest([scoped,rules_sha])) or saved
                if previous and previous["decision"]["status"]=="keep":return previous
                base={**scoped,"writing_contract":edit.PUBLIC_CONTRACT}
                # An earlier approval can supply a draft, but all 100 selected edits must pass the
                # same public-contract authoring and judgment. Historical decisions stay in the cache.
                if previous and previous["decision"]["status"]=="approved":
                    change=previous["decision"]["edits"][0]
                    if change["op"]=="add":
                        plan=edit.prefix.plan_prefix(item["row"],{**base,"target":previous["decision"]["target"]})
                        try:edit.validate_contract_wording(change["text"],edit.public_contracts(item["row"],plan)["target"])
                        except ValueError as exc:base["contract_revision"]=str(exc)
                        else:base["previous_clause"]=change["text"].lstrip(". ").strip()
                key=data_digest([base,rules_sha]);saved=saved_unit(db,packet_kind,key)
                if structured and (saved is None or saved["decision"]["status"]=="withheld"):
                    base=feedback_case(item,base,saved,rules)
                    key=data_digest([base,rules_sha]);output_kind=new_kind
                    saved=saved_unit(db,output_kind,key)
            if saved is not None:return saved
            # Use the approved system prompt unmodified. The public request allows genuine grounding or retention.
            text=edit.prefix.plan_prefix(item["row"],base)["sources"][base["target"]["requirement"]]["text"]
            kind="delete" if edit.duplicate_spans(text) else "add"
            for retry in range(2):
                try:
                    decision=edit.check_case(item,base,rules,True,db,kind=kind)
                    break
                except RuntimeError as exc:
                    if "response could not be validated" not in str(exc):raise
                    if retry:
                        decision={"status":"withheld","reason":"unresolved_judgment_format"}
            result={"id":uid,"base":base,"kind":kind,"decision":decision}
            put(db,output_kind,key,result)
            return result
    def accept(packet,tokens):
        uid=packet["id"];base=packet["base"];decision=packet["decision"]
        item={"id":uid,"source_sha256":base["source_sha256"],"row":rows[uid]}
        updated,*_=supervised_edit(engine,encode,tokens,item,index[uid],base,decision)
        edit.check_case(item,base,rules,archived=decision,kind=packet["kind"])
        approved[uid]={**packet,"edited_sha256":data_digest(updated)}
        lesson=rules["bank"]["patterns"][decision["review_id"]].get("verified_lesson")
        needed.discard(lesson)
        accepted_relations[lesson or decision["review_id"]]+=1
        counts["accepted"]+=1
    with ThreadPoolExecutor(max_workers=4) as pool,(SOURCE/"data/train.i32").open("rb") as tokens:
        if target>TARGET:
            # The size comparison extends the exact pilot, including its text and supervision.
            pilot=stream(accepted_path(TARGET))
            if len({p["id"] for p in pilot})!=TARGET or len(pilot)!=TARGET:raise ValueError("Incomplete pilot cohort")
            for p in pilot:
                accept(p,tokens)
                if approved[p["id"]]!=p:raise ValueError("Pilot edit changed in the larger cohort")
        if structured:
            # An earlier confirmed case can occur late in the queue. Reserve it before filling the new quota.
            positions={(b["id"],b.get("review_id"),data_digest(b["target"])):i for i,b in enumerate(reserves)}
            with closing(units_db(1)) as db:
                earlier=[json.loads(x[0]) for x in db.execute(
                    "SELECT payload FROM units WHERE kind=? AND json_extract(payload,'$.base.writing_contract')=? "
                    "AND json_extract(payload,'$.decision.rules_sha256')=? AND json_extract(payload,'$.decision.status')='approved'",
                    (packet_kind,edit.PUBLIC_CONTRACT,rules_sha))]
            def position_key(p):return (p["id"],p["decision"]["review_id"],data_digest(p["decision"]["target"]))
            for packet in sorted((p for p in earlier if position_key(p) in positions),key=lambda p:positions[position_key(p)]):
                if packet["id"] in approved:continue
                try:accept(packet,tokens)
                except ValueError:continue  # Earlier model approval alone is insufficient; token and MCP replay still apply.
                progress["preserved_approved"]+=1
        status("authoring",changed=len(approved),target=target,reserve_opportunities=len(reserves),feedback_review=dict(progress))
        # Overlap independent judgements. Always accept in the frozen reserve order, never in response-time order.
        pending=deque();active_ids=set()
        while len(approved)<target:
            while i<len(reserves) and len(pending)<min(8,target-len(approved)):
                b=reserves[i];uid=b["id"]
                if uid in active_ids:break
                i+=1
                if uid not in approved:
                    pending.append((uid,pool.submit(evaluate,b)));active_ids.add(uid)
            if not pending:break
            uid,future=pending.popleft();packet=future.result();active_ids.remove(uid)
            base=packet["base"];d=packet["decision"]
            lesson=rules["bank"]["patterns"].get(d.get("review_id"),{}).get("verified_lesson")
            if base.get("feedback_protocol")==edit.draft_review.PROTOCOL:
                progress["processed"]+=1
                progress["rejudged_saved_drafts"]+=int("carried_writer" in base)
                progress["writer_receipts_with_correction"]+=sum(bool(v.get("writer_response")) for v in d.get("feedback_deliveries",[]))
                progress["independent_audits"]+=sum("independent_audit" in h for h in d.get("history",[]))
            if d["status"]=="approved" and target-len(approved)<=len(needed) and lesson not in needed:
                counts["reserved_for_corrected_diagnosis"]+=1
            elif d["status"]=="approved":
                try:
                    accept(packet,tokens)
                except ValueError as exc:
                    counts["replay_or_supervision:"+str(exc)[:150]]+=1
                else:
                    if base.get("feedback_protocol")==edit.draft_review.PROTOCOL:progress["newly_approved"]+=1
            else:
                counts[d["reason"]]+=1
            status("authoring",changed=len(approved),target=target,reviewed=sum(counts.values()),dispositions=dict(counts),
                   feedback_review=dict(progress),approved_by_relation=dict(accepted_relations))
    if needed:raise ValueError(f"Could not validate edits for corrected diagnoses: {sorted(needed)}")
    if len(approved)!=target:
        raise ValueError(f"Approved {len(approved)}/{target} distinct original training cases; reserve bank exhausted")
    archive(path,[approved[k] for k in order if k in approved])
    status(f"{target}_edits_verified",changed=target,dispositions=dict(counts),ledger_sha256=digest(path))


def verified_dataset():
    folder=TASK/"dataset"
    proof=read(folder/"audit.json")
    ready=read(folder/"data/READY.json")["splits"]["train"]
    if (proof["changed"]!=TARGET or proof["unchanged"]!=N-TARGET or ready["n"]!=N or
            proof["ledger"]!=digest(AUTH/"accepted.jsonl.gz") or proof["ready"]!=digest(folder/"data/READY.json")):
        raise ValueError("Dataset no longer matches its edit and audit records")
    for name,key in (("delivery/train.messages.jsonl","source_sha256"),("data/train.i32","tokens_sha256"),
                     ("data/train.index.json","index_sha256")):
        if digest(folder/name)!=ready[key]:raise ValueError("Changed fitted data: "+name)
    return proof


def build(engine):
    if (TASK/"dataset").exists():return verified_dataset()
    rules=prompt_rules(False);order,index,rows=originals()
    entries=stream(AUTH/"accepted.jsonl.gz");edits={r["id"]:r for r in entries}
    if len(entries)!=len(edits) or len(edits)!=TARGET or not edits.keys()<=rows.keys():
        raise ValueError("Expected exactly 100 distinct approved originals")
    if rules["bank"].get("review_protocol") and any(p["base"].get("writing_contract")!=edit.PUBLIC_CONTRACT for p in entries):
        raise ValueError("Every selected alpha edit must be checked against the published MCP contract")
    ready=read(SOURCE/"data/READY.json")
    for name,key in (("data/train.i32","tokens_sha256"),("data/train.index.json","index_sha256")):
        if digest(SOURCE/name)!=ready["splits"]["train"][key]:raise ValueError("Parent dataset changed")
    raw_rows={}
    with (SOURCE/"delivery/train.messages.jsonl").open("rb") as f:
        for raw in f:
            uid=json.loads(raw)["id"]
            if uid in rows:raw_rows[uid]=raw
    enc=encoder();same_m=hashlib.sha256();same_t=hashlib.sha256()
    hist=[];offset=0;kinds=Counter();topics=Counter();families=Counter();outlines=[]
    with tempfile.TemporaryDirectory(dir=TASK) as tmp:
        folder=Path(tmp)/"dataset";data=folder/"data";delivery=folder/"delivery"
        data.mkdir(parents=True);delivery.mkdir()
        with (SOURCE/"data/train.i32").open("rb") as old,(data/"train.i32").open("wb") as tokens, \
                (delivery/"train.messages.jsonl").open("wb") as messages:
            for uid in order:
                source=index[uid];meta={**source,"offset":offset};row=rows[uid]
                if uid in edits:
                    packet=edits[uid];base=packet["base"];decision=packet["decision"]
                    item={"id":uid,"row":row,"source_sha256":data_digest(row)}
                    edit.check_case(item,base,rules,archived=decision,kind=packet["kind"])
                    updated,payload,spans,ct=supervised_edit(engine,enc,old,item,source,base,decision)
                    if decision["status"]!="approved" or data_digest(updated)!=packet["edited_sha256"] or row==updated:
                        raise ValueError("Unchanged or unreproducible approved edit")
                    first=row["supervised_message_indices"][0]
                    target=decision["target"]["requirement"]
                    def goal(r):
                        return next(g["goal"] for g in json.loads(r["messages"][first]["content"])["plan"] if g["id"]==target)
                    outlines.append(dict(id=uid,review=decision["review_id"],target=target,before=goal(row),after=goal(updated)))
                    raw=(packed(updated)+"\n").encode()
                    meta.update(length=len(payload)//4,label_spans=spans,masked_token_spans=[],
                                completion_tokens=sum(b-a for a,b in spans),tool_call_tokens=ct)
                    kinds.update(e["op"] for e in decision["edits"])
                    topics[decision["review_id"]]+=1;families[source["graph_family"]]+=1
                else:
                    raw=raw_rows[uid];old.seek(4*source["offset"]);payload=old.read(4*source["length"])
                    if len(payload)!=4*source["length"]:raise ValueError("Truncated unmodified episode")
                    same_m.update(raw);same_t.update(payload)
                messages.write(raw);tokens.write(payload);offset+=meta["length"];hist.append(meta)
        write(data/"train.index.json",hist)
        write(data/"train-order.json",order)
        for name,key in (("data/val.i32","tokens_sha256"),("data/val.index.json","index_sha256"),
                         ("delivery/val.messages.jsonl","source_sha256")):
            if digest(SOURCE/name)!=ready["splits"]["val"][key]:raise ValueError("Fitted validation split changed")
            (folder/name).symlink_to(SOURCE/name)
        sizes=sorted(r["length"] for r in hist)
        train=dict(n=N,source_sha256=digest(delivery/"train.messages.jsonl"),tokens_sha256=digest(data/"train.i32"),
                   index_sha256=digest(data/"train.index.json"),tokens=offset,max_tokens=sizes[-1],p95=sizes[int(.95*(N-1))],
                   completion_tokens=sum(r["completion_tokens"] for r in hist),tool_call_tokens=sum(r["tool_call_tokens"] for r in hist),
                   assistant_turns=sum(r["assistant_turns"] for r in hist),masked_assistant_turns=sum(len(r["masked_assistant_indices"]) for r in hist))
        train["tool_call_fraction"]=train["tool_call_tokens"]/train["completion_tokens"]
        for name,field in (("graph_family","graph_family"),("source_count","source_count"),("modes","mode"),("parent_modes","parent_mode")):
            train[name]=dict(Counter(r[field] for r in hist))
        ready["splits"]["train"]=train
        ready["method"]="round-01 slot 01's 1000 original trajectories with 100 review-driven supervised plan edits"
        write(data/"READY.json",ready);archive(folder/"changes.jsonl.gz",outlines)
        write(folder/"audit.json",dict(changed=len(outlines),unchanged=N-len(outlines),same_ids_and_order=N,
              question_calls_arguments_results_updates_termination_unchanged=N,changed_supervised_and_replayed=len(outlines),
              unchanged_messages_sha256=same_m.hexdigest(),unchanged_tokens_sha256=same_t.hexdigest(),truncated_new=0,
              by_operation=dict(kinds),by_review=dict(topics),by_graph=dict(families),evaluation_questions_copied=0,
              ledger=digest(AUTH/"accepted.jsonl.gz"),rules=digest(AUTH/"review-to-generator.json"),ready=digest(data/"READY.json"),
              ids_sha256=data_digest(order),changes_sha256=digest(folder/"changes.jsonl.gz")))
        folder.rename(TASK/"dataset")
    return verified_dataset()
