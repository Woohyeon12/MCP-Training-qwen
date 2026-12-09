"""Recovery study. Only the recorded public prefix and a single supervised decision enter SFT."""
import json
import struct
import tempfile
from collections import Counter
from pathlib import Path

from common import CFG, RUN, data_digest, digest, read
from curriculum import packed
from error_correction import (Skip, bind, encode, locate, prepare_at, read_note, replay, require)
from error_mining import evaluate, unpack
from balanced_select import categorize
from balanced_teacher import audit_semantics, grounded
from sequential_trials import finish_bundle
from train_replay import train_case

TARGETS = {"first":25, "retry":25, "terminal":30, "normal":20}
VERSION = "recovery_sft_v1"


def candidates(trace, first, kind):
    """Include the first fault, later chances to retry, and the actual failed stop separately."""
    ds = trace["decisions"]
    yield first, "first", kind
    for i in range(first+1, len(ds)):
        note = read_note(ds[i])
        if not note["tool_calls"]:
            if trace["premature_finish"] and i == len(ds)-1:
                event = "remaining_stop" if note["update"].get("remaining") else "false_completion"
                yield i, "terminal", event
        elif i+1 < len(ds):
            yield i, "retry", "retry_after_error"


def stop_state(item):
    if item["material"]["failed"]["tool_calls"]:
        return "continue"
    return "declared_remaining" if item["material"]["failed"]["update"].get("remaining") else "declared_complete"


def check_action(engine,case,trace,t,answer,spec):
    """A local eligibility check, never a claim of full recovery. No reference suffix is executed."""
    # The check stops immediately after the one proposed call batch. Its score is discarded.
    before=[d["text"] for d in trace["decisions"][:t]]
    sentinel=packed({"update":{"done":[],"remaining":[],"execute":[],"evidence":[]},"tool_calls":[]})
    r,_=replay(engine,case,before+[packed(answer),sentinel])
    require(len(r["decisions"])==t+2 and not r["execution_errors"] and not r["flags"],"cannot replay decision")
    require([d["prompt_sha256"] for d in r["decisions"][:t+1]]==
            [d["prompt_sha256"] for d in trace["decisions"][:t+1]], "different public prefix")
    require(not r["decisions"][t]["strict_plan_error"],"invalid recovery note")
    covered={e["gold_id"] for e in r["equivalence_audit"] if e["actual_id"].startswith(f"policy_{t}_")}
    require(set(spec["ready"])<=covered and not any(x.startswith(f"policy_{t}_")
            for x in r["off_reference_call_ids"]), "recovery did not obtain the required records")
    return {"local_action_verified":True, "fixed_prefix_turns":t, "forced_reference_suffix_calls":0,
            "remaining_after_action":len(r["missing_gold_ids"])}


def trace_for(db,uid):
    return unpack(*db.execute("SELECT trace,sha FROM episodes WHERE uid=?", (uid,)).fetchone())


def inspect_failure(engine,row,tr,parent,selected=None,reasons=None):
    """One replay of the source episode. Reject ambiguous mappings rather than inventing a step."""
    case,prefixes=bind(engine,row,tr,parent)
    notes=[read_note(d) for d in tr["decisions"]]
    first,kind=locate(tr,case,notes)
    for t,stage,event in candidates(tr,first,kind):
        if selected and (selected["turn"],selected["stage"])!=(t+1,stage):
            continue
        try:
            item=prepare_at(engine,row,tr,case,prefixes,notes,t,event,recovery=True)
            audit_semantics(item,row)
            family,turn,detail=categorize(item)
            detail["material"]=data_digest(item["material"])
            info={"id":row["id"],"group":row.get("parent_uid",row["id"]),"stage":stage,
                  "turn":turn,"first_turn":first+1,"initial_fault":kind,"family":family,
                  "dependency":detail["dependency"],"detail":detail,"stop_state":stop_state(item),
                  "required":tr["required_calls"],"decisions":len(notes),"trace_sha256":data_digest(tr)}
            if stage=="terminal":
                require(not notes[t]["tool_calls"] and tr["missing_gold_ids"],"not an incomplete stop")
            if selected:
                require(info==selected,"candidate changed after selection")
            item=grounded(item,info,row)
            item["material"]["intervention"]={"stage":stage,"first_error_turn":first+1,
                                              "current_decision":turn,"stop_state":info["stop_state"]}
            yield info,item
        except Skip as exc:
            if selected:
                raise
            if reasons is not None:
                reasons[stage+" | "+str(exc)[:100]]+=1


def load_turn(engine,db,pool,parent,info):
    uid=info["id"]
    match=list(inspect_failure(engine,pool[uid],trace_for(db,uid),parent,selected=info))
    require(len(match)==1,"lost recovery decision")
    return match[0][1]


def continuation_ok(r,t):
    """A valid answer cannot introduce a new unrelated action, malformed stop or missing lookup."""
    ds=r["decisions"]
    extra=[x for x in r["off_reference_call_ids"] if int(x.split("_")[1])>=t]
    return (len(ds)>t+1 and r["strict_execution_success"] and r["stopped"] and not r["premature_finish"]
            and not r["missing_gold_ids"] and not r["execution_errors"] and not r["flags"] and not extra
            and all(not d["strict_plan_error"] and not d["parse_error"] and d["finish_reason"]=="stop"
                    and not d["reused_identical_prompt_response"] for d in ds[t:])
            and not read_note(ds[-1])["update"].get("remaining") and not read_note(ds[-1])["tool_calls"])


def rollout(engine,item,record,parent):
    """Force only the observed prefix + OSS patch. All following calls AND stopping come from the alpha."""
    t=item["turn"]
    fixed=[x["text"] for x in item["trace"]["decisions"][:t]]+[packed(record["answer"])]
    issued=iter(fixed)
    live=[]
    def respond(ids):
        txt=next(issued,None)
        if txt is None:
            r=engine.generate(ids)
            live.append(r["text"])
            return r
        return {"text":txt,"prompt_tokens":len(ids),"finish_reason":"stop",
                "completion_tokens":len(engine.TOK.encode(txt,add_special_tokens=False))}
    require(not engine.A.response_cache,"cached completion not allowed")
    tr=evaluate(engine,item["case"],respond)
    require([d["prompt_sha256"] for d in tr["decisions"][:t+1]]==
            [d["prompt_sha256"] for d in item["trace"]["decisions"][:t+1]],"rollout prefix drift")
    try:
        passed=bool(live and len(tr["decisions"])==len(fixed)+len(live) and continuation_ok(tr,t))
    except (Skip,KeyError,TypeError):
        passed=False
    return {"ok":passed,"id":item["id"],"turn":t+1,"model":parent["adapter_sha256"],
            "source_sha256":data_digest(item["trace"]),"answer_sha256":data_digest(record["answer"]),
            "live_turns":len(live),"live_texts":live,"forced_reference_suffix_calls":0,
            "premature":tr["premature_finish"],"missing":tr["missing_gold_ids"],
            "flags":tr["flags"],"extra":tr["off_reference_call_ids"],"trace_sha256":data_digest(tr)}


def check_proof(item,record,proof,parent):
    require(proof["ok"] and proof["model"]==parent["adapter_sha256"] and proof["id"]==item["id"]
            and proof["turn"]==item["turn"]+1 and proof["live_turns"]==len(proof["live_texts"])>0
            and proof["source_sha256"]==data_digest(item["trace"]) and not proof["missing"]
            and not proof["flags"] and not proof["premature"] and not proof["forced_reference_suffix_calls"]
            and proof["answer_sha256"]==data_digest(record["answer"]),"unverified autonomous continuation")


def recheck(engine,item,record,proof,parent):
    check_proof(item,record,proof,parent)
    t=item["turn"]
    txt=[x["text"] for x in item["trace"]["decisions"][:t]]+[packed(record["answer"])]+proof["live_texts"]
    tr,_=replay(engine,item["case"],txt)
    require(continuation_ok(tr,t) and len(tr["decisions"])==len(txt),"live response replay failed")


def normal_pair(engine,row,tr,parent,stop):
    """Correct historical controls have no synthetic rejected response. Supervise one real stop or call."""
    require(tr["strict_execution_success"] and tr["stopped"] and not tr["flags"] and not tr["execution_errors"]
            and not tr["premature_finish"] and not tr["missing_gold_ids"] and not tr["off_reference_call_ids"]
            and tr["parent_sha256"]==parent["adapter_sha256"] and tr["row_sha256"]==data_digest(row)
            and tr["id"]==row["id"] and len(tr["decisions"])>=2, "not a clean alpha success")
    require(all(d["finish_reason"]=="stop" and not d["reused_identical_prompt_response"]
                and not d["strict_plan_error"] and not d["parse_error"] for d in tr["decisions"]),"unclean normal")
    check,inputs=replay(engine,train_case(row),[d["text"] for d in tr["decisions"]])
    require(check["actual_calls"]==tr["actual_calls"] and continuation_ok(check,0) and
            [d["prompt_sha256"] for d in check["decisions"]]==[d["prompt_sha256"] for d in tr["decisions"]],
            "normal replay mismatch")
    t=len(inputs)-(1 if stop else 2)
    dec=tr["decisions"][t]
    note=read_note(dec)
    require(bool(note["tool_calls"])!=stop and not (stop and note["update"]["remaining"]),"normal action mismatch")
    tok=engine.TOK
    text=engine.prompt_text(tok,inputs[t])
    ids=tok.encode(text,add_special_tokens=False)
    whole=tok.apply_chat_template([*inputs[t],{"role":"assistant","content":dec["text"]}],tokenize=False,
                                  add_generation_prompt=False,enable_thinking=False)
    full=tok.encode(whole,add_special_tokens=False)
    require(len(ids)==dec["prompt_tokens"] and full[:len(ids)]==ids and len(full)<=32768
            and 0<len(full)-len(ids)<=3072,"normal target would be truncated")
    pair={"id":row["id"],"prefix":ids,"chosen":full[len(ids):],"rejected":[],"kind":"normal",
          "turn":t+1,"source_sha256":tr["row_sha256"],"chosen_text":dec["text"],"rejected_text":None}
    audit={"id":row["id"],"turn":t+1,"kind":"normal","model_hash":parent["adapter_sha256"],
           "trace_sha256":data_digest(tr),"normal_stop":stop,"prompt_sha256":dec["prompt_sha256"]}
    return pair,audit


def publish_recovery(engine,db,pool,parent,selection,obtain):
    """Write exactly one target per distinct question. No rejected token or teacher instruction is labelled."""
    order=selection["order"]
    require(len(order)==len(set(order))==100,"expected 100 unique training questions")
    rows=[]; receipts=set(); offset=0
    with tempfile.TemporaryDirectory(dir=RUN) as tmp:
        folder=Path(tmp)/"staged"
        (folder/"data").mkdir(parents=True)
        edits=folder/"corrections.jsonl"
        pairs=folder/"pairs.jsonl"
        with edits.open("w",encoding="utf8") as log,pairs.open("w",encoding="utf8") as stream,(folder/"data/train.i32").open("wb") as tx:
            for uid in order:
                info=selection["targets"][uid]
                if info["stage"]=="normal":
                    pair,line=normal_pair(engine,pool[uid],trace_for(db,uid),parent,info["stop"])
                else:
                    item,record,proof=obtain(info)
                    recheck(engine,item,record,proof,parent)
                    pair,line=encode(engine,item,record)
                    receipts.add(record["receipt"]["response_id"])
                    line["checks"].update(proof)
                line["stage"]=info["stage"]
                stream.write(packed(pair)+"\n")
                log.write(packed(line)+"\n")
                ids=pair["prefix"]+pair["chosen"]
                span=[len(pair["prefix"]),len(ids)]
                rows.append({"id":uid,"offset":offset,"length":len(ids),"label_spans":[span],
                             "feedback_spans":[span] if info["stage"]!="normal" else [],"kind":pair["kind"]})
                tx.write(struct.pack(f"<{len(ids)}i",*ids))
                offset+=len(ids)
        require(len(receipts)==80,"expected 80 different OSS receipts")
        proof=finish_bundle(folder,rows,offset,edits,{"pairs_sha256":digest(pairs),"teacher":CFG["teacher_model"],
            "protocol":VERSION,"selection_sha256":data_digest(selection),"parent":parent["adapter_sha256"],
            "target_turn_count":100,"verified_oss_answers":80,"normal_controls":20,"train_mcp_replays":100,
            "autonomous_success":80,"forced_reference_suffix_calls":0,"input_truncations":0,
            "max_tokens":max(x["length"] for x in rows),"objective":"chosen","counts":selection["counts"]})
        verify_training(folder,proof,parent)
        folder.rename(RUN/"cohort")


def verify_training(folder,proof,parent):
    require(proof["protocol"]==VERSION and proof["parent"]==parent["adapter_sha256"]
            and proof["autonomous_success"]==80 and proof["normal_controls"]==20
            and proof["forced_reference_suffix_calls"]==proof["input_truncations"]==0
            and proof["selection_sha256"]==data_digest(read(RUN/"selection.json"))
            and proof["messages_sha256"]==digest(folder/"corrections.jsonl")
            and proof["pairs_sha256"]==digest(folder/"pairs.jsonl"),"recovery bundle integrity failure")
    with (folder/"corrections.jsonl").open(encoding="utf8") as f:
        rows=list(map(json.loads,f))
    controls=[r for r in rows if r["stage"]=="normal"]
    failures=[r for r in rows if r["stage"]!="normal"]
    require(len({r["id"] for r in rows})==100 and len(controls)==20 and len(failures)==80
            and all(r["checks"]["ok"] and r["checks"]["live_turns"]>0
                    and not r["checks"]["forced_reference_suffix_calls"]
                    and r["checks"]["answer_sha256"]==data_digest(r["oss"])
                    and r["checks"]["model"]==parent["adapter_sha256"] for r in failures),
            "unverified recovery rows")
