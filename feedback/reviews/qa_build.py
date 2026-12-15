"""독립 선정한 학습 원본 100개만 같은 위치에서 교체하고 나머지 JSONL·토큰을 바이트 단위로 복사한다."""
import hashlib
import json
import os
import struct
import tempfile
from pathlib import Path

from shared import CFG, RUN, SOURCE, data_digest, dataset, digest, freeze, read, workspace, write
from curriculum import archive, packed
from data import question
from decision_review import PROTOCOL as DESIGN, revision
from qa_regenerate import reconstruct, stream, verify
from qa_panel import TARGET, forbidden, order_of
from targeted_examples import validate_trace
from train_replay import load_engine
from units import ENCODER_SHA, encoder


def verify_labeled_decision(base, meta, payload, spans, turn):
    """첫 계획의 실제 학습 토큰 변경과 해당 후속 행동 라벨의 보존을 함께 확인한다."""
    old_spans=meta["label_spans"]
    if len(old_spans)!=len(spans) or not 1<=turn<=len(spans):
        raise ValueError("Selected decision is outside the supervised conversation")
    def labels(i):
        a,b=old_spans[i];x,y=spans[i]
        base.seek(4*(meta["offset"]+a));previous=base.read(4*(b-a))
        if not (len(previous)==4*(b-a)>0 and 0<=x<y<=len(payload)//4):
            raise ValueError("Incomplete decision label")
        return previous,payload[4*x:4*y]
    old,new=labels(0)
    if old==new:raise ValueError("Edited judgment is missing from the trained tokens")
    old,new=labels(turn-1)
    if turn>1 and (spans[0][1]>spans[turn-1][0] or old!=new):
        raise ValueError("The supervised action changed or its new cue lies outside its input")


def build(cycle,parent,version,slot):
    from error_structure import PROTOCOL as local_protocol
    from transition_retry import fitted_count
    src=dataset(parent);out=dataset(version);log=revision(cycle)
    proof=verify(log,version,slot);n=fitted_count(cycle)
    order=order_of(parent);fit=set(order[:n]);entries={v["id"]:v for v in stream(log/(version+"-ledger.jsonl.gz"))}
    local=proof.get("authoring_protocol")==local_protocol
    from reviewed_cot import PROTOCOL as prefix_protocol
    prefix=proof.get("prefix_protocol")==prefix_protocol
    selected=proof["selected_originals"] if local else TARGET
    if len(entries)!=selected or not set(entries)<=fit:raise ValueError("The entire panel must belong to the fitted sample")
    if local:
        from local_cot import apply
        choices={v["id"]:v for v in read(log/"structure-cot-panel.json")["cases"]}
        changed={k for k,v in entries.items() if v["ops"]}
        if set(choices)!=set(entries) or len(changed)!=proof["actual_changed"]:raise ValueError("Edit counts differ")
        normalized={}
    else:
        changed=set(entries)
        normalized={k:question({"messages":[{"role":"user","content":v["answer"]["question"]}]}) for k,v in entries.items()}
        if len(set(normalized.values()))!=selected or set(normalized.values()) & forbidden(parent)[1]:raise ValueError("Regenerated questions collide or overlap held-out data")
    new_questions=set(normalized.values());ready=read(src/"data/READY.json");original=ready["splits"]["train"]
    original_source_sha=original["source_sha256"];original_tokens_sha=original["tokens_sha256"]
    for f,k in (("delivery/train.messages.jsonl","source_sha256"),("data/train.i32","tokens_sha256"),("data/train.index.json","index_sha256")):
        if digest(src/f)!=original[k]:raise ValueError("Parent source changed")
    freeze(out/"owner.json",{"run":read(RUN/"identity.json")["id"],"version":version})
    data=out/"data";delivery=out/"delivery";data.mkdir(exist_ok=True);delivery.mkdir(exist_ok=True)
    tok=data/"train.i32";msgs=delivery/"train.messages.jsonl";meta=read(src/"data/train.index.json")
    hist=[];seen=set();offset=0;labeled=0;unchanged=hashlib.sha256();unchanged_tokens=hashlib.sha256()
    encode=encoder()
    with tempfile.TemporaryDirectory(dir=workspace(cycle)) as tmp, (src/"delivery/train.messages.jsonl").open("rb") as lines, \
         (src/"data/train.i32").open("rb") as base_tokens, msgs.with_suffix(".tmp").open("wb") as m, tok.with_suffix(".tmp").open("wb") as t:
        eng=load_engine(Path(tmp))
        for raw,idx in zip(lines,meta,strict=True):
            row=json.loads(raw);key=row["id"]
            if idx["id"]!=key or key in seen:raise ValueError("Unexpected row order or duplicate")
            seen.add(key);new_meta={**idx,"offset":offset}
            if key in changed:
                v=entries[key]
                if data_digest(row)!=v["source_sha256"]:raise ValueError("Source answer identity changed")
                if local:
                    case={**choices[key],"target":v["decision_target"]} if prefix else choices[key]
                    updated=apply(row,case,v["ops"])
                else:
                    updated=reconstruct(row,v["answer"],v["answer"]["question"])
                if data_digest(updated)!=v["result_digest"]:raise ValueError("Teacher answer and fitted row differ")
                validate_trace(eng,updated)
                ids,good,bad,ct=encode(eng.TOK,updated)
                if bad or len(good)!=len(row["supervised_message_indices"]) or len(ids)>32768:raise ValueError("Invalid grading mask or token limit")
                payload=struct.pack(f"<{len(ids)}i",*ids);m.write((packed(updated)+"\n").encode())
                if prefix:
                    verify_labeled_decision(base_tokens,idx,payload,good,v["decision_target"]["turn"])
                    labeled+=1
                new_meta.update(length=len(ids),label_spans=good,masked_token_spans=bad,
                                completion_tokens=sum(b-a for a,b in good),tool_call_tokens=ct)
            else:
                if key in entries and entries[key]["result_digest"]!=data_digest(row):raise ValueError("Unedited original differs")
                if question(row) in new_questions:raise ValueError("Regenerated question duplicates another training row")
                base_tokens.seek(idx["offset"]*4);payload=base_tokens.read(idx["length"]*4)
                if len(payload)!=idx["length"]*4:raise ValueError("Truncated original tokens")
                m.write(raw);unchanged.update(raw);unchanged_tokens.update(payload)
            t.write(payload);offset+=new_meta["length"];hist.append(new_meta)
        if seen!=set(order):raise ValueError("Training pool IDs changed")
        for handle in (m,t):handle.flush();os.fsync(handle.fileno())
    msgs.with_suffix(".tmp").replace(msgs);tok.with_suffix(".tmp").replace(tok)
    write(data/"train.index.json",hist);write(data/"train-order.json",order)
    train=ready["splits"]["train"];lens=sorted(x["length"] for x in hist)
    train.update(source_sha256=digest(msgs),tokens_sha256=digest(tok),index_sha256=digest(data/"train.index.json"),
                 tokens=offset,completion_tokens=sum(x["completion_tokens"] for x in hist),tool_call_tokens=sum(x["tool_call_tokens"] for x in hist),
                 max_tokens=lens[-1],p95=lens[int(.95*(len(lens)-1))])
    train["tool_call_fraction"]=train["tool_call_tokens"]/train["completion_tokens"]
    for f in ("data/val.i32","data/val.index.json","delivery/val.messages.jsonl"):
        path=out/f;origin=SOURCE/f
        if os.name == "nt":
            # Unprivileged Windows users may create hard links on the same volume.
            if not path.exists():
                path.hardlink_to(origin)
            if not path.samefile(origin):
                raise ValueError("Validation reference changed")
        else:
            if not path.exists():
                path.symlink_to(origin)
            if not path.is_symlink() or path.resolve(strict=True) != origin.resolve(strict=True):
                raise ValueError("Validation reference changed")
    order_log=log/(version+"-order.jsonl.gz");archive(order_log,({"id":k} for k in order))
    by_id={x["id"]:x for x in hist};subsets={}
    for count in CFG["values"]["train_examples"]:
        rows=[by_id[k] for k in order[:count]]
        binary=(json.dumps(rows,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode()
        subsets[str(count)]={"index_sha256":hashlib.sha256(binary).hexdigest(),"ids_sha256":data_digest(order[:count])}
    for other in (30,31,32,33):
        f=log/f"c{cycle:02d}-decision-{other}-audit.json"
        if other!=slot and f.exists():
            a=read(f)
            if local and (a["panel_sha256"]!=proof["panel_sha256"] or a["profile_sha256"]!=proof["profile_sha256"]):
                raise ValueError("Conditions used a different structural panel")
            if (proof.get("arm_design") and proof["actual_changed"]==TARGET and a["actual_changed"]==TARGET
                    and a["messages_sha256"]==train["source_sha256"]):
                raise ValueError("Two fully edited arms produced identical fitted training data")
            if a["subset_ids"]!=data_digest(order[:n]) or (not local and (
                    a["messages_sha256"]==train["source_sha256"] or a["unchanged_messages_sha256"]!=unchanged.hexdigest()
                    or a["unchanged_tokens_sha256"]!=unchanged_tokens.hexdigest())):
                raise ValueError("Unmatched conditions or duplicate complete corpus")
    if local and not changed and (train["source_sha256"]!=original_source_sha or train["tokens_sha256"]!=original_tokens_sha):
        raise ValueError("Control is not byte-identical to the source")
    freeze(log/(version+"-audit.json"),{**proof,"protocol":DESIGN,"changed_in_fit":len(changed),"new_verified":0 if local else TARGET,"fitted_subset":n,
           **({"verified_plan_training_labels":labeled,"verified_target_training_labels":labeled} if prefix else {}),
           "unchanged_in_fit":n-len(changed),"unchanged_pool":len(hist)-len(changed),"unchanged_messages_sha256":unchanged.hexdigest(),
           "unchanged_tokens_sha256":unchanged_tokens.hexdigest(),"episodes":len(hist),"subset_ids":data_digest(order[:n]),
           "order_sha256":digest(order_log),"subset_hashes":subsets,"encoder_sha256":ENCODER_SHA,"truncated":0,
           "messages_sha256":train["source_sha256"],"tokens_sha256":train["tokens_sha256"],"evaluation_rows_used_for_training":0})
    ready["method"]="local decision edits on original trajectories" if local else "whole-answer regeneration on a precommitted independent training panel"
    write(data/"READY.json",ready)
