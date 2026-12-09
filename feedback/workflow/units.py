# 학습 문항의 정답 턴에 대한 토큰 단위 오차를 측정하고, OSS가 고친 대화를 기존 토크나이저와 손실 마스크로 다시 인코딩한다.
"""Measure each positive target with the actual adapter, and re-use the frozen SFT encoder."""
import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path

from shared import (CFG, HOME, RUN, SOURCE, data_digest, dataset, digest, freeze, logdir,
                    put, read, records, units_db, worker_rows, write)

ENCODER_SHA = "8a9772373650ab5316650a011b9b0d193e7bbb8f8df32c7d1b61dac586624b19"


# 원래 압축 학습셋 인코더의 파일 해시를 검증한 뒤 같은 encode 함수를 불러온다.
def encoder():
    source=SOURCE.parents[1]/"mcp-cot-compressed-1000-20261113/prepare_compressed.py"
    if digest(source)!=ENCODER_SHA:
        raise ValueError("The upstream mask/token encoder changed")
    spec=importlib.util.spec_from_file_location("ktl_registered_encoder",source)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.encode


# 기본 35B에 사용한 토크나이저를 서버에 보관한 모델 파일에서 읽는다.
def load_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(CFG["base_model"],local_files_only=True)


# 원본과 편집본을 턴별로 비교해 질문, 도구 호출, 결과, 오류 턴 마스크가 보존되고 허용된 계획·근거만 바뀌었는지 검사한다.
def check_invariants(row,new,slot):
    from curriculum import evidence_options
    if {k:v for k,v in row.items() if k!="messages"}!={k:v for k,v in new.items() if k!="messages"}:
        raise ValueError("Episode metadata or the supervision mask was modified")
    good=set(row["supervised_message_indices"])
    eligible=evidence_options(row) if slot==23 else {}
    for i,(a,b) in enumerate(zip(row["messages"],new["messages"],strict=True)):
        # 손실에서 제외한 턴과 사용자·도구 메시지는 원본과 동일해야 한다.
        if i not in good:
            if a!=b: raise ValueError("A question, source, system or masked turn changed")
            continue
        if {k:v for k,v in a.items() if k!="content"}!={k:v for k,v in b.items() if k!="content"}:
            raise ValueError("Message envelope changed")
        old=json.loads(a["content"]); fresh=json.loads(b["content"])
        if set(old)!=set(fresh) or old["tool_calls"]!=fresh["tool_calls"]:
            raise ValueError("Output schema or executable calls changed")
        for source,edited in zip(old.get("plan",[]),fresh.get("plan",[]),strict=True):
            if {k:v for k,v in source.items() if k!="goal"}!={k:v for k,v in edited.items() if k!="goal"}:
                raise ValueError("A dependency, tool or task identifier changed")
            if edited["goal"]!=source["goal"] and not edited["goal"].startswith(source["goal"]):
                raise ValueError("An existing goal or earlier improvement was removed")
        baseline=old["update"]; revised=fresh["update"]
        if {k:v for k,v in baseline.items() if k!="evidence"}!={k:v for k,v in revised.items() if k!="evidence"}:
            raise ValueError("Changed original execution state")
        prev=baseline["evidence"]; now=revised["evidence"]
        if now!=prev and now!=prev+eligible.get(i,[]):
            raise ValueError("Unobserved or removed evidence")


# 정답 이력을 입력한 모델의 다음 토큰 예측을 지도 대상 구간에서만 채점한다. 턴별 정답 수, 평균 음의 로그우도, 주요 불일치를 반환한다.
def unit_scores(backbone,head,tokenizer,arr,row,verify=None):
    import torch
    from torch.nn.functional import cross_entropy
    ids=torch.as_tensor(arr.copy(),dtype=torch.long,device="cuda").unsqueeze(0)
    hidden=backbone(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,
                    return_dict=True).last_hidden_state[0]
    result=[]
    for msg,(a,b) in zip(row["supervised_message_indices"],row["label_spans"],strict=True):
        if not 0<a<b<=ids.shape[1]:
            raise ValueError("Invalid positive token span")
        if verify is not None:
            pos=torch.tensor([a-1],device="cuda")
            ref=verify(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,
                       logits_to_keep=pos,return_dict=True).logits
            if ref.shape[1]!=1 or not torch.allclose(head(hidden[a-1:a]).float(),ref[0].float(),atol=.25,rtol=.025):
                raise ValueError("Selected-token projection differs from model.forward")
            verify=None
        total=correct=0
        errors=[]
        # 라벨 위치 바로 전의 로짓으로 정답 토큰을 예측한다. 큰 어휘 집합 때문에 구간을 나눠 GPU 메모리를 제한한다.
        for start in range(a,b,48):
            stop=min(start+48,b)
            logits=head(hidden[start-1:stop-1]).float()
            gold=ids[0,start:stop]
            losses=cross_entropy(logits,gold,reduction="none")
            pred=logits.argmax(dim=-1)
            total+=losses.sum().item()
            correct+=int((pred==gold).sum().item())
            wrong=(pred!=gold).nonzero().flatten()
            if wrong.numel():
                for j in wrong[losses[wrong].argsort(descending=True)[:2]].tolist():
                    errors.append((float(losses[j]),start-a+j,tokenizer.decode([int(gold[j])]),
                                   tokenizer.decode([int(pred[j])])))
        if not math.isfinite(total):
            raise ValueError("Nonfinite per-turn training diagnostic")
        result.append({"turn":msg,"tokens":b-a,"top1_correct":correct,"mean_nll":round(total/(b-a),5),
                       "mismatches":[{"offset":j,"expected":g,"predicted":v}
                                     for _,j,g,v in sorted(errors,reverse=True)[:3]]})
    return result


# 우승 가중치와 학습 토큰 파일을 확인하고 32문항 직접 실행을 먼저 마친다. 이후 풀 전체의 지도 대상 턴을 측정한다.
def probe(cycle,version,adapter,sha,rank,count,rollout_only=False):
    os.environ["UNSLOTH_RETURN_LOGITS"]="1"
    from unsloth import FastModel
    from train_replay import panel_ids, serve_model
    import numpy as np
    import torch
    if digest(adapter/"adapter_model.safetensors")!=sha:
        raise ValueError("Wrong diagnostic adapter")
    base=dataset(version)
    ready=read(base/"data/READY.json")["splits"]["train"]
    for name,key in (("train.i32","tokens_sha256"),("train.index.json","index_sha256")):
        if digest(base/"data"/name)!=ready[key]:
            raise ValueError("Training diagnostic input changed")
    rows=read(base/"data/train.index.json")
    ids=np.memmap(base/"data/train.i32",mode="r",dtype="<i4")
    seen=set(read(RUN/"data/train-order.json")[:count])
    # 같은 주기 DB에서 완료된 토큰 측정과 직접 실행을 서로 다른 종류로 추적한다.
    with units_db(cycle) as db:
        done={x[0] for x in db.execute("SELECT id FROM units WHERE kind='probe'")}
        jobs=[r for r in worker_rows(rows,rank) if r["id"] not in done]
        replay_ids=set(worker_rows(panel_ids(),rank))
        replay_done={x[0] for x in db.execute("SELECT id FROM units WHERE kind='rollout'")}
        if (rollout_only or not jobs) and replay_ids <= replay_done:
            return
        model,proc=FastModel.from_pretrained(model_name=str(adapter),dtype=torch.bfloat16,load_in_4bit=True,
            load_in_16bit=False,max_seq_length=32768,device_map={"":0},local_files_only=True)
        if not getattr(model,"peft_config",{}) or not getattr(model,"active_adapters",None):
            raise ValueError("No active diagnostic adapter")
        FastModel.for_inference(model)
        model.eval()
        net=model.get_base_model()
        tok=getattr(proc,"tokenizer",proc)
        # 이 시점까지 CPU는 도구 실행을, GPU의 우승 어댑터는 다음 결정 생성을 맡는다.
        if replay_ids - replay_done:
            serve_model(model,tok,cycle,version,rank,count,sha)
            FastModel.for_inference(model)
            model.eval()
        # 오답 중심 주기는 직접 실행만 재개한다. 예전 5,000건 토큰 측정은 호출하지 않는다.
        if rollout_only:
            return
        with torch.inference_mode():
            for index,row in enumerate(jobs):
                start=row["offset"]
                stats=unit_scores(net.model,net.get_output_embeddings(),tok,ids[start:start+row["length"]],
                                  row,verify=net if index==0 else None)
                put(db,"probe",row["id"],{"adapter_sha256":sha,"seen_in_fit":row["id"] in seen,"turns":stats})


# 수락된 편집을 원본 메시지에 재적용하고 토큰·지도 마스크를 만든다. 문항 순서, 지문과 학습 대상 턴 수를 검산한다.
def build(cycle,parent,version,slot):
    import numpy as np
    from curriculum import apply_choices
    src=dataset(parent); out=dataset(version)
    out.mkdir(parents=True,exist_ok=True)
    freeze(out/"owner.json",{"run":read(RUN/"identity.json")["id"],"version":version})
    data=out/"data"; delivery=out/"delivery"
    data.mkdir(exist_ok=True); delivery.mkdir(exist_ok=True)
    src_ready=read(src/"data/READY.json")
    original_rows=read(src/"data/train.index.json")
    order=read(RUN/"data/train-order.json")
    winner=read(logdir(cycle)/"review-ready.json")
    fit_ids=set(order[:winner["train_examples"]])
    if {r["id"] for r in original_rows}!=set(order):
        raise ValueError("Input pool mismatch")
    tok=load_tokenizer(); encode=encoder()
    hist=[]; offset=0; changed=changed_fit=0
    messages_file=delivery/"train.messages.jsonl"; token_file=data/"train.i32"
    with units_db(cycle) as db, messages_file.with_suffix(".tmp").open("w",encoding="utf8") as msgs, token_file.with_suffix(".tmp").open("wb") as tokens:
        for row,meta in zip(records(src),original_rows,strict=True):
            if row["id"]!=meta["id"]:
                raise ValueError("Episode order mismatch")
            item=db.execute("SELECT payload FROM units WHERE kind=? AND id=?",("edit-"+version,row["id"])).fetchone()
            if not item:
                raise ValueError("Missing accepted generation")
            saved=json.loads(item[0])
            new=apply_choices(row,saved["choices"],slot)
            check_invariants(row,new,slot)
            # 생성 당시 남긴 부모·출력 지문을 확인하고 같은 입력이 같은 메시지로 복원되는지 검사한다.
            if data_digest(row)!=saved["parent_digest"] or data_digest(new)!=saved["output_digest"]:
                raise ValueError("Regenerated data differs from the accepted OSS output")
            touched=new!=row
            changed+=int(touched); changed_fit+=int(touched and row["id"] in fit_ids)
            ids,good,bad,ct=encode(tok,new)
            if len(good)!=len(meta["supervised_message_indices"]) or len(bad)!=len(meta["masked_assistant_indices"]):
                raise ValueError("Supervision mask changed")
            np.asarray(ids,dtype="<i4").tofile(tokens)
            msgs.write(json.dumps(new,ensure_ascii=False,separators=(",",":"))+"\n")
            hist.append({**meta,"offset":offset,"length":len(ids),"label_spans":good,"masked_token_spans":bad,
                        "completion_tokens":sum(b-a for a,b in good),"tool_call_tokens":ct})
            offset+=len(ids)
        for f in (msgs,tokens):
            f.flush(); os.fsync(f.fileno())
    # 학습에 들어갈 부분집합에도 실제 편집이 최소 한 건 있어야 개선안을 학습 대상으로 인정한다.
    if not changed_fit or not changed or len(hist)!=len(order):
        raise ValueError("No real curriculum edits in the fitted subset")
    messages_file.with_suffix(".tmp").replace(messages_file); token_file.with_suffix(".tmp").replace(token_file)
    write(data/"train.index.json",hist)
    ready=copy.deepcopy(src_ready)
    ready["splits"]["train"].update(source_sha256=digest(messages_file),tokens_sha256=digest(token_file),
        index_sha256=digest(data/"train.index.json"),tokens=offset,completion_tokens=sum(x["completion_tokens"] for x in hist),
        tool_call_tokens=sum(x["tool_call_tokens"] for x in hist),max_tokens=max(x["length"] for x in hist),
        p95=sorted(x["length"] for x in hist)[int(.95*(len(hist)-1))])
    ready["splits"]["train"]["tool_call_fraction"]=ready["splits"]["train"]["tool_call_tokens"]/ready["splits"]["train"]["completion_tokens"]
    for dest,orig in [(data/"val.i32",SOURCE/"data/val.i32"),(data/"val.index.json",SOURCE/"data/val.index.json"),
                      (delivery/"val.messages.jsonl",SOURCE/"delivery/val.messages.jsonl")]:
        if not dest.exists(): dest.symlink_to(orig)
        if not dest.is_symlink() or dest.resolve(strict=True)!=orig.resolve(strict=True):
            raise ValueError("Invalid shared validation reference")
    write(data/"READY.json",ready)
    train=ready["splits"]["train"]
    indexed={r["id"]:r for r in hist}
    subset_hashes={}
    for n in CFG["values"]["train_examples"]:
        selected=[indexed[k] for k in order[:n]]
        blob=(json.dumps(selected,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode()
        subset_hashes[str(n)]={"index_sha256":hashlib.sha256(blob).hexdigest(),"ids_sha256":data_digest(order[:n])}
    # 서로 다른 이름의 두 개선안이 동일한 메시지 파일을 만들었는지 해시로 검사한다.
    for other in (21,22,23):
        if other==slot: continue
        prev=logdir(cycle)/f"c{cycle:02d}-v{other-20}-audit.json"
        if prev.is_file() and read(prev)["messages_sha256"]==train["source_sha256"]:
            raise ValueError("Duplicate sibling curriculum")
    freeze(logdir(cycle)/(version+"-audit.json"),{"episodes":len(hist),"changed":changed,"changed_in_fit":changed_fit,
        "fitted_subset":len(fit_ids),"masked_turns":sum(len(x["masked_assistant_indices"]) for x in hist),
        "messages_sha256":train["source_sha256"],"source_messages_sha256":src_ready["splits"]["train"]["source_sha256"],
        "tokens_sha256":train["tokens_sha256"],"subset_hashes":subset_hashes,
        "encoder_sha256":ENCODER_SHA,"truncated":0})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    cmd=p.add_subparsers(dest="task",required=True)
    a=cmd.add_parser("probe")
    a.add_argument("--rollout-only",action="store_true")
    for name in ("cycle","rank","count"): a.add_argument("--"+name,type=int,required=True)
    for name in ("version","sha"): a.add_argument("--"+name,required=True)
    a.add_argument("--adapter",type=Path,required=True)
    b=cmd.add_parser("build")
    b.add_argument("--cycle",type=int,required=True); b.add_argument("--slot",type=int,required=True)
    b.add_argument("--parent",required=True); b.add_argument("--version",required=True)
    args=vars(p.parse_args()); task=args.pop("task")
    (probe if task=="probe" else build)(**args)
