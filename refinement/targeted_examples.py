# 오답의 일반 유형으로 학습 분할의 독립된 두 과제를 고르고, 실제 MCP로 검산한 새 복합 문항을 만든다.
import argparse
import hashlib
import json
import math
import os
import random
import shutil
import tempfile
from collections import Counter

from curriculum import (STR, apply_choices, archive, choices_for, obj, packed, parallel_write,
                        plan_of, request)
from data import question
from experiment import command
from machine import environment, teacher
from shared import (CFG, DESIGN, PROJECT, RUN, SOURCE, data_digest, dataset, digest, freeze, logdir,
                    pointer, question_text, read, records, steps, units_db, workspace, write)
from train_replay import execute, load_engine
from units import ENCODER_SHA, encoder, load_tokenizer

AUTHOR = """학습 분할에서 새로 조합한 MCP 문항에 맞는 구체적인 실행 절차를 작성하라. 평가에서
일반화한 판단 규칙과 이 버전의 초점을 적용한다. 가능한 단계 중 하나를 골라, 고른 목표의 anchor를
그대로 포함한 짧은 한국어 절차를 적어라. 관측 전 식별자·수치·조회 결과를 만들어내지 않는다."""
BRIDGES = ("별도로 다음 요청도 함께 확인해 주세요.", "두 번째 분석 대상에 대해서도 아래 내용을 조사해 주세요.",
           "앞선 대상과 구분하여 다음 분석도 부탁드립니다.", "다음 요청도 각각의 조건에 맞춰 함께 처리해 주세요.")


# 원본 풀과 이전 주기의 신규 문항을 모두 유지한 채, 실제 N건 학습 안에 새 문항을 고르게 배치한다.
def mix_order(previous, added, n):
    if len(set(previous+added))!=len(previous)+len(added) or not 0<len(added)<n<=len(previous):
        raise ValueError("Invalid paired curriculum order")
    positions={(k*n)//len(added)-1 for k in range(1,len(added)+1)}
    old=iter(previous); new=iter(added)
    order=[next(new) if i in positions else next(old) for i in range(n)]
    return order+list(old)


# 지도 턴의 실제 호출과 근거 포인터를 뽑는다. 복구 오류가 마스킹된 원본은 새 정답 조립에 사용하지 않는다.
def donor(row):
    if row["masked_assistant_indices"] or len([m for m in row["messages"] if m["role"]=="user"])!=1:
        return None
    plan=plan_of(row); tasks={t["id"]:t for t in plan}
    if not 1<=len(tasks)<=6 or len(tasks)!=len(plan): return None
    calls={}; references={}; seen={}
    for idx,turn in steps(row):
        for ev in turn["update"]["evidence"]:
            rid=ev["requirement"]
            if seen.get(ev["call_id"])==rid and ev["pointer"]:
                refs=references.setdefault(rid,[])
                if ev["pointer"] not in refs: refs.append(ev["pointer"])
        if not turn["tool_calls"]: continue
        observed=json.loads(row["messages"][idx+1]["content"])["results"]
        for rid,call,obs in zip(turn["update"]["execute"],turn["tool_calls"],observed,strict=True):
            if rid in calls or rid not in tasks or tasks[rid]["tool"]!=call["name"]: return None
            if call["name"]!=obs["tool"] or call["arguments"]!=obs["arguments"] or "error" in obs["output"]: return None
            calls[rid]=(call,obs["output"]); seen[obs["call_id"]]=rid
    if set(calls)!=set(tasks) or set(references)!=set(tasks): return None
    callsig={data_digest(c) for c,_ in calls.values()}
    if len(callsig)!=len(calls): return None
    return {"id":row["id"],"question":question_text(row),"system":row["messages"][0],"tasks":plan,"calls":calls,
            "refs":references,"signatures":callsig,"dependent":any(t["after"] for t in plan),
            "empty":any(o.get("rows")==[] or o.get("found") is False for _,o in calls.values())}


# 서로 다른 두 과제의 요구 ID를 새로 매기고, 실제 선행 조건이 확보된 조회를 턴마다 함께 실행한다.
def compose(first,second,bridge,backend):
    if first["system"]!=second["system"] or first["signatures"] & second["signatures"]:
        raise ValueError("Incompatible or repeated work across donors")
    key="AUG-"+data_digest(sorted([first["id"],second["id"]]))[:23]
    messages=[first["system"],{"role":"user","content":first["question"]+"\n\n"+bridge+" "+second["question"]}]
    plan=[];calls={};refs={}
    for item in (first,second):
        mapping={t["id"]:"r"+str(len(plan)+n) for n,t in enumerate(item["tasks"],1)}
        for t in item["tasks"]:
            rid=mapping[t["id"]]
            plan.append({**t,"id":rid,"after":[mapping[d] for d in t["after"]]})
            calls[rid]=item["calls"][t["id"]]; refs[rid]=item["refs"][t["id"]][:2]
    done=[];ev=[];positive=[];turn=0
    while True:
        remaining=[t for t in plan if t["id"] not in done]
        ready=[t["id"] for t in remaining if all(d in done for d in t["after"])]
        if remaining and not ready:raise ValueError("Unsupported dependency cycle")
        state={"done":list(done),"remaining":[t["id"] for t in remaining],"execute":ready,"evidence":list(ev)}
        note={"plan":plan} if not turn else {}
        note.update(update=state,tool_calls=[calls[i][0] for i in ready])
        positive.append(len(messages)); messages.append({"role":"assistant","content":packed(note)})
        if not remaining:break
        observations=[]
        for pos,rid in enumerate(ready):
            call,stored=calls[rid]
            value=backend.clean(backend.backend.TOOLS[call["name"]](**call["arguments"]))
            if value!=backend.clean(stored):raise ValueError("Train MCP result differs from the recorded source")
            cid=f"t{turn}_{pos}"
            observations.append({"call_id":cid,"tool":call["name"],"arguments":call["arguments"],"output":value})
            for ptr in refs[rid]:
                pointer(value,ptr); ev.append({"requirement":rid,"call_id":cid,"pointer":ptr})
        messages.append({"role":"tool","tool_call_id":f"t{turn}","content":packed({"results":observations})})
        done.extend(ready);turn+=1
    return {"id":key,"messages":messages,"supervised_message_indices":positive,
            "masked_assistant_indices":[],"mode":"targeted_augmented","parent_mode":"preserved"}


# 기존 폐루프 실행기에 새 정답 행동을 공급해 별도 재실행한다. 관측되지 않은 식별자·누락·잘린 실행은 통과하지 못한다.
def validate_trace(engine,row):
    notes=iter([row["messages"][i]["content"] for i in row["supervised_message_indices"]])
    def replay(ids):
        note=next(notes)
        return {"text":note,"prompt_tokens":len(ids),"completion_tokens":len(engine.TOK(note,add_special_tokens=False)["input_ids"]),
                "finish_reason":"stop"}
    diag=execute(engine,row,replay)
    if (next(notes,None) is not None or not diag["success"] or diag["premature"] or diag["execution_errors"]
            or diag["termination"]["strict_plan_error"] or diag["context"]["blocked_turn"]):
        raise ValueError("New gold trace failed the real train-split MCP replay")


# 문항별 오답 원문을 읽지 않는다. 검증셋·검증용 학습 모니터의 질문 지문은 중복 배제에만 사용한다.
def prepare_pairs(cycle,parent):
    from benchmark1500 import cases
    ready=read(logdir(cycle)/"review-ready.json"); stage=workspace(cycle); dest=stage/"paired-cases.jsonl.gz"
    manifest=logdir(cycle)/"paired-scenarios.json"
    if manifest.is_file():
        if digest(dest)!=read(manifest)["bundle_sha256"]:raise ValueError("Paired examples changed")
        return
    idx={i["id"]:i for i in read(SOURCE/"data/train.index.json")}
    forbid={question({"messages":[{"role":"user","content":c["question"]}]}) for c in cases()}
    with (SOURCE/"delivery/val.messages.jsonl").open(encoding="utf8") as f:
        forbid.update(question(json.loads(line)) for line in f)
    existing=set();pool=[]
    for row in records(dataset(parent)):
        q=question(row)
        if q in forbid:raise ValueError("Training and evaluation question overlap")
        existing.add(q)
        if row["id"] not in idx or idx[row["id"]]["length"]>8500:continue
        d=donor(row)
        if d is not None:pool.append(d)
    original_ids={m["id"] for m in read(dataset(parent)/"data/train.index.json")}
    rng=random.Random(data_digest(["five-errors",cycle,parent])); pool.sort(key=lambda x:x["id"])
    topics=sorted(ready["lessons"]); weights=[math.sqrt(ready["categories"][t]) for t in topics]
    target=ready["generation_target"]; items=[]; seen=set(original_ids); fingerprints=set();rejected=Counter()
    pools={t:[d for d in pool if (t!="empty_branch" or d["empty"]) and
             (t not in ("identifier","dependency") or d["dependent"])] for t in topics}
    if any(not p for p in pools.values()):raise ValueError("No training donors for an observed failure type")
    with tempfile.TemporaryDirectory(dir=stage) as tmp:
        from pathlib import Path
        eng=load_engine(Path(tmp)); tok=eng.TOK; encode=encoder()
        for _ in range(target*100):
            topic=topics[len(items)] if len(items)<len(topics) else rng.choices(topics,weights)[0]
            a,b=rng.choice(pools[topic]),rng.choice(pool)
            try:
                row=compose(a,b,rng.choice(BRIDGES),eng); q=question(row)
                if row["id"] in seen or q in forbid or q in existing or q in fingerprints:continue
                validate_trace(eng,row)
                # CoT 편집 여유를 두고 잘림 없이 인코딩할 수 있는 사례만 고른다.
                ids,*_=encode(tok,row)
                if len(ids)>30000:continue
            except (ValueError,AssertionError,KeyError,IndexError,StopIteration) as error:
                rejected[str(error)[:100] or type(error).__name__]+=1;continue
            items.append({"id":row["id"],"topic":topic,"donors":[a["id"],b["id"]],"row":row})
            seen.add(row["id"]);fingerprints.add(q)
            if len(items)==target:break
    if len(items)!=target:raise ValueError(f"Only {len(items)} verified pairs for {target}; reasons={rejected}")
    archive(dest,items)
    freeze(manifest,{"parent":parent,"target":target,"bundle_sha256":digest(dest),"rejected":dict(rejected),
          "pairs":[{k:item[k] for k in ("id","topic","donors")} for item in items]})


# 실제 문항과 이 버전에 허용된 선택지만 OSS에 보낸다. 형식 재시도 뒤에는 검증된 대안 중 교사가 직접 선택한다.
def author(item,slot,rule,system):
    row=item["row"]; plan=plan_of(row); offered=choices_for(row,slot); options=[]
    for t in plan:
        anchor=t["goal"].partition(" · 절차 ")[0].strip()[:18].strip()
        if len(anchor)<2:continue
        for key,method in offered[t["id"]].items():
            try:
                apply_choices(row,{"goals":[{"id":t["id"],"steps":[{"key":key,"anchor":anchor,
                    "text":anchor+" 항목 "+method}]}],"evidence_turns":[]},slot)
            except ValueError:
                continue
            options.append({"requirement":t["id"],"key":key,"anchor":anchor,"method":method})
    if not options:raise ValueError("No executable teaching choices")
    payload={"question":question_text(row),"steps":plan,"general_rule":rule,"topic":item["topic"],
             "focus":DESIGN["variants"][slot-21],"choices":options}
    seed=int(data_digest([row["id"],slot])[:7],16)
    def selection(k,instruction):
        if type(k)!=int or not 0<=k<len(options):raise ValueError("Invalid offered index")
        chosen=options[k]
        s={"goals":[{"id":chosen["requirement"],"steps":[{"key":chosen["key"],"anchor":chosen["anchor"],
              "text":instruction}]}],"evidence_turns":[]}
        apply_choices(row,s,slot)
        return s
    def check(obj_):
        if set(obj_)!={"index","instruction"}:raise ValueError("Return index and instruction")
        selection(obj_["index"],obj_["instruction"])
    choices={"type":"integer","enum":list(range(len(options)))}
    try:
        result,receipt=request(system,payload,"write_grounded_step",obj({"index":choices,"instruction":STR}),check,seed)
        selected=selection(result["index"],result["instruction"]); tool="write_grounded_step"
    except RuntimeError as err:
        def check_index(value):
            if set(value)!={"index"} or type(value["index"])!=int or not 0<=value["index"]<len(options):
                raise ValueError("Select one listed option")
        result,receipt=request(system,payload,"select_grounded_step",obj({"index":choices}),check_index,seed+19)
        option=options[result["index"]]
        selected=selection(result["index"],option["anchor"]+" 항목 "+option["method"])
        receipt["retried_free_text"]=str(err);tool="select_grounded_step"
    return {"selection":selected,"receipt":receipt,"input":payload,"tool":tool,
            "result_digest":data_digest(apply_choices(row,selected,slot))}


# 이미 검증한 부모 토큰과 전체 원문을 그대로 복사하고 새 문항만 인코딩한다.
def build_version(cycle,parent,version,slot):
    import gzip
    import numpy as np
    from pathlib import Path
    src=dataset(parent);out=dataset(version); log=logdir(cycle);stage=workspace(cycle)
    revised=slot in (30,31,32,33)
    if revised:
        from contrast_data import evidence_ok, graph, vary
        from decision_review import PROTOCOL, revision
        from review_methods import PROTOCOL as written_protocol, apply_procedure
        log=revision(cycle)
    out.mkdir(parents=True,exist_ok=True);freeze(out/"owner.json",{"run":read(RUN/"identity.json")["id"],"version":version})
    data=out/"data";delivery=out/"delivery";data.mkdir(exist_ok=True);delivery.mkdir(exist_ok=True)
    ready=read(src/"data/READY.json"); rows=read(src/"data/train.index.json");spec=read(log/"review-ready.json")
    pf=src/"data/train-order.json"; prev=read(pf if pf.is_file() else RUN/"data/train-order.json")
    token=data/"train.i32";messages=delivery/"train.messages.jsonl"
    if digest(src/"data/train.i32")!=ready["splits"]["train"]["tokens_sha256"] or digest(src/"delivery/train.messages.jsonl")!=ready["splits"]["train"]["source_sha256"]:
        raise ValueError("Parent corpus checksum changed")
    with gzip.open(stage/("decision-cases.jsonl.gz" if revised else "paired-cases.jsonl.gz"),"rt",encoding="utf8") as f:items=list(map(json.loads,f))
    order=mix_order(prev,[r["id"] for r in items],spec["train_examples"])
    with units_db(cycle) as db:
        edits={i:json.loads(s) for i,s in db.execute("select id,payload from units where kind=?",("edit-"+version,))}
    if set(edits)!={r["id"] for r in items}:raise ValueError("Missing OSS-authored examples")
    written_audit={}
    ttmp=token.with_suffix(".tmp");mtmp=messages.with_suffix(".tmp")
    shutil.copyfile(src/"data/train.i32",ttmp);shutil.copyfile(src/"delivery/train.messages.jsonl",mtmp)
    with mtmp.open("rb") as stream:
        stream.seek(-1,2)
        if stream.read()!=b"\n":raise ValueError("Missing parent JSONL record delimiter")
    with tempfile.TemporaryDirectory(dir=stage) as tmp, ttmp.open("ab") as t,mtmp.open("a",encoding="utf8") as m:
        eng=load_engine(Path(tmp));encode=encoder();offset=t.tell()//4
        for item in items:
            edit=edits[item["id"]]
            unchanged=False
            if revised and edit.get("authoring_protocol")==written_protocol:
                unchanged=edit.get("reason") in ("no_verified_topic","method_withheld","procedure_withheld")
                row=item["row"] if unchanged else apply_procedure(item,edit["procedure"])
            else:
                row=vary(item,slot,edit["choice"]) if revised else apply_choices(item["row"],edit["selection"],slot)
            if (slot!=30 and not unchanged and row==item["row"]) or data_digest(row)!=edit["result_digest"]:
                raise ValueError("Unverified treatment edit")
            if revised:
                evidence_ok(row)
                if ([(n["update"],n["tool_calls"]) for _,n in steps(row)]!=[(n["update"],n["tool_calls"]) for _,n in steps(item["row"])]
                    or row["supervised_message_indices"]!=item["row"]["supervised_message_indices"]):
                    raise ValueError("Mismatched actions or supervision across arms")
            validate_trace(eng,row)
            ids,good,bad,ct=encode(eng.TOK,row)
            if bad or len(good)!=len(row["supervised_message_indices"]):raise ValueError("Wrong loss mask")
            np.asarray(ids,dtype="<i4").tofile(t);m.write(packed(row)+"\n")
            plan=plan_of(row); tools=[x["tool"] for x in plan]
            # 서비스 수와 DAG 구조는 조합된 정답에서 다시 계산한다.
            services={("patent" if "patent" in x else "paper" if "paper" in x else "news" if "news" in x else "company") for x in tools}
            roots=sum(not x["after"] for x in plan)
            family=graph(plan) if revised else ("parallel_join" if roots==len(plan) else "parallel_then_depth")
            rows.append({"id":row["id"],"offset":offset,"length":len(ids),"label_spans":good,"masked_token_spans":bad,
                 "supervised_message_indices":row["supervised_message_indices"],"masked_assistant_indices":[],
                 "completion_tokens":sum(b-a for a,b in good),"assistant_turns":len(good),"all_assistant_turns":len(good),
                 "tool_call_tokens":ct,"graph_family":family,"source_count":len(services),"mode":row["mode"],"parent_mode":row["parent_mode"]})
            offset+=len(ids)
        for stream in (m,t):stream.flush();os.fsync(stream.fileno())
    mtmp.replace(messages);ttmp.replace(token);write(data/"train.index.json",rows);write(data/"train-order.json",order)
    tr=ready["splits"]["train"];lens=sorted(x["length"] for x in rows)
    tr.update(n=len(rows),source_sha256=digest(messages),tokens_sha256=digest(token),index_sha256=digest(data/"train.index.json"),
              tokens=sum(lens),completion_tokens=sum(x["completion_tokens"] for x in rows),tool_call_tokens=sum(x["tool_call_tokens"] for x in rows),
              max_tokens=lens[-1],p95=lens[int(.95*(len(rows)-1))],graph_family=dict(Counter(x["graph_family"] for x in rows)),
              source_count=dict(Counter(x["source_count"] for x in rows)),parent_modes=dict(Counter(x["parent_mode"] for x in rows)),
              modes=dict(Counter(x["mode"] for x in rows)),assistant_turns=sum(len(x["supervised_message_indices"]) for x in rows),
              masked_assistant_turns=sum(len(x["masked_assistant_indices"]) for x in rows))
    tr["tool_call_fraction"]=tr["tool_call_tokens"]/tr["completion_tokens"]
    ready["method"]="preserved parent plus independently replayed train-split composite episodes"
    ready["development_feedback"]={"source":"five-candidate 1500-case development benchmark","raw_benchmark_examples_in_sft":0,
                                  "used_aggregate_error_rules":True}
    for p,origin in [(data/"val.i32",SOURCE/"data/val.i32"),(data/"val.index.json",SOURCE/"data/val.index.json"),
                     (delivery/"val.messages.jsonl",SOURCE/"delivery/val.messages.jsonl")]:
        if not p.exists():p.symlink_to(origin)
        if not p.is_symlink() or p.resolve()!=origin.resolve():raise ValueError("Validation reference changed")
    for other in ((30,31,32,33) if revised else DESIGN["candidate_slots"]):
        from shared import version_name
        audit=log/(version_name(cycle,other)+"-audit.json")
        if revised and audit.is_file() and read(audit)["subset_ids"]!=data_digest(order[:spec["train_examples"]]):
            raise ValueError("Four arms must use identical fitted IDs")
        if other!=slot and audit.is_file() and read(audit)["messages_sha256"]==tr["source_sha256"]:
            raise ValueError("Two treatments have the same training corpus")
    # 데이터 삭제 후에도 실제로 읽은 ID와 토큰 인덱스를 검증할 수 있도록 순서와 표본 지문을 남긴다.
    order_log=log/(version+"-order.jsonl.gz")
    archive(order_log,({"id":i} for i in order))
    indexed={r["id"]:r for r in rows}
    subset_hashes={}
    for n in CFG["values"]["train_examples"]:
        selected=[indexed[i] for i in order[:n]]
        wire=(json.dumps(selected,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode()
        subset_hashes[str(n)]={"index_sha256":hashlib.sha256(wire).hexdigest(),"ids_sha256":data_digest(order[:n])}
    if revised and any(e.get("authoring_protocol")==written_protocol for e in edits.values()):
        actual=sum("procedure" in e for e in edits.values())
        if actual==0:raise ValueError("No certified method was added to the training set")
        written_audit={"authored_procedures":actual,"withheld_procedures":dict(Counter(e["reason"] for e in edits.values() if "reason" in e))}
    freeze(log/(version+"-audit.json"),{**written_audit,"protocol":PROTOCOL if revised else "five_candidate_error_review_v1","episodes":len(rows),"changed_in_fit":len(items),
           "fitted_subset":spec["train_examples"],"new_verified":len(items),"preserved_parent":len(prev),
           "messages_sha256":tr["source_sha256"],"tokens_sha256":tr["tokens_sha256"],"subset_ids":data_digest(order[:spec["train_examples"]]),
           "encoder_sha256":ENCODER_SHA,"truncated":0,"evaluation_rows_used_for_training":0,
           "subset_hashes":subset_hashes,"order_sha256":digest(order_log)})
    write(data/"READY.json",ready)


# CPU에서 검산한 공통 사례를 세 버전에서 재사용하고, 교사의 생성 기록 보관 후 독립 학습기로 넘긴다.
def generate_version(cycle,parent,version,slot,best):
    import gzip
    log=logdir(cycle); stage=workspace(cycle); ready=read(log/"review-ready.json")
    ledger=log/(version+"-ledger.jsonl.gz"); audit=log/(version+"-audit.json")
    if audit.is_file() and ledger.is_file():
        if digest(dataset(version)/"delivery/train.messages.jsonl")!=read(audit)["messages_sha256"]:raise ValueError("Generated version changed")
        return
    prefix=[CFG["teacher_python"],"-B","-u",str(PROJECT/"refinement/targeted_examples.py")]
    args=["--cycle",str(cycle),"--parent",parent,"--version",version,"--slot",str(slot)]
    def cpu(task):
        if command(prefix+[task]+args,stage,environment([],"policy-client"),log/(version+"-"+task+".log")).wait():
            raise RuntimeError("Targeted "+task+" failed: "+version)
    if not (log/"paired-scenarios.json").is_file():cpu("pair")
    pair_file=stage/"paired-cases.jsonl.gz"
    if digest(pair_file)!=read(log/"paired-scenarios.json")["bundle_sha256"]:raise ValueError("Changed paired scenarios")
    with gzip.open(pair_file,"rt",encoding="utf8") as f:items=list(map(json.loads,f))
    system=read(log/f"prompt-{slot}.json")["system"]
    kind="edit-"+version
    with units_db(cycle) as db:
        if db.execute("select count(*) from units where kind=?",(kind,)).fetchone()[0]!=len(items):
            with teacher(log):
                parallel_write(db,kind,items,lambda item:author(item,slot,ready["lessons"][item["topic"]],system))
        archive(ledger,({"id":i,**json.loads(v)} for i,v in db.execute("select id,payload from units where kind=? order by id",(kind,))))
    cpu("build")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("pair","build"))
    parser.add_argument("--cycle",type=int,required=True);parser.add_argument("--parent",required=True)
    parser.add_argument("--version",required=True);parser.add_argument("--slot",type=int,required=True)
    a=parser.parse_args()
    if a.action=="pair":prepare_pairs(a.cycle,a.parent)
    else:build_version(a.cycle,a.parent,a.version,a.slot)
