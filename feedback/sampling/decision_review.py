"""다섯 후보의 익명 실행을 같은 공개 근거 상태에서 정렬하고 교사의 판단을 근거에 묶는다."""
import argparse
import ast
import json
import random
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from common import round_dir, trial_dir
from curriculum import TeacherValidationExhausted, archive, obj, parallel_write, request
from failure_curriculum import signals, TOPICS, training_diagnostic
from paired import verified_rows
from shared import CFG, PROJECT, RUN, data_digest, freeze, logdir, read, units_db, workspace
from rollout_review import diagnose
from benchmark1500 import cases

PROTOCOL = "decision_contrasts_v2"
STATE_PROTOCOL = "ordered_public_calls_arguments_results_errors_v2"
FOCUS = {30:"설명 추가 없는 대조군",31:"요구 범위·조건",32:"의존성·병렬 실행",33:"근거·완료 판단"}
REVIEW = """익명 실행 기록에서 오답과 성공 실행 또는 검산한 기준 경로가 갈라지는 판단을 검토한다.
각 사건의 공개 근거와 실제 행동을 사용한다. 사건 번호, 주된 유형, 함께 관측된 다른 유형을 제출한다.
확정할 수 없으면 abstain을 제출한다. 실행 한도와 답지 문제는 학습 규칙에서 제외한다."""
# 일반화 경계를 강제한다. 개별 시험 인수나 자유서술이 학습 생성 프롬프트로 넘어가지 않는다.
CONTRACTS = {
    "premature":("미확보 요구가 있고 실행 가능한 조회가 남음","준비된 요구 조회","모든 요구의 근거 또는 확인된 한계 있음","미관측 식별자 사용 금지"),
    "empty_branch":("빈 반환 후 독립 요구가 남음","그 독립 요구를 실행","독립 요구 완료 및 빈 응답 근거 연결","빈 반환에 의존한 후속 조회만 생략"),
    "identifier":("상세 조회 식별자 필요","공개 질문 또는 선행 결과에서 식별자 확인","모든 요청 대상에 근거 연결","인접 행의 식별자 대입 금지"),
    "dependency":("후속 조회에 선행 결과 필요","준비된 분기를 먼저 실행","각 의존 조회의 완료 확인","독립 조회까지 대기시키지 않음"),
    "arguments":("기간·대상·순위 조건이 있는 조회","공개 조건과 실제 호출 인수 대조","요청 범위에 맞는 근거 확보","서로 다른 범위를 같은 결과로 대체하지 않음"),
    "repeat":("요청 근거가 이미 확보됨","남은 독립 요구만 실행","전부 확보됐으면 빈 호출로 종료","다른 대상·기간을 같은 조회로 취급하지 않음"),
    "format":("호출을 실행할 공개 상태","실행 항목과 도구 인수를 짝지어 출력","미완료 항목 없이 유효한 빈 호출","길이 제한은 형식 오류와 구분")}
FIELDS = ("observable_trigger","permitted_action","terminal_condition","exception")


def revision(cycle):
    return logdir(cycle)/PROTOCOL


def observed_batch(decision, calls, errors):
    # The runner's positional IDs bind results to calls even for duplicate names and arguments.
    successes={int(c["id"].rsplit("_",1)[-1]):c for c in calls}
    failures=iter(errors)
    observations=[]
    for pos,call in enumerate(decision.get("parsed_calls") or []):
        if pos in successes:
            output=successes[pos]["output"]
        else:
            failure=next(failures,None)
            if failure is None:  # call/round budget can reject a batch before executing it
                continue
            if failure["call"]!=call:
                raise ValueError("Public error could not be bound to its call")
            message=failure["error"]
            try:
                expr=ast.parse(message,mode="eval").body
                if isinstance(expr,ast.Call) and len(expr.args)==1:
                    literal=ast.literal_eval(expr.args[0])
                    if isinstance(literal,str):message=literal
            except (SyntaxError,ValueError,TypeError):
                pass
            output={"error":message}
        observations.append([call["name"],call["arguments"],output])
    if next(failures,None) is not None:
        raise ValueError("Unmatched execution error")
    return observations


def timeline(case,row,legacy_state=False):
    # 정답 근거의 충족 여부와 모델이 관측한 조회 이력을 따로 기록한다.
    initial = {c["id"] for c in case.get("initial_observations",[])}
    gold = {c["id"]:c for c in case["gold_calls"]}
    matched = defaultdict(set)
    for a in row["equivalence_audit"]: matched[a["actual_id"]].add(a["gold_id"])
    covered = set().union(*(matched[k] for k in initial))
    available = set(initial); evidence = set(); by_turn = defaultdict(list)
    public_history = data_digest([STATE_PROTOCOL,case.get("messages",[]),case.get("initial_observations",[])])
    for c in row["actual_calls"]: by_turn[int(c["id"].split("_")[1])].append(c)
    records = []
    for d in row["decisions"]:
        t=d["round"]
        calls=by_turn[t]; newly=set().union(*(matched[c["id"]] for c in calls))-covered
        ready={k for k,g in gold.items() if k not in covered and
               set(g.get("dependencies",g.get("depends_on",[]))) <= (covered|available)}
        # 반환값이 달라지면 동일 상태로 간주하지 않는다. 민감한 값은 불투명한 지문으로만 비교한다.
        if legacy_state:
            state=(tuple(sorted(covered)),tuple(sorted(evidence)))
        else:
            # Private interfaces transform names and outputs. The next actual prompt additionally
            # commits to the public representation the model observed, including tool errors.
            interface_prompt=d["prompt_sha256"] if case.get("private_interface") else None
            state=(tuple(sorted(covered)),public_history,interface_prompt)
        if legacy_state:
            signatures=sorted(data_digest([c["name"],c["output"]]) for c in calls)
            action=(tuple(sorted(newly)),tuple(signatures),d["parsed_calls"]==[])
        else:
            batch=observed_batch(d,calls,[e for e in row["execution_errors"] if e["round"]==t])
            action=(tuple(sorted(newly)),data_digest(batch),d["parsed_calls"]==[])
            if batch:public_history=data_digest([public_history,batch])
        records.append(dict(turn=t+1,state=state,action=action,ready=ready,covered=set(covered),
                            newly=newly,tools=sorted(c["name"] for c in calls),stop=d["parsed_calls"]==[],empty=False if not t else
                            any(c["output"].get("rows")==[] or c["output"].get("found") is False for c in by_turn[t-1]),
                            errors=[e["error"] for e in row["execution_errors"] if e["round"]==t],
                            parsed=d["parsed_calls"] is not None,capped=d["finish_reason"]=="length"))
        covered.update(newly)
        for c in calls:
            available.add(c["id"])
            if legacy_state:evidence.add(data_digest([c["name"],c["output"]]))
    return records


def divergence(case, bad, peers):
    diag=diagnose(case,bad,32768,CFG["max_new_tokens"])
    observed=signals(diag)
    witnesses=defaultdict(list)
    for peer in peers:
        for turn in timeline(case,peer): witnesses[turn["state"]].append(turn)
    missing=set(bad["missing_gold_ids"])
    for turn in timeline(case,bad):
        alternatives=witnesses.get(turn["state"],[])
        labels=set()
        if turn["stop"] and missing: labels.add("premature")
        if turn["empty"] and turn["stop"] and turn["ready"] & missing:
            # 독립임을 확인할 수 없는 빈 결과는 단순 조기 종료로 남긴다.
            prior_empty={c["id"] for c in bad["actual_calls"] if int(c["id"].split("_")[1])==turn["turn"]-2 and
                         (c["output"].get("rows")==[] or c["output"].get("found") is False)}
            empty_requirements={a["gold_id"] for a in bad["equivalence_audit"] if a["actual_id"] in prior_empty}
            if any(g["id"] in turn["ready"] & missing and not empty_requirements.intersection(
                    g.get("dependencies",g.get("depends_on",[]))) for g in case["gold_calls"]): labels.add("empty_branch")
        if any("unobserved_identifier" in e for e in turn["errors"]): labels.add("identifier")
        if any("repeated_call_loop" in e for e in turn["errors"]): labels.add("repeat")
        if not turn["parsed"] and not turn["capped"]: labels.add("format")
        different=[s for s in alternatives if s["action"]!=turn["action"] and s["newly"] & missing & turn["ready"]]
        if different and not turn["newly"] and not turn["stop"]:
            labels.update(set(observed["observed"]) & {"arguments","dependency"})
        if labels:
            def public_action(x):
                return {"turn":x["turn"],"action":"stop" if x["stop"] else "call_or_parse",
                        "tools":x["tools"],"new_requirements_covered":len(x["newly"]),"ready":len(x["ready"])}
            witnesses_unique={data_digest(public_action(x)):public_action(x) for x in alternatives}
            return dict(turn=turn["turn"],labels=sorted(labels),same_public_state=bool(alternatives),
                        state_protocol=STATE_PROTOCOL,state_sha256=data_digest(turn["state"]),
                        peer_progress=bool(different),prior_empty=turn["empty"],ready=len(turn["ready"]),
                        already_covered=len(turn["covered"]),action="stop" if turn["stop"] else "call_or_parse",
                        failed_decision=public_action(turn),reference_decisions=[witnesses_unique[k] for k in sorted(witnesses_unique)],
                        observed=observed)
    return dict(turn=diag["termination"]["turn"] or 0,labels=["budget" if "budget" in observed["observed"] else "other"],
                same_public_state=False,peer_progress=False,observed=observed)


def oracle(engine,case):
    # 공개 식별자가 준비된 단계만 제출한다. 실제 동결 test MCP·실행기·채점기가 모두 승인해야 기준 경로로 쓴다.
    from curriculum import packed
    initial={o["id"] for o in case.get("initial_observations",[])}
    done=set(initial); targets={x["id"]:x for x in case["gold_calls"]}; notes=[]
    private=case.get("private_interface")
    if private: return None,"unsupported_private_oracle"
    while set(targets)-done:
        ready=[g for k,g in targets.items() if k not in done and set(g.get("dependencies",g.get("depends_on",[])))<=done]
        if not ready: return None,"unresolved_reference_dependencies"
        notes.append([{"name":g["name"],"arguments":g["arguments"]} for g in ready])
        done.update(g["id"] for g in ready)
    notes.append([]); stream=iter(notes)
    def generate(ids):
        calls=next(stream,[]); raw=packed({"tool_calls":calls})
        return dict(text=raw,prompt_tokens=len(ids),completion_tokens=len(engine.TOK(raw,add_special_tokens=False)["input_ids"]),finish_reason="stop")
    engine.generate=generate
    result=engine.evaluate(case)
    if result["flags"] or result["execution_errors"] or not result["policy_success"]:
        return None,"reference_replay_failed"
    return result,"reference_replayed"


def collect_cpu(cycle):
    import gzip
    from train_replay import load_engine
    log=revision(cycle);log.mkdir(parents=True,exist_ok=True)
    panel={r["id"]:r for r in cases()}; prompts=read(RUN/"provenance/policy1500/initial-prompt-sha.json")
    slots=read(logdir(cycle)/"parameters.json")["slots"]
    if len(slots)!=len(set(slots)) or len(slots)!=5: raise ValueError("Expected five parameter arms")
    # 두 번 스트리밍해 성공 5건인 문항의 원문을 메모리에 쌓지 않는다.
    failed=set(); metrics=[]; hashes=[]
    for slot in slots:
        m=read(trial_dir(round_dir(cycle),slot)/"metrics.json");metrics.append(m);hashes.append(m["adapter_sha256"])
        ids={k for k,r in verified_rows(m,panel,prompts) if not r["policy_success"]}
        if len(ids)!=1500-m["correct"]: raise ValueError("Official error count mismatch")
        failed.update(ids)
    inputs=defaultdict(list)
    for m in metrics:
        for k,row in verified_rows(m,panel,prompts):
            if k in failed:inputs[k].append(row)
    bundles=[];counts=Counter()
    with tempfile.TemporaryDirectory(dir=workspace(cycle)) as tmp:
        engine=load_engine(Path(tmp));engine.backend.SPLIT="test";engine.backend.data.cache_clear()
        for k,attempts in sorted(inputs.items()):
            peers=[r for r in attempts if r["policy_success"]]; bad=[r for r in attempts if not r["policy_success"]]
            kind="successful_peer" if peers else "common_failure"
            if not peers:
                ref,kind=oracle(engine,panel[k])
                if ref:peers=[ref]
            events=[divergence(panel[k],r,peers) for r in bad]
            random.Random(data_digest([PROTOCOL,k,cycle])).shuffle(events)
            for i,event in enumerate(events):event["event"]=f"e{i+1}"
            bundles.append(dict(id=data_digest([PROTOCOL,cycle,k]),reference=kind,successes=len(attempts)-len(bad),events=events))
            counts[kind]+=1;counts["failed_attempts"]+=len(bad)
    archive(log/"review-input.jsonl.gz",bundles)
    freeze(log/"coverage.json",{"unique":len(bundles),"counts":dict(counts),"parameter_adapters":hashes})


def review(bundle):
    events=bundle["events"]
    actionable=[e for e in events if set(e["labels"])&CONTRACTS.keys() and e["same_public_state"]]
    if not actionable or bundle["reference"] not in ("successful_peer","reference_replayed"):
        return {"status":"unresolved","reference":bundle["reference"],"event":None}
    labels=sorted({v for e in actionable for v in e["labels"] if v in CONTRACTS})
    by_id={e["event"]:e for e in actionable}
    enum=lambda v:{"type":"string","enum":v}
    schema=obj({"event":enum([*by_id,"abstain"]),"primary":enum([*labels,"abstain"]),"secondary":enum([*labels,"none"])})
    def check(x):
        if set(x)!={"event","primary","secondary"}:raise ValueError("Submit event, primary and secondary")
        if x["event"]=="abstain" and x["primary"]=="abstain" and x["secondary"]=="none":return
        if x["event"] not in by_id:raise ValueError("To abstain submit event=abstain, primary=abstain, secondary=none")
        permitted=sorted(set(by_id[x["event"]]["labels"]) & CONTRACTS.keys())
        if x["primary"] not in permitted or (x["secondary"]!="none" and
                (x["secondary"]==x["primary"] or x["secondary"] not in permitted)):
            raise ValueError(f"{x['event']} allows {', '.join(permitted)}. Use one for primary; use none or a different allowed label for secondary")
    receipts=[];answers=[]
    for i,event_list in enumerate((actionable,list(reversed(actionable)))):
        inp={"reference":bundle["reference"],"successful_peers":bundle["successes"],"events":event_list}
        seed=int(bundle["id"][:7],16)
        try:
            ans,receipt=request(REVIEW,inp,"review_observed_turn",schema,check,seed)
        except TeacherValidationExhausted as exc:
            # 이 문항을 보류로 확정해 저장한다. 확인되지 않은 분류는 규칙 생성이나 이후 학습에 쓰지 않는다.
            receipts.append({"validation_exhausted":True,"seed_start":seed,"view":i+1,"corrections":exc.corrections})
            return dict(status="abstained",reference=bundle["reference"],turn=None,event="abstain",
                        primary="abstain",secondary="none",reason="teacher_validation_exhausted",
                        receipts=receipts,accepted_views=answers)
        receipts.append(receipt);answers.append(ans)
        if len(actionable)==1:break
    first=answers[0]
    consistent=all(a==first or (a["primary"]==first["primary"] and a["secondary"]==first["secondary"] and
        by_id.get(a["event"],{}).get("turn")==by_id.get(first["event"],{}).get("turn")) for a in answers)
    return dict(status="verified" if consistent and first["event"]!="abstain" else "abstained",
                reference=bundle["reference"],turn=by_id.get(first["event"],{}).get("turn"),**first,receipts=receipts)


def prepare(cycle,parent,best,adapter):
    import gzip
    from cycle import status
    from contextlib import nullcontext
    from experiment import command
    from machine import environment,teacher
    log=revision(cycle); stage=workspace(cycle);stage.mkdir(parents=True,exist_ok=True)
    freeze(stage/"owner.json",{"cycle":cycle,"run":read(RUN/"identity.json")["id"]})
    training_diagnostic(cycle,parent,best,adapter)
    if not (log/"coverage.json").exists():
        args=[CFG["teacher_python"],"-B","-u",str(PROJECT/"refinement/decision_review.py"),str(cycle)]
        if command(args,stage,environment([],"policy-client"),log/"collect.log").wait():raise RuntimeError("Decision collection failed")
    with gzip.open(log/"review-input.jsonl.gz","rt",encoding="utf8") as f: bundles=list(map(json.loads,f))
    status("reviewing_paired_decisions",round=cycle,review_target=len(bundles))
    with units_db(cycle) as db:
        known={k for k, in db.execute("select id from units where kind=?",(PROTOCOL,))}
        if any(b["id"] not in known for b in bundles):
            with teacher(log):
                parallel_write(db,PROTOCOL,bundles,review)
        reviewed={k:json.loads(v) for k,v in db.execute("select id,payload from units where kind=?",(PROTOCOL,))}
    if set(reviewed)!={b["id"] for b in bundles}:raise ValueError("Missing decisions")
    archive(log/"reviews.jsonl.gz",({"id":k,**v} for k,v in sorted(reviewed.items())))
    counts=Counter(v["primary"] for v in reviewed.values() if v["status"]=="verified")
    rules={}
    if counts:
        # 교사는 동반 오류 및 해당 턴의 신호로 적용 예외를 정한다. 요구를 삭제하는 자유 문구는 계약에 들어갈 수 없다.
        system="같은 주된 오류를 보인 관측 사건들을 종합하라. 고정된 판단 규칙의 네 필드를 보존하고 함께 적용할 예외 하나를 고르라. 자료가 부족하면 primary_only를 고르라."
        missing_rules=any(not (log/("rule-"+k+".json")).is_file() for k in counts)
        with teacher(log) if missing_rules else nullcontext():
            for k in sorted(counts):
                target=log/("rule-"+k+".json")
                group=[v for v in reviewed.values() if v["status"]=="verified" and v["primary"]==k]
                counts2=Counter(v["secondary"] for v in group if v["secondary"] in CONTRACTS and v["secondary"]!=k)
                options=["primary_only",*sorted(counts2)]
                inputs={"primary":dict(zip(FIELDS,CONTRACTS[k])),"secondary_exceptions":{c:CONTRACTS[c][3] for c in counts2},
                        "support":len(group),"counts":dict(counts2),"decision_turns":dict(Counter(str(v["turn"]) for v in group))}
                if not target.is_file():
                    def check(x):
                        if x.get("exception_key") not in options:raise ValueError("Unwitnessed rule")
                    answer,receipt=request(system,inputs,"generalize_decision_rule",obj({"exception_key":{"type":"string","enum":options}}),
                                           check,int(data_digest([cycle,k])[:7],16))
                    key=answer["exception_key"]
                    freeze(target,{"input":inputs,"system":system,"receipt":receipt,"rule":{**inputs["primary"],
                          "additional_exception":None if key=="primary_only" else CONTRACTS[key][3]}})
                rules[k]=read(target)["rule"]
    n=best["parameters"]["train_examples"]
    from qa_panel import TARGET
    from step_curriculum import active as step_active
    actionable=bool(rules)
    target=TARGET if step_active(cycle) else n//10
    freeze(log/"review-ready.json",dict(protocol=PROTOCOL,review_system=REVIEW,coverage=read(log/"coverage.json"),
            verified_counts=dict(counts),lessons=rules,actionable=actionable,train_examples=n,
            generation_target=target if actionable else 0,parent=parent,adapter_sha256=best["adapter_sha256"]))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("cycle",type=int);collect_cpu(p.parse_args().cycle)

