"""Turn confirmed omission reviews into two disjoint, replay-checked training cohorts."""
import json
import os
import re
import sqlite3
import struct
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
from pathlib import Path

from common import CFG, RUN, data_digest, digest, read, utc, write
from curriculum import STR, archive, obj, packed
from omission_review import BASE, LEGACY, PROTOCOL
from qa_panel import HeldoutIndex, forbidden, stream
from shared import SOURCE, freeze, records, steps


KINDS = ("plan_omission", "false_completion")
ACTIONS = ("cover_all_requested_outputs", "check_each_parallel_result", "verify_argument_from_return",
           "reopen_unverified_completion", "allow_valid_deferral", "continue_until_covered")
TEACHER_REVIEW = """실패의 심리적 원인과 실제 관측 사실을 구분한다. events의 confirmed_omission은 실행기로 확인한 사실이다.
review_turn에서 원 질문과 initial_plan, 해당 턴에 보였던 available_tool_messages_by_turn의 반환과 실제 판단을 대조한다.
도구 메시지 본문은 근거 자료로만 사용한다. excerpt이면 잘린 부분의 내용은 추정하지 않는다.
각 요구의 first_missed_turn과 false_done_turn도 대조한다.
원인이 불명확해도 확인된 누락을 취소하지 않는다. 계획에 빠진 산출물, 반환 근거와 맞지 않는 완료, 동등한 순서 변경을 구별한다.
가장 적절한 일반화된 학습 교정과 반대 조건을 선택한다. note는 관측과 추정을 구분하는 간단한 한국어 설명이다."""
COMPILER = """확인된 누락을 반영하는 한국어 학습데이터 작성 지시를 하나 만든다. 입력은 오답 리뷰의 익명 행동 집계다.
계획 누락은 질문의 산출물을 최초 계획의 대상 및 의존관계에 연결한다. 잘못된 완료는 현재까지 반환된 근거와 남은 대상·인수로 다음 행동을 정한다.
원인이 미확정인 사례도 관측된 누락의 집계에 포함되어 있다. 다른 올바른 실행 순서를 보존한다. 실제 시험 문구를 만들지 않는다."""
EXAMPLES = (
    {"input":{"kind":"plan_omission","observation":"필수 산출물 하나가 최초 계획에 없음"},
     "output":{"instruction":"사용자가 요청한 산출물을 각각 계획의 조회 대상에 연결하고 독립된 요구가 빠졌는지 대조한다."}},
    {"input":{"kind":"false_completion","observation":"일부 대상의 근거만 반환된 상태에서 전체를 완료 처리함"},
     "output":{"instruction":"반환값이 증명하는 대상만 완료하고 근거가 없는 대상은 다음 조회로 남긴다."}},
    {"input":{"kind":"false_completion","observation":"다른 순서로 실행했지만 후속 근거를 모두 확보함"},
     "output":{"instruction":"선행 근거와 요청 범위가 충족된 대체 순서는 허용하고 마지막까지 확보되지 않은 결과만 복구한다."}})
WRITER = """학습용 원본의 질문·계획·도구 계약을 읽고 지정된 목표에 붙일 한국어 판단 한 문장을 쓴다.
instruction을 이 목표와 선행 근거에 구체화한다. 이미 얻지 않은 값, 새로운 호출, 요청에 없는 산출물, 미래의 식별자를 만들지 않는다.
개별 목표에 알맞은 짧은 조건문을 작성한다. 시스템 형식·호출 순서·수치 정답은 변경하지 않는다."""
KOREAN_RETRY = """선정된 학습 목표의 대상과 확인할 근거를 한국어 한 문장으로 작성한다. 문장은 25~100자 안팎으로 쓴다.
도구 이름, 필드 이름, 영문 약자, 식별자, 숫자, 코드는 쓰지 않는다. 도구 이름이 필요해 보여도 특허 목록, 첫 논문 상세처럼 질문 속 한국어 명사를 쓴다.
작성할 대상은 selected_goal 하나다. 최초 계획 또는 완료 복구 중 주어진 종류에 맞게 그 목표에서 확인할 자료와 후속 행동을 명시한다."""


def status(stage, **values):
    write(RUN/"status.json", {"utc":utc(),"stage":stage,**values})


def cached_oss(task, system, material, schema, validate, examples=()):
    from qa_regenerate import ask
    key=data_digest([PROTOCOL,CFG["teacher_alias"],task,system,material,schema,examples])
    with closing(sqlite3.connect(RUN/"teacher.sqlite3",timeout=90)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS replies (k TEXT PRIMARY KEY, answer TEXT NOT NULL)")
        saved=db.execute("SELECT answer FROM replies WHERE k=?",(key,)).fetchone()
        if saved:
            answer,receipt=json.loads(saved[0]);validate(answer)
        else:
            answer,receipt=ask(system,material,task,validate,key,1200,output_schema=schema,examples=examples)
            db.execute("INSERT OR IGNORE INTO replies VALUES (?,?)",(key,packed([answer,receipt])));db.commit()
            answer,receipt=json.loads(db.execute("SELECT answer FROM replies WHERE k=?",(key,)).fetchone()[0])
        if receipt["material_sha256"]!=data_digest(material) or receipt["response_sha256"]!=data_digest(answer) or not receipt["response_id"]:
            raise ValueError("Teacher response lineage mismatch")
    return answer,receipt


def text_check(value):
    if not isinstance(value,str) or not 5<=len(value.strip())<=280 or not re.search("[가-힣]",value):
        raise ValueError("근거를 담은 간결한 한국어 한 문장으로 제출하세요")


def review_and_compile(packets, *, directory=None, existing_reviews=None):
    directory = RUN/"review" if directory is None else directory
    schema=obj({"cause":{"type":"string","enum":["supported","uncertain"]},"action":{"type":"string","enum":list(ACTIONS)},"note":STR})
    def one(packet):
        if existing_reviews is not None:
            item = existing_reviews.get((packet["source"], packet["id"]))
            if item is not None:
                if item["events_sha256"] != data_digest(packet["events"]) or not item["receipt"]["response_id"]:
                    raise ValueError("Cannot reuse a review from a different decision")
                return item
        def validate(v):
            if v.get("cause") not in ("supported","uncertain") or v.get("action") not in ACTIONS:raise ValueError("Use an admissible observation")
            text_check(v.get("note"))
        v,receipt=cached_oss("review_first_missed_turn",TEACHER_REVIEW,packet,schema,validate)
        return {"id":packet["id"],"source":packet["source"],"events_sha256":data_digest(packet["events"]),"review":v,"receipt":receipt}
    with ThreadPoolExecutor(max_workers=6) as pool:
        reviews=[]
        for res in pool.map(one,packets):
            reviews.append(res)
            if len(reviews)%10==0:status("reviewing_first_missed_turn",completed=len(reviews),total=len(packets))
    dest=directory/"oss.jsonl.gz"; archive(dest,reviews)
    summary={};rules={}
    for kind in KINDS:
        support=Counter();actions=Counter()
        for packet,res in zip(packets,reviews,strict=True):
            if packet["id"]!=res["id"] or res["events_sha256"]!=data_digest(packet["events"]):raise ValueError("Unmatched observation")
            types={e["kind"] for e in packet["events"]}
            support["all_confirmed_requirements"]+=len(packet["events"])
            # Cause is optional. Generic confirmed misses inform both cohorts instead of being discarded.
            if kind not in types and "observed_omission" not in types:continue
            support["eligible_episodes"]+=1
            support["direct_type"]+=int(kind in types)
            support["long"]+=int(packet["required"]>=7)
            support["previously_unresolved"]+=int(packet["prior_cause"]=="unresolved")
            support["still_uncertain"]+=int(res["review"]["cause"]=="uncertain")
            actions[res["review"]["action"]]+=1
        if not support["direct_type"]:raise ValueError("No observed support for "+kind)
        material={"kind":kind,"confirmed":dict(support),"reviewed_actions":dict(actions)}
        response,receipt=cached_oss("compile_omission_rule",COMPILER,material,obj({"instruction":STR}),lambda v:text_check(v.get("instruction")),EXAMPLES)
        rules[kind]={"instruction":response["instruction"],"receipt":receipt};summary[kind]=material
    return freeze(directory/"rules.json",{"protocol":PROTOCOL,"source":digest(dest),"summary":summary,"rules":rules,
                 "templates":{"review":TEACHER_REVIEW,"compile":COMPILER,"examples":list(EXAMPLES),"writer":WRITER}})


def source_pool():
    from data import question
    old=read(LEGACY/"identity.json");order=read(BASE/"data/train-order.json")[:1000]
    file=SOURCE/"delivery/train.messages.jsonl"
    if len(set(order))!=1000 or digest(file)!=old["source_sha256"] or digest(BASE/"data/train-order.json")!=old["original_order"]:
        raise ValueError("The incumbent source pool changed")
    ids=set(order);originals={v["id"]:v for v in records(SOURCE) if v["id"] in ids}
    if set(originals)!=ids:raise ValueError("Missing original alpha training rows")
    held_ids,questions=forbidden("original");held=HeldoutIndex(questions)
    earlier=set()
    for ledger in [LEGACY/"authoring/accepted.jsonl.gz",*sorted(LEGACY.glob("feedback-cycles/cycle-*/authoring/accepted.jsonl.gz"))]:
        earlier.update(x["id"] for x in stream(ledger))
    freqs=Counter(question(v) for v in originals.values())
    usable={}
    for uid in order:
        row=originals[uid];q=question(row)
        if uid in earlier or uid in held_ids or freqs[q]!=1 or row["masked_assistant_indices"] or held.overlaps(q):continue
        if sum(m["role"]=="user" for m in row["messages"])==1 and conditional_evidence(row) is not None:usable[uid]=row
    return usable,earlier


def conditional_evidence(row):
    """Bind an unavailable follow-up to the verified empty list of its original prerequisite."""
    from shared import pointer
    work=steps(row);nodes={p["id"]:p for p in work[0][1].get("plan",[])};observed={};waivers=set()
    for mi,note in work:
        for ev in note["update"]["evidence"]:
            producer,payload=observed[ev["call_id"]];rid=ev["requirement"]
            if rid==producer:continue
            if (producer not in nodes[rid]["after"] or ev["pointer"]!="/rows"
                    or pointer(payload,ev["pointer"])!=[]):return None
            waivers.add((rid,producer,ev["pointer"],data_digest(payload)))
        if note["tool_calls"]:
            for rid,rec in zip(note["update"]["execute"],json.loads(row["messages"][mi+1]["content"])["results"],strict=True):
                observed[rec["call_id"]]=(rid,rec["output"])
    return waivers


def target_options(row,kind):
    turns=steps(row);plan=turns[0][1].get("plan") or []
    if not plan:return []
    nodes={p["id"]:p for p in plan};candidates=[]
    required_calls=sum(len(note["tool_calls"]) for _,note in turns)
    for turn,(_,note) in enumerate(turns[1:-1],2):
        u=note["update"];ids=u["execute"]
        if len(ids)!=len(note["tool_calls"]) or not ids:continue
        following=turns[turn][1]["update"]
        for j,rid in enumerate(ids):
            node=nodes[rid]
            if rid not in u["remaining"] or rid not in following["done"] or not node["after"]:continue
            if kind=="false_completion" and (len(ids)<2 or not all(k in u["done"] for k in node["after"])):continue
            if kind=="false_completion" and not all(any(e["requirement"]==other for e in following["evidence"]) for other in ids):continue
            # Favour later independent outputs for first-plan coverage and parallel, grounded decisions for recovery.
            preferred=(not any(rid in x["after"] for x in plan)) if kind=="plan_omission" else len(ids)>=2
            candidates.append((not preferred,data_digest([42,kind,row["id"],rid]),{"turn":turn,"index":j,"rid":rid,"n":required_calls}))
    return [x[-1] for x in sorted(candidates)]


def select(usable,rules,*,seed=42,long_counts=None):
    pools={k:[] for k in KINDS}
    for uid,row in usable.items():
        for kind in KINDS:
            opts=target_options(row,kind)
            if opts:pools[kind].append((uid,opts[0]))
    selected=[];used=set()
    # Recovery requires a valid parallel partial-result state, so allocate its scarcer pool first.
    for kind in reversed(KINDS):
        evidence=rules["summary"][kind]["confirmed"]
        desired=round(50*evidence["long"]/evidence["eligible_episodes"])
        if long_counts is not None:
            desired=long_counts[kind]
        group=[p for p in pools[kind] if p[0] not in used]
        group.sort(key=lambda p:data_digest([PROTOCOL,seed,kind,p[0]]))
        long=[p for p in group if p[1]["n"]>=7];short=[p for p in group if p[1]["n"]<7]
        selected_n=max(50-len(short),min(desired,len(long)))
        choice=long[:selected_n]+short[:50-selected_n]
        if len(choice)!=50:raise ValueError("Fewer than 50 distinct verified training states for "+kind)
        for uid,tgt in choice:
            selected.append({"id":uid,"kind":kind,"target":tgt,"source_sha256":data_digest(usable[uid])});used.add(uid)
    assert len(used)==100
    return sorted(selected,key=lambda v:data_digest([PROTOCOL,"shuffle",v["id"]]))


def authored_clause(item,row,rule):
    from step_curriculum import Rejected
    t=item["target"];work=steps(row);plan=work[0][1]["plan"];goal=next(v for v in plan if v["id"]==t["rid"])
    note=work[t["turn"]-1][1]
    material={"kind":item["kind"],"instruction":rule["instruction"],
              "question":"\n".join(m["content"] for m in row["messages"] if m["role"]=="user"),
              "plan":plan,"selected_goal":goal,"scheduled_tools":[c["name"] for c in note["tool_calls"]],
              "expected_argument_fields":list(note["tool_calls"][t["index"]]["arguments"])}
    visible=packed(material)
    class RepeatedGoal(ValueError):
        pass
    def validate(v):
        text_check(v.get("clause"));s=v["clause"]
        if any(tok.rstrip(".-") not in visible for tok in re.findall(r"[A-Za-z][A-Za-z_0-9.-]{2,}|\d{4,}",s)):
            raise ValueError("학습 질문이나 계획에 없는 도구명·고유값을 쓰지 마세요")
        if any(x in s for x in ("\n","http://","https://")):raise ValueError("목표의 판단 한 문장만 제출하세요")
        if s.strip() in goal["goal"]:raise RepeatedGoal("원 목표의 단순 반복을 피하고 판단에 사용할 근거를 쓰세요")
    try:
        method="standard"
        answer,receipt=cached_oss("author_omission_example",WRITER,material,obj({"clause":STR}),validate)
    except (Rejected,RepeatedGoal):
        method="korean_rephrase"
        answer,receipt=cached_oss("rephrase_omission_example",KOREAN_RETRY,material,
                                  obj({"clause":{"type":"string","minLength":12,"maxLength":160}}),validate)
    return {**item,"clause":answer["clause"].strip(),"receipt":receipt,"writing_method":method}


def repair_view(row,target):
    """Mask a false completion, retain its actual sibling returns, then teach the missing action.

    Only the schedule of the independent original batch changes. Results and arguments are copied
    from the training MCP transcript and are independently replayed by audit_view.
    """
    work=steps(row);first=work[0][0]
    messages=deepcopy(row["messages"][:first]);positive=[];masked=[];mapping={};sites={};batch_number=0
    def append(note,results,learn=True):
        nonlocal batch_number
        note=deepcopy(note)
        for ev in note["update"]["evidence"]:
            ev["call_id"]=mapping[ev["call_id"]]
        idx=len(messages);(positive if learn else masked).append(idx)
        messages.append({"role":"assistant","content":packed(note)})
        if results:
            changed=[]
            for j,record in enumerate(results):
                new_id=f"t{batch_number}_{j}";mapping[record["call_id"]]=new_id
                changed.append({**record,"call_id":new_id})
            messages.append({"role":"tool","tool_call_id":f"t{batch_number}","content":packed({"results":changed})})
            batch_number+=1
        return idx
    for turn,(mi,note) in enumerate(work,1):
        results=json.loads(row["messages"][mi+1]["content"])["results"] if note["tool_calls"] else []
        if turn!=target["turn"]:
            idx=append(note,results)
            if turn==target["turn"]+1:sites["verified"]=idx
            continue
        j=target["index"];rid=target["rid"];u=note["update"];others=[i for i in range(len(results)) if i!=j]
        assert others and u["execute"][j]==rid and rid in u["remaining"] and rid not in u["done"]
        siblings=[u["execute"][i] for i in others]
        broken=deepcopy(note);broken["tool_calls"]=[note["tool_calls"][i] for i in others]
        broken["update"]={**u,"done":[*u["done"],rid],"remaining":[k for k in u["remaining"] if k!=rid],"execute":siblings}
        append(broken,[results[i] for i in others],learn=False)
        # Repeat the preceding decision's genuine evidence in the supervised recovery. This includes
        # conditional closures grounded by empty lists, even when the preceding assistant was masked.
        evidence=[*u["evidence"],*(ev for ev in work[turn][1]["update"]["evidence"] if ev["requirement"] in siblings)]
        correct={"update":{"done":[*u["done"],*siblings],"remaining":[k for k in u["remaining"] if k not in siblings],
                           "execute":[rid],"evidence":evidence},"tool_calls":[note["tool_calls"][j]]}
        sites["recovered"]=append(correct,[results[j]])
    return {**row,"messages":messages,"supervised_message_indices":positive,"masked_assistant_indices":masked},sites


def audit_view(engine,source,row,kind):
    from shared import pointer
    from train_replay import execute
    source_notes=steps(source);expected=Counter()
    for mi,note in source_notes:
        if note["tool_calls"]:
            for v in json.loads(source["messages"][mi+1]["content"])["results"]:
                expected[data_digest([v["tool"],v["arguments"],v["output"]])]+=1
    actual=Counter();seen={};done=set();notes=[];waivers=conditional_evidence(source)
    if waivers is None:raise ValueError("Unsupported cross-requirement training evidence")
    valid=set(row["supervised_message_indices"]);masked=set(row["masked_assistant_indices"])
    if len(masked)!=int(kind=="false_completion") or valid&masked:raise ValueError("Incorrect label mask")
    for ix,msg in enumerate(row["messages"]):
        if msg["role"]!="assistant":continue
        n=json.loads(msg["content"]);u=n["update"];notes.append(msg["content"])
        if ix in valid:
            for e in u["evidence"]:
                r,payload=seen[e["call_id"]]
                pointer(payload,e["pointer"])
                if e["requirement"]!=r:
                    if (e["requirement"],r,e["pointer"],data_digest(payload)) not in waivers:raise ValueError("Evidence belongs to another target")
                    done.add(e["requirement"])
            if not set(u["done"])<=done or set(u["done"])&set(u["remaining"]):raise ValueError("A positive answer claims unobserved completion")
        elif ix not in masked:raise ValueError("Unindexed assistant message")
        if n["tool_calls"]:
            for req,call,v in zip(u["execute"],n["tool_calls"],json.loads(row["messages"][ix+1]["content"])["results"],strict=True):
                if (v["tool"],v["arguments"])!=(call["name"],call["arguments"]):raise ValueError("Action/result mismatch")
                actual[data_digest([v["tool"],v["arguments"],v["output"]])]+=1
                seen[v["call_id"]]=(req,v["output"]);done.add(req)
    if actual!=expected or json.loads(notes[-1])["update"]["remaining"] or json.loads(notes[-1])["tool_calls"]:
        raise ValueError("Training view changed the original results or endpoint")
    # Grade against the original task, including targets fulfilled in the masked prefix.
    answers=iter(notes)
    def reply(ids):
        content=next(answers)
        return {"text":content,"prompt_tokens":len(ids),"completion_tokens":len(engine.TOK(content,add_special_tokens=False)["input_ids"]),"finish_reason":"stop"}
    audit=execute(engine,source,reply)
    if next(answers,None) is not None or not audit["success"] or audit["premature"] or audit["execution_errors"] or audit["context"]["blocked_turn"]:
        raise ValueError("Training view failed the frozen train MCP")
    return sum(actual.values())


def build(engine,rules,*,workdir=None,selection=None,seed=42):
    from feedback100 import validate_bundle,weighted_spans
    from local_cot import apply
    from omission_semantics import CRITERIA,JUDGE,REVISE,SELECT,VERSION,approved
    from units import encoder
    root=RUN if workdir is None else workdir
    root.mkdir(parents=True,exist_ok=True)
    folder=root/"feedback100";ledger=root/"data/accepted.jsonl.gz"
    if folder.exists():return validate_bundle(folder,ledger,expected_protocol=PROTOCOL)
    usable,previous=source_pool();selected=select(usable,rules) if selection is None else selection
    freeze(root/"data/selection.json",{"rules_sha256":data_digest(rules),"selected":selected,"eligible_pool":len(usable),
                                      "excluded_previous":len(previous),"selection_seed":seed})
    if ledger.is_file():
        entries=stream(ledger)
    else:
        draft_path=root/"draft-before-semantic-qa/drafts.jsonl.gz"
        drafts={v["id"]:v for v in stream(draft_path)} if draft_path.exists() else {}
        if drafts and set(drafts)!={i["id"] for i in selected}:raise ValueError("Wrong source draft cohort")
        def one(it):
            row=usable[it["id"]];rule=rules["rules"][it["kind"]]
            draft=drafts.get(it["id"]) or authored_clause(it,row,rule)
            if any(draft[k]!=v for k,v in it.items()):raise ValueError("Draft does not match its training source")
            return approved(it,row,rule,draft)
        status("checking_feedback_sentences_against_actions",completed=0,total=100)
        with ThreadPoolExecutor(max_workers=6) as pool:
            entries=[]
            for ent in pool.map(one,selected):
                entries.append(ent)
                if len(entries)%10==0:status("checking_feedback_sentences_against_actions",completed=len(entries),total=100)
        archive(ledger,entries)
    if [{k:v[k] for k in ("id","kind","target","source_sha256")} for v in entries]!=selected:raise ValueError("Cohort binding changed")
    if any(e["semantic_review"]["version"]!=VERSION or not all(e["semantic_review"]["rubric"][k] is True for k in CRITERIA)
           for e in entries):raise ValueError("A training explanation did not pass its action audit")
    engine.backend.SPLIT="train";engine.backend.data.cache_clear()
    enc=encoder();hist=[];ids=[];size=0;extra=0;supervised=0;blocked=0;calls=0
    with tempfile.TemporaryDirectory(dir=RUN) as tmp:
        draft=Path(tmp)/"ready";d=draft/"data";d.mkdir(parents=True)
        with (d/"train.i32").open("wb") as tokens,(draft/"train.messages.jsonl").open("wb") as text:
            for i,entry in enumerate(entries,1):
                uid=entry["id"];source=usable[uid];target=entry["target"];kind=entry["kind"]
                if uid in ids or uid in previous or data_digest(source)!=entry["source_sha256"]:raise ValueError("Invalid source row")
                edited=apply(source,{"target":{"requirement":target["rid"]}},[{"op":"add","anchor":"$END","text":" "+entry["clause"]}])
                work=steps(edited);fields=lambda *paths:[(tuple(p),"value") for p in paths]
                if kind=="plan_omission":
                    view=edited
                    locations={work[0][0]:fields(["plan"],["update","remaining"]),work[target["turn"]-1][0]:fields(["tool_calls"],["update","execute"])}
                else:
                    view,sites=repair_view(edited,target)
                    locations={sites["recovered"]:fields(["update"],["tool_calls"]),sites["verified"]:fields(["update","done"],["update","evidence"],["update","remaining"])}
                locations.setdefault(view["supervised_message_indices"][-1],[]).extend(fields(["tool_calls"]))
                calls+=audit_view(engine,source,view,kind)
                values,spans,bad,_=enc(engine.TOK,view)
                if len(bad)!=len(view["masked_assistant_indices"]):raise ValueError("False completion label was not masked")
                payload=struct.pack(f"<{len(values)}i",*values)
                weights=weighted_spans(engine.TOK,view,payload,spans,locations)
                if any(max(a,u)<min(b,v) for a,b in bad for u,v in weights):raise ValueError("A rejected action contributes to training")
                tokens.write(payload);text.write((packed(view)+"\n").encode());ids.append(uid)
                hist.append({"id":uid,"offset":size,"length":len(values),"label_spans":spans,"feedback_spans":weights,
                             "kind":kind,"target":target,"masked_spans":bad})
                size+=len(values);extra+=sum(b-a for a,b in weights);supervised+=sum(b-a for a,b in spans);blocked+=len(bad)
                if i%10==0:status("replaying_train_mcp_and_checking_masks",completed=i,total=100)
        write(d/"train.index.json",hist)
        write(d/"READY.json",{"max_length":read(SOURCE/"data/READY.json")["max_length"],"splits":{"train":{
              "n":len(ids),"tokens":size,"index_sha256":digest(d/"train.index.json"),"tokens_sha256":digest(d/"train.i32")}}})
        if len(set(ids))!=100 or blocked!=50 or Counter(x["kind"] for x in hist)!=dict.fromkeys(KINDS,50):
            raise ValueError("Unbalanced or incomplete training set")
        write(draft/"audit.json",{"protocol":PROTOCOL,"n":len(ids),"allocation":dict.fromkeys(KINDS,50),
              "long_training":sum(v["target"]["n"]>=7 for v in hist),"ids_sha256":data_digest(ids),
              "ready_sha256":digest(d/"READY.json"),"ledger_sha256":digest(ledger),"messages_sha256":digest(draft/"train.messages.jsonl"),
              "masked_false_completion_turns":blocked,"verified_training_mcp_calls":calls,"evaluation_examples_fitted":0,
              "weighted_tokens":extra,"supervised_tokens":supervised,"original_source":digest(SOURCE/"delivery/train.messages.jsonl"),
              "writing_methods":dict(Counter(e.get("writing_method","standard") for e in entries)),"rephrase_prompt":KOREAN_RETRY,
              "semantic_qa":{"version":VERSION,"passed":len(entries),"revised":sum(e["semantic_review"]["rewritten"] for e in entries),
                             "method_counts":dict(Counter(e["semantic_review"]["method"] for e in entries)),
                             "rubric":list(CRITERIA),"judge_prompt_sha256":data_digest(JUDGE),"rewrite_prompt_sha256":data_digest(REVISE),
                             "structured_choice_prompt_sha256":data_digest(SELECT)},
              "all_100_preserve_question_gold_calls_args_results":True,"feedback_weight":2,"ordinary_weight":1})
        validate_bundle(draft,ledger,expected_protocol=PROTOCOL);draft.rename(folder)
    return validate_bundle(folder,ledger,expected_protocol=PROTOCOL)
