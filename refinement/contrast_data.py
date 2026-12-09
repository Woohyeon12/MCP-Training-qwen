"""학습 분할에서 조건 하나가 실제 행동을 바꾸는 문항 쌍과 종료 경계 문항을 만든다."""
import argparse
import copy
import gzip
import json
import random
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from curriculum import archive, obj, packed, parallel_write, request
from decision_review import CONTRACTS, FOCUS, PROTOCOL, revision
from shared import CFG, PROJECT, RUN, SOURCE, data_digest, dataset, digest, freeze, pointer, put, question_text, read, records, steps, units_db, workspace
from targeted_examples import build_version, validate_trace
from train_replay import load_engine
from units import encoder

FAMILIES=("serial_chain","parallel_join","parallel_then_depth","depth_then_parallel")
DETAIL={"search_company_patents":("get_patent","applicate_number","등록상태와 IPC"),
        "search_papers":("get_paper","cn","소속과 키워드"),"search_portal_news":("get_portal_news","url_md5","기사 본문과 수집 상태")}
STYLE={31:("요청한 대상·범위를 이 요구에 맞춰 확인","조건에 지정된 항목만 조회"),
       32:("선행 결과로 인수를 정한 후 실행","준비된 독립 조회를 함께 실행"),
       33:("반환 근거와 미확보 요구를 대조","종료 전 남은 대상의 근거 확인")}
AUTHOR="""지정된 공개 판단 턴과 요구 ID의 실행 방법을 고른다. 관측 전에는 반환값을 가정하지 않는다.
근거 포인터와 실제로 남은 요구를 확인한다. 제시한 두 문구 중 이 시점에 맞는 문구의 고정 키를 반환한다."""


def graph(plan):
    pending={t["id"]:set(t["after"]) for t in plan}; layers=[];done=set()
    while pending:
        roots={k for k,v in pending.items() if v<=done}
        if not roots:raise ValueError("Invalid dependency graph")
        layers.append(len(roots));done.update(roots)
        for k in roots:del pending[k]
    if len(layers)==1:return "parallel_join" if layers[0]>1 else "single"
    if max(layers)==1:return "serial_chain"
    return "parallel_then_depth" if layers[0]>1 else "depth_then_parallel"


def catalog(source):
    ids={r["id"] for r in read(SOURCE/"data/train.index.json")}
    seeds={}; system=None
    for row in records(source):
        if row["id"] not in ids or row["masked_assistant_indices"]:continue
        system=system or row["messages"][0]
        if row["messages"][0]!=system:continue
        for i,t in steps(row):
            if not t["tool_calls"]:continue
            obs=json.loads(row["messages"][i+1]["content"])["results"]
            for c,o in zip(t["tool_calls"],obs,strict=True):
                if c["name"] in DETAIL and c["name"]==o["tool"] and c["arguments"]==o["arguments"] and isinstance(o["output"].get("rows"),list):
                    seeds.setdefault(data_digest(c),(c,o["output"],row["id"]))
    return system,list(seeds.values())


def title(call):
    a=call["arguments"];name=call["name"]
    if name=="search_papers":
        return f"‘{a['query']}’ OR 검색, {a['year_from']}~{a['year_to']}년, 피인용 {a['min_citations']} 이상인 논문을 기본순 {a['limit']}편"
    label="특허를 출원일·출원번호 내림차순" if name=="search_company_patents" else "뉴스를 기본순"
    filters="".join(f", {s} {a[k]}" for k,s in (("term","검색어"),("ipc_prefix","IPC 접두어")) if a.get(k))
    return f"종목 {a['stock_code']}의 {a['date_from']} 이상 {a['date_to_exclusive']} 미만{filters} {label} 최대 {a['limit']}건"


def render(engine,system,question,spec,late=()):
    """실제 백엔드를 호출한다. 계획에는 질문으로 알 수 있는 정보만 쓰고 증거는 관측 다음 턴에 연결한다."""
    plan=[]; calls={}; results={}; sources={}; nodes={}
    for rid,goal,call,after in spec:
        plan.append(dict(id=rid,goal=goal,tool=call["name"],after=after));calls[rid]=call
        nodes[rid]=after
    done=[]; evidence=[];messages=[system,{"role":"user","content":question}]; good=[]
    for turn in range(len(plan)+1):
        remaining=[k for k in nodes if k not in done]
        ready=[k for k in remaining if set(nodes[k])<=set(done) and (turn or k not in late)]
        if remaining and not ready:raise ValueError("Stalled training case")
        update=dict(done=done.copy(),remaining=remaining,execute=ready,evidence=evidence.copy())
        note={"update":update,"tool_calls":[calls[k] for k in ready]}
        if not turn: note={"plan":plan,**note}
        good.append(len(messages));messages.append(dict(role="assistant",content=packed(note)))
        if not ready:break
        obs=[]
        for j,k in enumerate(ready):
            c=calls[k];o=engine.clean(engine.backend.TOOLS[c["name"]](**c["arguments"]))
            if "error" in o or not o:raise ValueError("Invalid frozen response")
            cid=f"t{turn}_{j}"; results[k]=o; sources[k]=cid
            obs.append(dict(call_id=cid,tool=c["name"],arguments=c["arguments"],output=o))
            if "rows" in o: paths=["/rows",next(("/"+v for v in ("matched_selected_count","matched_snapshot_count","matched_captured_count") if v in o),"/rows")]
            else:paths=[next(("/"+v for v in ("detail","row","found","total") if v in o),""),"/found" if "found" in o else "/year_counts"]
            for path in dict.fromkeys(paths):
                pointer(o,path);evidence.append(dict(requirement=k,call_id=cid,pointer=path))
        messages.append(dict(role="tool",tool_call_id=f"t{turn}",content=packed({"results":obs})));done+=ready
    return dict(id="CTR-"+data_digest(question)[:24],messages=messages,supervised_message_indices=good,
                masked_assistant_indices=[],mode="decision_contrast",parent_mode="preserved")


def detail(seed,index):
    c,o,_=seed; name,key,_=DETAIL[c["name"]]
    return {"name":name,"arguments":{key:o["rows"][index][key]}}


def pair(engine,system,family,a,b):
    ac,ao,_=a;bc,bo,_=b;qa,qb=title(ac),title(bc)
    out=[]
    for side in (0,1):
        spec=[("r1",qa,ac,[])]; aim=1
        if family=="parallel_join":
            # 두 목록의 유형·범위는 같고 두 번째 목록의 요청 한도만 다르다.
            alt={"name":bc["name"],"arguments":{**bc["arguments"],"limit":1+side*2}}
            if len(bo["rows"])<2:raise ValueError("Pagination must change delivered records")
            spec.append(("r2",title(alt),alt,[]));q=f"{qa}, 그리고 {title(alt)}을 각각 확인해 주세요. 두 목록은 별도로 사용합니다."
            aim=0;rid="r2"
        elif family=="parallel_then_depth":
            if not ao["rows"] or not bo["rows"]:raise ValueError("Both lists need a first row")
            spec.append(("r2",qb,bc,[]));which=(a,b)[side]; label=("첫째","둘째")[side]
            doc=DETAIL[which[0]["name"]][2]
            q=f"두 조사 대상을 나란히 확인해 주세요. 첫째는 {qa}, 둘째는 {qb}입니다. 두 목록을 받은 후 {label} 목록 첫 자료의 {doc}도 상세 조회해 주세요."
            spec.append(("r3",label+" 목록 첫 자료 상세",detail(which,0),["r"+str(side+1)]));rid="r3"
        else:
            needed=3 if family=="depth_then_parallel" else 2
            if len(ao["rows"])<needed:raise ValueError("Insufficient distinct ranks")
            doc=DETAIL[ac["name"]][2]
            if family=="depth_then_parallel":
                spec.append(("r2","목록 첫 자료 상세",detail(a,0),["r1"]))
                pos=side+1;rid="r3"; label=("두","세")[side]
                q=f"{qa}을 확인하고, 반환 목록의 첫 번째와 {label} 번째 자료 각각의 {doc}을 확인해 주세요."
            else:
                pos=side;rid="r2";label=("첫","두")[side]
                q=f"{qa}을 확인해 주세요. 반환 순위 중 {label} 번째 자료의 {doc}이 내부 검토에 필요합니다."
            spec.append((rid,label+" 번째 자료 상세",detail(a,pos),["r1"]))
        if len({data_digest(x[2]) for x in spec})!=len(spec):raise ValueError("Repeated query in a contrast")
        row=render(engine,system,q,spec)
        out.append((row,aim,rid))
    return out


def boundary(engine,system,a,b,keep):
    ac,ao,_=a;bc,_,_=b
    if ao["rows"]:raise ValueError("Expected observed empty result")
    qa,qb=title(ac),title(bc)
    spec=[("r1",qa,ac,[])];q=f"{qa}을 먼저 확인해 주세요."
    if keep:
        # 독립 요구는 첫 결과가 비어도 남는다. 실제 관측과 다음 호출 사이의 경계를 검사한다.
        q+=f" 첫 조회 결과를 받은 뒤, 결과 유무에 관계없이 {qb}도 별도로 확인해 주세요."
        spec.append(("r2",qb,bc,[]))
    else:q+=" 목록이 비어 있으면 그 사실을 알려 주시고 추가 조회는 마쳐 주세요."
    row=render(engine,system,q,spec,late=("r2",))
    return row,1,"r2" if keep else "r1"


def local_signature(note):
    return sorted(data_digest([c["name"],c["arguments"]]) for c in note["tool_calls"])


def wrong_action(engine,note,foil):
    """대조 행동을 같은 상태에 넣어 종료 조건 또는 실제 반환 대상·목록 범위가 달라지는지 검사한다."""
    gold,other=note["tool_calls"],foil["tool_calls"]
    if not other and gold and note["update"]["remaining"]:return "stop_with_ready_requirement"
    if not gold and other and not note["update"]["remaining"]:return "extra_call_after_completion"
    def result_set(calls):
        values=[]
        for c in calls:
            o=engine.clean(engine.backend.TOOLS[c["name"]](**c["arguments"]))
            if "rows" in o:
                keys=("applicate_number","url_md5","cn","stock_code")
                values.append([c["name"],[next(r[k] for k in keys if k in r) for r in o["rows"]]])
            else:values.append([c["name"],o])
        return sorted(map(data_digest,values))
    if result_set(gold)!=result_set(other):return "different_requested_records"
    raise ValueError("Counterfactual delivers equivalent records")


def evidence_ok(row):
    known={};last_done=set();expected={t["id"] for t in steps(row)[0][1]["plan"]}
    for m in row["messages"]:
        if m["role"]=="tool":
            known.update((o["call_id"],o["output"]) for o in json.loads(m["content"])["results"])
        if m["role"]!="assistant":continue
        n=json.loads(m["content"]);u=n["update"]; tagged=set()
        for e in u["evidence"]:
            pointer(known[e["call_id"]],e["pointer"]);tagged.add(e["requirement"])
        done=set(u["done"]);remain=set(u["remaining"])
        if (done|remain!=expected or done&remain or not last_done<=done or not done<=tagged
                or len(u["execute"])!=len(n["tool_calls"]) or not set(u["execute"])<=remain
                or (not n["tool_calls"] and remain)):raise ValueError("False completion or altered requirement")
        last_done=done


def case_item(engine, data, foil, family, topic, donors, pair_id, boundary_type=None):
    row,turn,rid=data;index,note=steps(row)[turn]
    if local_signature(note)==local_signature(foil):raise ValueError("Counterfactual would receive the same action label")
    witness=wrong_action(engine,note,foil)
    ground_decision(row,index,rid)
    evidence_ok(row);validate_trace(engine,row)
    if boundary_type:
        prev=json.loads(row["messages"][index-1]["content"])["results"]
        if not any(o["output"].get("rows")==[] for o in prev) or bool(note["tool_calls"])!=(boundary_type=="empty_continue"):
            raise ValueError("Boundary not observed at the labeled decision")
    if len(encoder()(engine.TOK,row)[0])>30000:raise ValueError("No context margin")
    return dict(id=row["id"],row=row,topic=topic,graph=family,donors=donors,pair_id=pair_id,
                boundary=boundary_type,turn=turn,index=index,requirement=rid,gold=local_signature(note),foil=local_signature(foil),
                rejection=witness)


def prepare_pairs(cycle,parent):
    from benchmark1500 import cases
    from data import question
    from collections import defaultdict
    log=revision(cycle);stage=workspace(cycle);dest=stage/"decision-cases.jsonl.gz";stage.mkdir(parents=True,exist_ok=True)
    manifest=log/"scenarios.json";spec=read(log/"review-ready.json")
    if manifest.is_file() and dest.is_file():
        if digest(dest)!=read(manifest)["bundle_sha256"]:raise ValueError("Changed contrast bundle")
        return
    system,pool=catalog(dataset(parent));pool.sort(key=lambda x:data_digest(x[0]))
    rng=random.Random(data_digest([PROTOCOL,parent,cycle,spec["verified_counts"]]));target=spec["generation_target"];pairs=(target*4//5)//2
    topics=spec["verified_counts"]; used=set(); items=[];reject=Counter()
    # 실험 원천과 분리된 평가 질문을 직접 복사하거나 일부 표현만 바꾼 문항도 배제한다.
    blocked=[question({"messages":[{"role":"user","content":c["question"]}]}) for c in cases()]
    with (SOURCE/"delivery/val.messages.jsonl").open(encoding="utf8") as inp:blocked += [question(r) for r in map(json.loads,inp)]
    def grams(s):
        s=re.sub(r"\s+","",s);return {s[i:i+5] for i in range(len(s)-4)}
    search=defaultdict(list); features=[]
    for i,q in enumerate(blocked):
        g=grams(q);features.append(g)
        for v in g:search[v].append(i)
    def overlaps(q):
        g=grams(q); hits=Counter(i for v in g for i in search.get(v,()))
        return any(n/(len(g)+len(features[i])-n)>=.65 for i,n in hits.items())
    existing={question(row) for row in records(dataset(parent))}
    historical_ids=set()
    for prior in range(1,cycle):
        path=revision(prior)/"scenarios.json"
        if path.is_file():historical_ids.update(x["id"] for x in read(path)["cases"])
    usage=Counter()
    def rule(preferred):
        viable=[t for t in preferred if t in topics]
        return min(viable,key=lambda t:((usage[t]+1)/topics[t],t)) if viable else None
    eligible={f:[s for s in pool if len(s[1]["rows"])>=(3 if f=="depth_then_parallel" else 2 if f=="serial_chain" else 1)] for f in FAMILIES}
    empty=[s for s in pool if not s[1]["rows"]];nonempty=[s for s in pool if s[1]["rows"]]
    def choose(values,i):
        # 자료 유형을 순환하되 해당 구조에서 실제 증거가 있는 데이터만 선택한다.
        kinds=sorted({v[0]["name"] for v in values});kind=kinds[i%len(kinds)]
        return rng.choice([v for v in values if v[0]["name"]==kind])
    with tempfile.TemporaryDirectory(dir=stage) as tmp:
        engine=load_engine(Path(tmp))
        for unit in range(pairs+target-2*pairs):
            success=False;family=FAMILIES[unit%4];normal=unit>=pairs
            focus=rule(("arguments","premature","format") if family=="parallel_join" else ("identifier","dependency","arguments","format"))
            for attempt in range(160):
                try:
                    candidates=empty if normal else eligible[family]
                    # 실제 오류 분포에 따라 같은 호출 구조 안에서 헷갈리기 쉬운 반환 행 또는 구체적인 조회 조건을 우선한다.
                    if not normal and attempt<30 and focus in ("identifier","arguments"):
                        hard=[s for s in candidates if (len(s[1]["rows"])>=3 if focus=="identifier" else
                              any(s[0]["arguments"].get(k) for k in ("term","ipc_prefix","min_citations","query")))]
                        candidates=hard or candidates
                    a=choose(candidates,unit//4+attempt//20)
                    second_pool=([v for v in nonempty if v[0]["name"]==a[0]["name"]]
                                 if not normal and family=="parallel_then_depth" else nonempty)
                    b=choose(second_pool,unit+1+attempt//20)
                    if a[0]==b[0] or a[2]==b[2]:continue
                    donors=[a[2],b[2]] if normal or family in ("parallel_join","parallel_then_depth") else [a[2]]
                    pair_id=data_digest([PROTOCOL,cycle,unit,a[0],b[0]])[:20]
                    if normal:
                        keep=(unit-pairs)%2==0
                        data=boundary(engine,system,a,b,keep)
                        foil={"tool_calls":[] if keep else [b[0]]}
                        kind="empty_continue" if keep else "complete_stop"
                        compatible=("empty_branch","premature","dependency","format") if keep else ("repeat","format")
                        block=[case_item(engine,data,foil,graph(steps(data[0])[0][1]["plan"]),rule(compatible),donors,pair_id,kind)]
                    else:
                        ds=pair(engine,system,family,a,b); block=[]
                        for j,d in enumerate(ds):
                            if graph(steps(d[0])[0][1]["plan"])!=family:raise ValueError("Wrong realized graph")
                            block.append(case_item(engine,d,steps(ds[1-j][0])[d[1]][1],family,
                                      rule(("identifier","dependency","arguments","format") if d[1] else ("arguments","premature","format")),donors,pair_id))
                    qs=[question(x["row"]) for x in block]
                    if any(x["id"] in historical_ids for x in block) or any(q in existing or q in used or overlaps(q) for q in qs):
                        raise ValueError("Question overlap")
                    items.extend(block);used.update(qs);usage.update(x["topic"] for x in block if x["topic"]);success=True;break
                except (ValueError,IndexError,KeyError,AssertionError,StopIteration) as exc:reject[str(exc)[:80]]+=1
            if not success:raise ValueError(f"Could not build verified unit {unit}: {dict(reject)}")
    if len(items)!=target or len({x["id"] for x in items})!=target:raise ValueError("Incomplete contrast set")
    archive(dest,items)
    freeze(manifest,{"bundle_sha256":digest(dest),"target":target,"pairs":pairs,
        "pair_families":dict(Counter(x["graph"] for x in items[0:2*pairs:2])),
        "boundary":dict(Counter(x["boundary"] for x in items if x["boundary"])),"rejected":dict(reject),
        "rule_coverage":dict(usage),"rules_without_verified_training_case":sorted(set(topics)-usage.keys()),
        "cases":[{k:v for k,v in x.items() if k!="row"} for x in items]})


def cue_options(item,slot):
    row=item["row"];n=json.loads(row["messages"][item["index"]]["content"])
    task=next(t for t in steps(row)[0][1]["plan"] if t["id"]==item["requirement"])
    if not n["tool_calls"]: return ("요청한 목록의 빈 반환을 확인하고 종료","확보한 근거와 남은 요구가 없는지 대조")
    if item["boundary"]=="empty_continue":return ("빈 목록의 근거를 남기고 독립 요구를 계속 조회","첫 조회의 결과 유무와 별도로 남은 대상 조회")
    if task["after"]:
        return (STYLE[slot][0],"요청 순위의 자료를 선행 목록에서 찾아 상세 식별자 대조")
    return STYLE[slot]


def ground_decision(row,index,rid):
    """네 조건이 같은 정답·근거·지도 턴을 받도록 공통 학습 행에 먼저 관측 포인터를 확정한다."""
    n=json.loads(row["messages"][index]["content"])
    evidence=n["update"]["evidence"]
    if not evidence:return
    task=next(t for t in steps(row)[0][1]["plan"] if t["id"]==rid)
    link=set(task["after"])|{rid}
    evidence.sort(key=lambda e:e["requirement"] not in link)
    observed={o["call_id"]:o["output"] for m in row["messages"][:index] if m["role"]=="tool"
              for o in json.loads(m["content"])["results"]}
    for e in evidence:
        if e["requirement"] not in task["after"] or e["pointer"]!="/rows":continue
        for c in n["tool_calls"]:
            if c["name"]!=task["tool"]:continue
            for j,rec in enumerate(observed[e["call_id"]].get("rows",[])):
                key=next((k for k,v in c["arguments"].items() if k in ("cn","applicate_number","url_md5") and rec.get(k)==v),None)
                if key:
                    e["pointer"]=f"/rows/{j}/{key}";break
            if e["pointer"]!="/rows":break
    row["messages"][index]["content"]=packed(n)


def vary(item,slot,choice):
    """설명 조건은 실행 시점에 연결된 요구의 절차 문구만 편집한다."""
    row=copy.deepcopy(item["row"])
    if slot!=30:
        i,n=steps(row)[0]
        task=next(t for t in n["plan"] if t["id"]==item["requirement"])
        task["goal"]+=" · 절차 "+cue_options(item,slot)[choice]
        row["messages"][i]["content"]=packed(n)
    return row


def author(item,slot,lessons):
    if slot==30:return {"choice":None,"result_digest":data_digest(item["row"])}
    i=item["index"]; row=item["row"];note=json.loads(row["messages"][i]["content"])
    choices={str(j):s for j,s in enumerate(cue_options(item,slot))}
    ordered=list(choices);random.Random(data_digest([item["id"],slot])).shuffle(ordered)
    query={"question":question_text(row),"focus":FOCUS[slot],"target_requirement":item["requirement"],
           "public_turn":item["turn"]+1,"update":note["update"],"gold_calls":note["tool_calls"],
           "verified_rule":lessons.get(item["topic"]),"options":[[k,choices[k]] for k in ordered]}
    def check(x):
        if x.get("key") not in choices:raise ValueError("Unknown teaching cue")
    ans,receipt=request(AUTHOR,query,"select_decision_cue",obj({"key":{"type":"string","enum":list(choices)}}),check,
                        int(data_digest([item["id"],slot])[:7],16))
    c=int(ans["key"]);return {"choice":c,"input":query,"receipt":receipt,"result_digest":data_digest(vary(item,slot,c))}


def generate(cycle,parent,version,slot,best):
    from experiment import command
    from machine import environment,teacher
    from review_methods import PROTOCOL as method_protocol, author_procedure, generator_prompt, method_bank, verify_edit
    log=revision(cycle);stage=workspace(cycle);spec=read(log/"review-ready.json")
    def cpu(action):
        argv=[CFG["teacher_python"],"-B","-u",str(PROJECT/"refinement/contrast_data.py"),action,str(cycle),parent,version,str(slot)]
        if command(argv,stage,environment([],"policy-client"),log/(version+"-"+action+".log")).wait():
            raise RuntimeError("Contrast "+action+" failed: "+version)
    path=stage/"decision-cases.jsonl.gz"
    if not path.is_file() or not (log/"scenarios.json").is_file():cpu("pair")
    if digest(path)!=read(log/"scenarios.json")["bundle_sha256"]:raise ValueError("Changed common examples")
    with gzip.open(path,"rt",encoding="utf8") as f:items=list(map(json.loads,f))
    from step_curriculum import active as step_active
    if step_active(cycle):
        from step_curriculum import generate as write_steps, verify_archives
        write_steps(cycle,parent,version,slot,items)
        audit_file=log/(version+"-audit.json")
        if not audit_file.is_file() or not (dataset(version)/"data/READY.json").is_file():cpu("build")
        recorded=read(audit_file)
        checked=verify_archives(log,version,slot)
        if (any(recorded.get(k)!=v for k,v in checked.items()) or
                digest(dataset(version)/"delivery/train.messages.jsonl")!=recorded["messages_sha256"]):
            raise ValueError("Step audit disagrees with actual training input")
        return
    prompt_file=log/f"prompt-{slot}.json"
    saved=read(prompt_file) if prompt_file.is_file() else None
    # 이미 시작한 선택형 조건은 원래 프롬프트로 재개한다. 새 설명 조건은 리뷰 기반 자유 작성만 허용한다.
    written=slot!=30 and (saved is None or saved.get("authoring_protocol")==method_protocol)
    if saved and saved.get("authoring_protocol") not in (None,method_protocol):
        raise ValueError("Unknown authoring protocol")
    if not written:
        freeze(prompt_file,{"focus":FOCUS[slot],"author":AUTHOR if slot!=30 else None,
               "lessons":spec["lessons"],"options":list(STYLE.get(slot,()))})
    kind="edit-"+version
    with units_db(cycle) as db:
        count=db.execute("select count(*) from units where kind=?",(kind,)).fetchone()[0]
        ledger=log/(version+"-ledger.jsonl.gz")
        if count!=len(items) and ledger.is_file():
            with gzip.open(ledger,"rt",encoding="utf8") as stream:
                for saved in map(json.loads,stream):
                    key=saved.pop("id");put(db,kind,key,saved)
            count=db.execute("select count(*) from units where kind=?",(kind,)).fetchone()[0]
        if written and (count!=len(items) or not prompt_file.is_file()):
            with teacher(log):
                bank=method_bank(db,cycle,spec,AUTHOR)
                prompt=freeze(prompt_file,generator_prompt(slot,bank))
                parallel_write(db,kind,items,lambda x:author_procedure(x,prompt))
        elif count!=len(items):
            if slot==30:
                for x in items:put(db,kind,x["id"],author(x,slot,{}))
            else:
                with teacher(log):parallel_write(db,kind,items,lambda x:author(x,slot,spec["lessons"]))
        edits=[{"id":i,**json.loads(s)} for i,s in db.execute("select id,payload from units where kind=? order by id",(kind,))]
        if written:
            bank=read(log/"review-methods.json")
            prompt=freeze(prompt_file,generator_prompt(slot,bank))
            topics={x["id"]:x["topic"] for x in items}
            if {e["id"] for e in edits}!=set(topics):raise ValueError("Missing authored training rows")
            for e in edits:
                verify_edit(e,prompt,topics[e["id"]])
        archive(ledger,edits)
    if not (log/(version+"-audit.json")).is_file() or not (dataset(version)/"data/READY.json").is_file():cpu("build")
    if digest(dataset(version)/"delivery/train.messages.jsonl")!=read(log/(version+"-audit.json"))["messages_sha256"]:
        raise ValueError("Changed fit input")


if __name__=="__main__":
    import sys
    action,c,p,v,s=sys.argv[1:]
    from qa_regenerate import configured
    if action=="pair" and configured(int(c)):
        from qa_regenerate import ensure_sources
        ensure_sources(int(c),p)
    elif action=="build" and configured(int(c)):
        from qa_build import build
        build(int(c),p,v,int(s))
    elif action=="pair":prepare_pairs(int(c),p)
    elif action=="build":build_version(int(c),p,v,int(s))
    else:raise ValueError("Unknown action")

