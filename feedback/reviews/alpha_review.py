"""Review only the selected alpha's observed mistakes. Correct references run on the frozen test MCP."""
import gzip
import json
import re
import tempfile
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

from benchmark1500 import cases
from common import ROOT,RUN,FEEDBACK_AREA,FEEDBACK_CYCLE,data_digest,digest,read,utc,write
from curriculum import STR,archive,obj
from decision_review import STATE_PROTOCOL,divergence,oracle,timeline
from error_structure import graph,phase
from qa_panel import stream
from review_evidence import SHAPES,action_summary,decision_load,shape_group
from rollout_review import public_note
from shared import freeze,put,units_db
from train_replay import load_engine
from review_grounding import DESCRIPTIONS, TOPICS, compact_observation, prove

AUTH=FEEDBACK_AREA/"authoring"
REVIEW_VERSION="alpha_exact_observation_v2"
SYSTEM="""현재 알파 모델 한 종이 실제로 틀린 문항의 실행 이력을 검토한다. 질문, 실패 시점의 공개 판단·호출·관측, 동결 MCP 정답 경로와의 대조를 읽는다.
관측이 뒷받침하는 주된 오류 유형 하나를 선택한다. 원인이 확인되지 않으면 unresolved를 선택한다.
check에는 이 오류를 줄일 때 대조할 조건과 근거, preserve에는 원문을 유지할 반대 조건을 각각 간결한 한국어 한 문장으로 쓴다.
두 문장은 다른 주제의 학습 질문에도 적용되어야 한다. 회사·문서·도구·필드명, 식별자, 수치, 이 시험 질문의 고유 표현을 복사하지 않는다.
깊은 요청의 단계를 줄이거나 독립 조회를 직렬로 바꾸지 않는다. 구조가 복잡하다는 사실만으로 실패 원인을 단정하지 않는다.
verified_facts와 exact_continuation을 대조한다. 이미 갖춘 근거를 다시 기다리라고 하지 않는다. 반환 건수 영은 정상일 수 있다.
primary에는 가장 직접적인 차이를 고르고, secondary에는 같은 턴에 함께 확인된 다른 구체적 차이만 적는다. 전체 종료는 별도 증상이다.
선택한 사실의 차이를 check에, 동일한 규칙이 정상 동작을 방해할 사례를 preserve에 쓴다. 관측값과 성공한 인수가 바뀐 방향을 뒤집지 않는다."""


def status(stage,**details):
    write(FEEDBACK_AREA/"status.json",{"stage":stage,"utc":utc(),**details})
    print(utc(),stage,details,flush=True)


def ensure_source():
    """Pin the selected model once. On resume the same adapter and predictions continue to define the cohort."""
    if (AUTH/"alpha-source.json").is_file():
        src,_=pinned()
        return src
    from benchmark1500 import group
    from policy_decisions import regrade
    from score_replay import inputs,rescore_trial
    base=ROOT/"runs/search-01"
    if FEEDBACK_CYCLE == 1:
        champion=read(base/"curriculum/champion.json")
        metrics=champion["metrics"]
        trial=base/f"round-{metrics['round']:02}"/"trials"/f"{metrics['slot']:02}"
        adapter=Path(champion["adapter"]).resolve(strict=True)
    else:
        from feedback_cycle import previous_decision
        parent=previous_decision(FEEDBACK_CYCLE)["winner"]
        trial=Path(parent["trial"])
        metrics=read(trial/"metrics.json")
        if metrics["adapter_sha256"]!=parent["sha"]:raise ValueError("Previous winner changed")
        adapter=(trial/"fit/final_adapter").resolve(strict=True)
    if adapter!=(trial/"fit/final_adapter").resolve(strict=True) or digest(adapter/"adapter_model.safetensors")!=metrics["adapter_sha256"]:
        raise ValueError("Promoted adapter path or weights changed")
    replay=rescore_trial(trial/"policy1500")
    if replay["adapter_sha256"]!=metrics["adapter_sha256"]:raise ValueError("Prediction archive belongs to a different alpha")
    panel,_,parser,grade=inputs();rows=[];groups=Counter()
    with gzip.open(trial/"policy1500/episodes.jsonl.gz","rt",encoding="utf8") as f:
        for case,record in zip(panel,map(json.loads,f),strict=True):
            result,_=regrade(case,record,parser,grade)
            if not result["policy_success"]:
                rows.append(dict(id=case["id"],source_round=metrics["round"],source_slot=metrics["slot"],
                            adapter_sha256=metrics["adapter_sha256"],record=result))
                groups[group(case)]+=1
    if len(rows)!=len(panel)-replay["corrected"]["correct"]:raise ValueError("Incorrect error cohort")
    raw=AUTH/"alpha-errors.jsonl.gz"
    if raw.is_file():
        if stream(raw)!=rows:raise ValueError("Previously extracted episodes differ")
    else:archive(raw,rows)
    return freeze(AUTH/"alpha-source.json",dict(round=metrics["round"],slot=metrics["slot"],adapter=str(adapter),
           adapter_sha256=metrics["adapter_sha256"],trial=str(trial),parameters=metrics["parameters"],wrong=len(rows),
           n=len(panel),premature=replay["corrected"]["premature"],groups=dict(groups),predictions_sha256=replay["predictions_sha256"],
           error_archive_sha256=digest(raw),original_prompt_sha256=digest(base/"provenance/policy1500/initial-prompt-sha.json")))


def pinned():
    src=read(AUTH/"alpha-source.json")
    if digest(AUTH/"alpha-errors.jsonl.gz")!=src["error_archive_sha256"]:raise ValueError("Unbound error archive")
    wrong=stream(AUTH/"alpha-errors.jsonl.gz")
    if len({v["id"] for v in wrong})!=len(wrong) or len(wrong)!=src["wrong"] or any(
            v["adapter_sha256"]!=src["adapter_sha256"] or v["record"]["policy_success"] for v in wrong):
        raise ValueError("An error belongs to a different model or is correct")
    return src,wrong


def reference_after(engine,case,row,turn):
    """Preserve the alpha's exact public prefix, then execute still-required gold queries in dependency order."""
    if case.get("private_interface"):return None
    points=timeline(case,row)
    past=turn-1
    if not 0<=past<len(points):return None
    covered=set(points[past]["covered"])|{o["id"] for o in case.get("initial_observations",[])}
    gold={g["id"]:g for g in case["gold_calls"]};suffix=[]
    while set(gold)-covered:
        batch=[g for k,g in gold.items() if k not in covered and set(g.get("dependencies",g.get("depends_on",[])))<=covered]
        if not batch:return None
        suffix.append([{"name":g["name"],"arguments":g["arguments"]} for g in batch]);covered.update(g["id"] for g in batch)
    suffix.append([])
    index=0
    def generate(ids):
        nonlocal index
        i=index;index+=1
        if i<past:return {k:row["decisions"][i][k] for k in ("text","prompt_tokens","completion_tokens","finish_reason")}
        calls=suffix[min(i-past,len(suffix)-1)];raw=json.dumps({"tool_calls":calls},ensure_ascii=False)
        return {"text":raw,"prompt_tokens":len(ids),"completion_tokens":len(engine.TOK(raw,add_special_tokens=False)["input_ids"]),"finish_reason":"stop"}
    engine.generate=generate
    reply=engine.evaluate(case)
    if not reply["policy_success"] or reply["execution_errors"] or reply["flags"] or len(reply["decisions"])<=past:return None
    if any(reply["decisions"][i]["prompt_sha256"]!=row["decisions"][i]["prompt_sha256"] for i in range(past+1)):return None
    return reply


def reuse_unchanged_alpha(src):
    """A retained champion already has signed reviews of all its own mistakes."""
    if FEEDBACK_CYCLE<=1:return
    from common import feedback_area
    previous=feedback_area(FEEDBACK_CYCLE-1)/"authoring"
    prior=read(previous/"alpha-source.json")
    if any(src[k]!=prior[k] for k in ("adapter_sha256","predictions_sha256","error_archive_sha256")):return
    proof=read(previous/"source-review-bank.json")
    for name,field in [("alpha-review-input.jsonl.gz","events_sha256"),("alpha-oss-reviews.jsonl.gz","reviews_sha256")]:
        old=previous/name;new=AUTH/name
        if digest(old)!=proof[field]:raise ValueError("Changed historical alpha review")
        if not new.exists():archive(new,stream(old))


def collect(src=None, wrong=None, dst=None, direction=None):
    if src is None:
        src,wrong=pinned()
        reuse_unchanged_alpha(src)
    if dst is None:dst=AUTH/"alpha-review-input.jsonl.gz"
    if dst.is_file():
        rows=stream(dst)
        if ({v["id"] for v in rows}!={v["id"] for v in wrong} or len(rows)!=len(wrong)
                or any(v.get("review_protocol")!=REVIEW_VERSION for v in rows)):raise ValueError("Different or incomplete alpha review inputs")
        if direction:
            expected={v["id"]:(data_digest(v["record"]),data_digest(v["passing_peer"])) for v in wrong}
            if any((v["row_sha256"],v.get("peer_sha256"))!=expected[v["id"]] or
                   v["adapter_sha256"]!=src["adapter_sha256"] or v["review_input"].get("outcome")!=direction for v in rows):
                raise ValueError("Paired review inputs belong to different predictions")
        return rows
    panel={c["id"]:c for c in cases()};items=[]
    with tempfile.TemporaryDirectory(prefix="ktl-alpha-review-") as tmp:
        eng=load_engine(Path(tmp),save_episode_files=False);eng.backend.SPLIT="test";eng.backend.data.cache_clear()
        for v in wrong:
            c=panel[v["id"]];r=v["record"];ref,reason=oracle(eng,c)
            refs=[ref] if ref else []
            if direction:refs.insert(0,v["passing_peer"])
            ev=divergence(c,r,refs)
            if ev.get("turn") and ev["turn"]<=len(r["decisions"]) and (not ev.get("same_public_state") or not ev.get("peer_progress")):
                prefix=reference_after(eng,c,r,ev["turn"])
                if prefix:
                    refs.append(prefix);reason="verified_alpha_prefix_continuation";ev=divergence(c,r,refs)
            turn=min(len(r["decisions"]),max(1,ev.get("turn",1)));d=r["decisions"][turn-1]
            exact=reference_after(eng,c,r,turn)
            if exact is None:
                # The independent oracle can also have exactly the same pre-decision input.
                exact=next((p for p in refs if len(p["decisions"])>=turn and
                            p["decisions"][turn-1]["prompt_sha256"]==d["prompt_sha256"]),None)
            if exact is None and direction:
                # A real regression still belongs in the review denominator even when its cause is unknown.
                matched=next(((n,p) for n in range(turn,0,-1) for p in refs if len(p["decisions"])>=n and
                              p["decisions"][n-1]["prompt_sha256"]==r["decisions"][n-1]["prompt_sha256"] and
                              p["decisions"][n-1]["parsed_calls"]!=r["decisions"][n-1]["parsed_calls"]),None)
                if matched:
                    turn,exact=matched;d=r["decisions"][turn-1]
            if exact is None:
                if not direction:raise ValueError(f"No exact-input reference at {v['id']} turn {turn}")
                material={"outcome":direction,"question":c["question"],"actual_calls":d["parsed_calls"],
                          "verified_facts":{},"exact_continuation":None,"unmatched_step":turn}
                items.append({"id":v["id"],"adapter_sha256":src["adapter_sha256"],"review_protocol":REVIEW_VERSION,
                              "row_sha256":data_digest(r),"relationships":{},"review_input":material,
                              "shape":graph([(g["id"],g.get("dependencies",g.get("depends_on",[]))) for g in c["gold_calls"]],
                                            [o["id"] for o in c.get("initial_observations",[])])})
                continue
            facts,continuation=prove(c,r,exact,turn)
            point=timeline(c,r)[turn-1];other=timeline(c,exact)[turn-1]
            def decision(p):
                return {"turn":turn,"action":"stop" if p["stop"] else "call_or_parse","tools":p["tools"],
                        "new_requirements_covered":len(p["newly"]),"ready":len(p["ready"])}
            ev={"turn":turn,"labels":sorted(facts),"same_public_state":True,"state_protocol":STATE_PROTOCOL,
                "state_sha256":data_digest(point["state"]),"peer_progress":bool(other["newly"] & point["ready"] & set(r["missing_gold_ids"])),
                "prior_empty":point["empty"],"ready":len(point["ready"]),"already_covered":len(point["covered"]),
                "failed_decision":decision(point),"reference_decisions":[decision(other)]}
            rel={k:[k] for k in facts}
            reason="verified_exact_input_continuation"
            shape=graph([(g["id"],g.get("dependencies",g.get("depends_on",[]))) for g in c["gold_calls"]],
                        [o["id"] for o in c.get("initial_observations",[])])
            material={"question":c["question"],"decision_turn":turn,"actual_public_note":public_note(d),
                      "actual_calls":d["parsed_calls"],"finish":d["finish_reason"],
                      "earlier_observations":[compact_observation(z) for z in [*c.get("initial_observations",[]),
                         *[a for a in r["actual_calls"] if int(a["id"].split("_")[1])<turn-1]]],
                      "execution_errors":r["execution_errors"],"gold_missing":[{"name":g["name"],"arguments":g["arguments"]}
                         for g in c["gold_calls"] if g["id"] in r["missing_gold_ids"]],
                      "verified_reference":reason,"event":ev,"verified_facts":facts,"exact_continuation":continuation,
                      "verified_relations":{k:DESCRIPTIONS[k] for k in facts}}
            if direction:material["outcome"]=direction
            items.append({"id":v["id"],"review_protocol":REVIEW_VERSION,"adapter_sha256":src["adapter_sha256"],"row_sha256":data_digest(r),"shape":shape,
                          "signature":sorted(g["name"] for g in c["gold_calls"]),"event":ev,"relationships":rel,"reference":reason,
                          "load":list(decision_load(c,r,ev)) if rel else [],"review_input":material})
            if len(items)%20==0:status("checking_alpha_error_traces",checked=len(items),target=len(wrong))
    if direction:
        peers={v["id"]:data_digest(v["passing_peer"]) for v in wrong}
        for item in items:item["peer_sha256"]=peers[item["id"]]
    archive(dst,items)
    return items


def diagnosis_options(facts):
    """Represent admissible primary/secondary choices in one field. Format rejection is never a diagnosis."""
    options=["unresolved"]
    for first in sorted(facts):
        if first=="ready_stop" and len(facts)>1:continue
        options.append(first)
        options.extend(first+"+"+second for second in sorted(facts) if second!=first)
    return options


def review_all(items,src=None,out=None,direction=None):
    if src is None:src,_=pinned()
    if out is None:out=AUTH/"alpha-oss-reviews.jsonl.gz"
    n=len(items)
    system_base=SYSTEM
    if direction:
        system_base=SYSTEM.replace("현재 알파 모델 한 종이 실제로 틀린 문항", "같은 문항을 푼 두 모델 중 실패한 쪽") + (
            "\n직전 피드백으로 새로 틀린 문항이다. 대조에서 확인한 실패 조건과 원래 정답 행동을 보존할 경계를 구별한다."
            if direction=="regressed" else "\n직전 피드백으로 회복한 문항이다. 실패 실행과 정확한 후속 경로를 읽고 보존할 개선 조건을 구별한다.")
    if out.is_file():
        rows=stream(out)
        if len(rows)!=n or {r["id"] for r in rows}!={i["id"] for i in items}:raise ValueError("Missing alpha reviews")
        if direction:
            evidence={i["id"]:i for i in items}
            if any(r["alpha"]!=src["adapter_sha256"] or r["receipt"]["material_sha256"]!=data_digest(evidence[r["id"]]["review_input"])
                   or r["source_key"]!=data_digest([REVIEW_VERSION,src["adapter_sha256"],evidence[r["id"]],system_base])
                   or r["receipt"]["response_sha256"]!=data_digest(r["wire_answer"]) for r in rows):
                raise ValueError("Saved OSS review belongs to another paired decision")
        if all(r["receipt"].get("response_id") for r in rows):return rows
        raise ValueError("The saved cohort includes an uncompleted reviewer response")
    with closing(units_db(1)) as db:db.execute("SELECT 1").fetchone()
    def one(i):
        key=data_digest([REVIEW_VERSION,src["adapter_sha256"],i,system_base])
        with closing(units_db(1)) as db:
            found=db.execute("SELECT payload FROM units WHERE kind=? AND id=?",(REVIEW_VERSION,key)).fetchone()
            if found:
                prior=json.loads(found[0])
                if prior["receipt"].get("response_id"):return prior
            from qa_regenerate import ask
            choices=diagnosis_options(i["relationships"])
            schema=obj({"diagnosis":{"type":"string","enum":choices},"check":STR,"preserve":STR})
            system=system_base+" diagnosis에서 주된 차이와 함께 확인한 부차적 차이를 한 선택지로 제출한다. 더할 차이가 없으면 단일 선택지를 사용한다."
            version=REVIEW_VERSION+".joint-json"
            request_key=data_digest([key,system,schema])
            saved=db.execute("SELECT payload FROM units WHERE kind=? AND id=?",(version,request_key)).fetchone()
            if saved:return json.loads(saved[0])
            def validate(ans):
                if set(ans)!={"diagnosis","check","preserve"} or ans["diagnosis"] not in choices:raise ValueError("Choose a witnessed diagnosis")
                for col in ("check","preserve"):
                    val=ans[col]
                    if not isinstance(val,str) or not val.strip() or len(val)>260:raise ValueError("Use one short Korean sentence")
            result,receipt=ask(system,i["review_input"],"alpha_observed_error",validate,request_key,1400,output_schema=schema)
            primary,*secondary=result["diagnosis"].split("+")
            answer={"primary":primary,"secondary":secondary,"check":result["check"],"preserve":result["preserve"]}
            row=dict(id=i["id"],alpha=src["adapter_sha256"],request_sha256=request_key,source_key=key,
                     answer=answer,wire_answer=result,receipt=receipt)
            put(db,version,request_key,row);return row
    rows=[]
    stage="oss_reviewing_"+direction if direction else "oss_reviewing_alpha_errors"
    status(stage,reviewed=0,target=n)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for record in pool.map(one,items):
            rows.append(record)
            status(stage,reviewed=len(rows),target=n)
    archive(out,rows)
    return rows


def generic(text):
    if not isinstance(text,str) or not re.search("[가-힣]",text):return False
    return not re.search(r"[A-Za-z_0-9]|특허|논문|기사|기업|출원|사업자|종목|회사명|뉴스|피인용|데이터베이스|https?",text)


def make_bank(items,reviews):
    src,wrong=pinned()
    bank=aggregate_bank(src,wrong,items,reviews)
    if FEEDBACK_CYCLE > 1:
        from feedback_cycle import previous_decision
        from feedback_selector import incorporate
        prior=previous_decision(FEEDBACK_CYCLE)
        incorporate(bank,prior,AUTH)
        for key, pattern in bank["patterns"].items():
            old=prior["lessons"].get(key,{})
            pattern["previous_feedback"]={"gate_net":prior["gate_net"],"pilot_improved":prior["gate_net"]>0,
                "promoted":prior["promoted"],"observed":old,
                "newly_incorrect":prior["feedback_lost"],"fixed":prior["feedback_gained"],
                "paired_outcomes":bank["selection_evidence"]["by_pattern"].get(key,{})}
    return freeze(AUTH/"source-review-bank.json",bank)


def aggregate_bank(src,wrong,items,reviews,folder=None,direction=None):
    evidence={i["id"]:i for i in items};reviewed={r["id"]:r for r in reviews}
    if set(evidence)!=set(reviewed) or set(evidence)!={v["id"] for v in wrong}:
        raise ValueError("Alpha review coverage mismatch")
    sha=src["adapter_sha256"];panel=cases();den=Counter();bad=Counter();by=defaultdict(list);unresolved=Counter()
    for case in panel:
        s=graph([(g["id"],g.get("dependencies",g.get("depends_on",[]))) for g in case["gold_calls"]],
                [o["id"] for o in case.get("initial_observations",[])])
        den[shape_group(s)]+=1
    excluded=Counter();classified=0
    for uid,i in evidence.items():
        r=reviewed[uid];shape=shape_group(i["shape"]);bad[shape]+=1
        if r["alpha"]!=sha or i["adapter_sha256"]!=sha:raise ValueError("Another model contributed a mistake")
        if not r["receipt"].get("response_id"):raise ValueError("A reviewer format failure cannot enter the confirmed cohort")
        topic=r["answer"]["primary"]
        if topic=="unresolved":
            unresolved[shape]+=1
            continue
        if not i["relationships"].get(topic) or not r["receipt"].get("response_id"):
            raise ValueError("Could not bind OSS review to a replayed alpha error")
        classified+=1
        for relation in [topic,*r["answer"]["secondary"]]:
            if relation not in i["relationships"]:raise ValueError("Unwitnessed secondary diagnosis")
            if relation not in TOPICS:
                excluded[relation]+=1
            elif relation!=topic and relation=="ready_stop":
                continue  # Retain the terminal symptom in the per-case ledger without double-weighting it.
            else:by[(shape,relation)].append((i,r))
    totals={s:{"cases":den[s],"successful_attempts":den[s]-bad[s],"attempts":den[s],"all_correct_cases":den[s]-bad[s]} for s in SHAPES}
    patterns={};counts={}
    for (shape,lesson),group in sorted(by.items()):
        topic=TOPICS[lesson]
        key=f"alpha.{shape}.{lesson}"
        refs=Counter();stages=Counter();relations=Counter();contrasts=Counter();loads=Counter()
        for item,r in group:
            ev=item["event"];refs[item["reference"]]+=1
            stages[phase(ev["already_covered"],max(1,item["shape"]["calls"]))]+=1
            relations.update([lesson]);loads[tuple(item["load"])]+=1
            option=tuple(sorted({action_summary(a) for a in ev["reference_decisions"]}))
            contrasts[(action_summary(ev["failed_decision"]),option,bool(ev["prior_empty"]))]+=1
        # A check and its exception must come from the same review and cover this primary mechanism.
        pairs=Counter((r["answer"]["check"],r["answer"]["preserve"]) for _,r in group
                      if r["answer"]["primary"]==lesson and all(generic(r["answer"][k]) for k in ("check","preserve")))
        best=min(pairs,key=lambda p:(-pairs[p],data_digest(p))) if pairs else ()
        wording=[{"role":role,"text":text} for role,text in zip(("점검","유지 경계"),best)]
        sizes=[i["shape"] for i,_ in group]
        patterns[key]={"topic":topic,"verified_lesson":lesson,"shape_group":shape,"observed_difference":DESCRIPTIONS[lesson],"reviewed_cases":len(group),
            "distinct_workflows":len({tuple(i["signature"]) for i,_ in group}),"stage_counts":dict(stages),
            "reference_counts":dict(refs),"same_state_comparisons":[dict(failed=f,reference=list(rs),previous_result_empty=e,cases=n)
                for (f,rs,e),n in sorted(contrasts.items())],
            "decision_loads":[dict(ready=a,with_prerequisite=b,with_multiple_prerequisites=c,cases=n) for (a,b,c),n in sorted(loads.items())],
            "observed_relationships":[dict(observation=DESCRIPTIONS[rel],cases=n) for rel,n in sorted(relations.items())],
            "prior_review_checks":wording,"relation_types":sorted(relations),"stratum":totals[shape],
            "depth_range":[min(s["depth"] for s in sizes),max(s["depth"] for s in sizes)],
            "width_range":[min(s["width"] for s in sizes),max(s["width"] for s in sizes)],
            "with_join":sum(bool(s["joins"]) for s in sizes),
            "same_failure_by_structure":{s:{"reviewed_cases":len(by.get((s,lesson),[])),"evaluated_cases":den[s]} for s in SHAPES}}
        for rel,n in relations.items():counts[f"{key}.{rel}"]={"relation":rel,"support":n,"pattern_id":key}
    folder=folder or AUTH
    bank=dict(source=direction or "selected_alpha_errors_only",review_protocol=REVIEW_VERSION,reviewed=len(reviews),verified=classified,
              diagnostic_only=dict(excluded),
              parameter_adapters=[sha],records=counts,patterns=patterns,structure_totals=totals,unresolved=dict(unresolved),
              state_protocol=STATE_PROTOCOL,events_sha256=digest(folder/("alpha-review-input.jsonl.gz" if not direction else direction+"-inputs.jsonl.gz")),
              reviews_sha256=digest(folder/("alpha-oss-reviews.jsonl.gz" if not direction else direction+"-reviews.jsonl.gz")),predictions_sha256=src["predictions_sha256"])
    return bank
