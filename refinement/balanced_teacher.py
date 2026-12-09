"""Only a newly generated OSS decision can become an SFT target. Neither the alpha nor eval prompts change."""
import json
import tempfile
import unicodedata
from collections import Counter
from concurrent.futures import FIRST_COMPLETED,ThreadPoolExecutor,wait
from pathlib import Path

import benchmark1500 as bench
from balanced_mining import PREVIOUS,summarize
from balanced_quota import choose,counts,options
from balanced_select import TYPES,LEVELS,categorize
from common import CFG,ROOT,RUN,read,data_digest,digest,write,utc,FOLLOWUP_MODE
import adaptive_review as feedback
from curriculum import packed
from data import question
from error_correction import (SYSTEM,Skip,require,prepare,issue,encode,publish,train_compare,
                              verify_repair,validate_answer,EVIDENCE_EXAMPLE,answer_schema)
from error_mining import unpack
from machine import teacher
from qa_panel import forbidden,HeldoutIndex
from qa_regenerate import ask
from sequential_data import ORIGINAL
from sequential_trials import compact,matched_panel
from shared import freeze,pointer
from step_curriculum import Rejected
from train_replay import load_engine

ADAPTIVE=FOLLOWUP_MODE in ("adaptive","recovery")
VERSION=feedback.VERSION if ADAPTIVE else "balanced_verified_train_decision_v1"


def audit_semantics(item,row):
    """Exclude a typography-only failure or a request that contradicts the available filters."""
    from protocol import call_key
    def normalized(calls):
        def norm(v):
            return " ".join(unicodedata.normalize("NFKC",v).translate(
                str.maketrans({ch:"-" for ch in "‐‑‒–—−"})).split()) if isinstance(v,str) else v
        result=[]
        for c in calls:
            name,args=json.loads(call_key(c))
            result.append(data_digest([name,{k:norm(v) for k,v in args.items()}]))
        return sorted(result)
    if item["kind"]!="plan_omission":
        require(normalized(item["material"]["failed"]["tool_calls"])!=normalized(item["spec"]["calls"]),
                "typography or whitespace only")
    if row.get("balanced_source")=="archived":
        q=item["case"]["question"]
        require("종목코드 기준으로 논문" not in q and "종목코드로 논문" not in q,
                "archived question asks for unavailable stock filter on papers")
        for c in item["case"]["gold_calls"]:
            if c.get("dependencies"):continue
            for k in ("query","term","company_name"):
                v=c["arguments"].get(k)
                require(not v or v in q,"archived literal is not present in the question")


def grounded(item,info,row):
    """Show feedback only in the teacher prompt. Link a conditional date/limit to actual public counts."""
    spec=item["spec"];material=item["material"]
    require(info["detail"]["material"]==data_digest(material),"material hash changed")
    gold=spec["update"]
    if info["family"]=="entity" and row.get("design","").startswith("entity-") and item["turn"]:
        q=item["case"]["question"]
        selected_evidence=[]
        for task,cid,out in spec["sources"]:
            if not out.get("year_counts") or not any(x["call_id"]==cid for x in gold["evidence"]):
                continue
            y=out["year_counts"]
            if "연간 건수 합계" in q:
                paths=["/total"]
            elif "최다 연도와 최소 연도" in q:
                paths=["/year_counts"]
            else:
                left=2023 if "2023년 건수를 뺀" in q else min(v["year"] for v in y)
                paths=[f"/year_counts/{i}/distinct_applications" for i,v in enumerate(y) if v["year"] in (left,2024)]
            for ptr in paths:
                require(isinstance(pointer(out,ptr),(int,list)),"unverifiable selection evidence")
                selected_evidence.append({"requirement":task,"call_id":cid,"pointer":ptr})
        if selected_evidence:
            srcs={r["call_id"] for r in selected_evidence}
            gold["evidence"]=[x for x in gold["evidence"] if x["call_id"] not in srcs]+selected_evidence
            material["new_observed_evidence"]=gold["evidence"]
            for args in material["ready_arguments"].values():
                if "stock_code" in args and args["stock_code"] in q:
                    args["stock_code"]="[질문에 제시된 종목 중 연간 건수 비교로 결정]"
    if info["family"]=="filter" and row.get("design","").startswith("filter-") and item["turn"]:
        marked=[]
        for task,cid,out in spec["sources"]:
            if not out.get("year_counts") or not any(x["call_id"]==cid for x in gold["evidence"]):
                continue
            y=out["year_counts"]
            q=item["case"]["question"]
            if "총출원 수" in q:
                paths=["/total"]
                require(out["total"]==sum(v["distinct_applications"] for v in y),"bad total")
            else:
                select=[2023 if "2023년" in q else min(v["year"] for v in y),2024]
                paths=["/year_counts/"+str(i)+"/distinct_applications" for i,v in enumerate(y) if v["year"] in select]
                require(len(paths)==2,"unresolved comparison years")
            for ptr in paths:
                require(isinstance(pointer(out,ptr),int),"expected a count")
                marked.append({"requirement":task,"call_id":cid,"pointer":ptr})
        if marked:
            replaced={r["call_id"] for r in marked}
            gold["evidence"]=[x for x in gold["evidence"] if x["call_id"] not in replaced]+marked
            material["new_observed_evidence"]=gold["evidence"]
            # Prevent a ready-to-copy branch. Both alternatives occur in the visible user question.
            for args in material["ready_arguments"].values():
                for key in ("limit","date_from","date_to_exclusive"):
                    if key in args:args[key]="[질문의 조건과 연간 집계로 결정]"
    # 이 단계는 관측 근거만 준비한다. 승인된 개별 진단은 Feedback.bind에서 연결한다.
    return item


def load_item(engine,db,pool,parent,info):
    uid=info["id"]
    blob,sha=db.execute("SELECT trace,sha FROM episodes WHERE uid=? AND success=0",(uid,)).fetchone()
    item=prepare(engine,parent,pool[uid],unpack(blob,sha))
    audit_semantics(item,pool[uid])
    family,turn,detail=categorize(item)
    require((family,turn)==(info["family"],info["turn"]) and detail["dependency"]==info["dependency"],
            "diagnosis mismatch")
    return grounded(item,info,pool[uid])


def write_one(engine,item):
    """OSS must author the whole public note. A schema only limits container types and lengths."""
    uid=item["id"]
    if ADAPTIVE:
        require(item.get("review_proof") and item.get("generator_system") and "feedback_review" in item["material"],
                "missing adaptive review")
    system=item.get("generator_system",SYSTEM)
    def review(answer):
        try:validate_answer(item,answer)
        except Skip as ex:
            if not item["turn"] and str(ex).startswith("작업표의 순서와 ID"):
                # 교사가 계획을 새로 설계하지 못하게 하고 손상된 공개 필드만 되돌려 준다.
                for pos,(node,ref) in enumerate(zip(answer["plan"],item["spec"]["tasks"]),1):
                    changed={k:ref[k] for k in ("id","tool","after") if node.get(k)!=ref[k]}
                    if changed:
                        raise Skip(f"plan의 {pos}번째 항목에서 작업표와 다른 필드를 복구하세요. "+
                                   packed(changed)+" 나머지 항목도 원래 순서와 의존관계를 보존하세요.") from ex
            if str(ex).startswith(("new_observed_evidence","호출뿐 아니라")):
                refs=[choices[0] for choices in item["spec"]["argument_links"]]
                raise Skip("호출은 검증됐습니다. new_observed_evidence를 유지하고 선택 근거를 한 번씩만 추가하세요. "+
                           packed(refs)+" 검증된 호출 "+packed(answer["tool_calls"])) from ex
            raise
        verify_repair(engine,item["case"],item["trace"],item["turn"],answer,item["spec"])
    schema=answer_schema(item)
    if schema is None:
        from curriculum import obj,arr,STR
        u=item["spec"]["update"]
        ev=obj({"requirement":STR,"call_id":STR,"pointer":STR})
        update=obj({**{k:dict(arr(STR),minItems=len(u[k]),maxItems=len(u[k])) for k in ("done","remaining","execute")},
                    "evidence":arr(ev)})
        fields={}
        if item["turn"]==0:
            n=len(item["spec"]["tasks"])
            fields["plan"]=dict(arr(obj({"id":STR,"goal":STR,"tool":STR,"after":arr(STR)})),minItems=n,maxItems=n)
        # The OSS server handles heterogeneous parameter dictionaries better with open JSON.
        # All actions and arguments are independently validated against the executed snapshot.
        variants={}
        for c in item["spec"]["calls"]:
            args={k:{"type":"integer" if type(v) is int else "string"} for k,v in c["arguments"].items()}
            variants[packed(args)]=obj({"name":STR,"arguments":obj(args)})
        elem=next(iter(variants.values())) if len(variants)==1 else {"anyOf":list(variants.values())}
        n=len(item["spec"]["calls"])
        fields.update(update=update,tool_calls=dict(arr(elem),minItems=n,maxItems=n))
        schema=obj(fields)
    if not item["turn"]:
        # 작업표에 이미 공개된 도구·ID·의존관계만 허용한다. goal은 OSS가 직접 작성한다.
        schema["properties"]["plan"]=plan_contract(item["spec"]["tasks"])
    try:
        a,proof=ask(system,item["material"],"balanced_train_decision",review,
                    data_digest([uid,item["material"],system,VERSION]),budget=3100,output_schema=schema,examples=EVIDENCE_EXAMPLE)
    except Rejected as exc:
        from balanced_evidence import retry,proof_of_choice
        old={"failure":str(exc),"at":"oss_validation"}
        if not proof_of_choice(old,item) or len(item["spec"]["calls"])!=1 or item["spec"]["calls"][0]["name"] not in ("get_paper","get_patent","get_portal_news"):
            raise
        return retry(engine,item,old)
    record={"answer":a,"receipt":proof,"editor":VERSION}
    if "review_proof" in item:
        record["feedback"]=item["review_proof"]
    encode(engine,item,record)
    return record


def plan_contract(tasks):
    from curriculum import obj,arr,STR
    options=[]
    for task in tasks:
        n=len(task["after"])
        after=dict(arr({"type":"string","enum":task["after"]} if n else STR),minItems=n,maxItems=n)
        options.append(obj({"id":{"type":"string","enum":[task["id"]]},"goal":STR,
                            "tool":{"type":"string","enum":[task["tool"]]},"after":after}))
    return dict(arr({"anyOf":options}),minItems=len(tasks),maxItems=len(tasks))


def verify_distribution(rows):
    stats=counts(rows)
    require(stats["n"]==100 and len({x["id"] for x in rows})==100,"unique corrected items")
    require(all(stats["family"].get(f,0)==25 for f in TYPES),"unbalanced error families")
    require(all(stats["depth"].get(str(d),0)==20 for d in LEVELS),"unbalanced decision turns")
    return stats


def correct(db,pool,parent):
    require(ADAPTIVE,"Historical balanced run is read-only. Use --adaptive for a fresh run.")
    cache={}
    # 이전 교정 답안은 읽지 않고, 같은 학습 질문에서 편집 효과를 비교할 수 있도록 ID만 우선한다.
    preferred=set(read(feedback.previous_run()/"selection.json")["order"])
    def candidates():
        old=[x for x in options(db,pool) if x["id"] in preferred]
        if len(old)==100:
            verify_distribution(old)
            return old
        return choose(db,pool)
    with tempfile.TemporaryDirectory(dir=RUN) as tmp:
        engine=load_engine(Path(tmp),save_episode_files=False)
        engine.backend.data()
        require(engine.backend.SPLIT=="train","non-training MCP data")
        held_ids,held_questions=forbidden("original")
        held=HeldoutIndex(held_questions)
        def get(info):
            uid=info["id"]
            if uid not in cache:
                require(uid not in held_ids and not held.overlaps(question(pool[uid])),"held-out overlap")
                cache[uid]=load_item(engine,db,pool,parent,info)
            return cache[uid]
        def commit(uid,ok,record):
            with db:db.execute("INSERT INTO approval VALUES(?,?,?)",(uid,packed(record),int(ok)))
        def initial_panel():
            path=RUN/"teacher/review-panel.json"
            if path.is_file():
                return read(path)
            while True:
                batch=candidates()
                if len(batch)<100:
                    return []
                for info in batch:
                    try:
                        get(info)
                    except Skip as exc:
                        commit(info["id"],False,{"failure":str(exc)[:600],"at":"teacher_input"})
                        break
                else:
                    verify_distribution(batch)
                    return sorted(batch,key=lambda r:r["id"])

        panel=initial_panel()
        if not panel:
            (RUN/"ready-for-oss.json").unlink(missing_ok=True)
            return False
        def progress(n,total):
            summarize(db,"oss_failure_analysis",reviewed=n,total=total)
        def restore():
            editor.prompt=read(RUN/"teacher/prompt.json")
            require(editor.prompt["version"]==VERSION and editor.prompt["parent"]==parent["adapter_sha256"]
                    and editor.prompt["sample_ids"]==[i["id"] for i in panel]
                    and editor.prompt["audit"]["answer"]["verdict"]=="accept"
                    and feedback.render(SYSTEM,editor.prompt["steps"])==editor.prompt["system"],
                    "unbound generator on resume")
        def prepare_reviews(infos):
            todo=[(i,get(i)) for i in infos if i["id"] not in editor.reviews]
            if todo:
                editor.diagnose(todo)
            for i in infos:
                editor.bind(get(i))

        if len(choose(db,pool,approved=True))<100:
            summarize(db,"loading_oss")
            with teacher(RUN/"teacher",max_model_len=65536),ThreadPoolExecutor(max_workers=4) as workers:
                editor=feedback.Feedback(db,workers,parent)
                prior=feedback.prior(SYSTEM,parent,bench.CASE_SHA)
                summarize(db,"oss_failure_analysis",reviewed=0,total=len(panel))
                while True:
                    try:
                        prompt=editor.compile([(i,get(i)) for i in panel],SYSTEM,EVIDENCE_EXAMPLE,prior,progress,
                                              lambda stage:summarize(db,stage,reviewed=len(panel)))
                        break
                    except feedback.InvalidReviews as exc:
                        if (RUN/"teacher/review-panel.json").exists():
                            raise
                        for uid,reason in exc.rejected.items():
                            commit(uid,False,{"failure":reason,"at":"individual_review"})
                        panel=initial_panel()
                        if not panel:
                            (RUN/"ready-for-oss.json").unlink(missing_ok=True)
                            return False
                freeze(RUN/"teacher/review-panel.json",panel)
                freeze(RUN/"teacher/prompt.json",prompt)
                restore()
                summarize(db,"oss_correction")
                pending={}
                while True:
                    batch=candidates()
                    if len(batch)<100 and not pending:
                        # Earlier approved decisions persist. Only empty slots may trigger another train rollout.
                        need=read(RUN/"ready-for-oss.json")
                        write(RUN/"more-train-required.json",{"previous":need,"retained":len(choose(db,pool,approved=True))})
                        (RUN/"ready-for-oss.json").unlink()
                        summarize(db,"more_train_required")
                        return False
                    new=sorted((r for r in batch if not r["approved"] and r["id"] not in pending.values()),
                               key=lambda a:data_digest([42,a["id"]]))[:4-len(pending)] if len(batch)==100 else []
                    if not new and not pending:break
                    ready=[]
                    for info in new:
                        uid=info["id"]
                        try:
                            get(info)
                        except Skip as ex:
                            commit(uid,False,{"failure":str(ex)[:600],"at":"teacher_input"})
                            continue
                        ready.append(info)
                    try:
                        prepare_reviews(ready)
                    except feedback.InvalidReviews as exc:
                        for uid,reason in exc.rejected.items():
                            commit(uid,False,{"failure":reason,"at":"individual_review"})
                        continue
                    for info in ready:
                        pending[workers.submit(write_one,engine,get(info))]=info["id"]
                    if not pending:continue
                    for future in wait(pending,return_when=FIRST_COMPLETED).done:
                        uid=pending.pop(future)
                        try:commit(uid,True,future.result())
                        except (Rejected,Skip) as ex:commit(uid,False,{"failure":str(ex)[:900],"at":"oss_validation"})
                        summarize(db,"oss_correction",rejected=db.execute("SELECT count(*) FROM approval WHERE valid=0").fetchone()[0])
        # 모든 서명과 근거를 다시 검증한다. 검수 기록 누락 시 이전 고정 문구로 대체하지 않는다.
        editor=feedback.Feedback(db,None,parent)
        restore()
        selected=choose(db,pool,approved=True)
        stats=verify_distribution(selected)
        prepare_reviews(panel)
        prepare_reviews(selected)
        freeze(RUN/"teacher/reviews.json",editor.reviews)
        summarize(db,"independent_replay_of_100",strata=stats["matrix"])
        available={}
        sources=set()
        for info in selected:
            uid=info["id"]
            item=get(info)
            record=json.loads(db.execute("SELECT payload FROM approval WHERE uid=? AND valid=1",(uid,)).fetchone()[0])
            feedback.verify_bound(item,record)
            encode(engine,item,record)
            require(question(pool[uid]) not in sources,"duplicate train utterance")
            sources.add(question(pool[uid]))
            available[uid]=(item,record)
            info["source_train_ids"]=pool[uid].get("source_train_ids",[info["group"]])
            info["design"]=pool[uid].get("design")
            info["receipt"]=record["receipt"]["response_id"]
        order=sorted(available,key=lambda uid:data_digest(["turn-shuffle",42,uid]))
        prev=preferred
        freeze(RUN/"selection.json",{"summary":stats,"selection":selected,"order":order,
               "generator":data_digest(editor.prompt),"reviews":data_digest(editor.reviews),
               "decision_depth":"1-based observed failure decision, fifth and later combined",
               "dependency_depth":"minimum reference DAG depth for the affected action, initial plan=1",
               "shared_prior_training_ids":len(prev&set(order)),"excluded_held_out":True,
               "new_oss_answers":len({a["receipt"] for a in selected}),
               "previous_teacher_outputs_reused":0,"source_split":"train","case_set":bench.CASE_SHA})
        publish(engine,available,parent,order)
        return True


def finish(db,parent,hp):
    if ADAPTIVE:
        feedback.verify_publication()
    selection=read(RUN/"selection.json")
    verify_distribution(selection["selection"])
    folder=RUN/"cohort"
    require(read(folder/"audit.json")["teacher"]==CFG["teacher_model"],"teacher mismatch")
    if not (RUN/"comparison-1500.json").exists():
        train_compare(parent,hp)
    now=read(RUN/"comparison-1500.json")
    previous=read((feedback.previous_run() if ADAPTIVE else PREVIOUS)/"comparison-1500.json")
    require(now["baseline"]==previous["baseline"]==parent and previous["training"]==hp
            and now["cases_sha256"]==previous["cases_sha256"]==bench.CASE_SHA,"three-way panel mismatch")
    comp=matched_panel(bench.cases(),set(read(ORIGINAL/"design.json")["long_ids"]),
                       compact(previous["candidate"]),compact(now["candidate"]))
    for k,row in comp.items():
        for metric in ("correct","early","missing"):
            require(row[metric]==[previous["comparison"][k][metric][1],now["comparison"][k][metric][1]],"count mismatch")
    freeze(RUN/"comparison-three.json",{"alpha_to_balanced":now["comparison"],"alpha_to_previous":previous["comparison"],
           "previous_to_balanced":comp,"training":hp,"seed":42,"selection":selection["summary"],
           "overlap_with_previous_training":selection["shared_prior_training_ids"],"sha256":bench.CASE_SHA,
           "selection_sha256":digest(RUN/"selection.json"),"audit_sha256":digest(folder/"audit.json"),
           "models":[parent,previous["candidate"],now["candidate"]],"promotion":False})
    if ADAPTIVE:
        feedback.outcome(parent,hp)
        summarize(db,"adaptive_complete",**read(RUN/"next_feedback.json")["deltas"])
