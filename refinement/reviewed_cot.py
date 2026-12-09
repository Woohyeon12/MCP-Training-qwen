"""이전 오답 리뷰를 공개 시점에 맞는 판단으로 바꾸고 실제 지도 턴에 연결한다."""
import json
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from urllib.error import HTTPError, URLError

import cot_quota
import cot_text
import decision_prefix as prefix
from curriculum import STR, archive, obj
from decision_review import revision
from error_structure import ARMS, PROTOCOL as STRUCTURE, profile
from local_cot import apply, edited_text, goal_of, operations_for
from machine import teacher
from qa_panel import TARGET, stream
from qa_regenerate import aggregate, ask, bind_receipt
from review_methods import CONTRACT, TOPIC
from shared import CFG, HOME, data_digest, digest, freeze, put, read, units_db
from step_curriculum import Rejected
from structure_panel import panel

PROTOCOL = "review_to_public_decision_v4"
APPROVED = "prefix-cot-approved-v4"
RETRIES = "prefix-cot-retry-v4-"
LEDGER = "prefix-cot-approved.jsonl.gz"
LESSONS = "prefix-cot-review-inputs.json"
OLD_AUDIT = "prefix-cot-prior-drafts-v4.jsonl.gz"
REVIEW_FLOW = "review_saved_draft_v1"
RECOVERY_FLOW = "same_case_content_feedback_v1"
RECOVER_AFTER = 8
RECOVERY_GUIDE = "원 질문과 지정된 요구를 기준으로 이전 초안의 반려 사유를 대조한다. 해당 오류를 고쳐 판단 구절을 다시 쓴다. 요청된 필드·수량·순서와 조회 범위를 보존하고 원문에 없는 절차를 도입하지 않는다."
DRAFT = "prefix-cot-saved-draft-v1"
STAGE = {"audit":"prefix-cot-saved-audit-v1","probe":"prefix-cot-saved-probe-v1"}
RECHECK = "prefix-cot-recheck-v1-"
WRITE = """당신은 한국어 MCP 실행 계획의 편집자다. 지정된 오답 유형의 실제 리뷰에서 도출한 개선 원칙을 이 원본 문항의 지정 목표에 적용한다.
학생이 첫 계획을 쓰는 시점이다. 어떤 도구 결과도 아직 확정하지 않는다. 결과 수·값·빈 배열·타입·현재 남은 요구 수를 아는 것처럼 쓰지 않는다.
질문과 원래 계획에서 확인할 근거·출처·대상 또는 조건을 한 쌍 골라, 어느 경우에 무엇을 구분해야 할지 한 문장으로 쓴다.
조기 종료면 어떤 요구의 근거가 필요할 때 다음 조회가 남는지, 식별자면 어느 목록의 어떤 대상과 상세 식별자를 연결하는지 등 이 문항에 실제로 해당하는 판단만 다룬다.
새 도구·추가 조회·사용자에게 보낼 별도 답변을 만들지 않는다. 지시를 설명하는 메타 표현 대신 학습용 판단 문장 자체를 쓴다.
addition에는 새 한국어 문장 한 개 또는 빈 문자열을, remove에는 불필요한 중복을 뺄 때만 제공된 번호를 선택하고 그렇지 않으면 keep을 쓴다.
review_evidence에는 이 판단을 개선하는 데 사용한 과거 OSS 관측 번호를 선택한다. observed_errors에는 실패 행동과 비교 행동이, previous_review_questions에는 검증한 과거 점검 문장이 있다. 그중 이 업무에 맞는 근거를 골라 문항 자체의 표현으로 쓴다. 초기 계획의 요청 순위와 실제 식별자 값은 구별한다. 식별자 값은 이후 선행 목록에서 처음 얻을 수 있다. 이미 완료한 조회와 별개로 남은 독립 요구도 구분한다.
기존 조건이 이미 상세하면 유사 대상·순위·두 수량·독립 분기를 구별하는 데 도움이 되는 근거가 있는지 본다. sources는 판단을 뒷받침하는 공개 출처 번호다."""
JUDGE = """독립 심사자다. 최초 계획에서 볼 수 있는 질문과 계획만 보고 바뀐 구절을 심사한다. reason에는 짧은 한국어 근거, quote에는 근거가 되는 실제 편집 구절을 그대로 쓴다.
temporal은 질문의 대상·기준을 확인하거나 미래 행동의 조건을 적었으면 '계획시점가능', 실제 관측 전 결과나 현재 남은 개수를 사실로 단정했으면 '미래결과단정'이다.
faithful은 원래 호출·요구의 범위 내에서 증거 대조만 구체화하면 '원행동보존', 별도 행동을 요구하거나 자료형·집계 의미를 바꾸면 '원행동변경'이다.
review_applied는 지정 오류를 막는 판단이 사례의 근거에 구체적으로 연결되면 '유형반영', 원문 반복·막연한 조언이면 '유형미반영'이다.
grounded는 질문·원 계획의 출처가 뒷받침하면 '출처확인', 근거 없는 주장이면 '출처미확인'이다. 승인 시 source는 cited_sources에서, 비어 있으면 전체 공개 출처에서 고른다."""
SAVED_JUDGE = (
    JUDGE.replace("quote에는 근거가 되는 실제 편집 구절을 그대로 쓴다.",
                  "quote_id에는 근거 구절의 번호를 quote_options에서 고른다.")
    + "\nsource는 제출된 출처 중 하나를 고른다. 출처가 판단을 뒷받침하지 못하면 grounded를 출처미확인으로 판정한다."
)
PROBE = """호출 교육 문구의 적용성을 확인한다. actual은 해당 요구를 실행할 결정 직전의 공개 이력이다. 제시된 목표와 이미 관측된 자료만 사용하여 두 후보 중 그 요구를 올바르게 처리하는 쪽을 고른다.
boundary1과 boundary2는 별도의 가상 상황이다. 같은 판단 문구가 빈 결과·다른 행·완료 상태 등에서 원래 올바른 행동과 양립하는지 각각 확인한다.
문구가 분명히 잘못된 행동을 시키면 그 잘못된 선택을, 양쪽을 동시에 요구하면 conflict를 선택한다. 각 문제의 답은 a, b, conflict 중 하나다."""
CHECKS = ("temporal","faithful","review_applied","grounded")
RATINGS={"temporal":("계획시점가능","미래결과단정"),"faithful":("원행동보존","원행동변경"),
         "review_applied":("유형반영","유형미반영"),"grounded":("출처확인","출처미확인")}
REPAIR = {"temporal":"예상 결과·현재 상태 단정을 제거하고 질문에서 확인할 수 있는 조건으로 쓰세요.",
          "grounded":"목표와 직접 연결되는 질문 또는 선행 요구를 고르고 그 관계를 구체화하세요.",
          "faithful":"기존 요청·도구·단위·필수 조건을 유지하세요.",
          "review_applied":"지정 오류를 피하는 데 필요한 두 근거 또는 판단 경계를 명시하세요.",
          "behavior":"같은 판단을 반대 상황에도 적용할 수 있도록 두 행동의 경계를 구별하세요.",
          "format":"공개 출처 번호와 유효한 추가 또는 삭제를 제출하세요."}
PROBE_SCHEMA = obj({k:{"type":"string","enum":["a","b","conflict"]} for k in ("actual","boundary1","boundary2")})


def active(cycle):
    path=HOME/"structure-cot-schedule.json"
    settings=read(path).get("prefix_review",{}) if path.is_file() else {}
    return settings.get("protocol")==PROTOCOL and cycle in settings.get("cycles",[])


def check_receipt(proof, system, wire, raw, schema):
    bind_receipt(proof,system,wire,raw)
    if (proof.get("model")!=CFG["teacher_alias"] or not proof.get("response_id") or
            not proof.get("request_sha256") or proof.get("output_schema_sha256")!=data_digest(schema)):
        raise ValueError("Unbound OSS response, model or schema")


def prior_wording(log,topic,review_hash):
    """이전 OSS가 쓴 점검·예외 문구 중 실제 심사와 반례 검사를 통과한 문구만 전달한다."""
    from local_cot import rule_file
    observed=[]
    bank=log/"review-methods.json"
    if bank.is_file():
        saved=read(bank);entry=saved["topics"].get(topic)
        if entry:
            last=entry["judgments"][-1];rule=entry["result"]
            if (saved["binding"]["reviews_sha256"]!=review_hash or last["verdict"]!="accept"
                    or last["result"]!=rule or not last["receipt"].get("response_id") or not last["probe"]["passed"]
                    or last["probe"]["expected"]!=last["probe"]["actual"] or not last["probe"]["receipt"].get("response_id")):
                raise ValueError("Past review method lacks its source or approval")
            observed.append({"file_sha256":digest(bank),"method":rule["method"],"boundary":rule["boundary"]})
    path=rule_file(log,topic)
    if path.is_file():
        saved=read(path);rule=saved.get("rule")
        if rule:
            receipt=saved["receipt"];probe=saved["probe"]
            if (not receipt.get("response_id") or receipt.get("model")!=CFG["teacher_alias"]
                    or receipt["response_sha256"]!=data_digest(rule) or not probe["passed"]
                    or probe["expected"]!=probe["actual"] or not probe["receipt"].get("response_id")):
                raise ValueError("Past structural review rule lacks its source or approval")
            observed.append({"file_sha256":digest(path),**{k:rule[k] for k in ("add_when","delete_when","preserve")}})
    return observed


def review_sources(cycle,spec):
    current=profile(cycle)["aggregate"]
    materials={}
    reviewed={}
    for n in range(1,cycle+1):
        log=revision(n)
        if not (log/"reviews.jsonl.gz").is_file() or not read(log/"review-ready.json")["verified_counts"]:continue
        summary=aggregate(log,cycle if n==cycle else None)
        reviewed[n]=(summary,digest(log/"reviews.jsonl.gz"))
    counts=Counter(c["topic"] for c in spec["cases"])
    for topic,chosen in counts.items():
        groups=[{"cycle":n,"review_sha256":h,"previous_review_instructions":prior_wording(revision(n),topic,h),**g} for n,(s,h) in reviewed.items()
                for g in s["groups"] if g["type"]==TOPIC[topic] and g["verified_cases"]]
        if not groups:raise ValueError("No reviewed error supports this training topic: "+topic)
        focus=[v for v in current["targets"] if v["topic"]==topic]
        previous=reviewed.get(cycle,({},None))[0].get("previous_cot") or {}
        materials[topic]={"failure":TOPIC[topic],"anchor_errors":current["topics"].get(topic,0),
                          "anchor_error_total":current["wrong"],"selected_training_cases":chosen,"reviews":groups,
                          "matched_success_at_same_state":sum(v["witnessed"] for v in focus),
                          "structures":[{k:v[k] for k in ("cell","phase","wrong","peer_failures")} for v in focus],
                          "previous_conditions":[{k:v[k] for k in ("focus","fixed_vs_winner","regressed_vs_winner")}
                                                 for v in previous.get("arms",[])]}
    return materials


def eligible_review_question(text):
    """원래 실행 계약에 없는 외부 출처 또는 계획에 동적 식별자 값을 요구하는 과거 초안을 격리한다."""
    unsupported=r"리뷰어|공식\s*문서|외부\s*(?:기록|문서|검색|사이트)|플래그|계획에\s*(?:이미\s*)?(?:명시된|기재된|적힌|있는)\s*(?:실제\s*)?식별자"
    return isinstance(text,str) and not re.search(unsupported,text,re.I)


def direct_review(w):
    """이미 OSS가 검증한 동일 상태의 비교 관측과 점검 문장을 그대로 선별한다. 훈련 문구는 여기서 작성하지 않는다."""
    evidence={};guidance=[];withheld=[]
    for group in w["reviews"]:
        cycle=group["cycle"]
        patterns=sorted(group["observed_patterns"],key=lambda p:-p["count"])
        for i,p in enumerate(patterns,1):
            if p["count"]<=0:raise ValueError("Review observation lacks support")
            evidence[f"c{cycle}p{i}"]={"source_cycle":cycle,"review_sha256":group["review_sha256"],**p}
        for instruction in group["previous_review_instructions"]:
            for key,text in instruction.items():
                if key=="file_sha256":continue
                bound={"source_cycle":cycle,"file_sha256":instruction["file_sha256"],"field":key,"text":text}
                (guidance if eligible_review_question(text) else withheld).append(bound)
    if not evidence:raise ValueError("No verified OSS observation for the selected error")
    return {"type":w["failure"],"target_frequency":{"wrong":w["anchor_errors"],"all_wrong":w["anchor_error_total"]},
            "observed_errors":evidence,"previous_review_questions":guidance,"execution_contract":CONTRACT},withheld


def lessons_for(cycle,spec,create=False):
    path=revision(cycle)/LESSONS;sources=review_sources(cycle,spec);records={};lessons={}
    for topic,w in sources.items():
        lesson,excluded=direct_review(w)
        record={"material":w,"lesson":lesson,"withheld_prior_wording":excluded}
        records[topic]=record;lessons[topic]={**lesson,"review_lesson_sha256":data_digest(record)}
    bound={"protocol":PROTOCOL,"panel":spec["panel_sha256"],"topics":records}
    if create:freeze(path,bound)
    if read(path)!=bound:raise ValueError("Archived error reviews and writer input differ")
    return lessons


def writer_schema(plan,lesson):
    fields=prefix.schema(plan)["properties"]
    return obj({**fields,"review_evidence":{"type":"string","enum":list(lesson["observed_errors"])}})


def compile_reviewed(plan,lesson,raw):
    if not isinstance(raw,dict) or set(raw)!={"addition","remove","sources","review_evidence"} or raw["review_evidence"] not in lesson["observed_errors"]:
        raise ValueError("sources: 사용한 원래 오류 관측 번호를 review_evidence로 선택하세요")
    return prefix.compile_proposal(plan,{k:v for k,v in raw.items() if k!="review_evidence"})


def cited_lesson(lesson,raw):
    key=raw["review_evidence"]
    return {"type":lesson["type"],"selected_observation":lesson["observed_errors"][key],
            "observation_id":key,"execution_contract":lesson["execution_contract"]}


def audit_wire(plan, lesson, ops, refs):
    old=plan["sources"][plan["planned_requirement"]]["text"]
    return {"public_at_first_plan":plan,"review":lesson,"original":old,"edited":edited_text(old,ops),
            "changed_phrases":[op["text"].strip() for op in ops],"cited_sources":refs}


def audit_schema(plan):
    return obj({"reason":STR,"quote":STR,"source":{"type":"string","enum":list(plan["sources"])},
                **{k:{"type":"string","enum":list(RATINGS[k])} for k in CHECKS}})


def saved_audit_input(plan,lesson,ops,refs):
    """인용문을 다시 출력하는 대신 심사자가 선택한 번호를 실제 초안 구절과 연결한다."""
    wire=audit_wire(plan,lesson,ops,refs)
    wire["quote_options"]={f"e{i}":text for i,text in enumerate(wire["changed_phrases"],1)}
    return wire


def saved_audit_schema(wire):
    return obj({"reason":STR,"quote_id":{"type":"string","enum":list(wire["quote_options"])},
                "source":{"type":"string","enum":list(wire["cited_sources"])},
                **{k:{"type":"string","enum":list(RATINGS[k])} for k in CHECKS}})


def resolve_saved_audit(raw,wire):
    if (not isinstance(raw,dict) or set(raw)!=set(CHECKS)|{"source","reason","quote_id"}
            or not isinstance(raw["quote_id"],str) or raw["quote_id"] not in wire["quote_options"]
            or raw["source"] not in wire["cited_sources"]):
        raise ValueError("quote_id는 quote_options 번호, source는 cited_sources 번호를 선택하세요")
    verdict={k:v for k,v in raw.items() if k!="quote_id"}
    verdict["quote"]=wire["quote_options"][raw["quote_id"]]
    read_audit(verdict,wire)
    return verdict


def read_audit(v,wire):
    if (set(v)!=set(CHECKS)|{"source","reason","quote"} or any(v[k] not in RATINGS[k] for k in CHECKS)
            or not isinstance(v["quote"],str) or not v["quote"].strip() or not any(v["quote"].strip() in t for t in wire["changed_phrases"])
            or v["source"] not in wire["public_at_first_plan"]["sources"] or not isinstance(v["reason"],str) or not v["reason"].strip()):
        raise ValueError("네 판정과 공개 출처, 실제 changed_phrases에서 한 구절을 복사한 quote와 짧은 근거를 제출하세요")
    failure=next((k for k in CHECKS if v[k]==RATINGS[k][1]),None)
    if not failure and wire["cited_sources"] and v["source"] not in wire["cited_sources"]:
        raise ValueError("승인하는 판단의 source는 cited_sources의 공개 근거 중에서 고르세요")
    return failure


def audit(plan,lesson,ops,refs,salt):
    wire=audit_wire(plan,lesson,ops,refs)
    return ask(JUDGE,wire,"review_plan_prefix",lambda v:read_audit(v,wire),salt,1200,output_schema=audit_schema(plan))


def old_drafts(cycle,items,choices,lessons,db):
    if cycle!=2:return
    path=revision(cycle)/OLD_AUDIT
    old={key:json.loads(v) for key,v in db.execute("SELECT id,payload FROM units WHERE kind='cot-quota-approved-v2'")}
    if not old:return
    checked={key:json.loads(v) for key,v in db.execute("SELECT id,payload FROM units WHERE kind='prefix-cot-old-audit-v4'")}
    by_id={v["id"]:v for v in items}
    def inspect(key):
        draft=old[key];case=choices[key];plan=prefix.plan_prefix(by_id[key]["row"],case);ops=draft["edits"]
        base={"old_sha256":data_digest(draft),"training_eligible":False,"reason":"full_trajectory_author"}
        try:
            for op in ops:
                if op["op"]=="add":prefix.plan_language(op["text"])
        except ValueError:return {**base,"prefix_verdict":"temporal_failure"}
        lesson=lessons[case["topic"]];wire=audit_wire(plan,lesson,ops,[])
        try:v,proof=audit(plan,lesson,ops,[],[key,"old",data_digest(ops)])
        except Rejected:return {**base,"prefix_verdict":"unresolved"}
        check_receipt(proof,JUDGE,wire,v,audit_schema(plan))
        return {**base,"prefix_verdict":read_audit(v,wire) or "supported_by_prefix","judgment":v,"receipt":proof}
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending={pool.submit(inspect,k):k for k in old if k not in checked}
        for task in as_completed(pending):
            k=pending[task];checked[k]=task.result();put(db,"prefix-cot-old-audit-v4",k,checked[k])
    if set(checked)!=set(old) or any(v["old_sha256"]!=data_digest(old[k]) or v["training_eligible"] for k,v in checked.items()):
        raise ValueError("Inconsistent historical draft audit")
    if not path.exists():archive(path,({"id":k,**checked[k]} for k in sorted(checked)))
    if stream(path)!=[{"id":k,**checked[k]} for k in sorted(checked)]:raise ValueError("Changed historical review")


def saved_unit(db,kind,key):
    result=db.execute("SELECT payload FROM units WHERE kind=? AND id=?",(kind,key)).fetchone()
    return json.loads(result[0]) if result else None


def draft_context(item,case,lesson,attempt,repair):
    return {"id":item["id"],"source_sha256":item["source_sha256"],"topic":case["topic"],"target":case["target"],
            "lesson_sha256":lesson["review_lesson_sha256"],"attempt":attempt,"repair":repair}


def valid_choices(out,expected):
    if not isinstance(out,dict) or set(out)!=set(expected) or any(x not in ("a","b","conflict") for x in out.values()):
        raise ValueError("세 문제의 선택을 각각 a, b, conflict로 제출하세요")


def writer_input(item,case,lesson,plan,repair):
    """동일 문항에서 확인된 반려만 다음 초안에 연결한다. 행동 검사에서 본 실제 값과 정답은 전달하지 않는다."""
    if repair is None or isinstance(repair,str):
        if repair is not None and repair not in REPAIR.values():raise ValueError("Unknown repair instruction")
        return prefix.writer_wire(plan,lesson,repair)
    if set(repair)!={"protocol","stage","output","decision","receipt"} or repair["protocol"]!=RECOVERY_FLOW:
        raise ValueError("Unknown content recovery evidence")
    previous=repair["output"];ops=compile_reviewed(plan,lesson,previous);decision=repair["decision"]
    goal=plan["sources"][plan["planned_requirement"]]["text"]
    feedback={"previous_goal":edited_text(goal,ops),"instruction":RECOVERY_GUIDE}
    if repair["stage"]=="audit":
        wire=saved_audit_input(plan,cited_lesson(lesson,previous),ops,previous["sources"])
        verdict=resolve_saved_audit(decision,wire)
        if not read_audit(verdict,wire):raise ValueError("A passing judgment cannot trigger a rewrite")
        check_receipt(repair["receipt"],SAVED_JUDGE,wire,decision,saved_audit_schema(wire))
        feedback.update(reviewed_phrase=verdict["quote"],public_source=verdict["source"],reason=verdict["reason"],
                        failed_checks=[REPAIR[k] for k in CHECKS if verdict[k]==RATINGS[k][1]])
    elif repair["stage"]=="probe":
        wire,expected,_=prefix.probe(item["row"],case,ops)
        valid_choices(decision,expected)
        if decision==expected:raise ValueError("A passing behavior check cannot trigger a rewrite")
        check_receipt(repair["receipt"],PROBE,wire,decision,PROBE_SCHEMA)
        feedback.update(failed_checks=[REPAIR["behavior"]])
    else:
        raise ValueError("Unexpected review stage")
    return prefix.writer_wire(plan,lesson,feedback)


def content_repair(db,item,case,prior):
    """같은 목표·같은 학습행의 최근 유효한 부정 판정과 그 초안을 함께 불러온다."""
    for attempt,event in reversed(list(enumerate(prior,1))):
        stage={"content_audit":"audit","content_probe":"probe"}.get(event.get("origin"))
        if stage is None:continue
        key=json.dumps([item["id"],attempt],separators=(",",":"))
        draft=saved_unit(db,DRAFT,key)
        if draft is None or data_digest(draft)!=event["draft_sha256"] or draft["source_sha256"]!=item["source_sha256"]:
            raise ValueError("Prior failure does not match its saved author draft")
        if draft["target"]!=case["target"]:continue
        judged=saved_unit(db,STAGE[stage],key)
        if judged is None or judged["draft_sha256"]!=event["draft_sha256"]:
            raise ValueError("Prior failure does not match its saved review")
        return {"protocol":RECOVERY_FLOW,"stage":stage,"output":draft["output"],
                "decision":judged["output"],"receipt":judged["receipt"]}
    return None


def saved_review(db,key,stage,draft_hash,system,wire,name,validate,salt,budget,schema):
    """서식 오류·일시 통신 장애는 같은 초안의 같은 심사만 다시 요청한다. 유효한 부정 판정도 기록한다."""
    result=saved_unit(db,STAGE[stage],key)
    fresh=result is None
    if fresh:
        group=RECHECK+stage+"-"
        prior=db.execute("SELECT count(*) FROM units WHERE id=? AND kind LIKE ?",(key,group+"%")).fetchone()[0]
        try:
            answer,receipt=ask(system,wire,name,validate,salt+[stage,prior],budget,output_schema=schema)
        except (Rejected,URLError,TimeoutError,ConnectionError) as exc:
            if isinstance(exc,HTTPError) and exc.code not in (408,425,429) and not 500<=exc.code<600:
                raise
            cause="format" if isinstance(exc,Rejected) else "transport"
            issue={"draft_sha256":draft_hash,"stage":stage,"cause":cause,"detail":str(exc)[:1000]}
            put(db,group+f"{prior+1:05d}",key,issue)
            return {"review_pending":stage,"batches":prior+1,"cause":cause}
        result={"draft_sha256":draft_hash,"output":answer,"receipt":receipt,"recheck_batches":prior}
    if result["draft_sha256"]!=draft_hash:raise ValueError("A saved review belongs to another draft")
    validate(result["output"])
    check_receipt(result["receipt"],system,wire,result["output"],schema)
    if fresh:put(db,STAGE[stage],key,result)
    return result


def produce(item,case,lesson,attempt,repair,db):
    row=item["row"];plan=prefix.plan_prefix(row,case);wire=writer_input(item,case,lesson,plan,repair)
    schema=writer_schema(plan,lesson);salt=[item["id"],case["target"]["requirement"],attempt,lesson["review_lesson_sha256"]]
    key=json.dumps([item["id"],attempt],separators=(",",":"))
    context=draft_context(item,case,lesson,attempt,repair)
    def validate(v):
        ops=compile_reviewed(plan,lesson,v)
        if isinstance(repair,dict) and ops==compile_reviewed(plan,lesson,repair["output"]):
            raise ValueError("직전 내용 심사에서 반려한 구절과 동일합니다. 지적된 판단을 고치세요")
        try:cot_text.check_variants(item,case,ops)
        except (ValueError,KeyError,IndexError,TypeError):
            raise ValueError("sources: 원 요청의 수치·순위·의존관계와 기존 도구 행동을 보존하세요") from None
    draft=saved_unit(db,DRAFT,key)
    fresh=draft is None
    if fresh:
        try:
            raw,author=ask(WRITE,wire,"write_reviewed_plan",validate,salt,950,output_schema=schema)
        except Rejected as exc:
            errors=str(exc)
            signal="temporal" if "temporal:" in errors else "grounded" if "sources:" in errors or "식별자" in errors else "format"
            return {"retry":signal,"origin":"writer","detail":errors[:1200]}
        draft={**context,"output":raw,"author":author}
    if any(draft[k]!=v for k,v in context.items()):raise ValueError("Saved draft has a different source, target or attempt")
    raw=draft["output"];author=draft["author"];draft_hash=data_digest(draft)
    validate(raw);check_receipt(author,WRITE,wire,raw,schema)
    if fresh:put(db,DRAFT,key,draft)
    ops=compile_reviewed(plan,lesson,raw);refs=raw["sources"];tag=salt+[data_digest(raw)]
    specific=cited_lesson(lesson,raw)
    audit_input=saved_audit_input(plan,specific,ops,refs)
    audit_result=saved_review(db,key,"audit",draft_hash,SAVED_JUDGE,audit_input,"review_plan_prefix",
                              lambda v:resolve_saved_audit(v,audit_input),tag,1200,saved_audit_schema(audit_input))
    if "review_pending" in audit_result:return audit_result
    v=resolve_saved_audit(audit_result["output"],audit_input);judge=audit_result["receipt"];reason=read_audit(v,audit_input)
    if reason:return {"retry":reason,"origin":"content_audit","draft_sha256":draft_hash,"detail":v["reason"],"review":judge}
    probe,expected,index=prefix.probe(row,case,ops)
    behavior=saved_review(db,key,"probe",draft_hash,PROBE,probe,"check_next_decision",
                          lambda out:valid_choices(out,expected),tag,1000,PROBE_SCHEMA)
    if "review_pending" in behavior:return behavior
    answers=behavior["output"];probe_receipt=behavior["receipt"]
    if answers!=expected:
        return {"retry":"behavior","origin":"content_probe","draft_sha256":draft_hash,"detail":"action mismatch","answers":answers,"receipt":probe_receipt}
    return {"status":"approved",**context,"review_workflow":REVIEW_FLOW,"draft_sha256":draft_hash,
            "judge_output":audit_result["output"],"review_only_rechecks":{"audit":audit_result["recheck_batches"],"probe":behavior["recheck_batches"]},
            "output":raw,"edits":ops,"author":author,"judge":judge,"verdict":v,"probe":probe_receipt,"choices":answers,
            "cited_public_sources":{k:plan["sources"][k] for k in refs},"first_plan_index":plan["first_plan_message"],
            "supervised_decision_index":index,"later_prefix_sha256":probe["checks"]["actual"]["state"]["prefix_sha256"],
            "decision_evidence_sha256":data_digest(probe["checks"]["actual"]["state"]["facts"])}


def verify_case(item,base,lesson,record):
    if (record["source_sha256"]!=data_digest(item["row"]) or record["id"]!=item["id"] or record["topic"]!=base["topic"]
            or record["status"]!="approved" or record["lesson_sha256"]!=lesson["review_lesson_sha256"]
            or record["target"] not in prefix.decision_choices(item["row"],base)):
        raise ValueError("Edited judgment does not come from the selected training case and error review")
    case={**base,"target":record["target"]};row=item["row"];plan=prefix.plan_prefix(row,case)
    raw=record["output"];repair=record["repair"]
    ops=compile_reviewed(plan,lesson,raw);refs=raw["sources"]
    check_receipt(record["author"],WRITE,writer_input(item,case,lesson,plan,repair),raw,writer_schema(plan,lesson))
    if isinstance(repair,dict) and ops==compile_reviewed(plan,lesson,repair["output"]):
        raise ValueError("Rejected text was accepted without a revision")
    wire=audit_wire(plan,cited_lesson(lesson,raw),ops,refs);v=record["verdict"]
    flow=record.get("review_workflow")
    if flow not in (None,REVIEW_FLOW):raise ValueError("Unknown review workflow")
    if flow==REVIEW_FLOW:
        context=draft_context(item,case,lesson,record["attempt"],repair)
        if record["draft_sha256"]!=data_digest({**context,"output":raw,"author":record["author"]}):
            raise ValueError("The approved text does not match the saved writer draft")
        wire=saved_audit_input(plan,cited_lesson(lesson,raw),ops,refs)
        if resolve_saved_audit(record["judge_output"],wire)!=v:raise ValueError("Review points to another edit")
        check_receipt(record["judge"],SAVED_JUDGE,wire,record["judge_output"],saved_audit_schema(wire))
    else:
        check_receipt(record["judge"],JUDGE,wire,v,audit_schema(plan))
    test,expected,index=prefix.probe(row,case,ops)
    check_receipt(record["probe"],PROBE,test,record["choices"],PROBE_SCHEMA)
    if (read_audit(v,wire) or record["choices"]!=expected or ops!=record["edits"] or not ops
            or record["cited_public_sources"]!={k:plan["sources"][k] for k in refs}
            or record["first_plan_index"]!=plan["first_plan_message"] or record["supervised_decision_index"]!=index
            or record["later_prefix_sha256"]!=test["checks"]["actual"]["state"]["prefix_sha256"]
            or record["decision_evidence_sha256"]!=data_digest(test["checks"]["actual"]["state"]["facts"])
            or len({record[k]["response_id"] for k in ("author","judge","probe")})!=3):
        raise ValueError("Missing temporal grounding or wrong actual/counterfactual action")
    cot_text.check_variants(item,case,ops)
    return case


def legacy_review_failure(event):
    """이전 장부에서 확실하게 식별할 수 있는 심사 서식 실패만 골라낸다."""
    if "origin" in event:return False
    if event["retry"]=="behavior":return "answers" not in event
    return event["retry"]=="format" and any(t in event.get("detail","") for t in ("changed_phrases","cited_sources"))


def rewrite_count(history):
    return sum(not legacy_review_failure(v) for v in history)


def shared(cycle,spec,items):
    log=revision(cycle);dest=log/LEDGER;choices=cot_quota.checked_panel(spec,items)
    if dest.is_file():return {v["id"]:v for v in stream(dest)}
    by_id={v["id"]:v for v in items}
    with closing(units_db(cycle)) as db,teacher(log,max_model_len=65536):
        lessons=lessons_for(cycle,spec,True)
        approved={k:json.loads(v) for k,v in db.execute("SELECT id,payload FROM units WHERE kind=?",(APPROVED,))}
        history={k:[] for k in choices}
        for k,v in db.execute("SELECT id,payload FROM units WHERE kind LIKE ? ORDER BY kind,id",(RETRIES+"%",)):
            history[k].append(json.loads(v))
        for k,v in approved.items():verify_case(by_id[k],choices[k],lessons[choices[k]["topic"]],v)
        def work(k):
            item=by_id[k];base=choices[k];prior=history[k];opts=prefix.decision_choices(item["row"],base)
            target=opts[(rewrite_count(prior)//2)%len(opts)];case={**base,"target":target};lesson=lessons[case["topic"]]
            # 보통은 유형별 지침을 쓴다. 반복 반려된 문항에는 같은 목표의 검증된 교정 근거를 적용한다.
            last=next((event for event in reversed(prior) if not legacy_review_failure(event)),None)
            repair=REPAIR[last["retry"]] if last else None
            # 작업 스레드마다 별도 연결을 쓰고, 각 응답을 다음 모델 호출 전에 커밋한다.
            with closing(units_db(cycle)) as worker_db:
                if rewrite_count(prior)>=RECOVER_AFTER:
                    for option in [target,*(x for x in opts if x!=target)]:
                        candidate={**base,"target":option}
                        feedback=content_repair(worker_db,item,candidate,prior)
                        if feedback:
                            case,repair=candidate,feedback
                            break
                result=produce(item,case,lesson,len(prior)+1,repair,worker_db)
            if result.get("status")=="approved":verify_case(item,base,lesson,result)
            return result
        resume_after={}
        while len(approved)<TARGET:
            eligible=[k for k in choices if k not in approved]
            if not eligible:raise ValueError("The panel does not contain the required number of unique originals")
            now=time.monotonic()
            ready=[k for k in eligible if resume_after.get(k,0)<=now]
            if not ready:
                time.sleep(min(60,min(resume_after[k] for k in eligible)-now))
                continue
            with ThreadPoolExecutor(max_workers=4) as pool:
                jobs={pool.submit(work,k):k for k in ready}
                for job in as_completed(jobs):
                    k=jobs[job];v=job.result()
                    if "review_pending" in v:
                        resume_after[k]=time.monotonic()+min(60,2**min(v["batches"],6))
                    elif "retry" in v:
                        history[k].append(v);put(db,RETRIES+f"{len(history[k]):02d}",k,v)
                        # 어려운 사례의 재시도를 분산해 다른 문항을 먼저 처리한다.
                        extra=rewrite_count(history[k])-RECOVER_AFTER
                        if extra>0:resume_after[k]=time.monotonic()+min(60,2**min(extra,6))
                    else:
                        put(db,APPROVED,k,v);approved[k]=v
        old_drafts(cycle,items,choices,lessons,db)
        archive(dest,(approved[k] for k in choices))
    return approved


def prompt_record(cycle,spec,slot,checkpointed=True,recovery=True):
    return {"authoring_protocol":STRUCTURE,"quota_protocol":cot_quota.PROTOCOL,"prefix_protocol":PROTOCOL,
            "slot":slot,"condition":ARMS[slot],"panel_sha256":spec["panel_sha256"],"profile_sha256":spec["profile_sha256"],
            "review_lessons_sha256":digest(revision(cycle)/LESSONS),"editor":WRITE,"prefix_judge":JUDGE,
            **({"review_workflow":REVIEW_FLOW,"saved_draft_judge":SAVED_JUDGE} if checkpointed else {}),
            **({"content_recovery":{"protocol":RECOVERY_FLOW,"after":RECOVER_AFTER,"instruction":RECOVERY_GUIDE}} if recovery else {}),
            "decision_probe":PROBE,"review_source":"verified OSS contrasts and accepted archived guidance","required_unique_approved":TARGET}


def require_training_audit(audit):
    quantities=("all_edits_approved","actual_changed","changed_in_fit","prior_review_bound","prefix_audits",
                "actual_decisions_checked","verified_plan_training_labels","verified_target_training_labels")
    if (audit.get("prefix_protocol")!=PROTOCOL or any(audit.get(k)!=TARGET for k in quantities)
            or audit.get("boundary_checks")!=2*TARGET or audit.get("evaluation_rows_used_for_training")!=0):
        raise ValueError("Each fitted edit needs review lineage, timing, actual and opposite decisions, and supervised labels")


def generate(cycle,parent,version,slot):
    # 시작·완료한 v4 장부는 그 작성 지시로 재현한다. 새 장부는 단일 리뷰 편집 경로로 연다.
    import review_patch
    if review_patch.new_authoring(revision(cycle)):
        return review_patch.generate(cycle,parent,version,slot)
    spec=panel(cycle);log=revision(cycle);items=stream(log/"full-qa-sources.jsonl.gz")
    if spec["parent"]!=parent:raise ValueError("Changed parent cohort")
    records=shared(cycle,spec,items);choices=cot_quota.checked_panel(spec,items)
    prompt=log/f"prompt-{slot}.json"
    old_prompt=read(prompt) if prompt.exists() else None
    freeze(prompt,prompt_record(cycle,spec,slot,old_prompt is None or "review_workflow" in old_prompt,
                               old_prompt is None or "content_recovery" in old_prompt))
    target=log/(version+"-ledger.jsonl.gz")
    if not target.is_file():
        output=[]
        for item in items:
            k=item["id"];v=records[k];choice={**choices[k],"target":v["target"]};ops=operations_for(v["edits"],slot)
            output.append({"id":k,"source_sha256":item["source_sha256"],"decision_target":v["target"],"ops":ops,
                           "result_digest":data_digest(apply(item["row"],choice,ops))})
        archive(target,output)
    return verify(log,version,slot)


def verify(log,version,slot):
    import review_patch
    if read(log/f"prompt-{slot}.json").get("editing_protocol")==review_patch.VERSION:
        return review_patch.verify(log,version,slot)
    cycle=int(version[1:3]);spec=panel(cycle);f=log/"full-qa-sources.jsonl.gz";items=stream(f);choices=cot_quota.checked_panel(spec,items)
    prompt=log/f"prompt-{slot}.json";target=log/(version+"-ledger.jsonl.gz");approved=stream(log/LEDGER);arms=stream(target)
    stored=read(prompt)
    if (stored!=prompt_record(cycle,spec,slot,"review_workflow" in stored,"content_recovery" in stored) or [v["id"] for v in arms]!=list(choices) or
            [v["id"] for v in approved]!=list(choices) or digest(f)!=read(log/"scenarios.json")["archived_sources_sha256"]):
        raise ValueError("Review inputs or training rows changed")
    lessons=lessons_for(cycle,spec);ops_count=Counter();topics={};changed=0
    for item,record,arm in zip(items,approved,arms,strict=True):
        base=choices[item["id"]];case=verify_case(item,base,lessons[base["topic"]],record)
        ops=operations_for(record["edits"],slot);updated=apply(item["row"],case,ops)
        if (arm["ops"]!=ops or arm["decision_target"]!=case["target"] or arm["source_sha256"]!=item["source_sha256"]
                or arm["result_digest"]!=data_digest(updated)):raise ValueError("Uncertified edit reached the training input")
        changed+=bool(ops);ops_count.update(x["op"] for x in ops)
        topics.setdefault(base["topic"],Counter()).update(selected=1,changed=int(bool(ops)),withheld=0)
    return dict(authoring_protocol=STRUCTURE,quota_protocol=cot_quota.PROTOCOL,prefix_protocol=PROTOCOL,condition=ARMS[slot],
                all_edits_approved=len(approved),selected_originals=len(items),actual_changed=changed,operations=dict(ops_count),
                dispositions={"approved":len(approved)},by_topic=topics,verified_unchanged_trajectories=len(items),
                prior_review_bound=len(items),prefix_audits=len(items),actual_decisions_checked=len(items),boundary_checks=2*len(items),
                review_lessons_sha256=digest(log/LESSONS),approved_ledger_sha256=digest(log/LEDGER),
                source_ledger_sha256=digest(f),panel_sha256=spec["panel_sha256"],profile_sha256=spec["profile_sha256"],
                generator_sha256=digest(prompt),ledger_sha256=digest(target))
