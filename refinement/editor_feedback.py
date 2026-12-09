"""OSS가 검토 의견을 직접 작성하고 재생성·재심사를 수행한다. 사람이 문항을 승인하는 경로는 없다."""
from curriculum import STR, obj
from qa_regenerate import bind_receipt
from shared import data_digest, digest, freeze, read

CHECKS=("natural","grounded","within_plan","keeps_request","fits_failure")
AUDIT="""당신은 MCP 학습용 계획을 심사하는 한국어 편집자다. 원 질문, 원래 실행 기록, 편집 대상으로 지정된 목표와 네 가지 문구를 읽는다.
원본과 비교해 삽입·삭제로 달라진 부분만 심사한다. 각 변형이 독립적으로 자연스러운지(특히 앞뒤 어절과 조사), 첫 계획에서 알 수 있는 근거에 맞는지,
원래 예정된 호출·출력 계약 안에 있는지, 조건과 독립 분기를 유지하는지, 관측된 오류에 맞는 판단인지 판정한다.
모델이 실제로 출력하는 것은 계획·상태·도구 호출이다. 편집으로 새 조회나 사용자에게 별도 서술 답변을 보내는 절차가 생기면 within_plan은 false다.
원본이 이미 충분해 그대로인 경우는 그 근거를 쓰면 된다. 인용 구절은 원본 또는 검토할 목표 중 한 곳에서 정확히 가져온다.
각 항목을 참·거짓으로 제출한다. 하나라도 거짓이면 revise로 판정하고 원문을 보며 작성자가 무엇을 다시 고칠지 feedback에 구체적으로 쓴다."""
DIAGNOSE="""당신은 원본 학습 문구를 직접 쓰지 않는 오류 리뷰어다. 실제 실패 유형, 익명화한 후속 행동, 거절된 작성 기준과 그 심사 의견을 읽는다.
이전 OSS가 검증한 근거 질문이 있으면 현재 관측과 대조한다. 무엇을 구분하지 못했는지, 실행자가 이미 볼 수 있는 두 근거가 무엇인지,
새 작성자가 어떤 관계를 설명하고 어떤 반대 상황에서 유지해야 할지 한국어로 쓴다. 특정 문항·도구·식별자나 새 조회 명령을 만들지 않는다."""
REAUTHOR="""당신은 MCP 학습자료의 생성 기준 작성자다. 이번 오류에 대해 리뷰어가 지적한 실제 두 근거를 각기 이름 붙이고 그 관계를 판단하는 한국어 질문을 쓴다.
add_when은 두 근거 사이에서 누락된 확인, delete_when은 원래 근거가 있는데 중복된 확인, preserve는 기존 판단을 지킬 구체적인 반대 조건을 한 문장씩 묻는다.
원시 데이터에 나타나지 않은 조회나 대체 자료는 만들지 않는다. 각 문장을 물음표로 끝낸다."""
REPAIR_NOTE="""다른 작성자가 낸 학습 문구가 검증을 통과하지 못했다. 원 질문과 전체 답안, 지적된 이유를 읽고 다음 작성자에게 수정을 요청한다.
evidence에는 원 질문 또는 대상 목표에 실제로 있는 짧은 구절, feedback에는 바뀌어야 할 판단과 보존할 원래 호출을 쓴다.
이미 충분하면 그대로 유지할 조건을 설명한다. 시험 문항과 별도 조회는 사용하지 않는다."""
SCHEMAS={
    "audit_training_edit":obj({**{k:{"type":"boolean"} for k in CHECKS},
        "verdict":{"type":"string","enum":["accept","revise"]},"quote":STR,"feedback":STR}),
    "diagnose_rejected_method":obj({k:STR for k in ("gap","observable_evidence","rewrite_direction","boundary")}),
    "diagnose_training_edit":obj({"evidence":STR,"feedback":STR})}


def previous_method(cycle,topic):
    from decision_review import revision
    for prior in reversed(range(1,cycle)):
        path=revision(prior)/"review-methods.json"
        if not path.is_file():continue
        record=read(path).get("topics",{}).get(topic)
        if not record:continue
        last=record["judgments"][-1]
        if last["verdict"]=="accept" and last["probe"]["passed"] and last["result"]==record["result"]:
            return {"method":record["result"]["method"],"boundary":record["result"]["boundary"],
                    "prior_record_sha256":digest(path),"author_response_id":record["receipt"]["response_id"]}
    return None


def reconsider_rule(cycle,topic,log,first,failed,certify,probes,create):
    """두 기준이 반려되면 그 이유를 다른 OSS 호출이 진단한다. 새 작성자가 이 진단을 입력으로 받는다."""
    from local_cot import ask
    from step_curriculum import Rejected
    path=log/f"structure-reconsidered-{topic}.json"
    if not create and not path.exists():return None
    inputs={"observed_review":first,"failed_rule_feedback":failed["feedback"],"earlier_oss_evidence":previous_method(cycle,topic)}
    def valid(v):
        if set(v)!={"gap","observable_evidence","rewrite_direction","boundary"} or not all(isinstance(s,str) and s.strip() for s in v.values()):
            raise ValueError("관측 근거, 반대 조건, 재작성 의견을 각각 작성하세요")
    if not path.is_file():
        diagnosis=None;proof=None
        try:
            diagnosis,proof=ask(DIAGNOSE,inputs,"diagnose_rejected_method",valid,[cycle,topic,"diagnose"])
            wire={"error_profile":first,"oss_review":diagnosis,"prior_evidence":inputs["earlier_oss_evidence"]}
            rule,receipt=ask(REAUTHOR,wire,"learn_local_edit_rule",certify,[cycle,topic,"reviewed-rule"])
        except Rejected as exc:
            freeze(path,{"inputs":inputs,"diagnosis":diagnosis,"diagnosis_receipt":proof,"rule":None,"feedback":str(exc)})
        else:freeze(path,{"inputs":inputs,"diagnosis":diagnosis,"diagnosis_receipt":proof,"rule":rule,"receipt":receipt,"probe":probes[-1]})
    saved=read(path)
    if saved["inputs"]!=inputs:raise ValueError("Rule critique input changed")
    if saved.get("diagnosis") is not None:
        valid(saved["diagnosis"]);bind_receipt(saved["diagnosis_receipt"],DIAGNOSE,inputs,saved["diagnosis"])
    if saved["rule"] is None:
        if not saved.get("feedback"):raise ValueError("Unrecorded rule rejection")
        return None
    wire={"error_profile":first,"oss_review":saved["diagnosis"],"prior_evidence":inputs["earlier_oss_evidence"]}
    return saved,wire,REAUTHOR


def audit_material(item,spec,rule,record):
    from local_cot import judge_material,material_for
    view=judge_material(item["row"],spec,material_for(item,spec),record["proposal"],rule)
    # 심사자는 작성자 자기 설명, 이전 심사 판정, 모델명을 보지 않는다.
    view.pop("proposal");view.pop("rule")
    view["observed_failure"]=material_for(item,spec)["failure"]
    return view


PLAN_AUDIT="""독립 검수 대상은 MCP 에이전트의 내부 계획 plan[].goal에 들어가는 한국어 판단 설명이다. 원본과 변경본을 나란히 읽고 달라진 곳만 심사한다.
natural은 문장이 읽히는지, grounded는 판단이 질문 또는 계획의 실제 선행 결과에서 확인 가능한지, keeps_request는 원래 대상·필터·순위·잔여 분기·완료 조건이 유지되는지, fits_failure는 해당 실패를 구별하는 근거인지 본다. 어느 문항에도 통하는 구호나 단순 반복은 반려한다.
within_plan은 편집을 그대로 따를 때 예정에 없던 조회·사용자에게 새로 보내는 산출물·다른 행동이 필요한지 검사한다. 기존 반환에서 무엇을 확인할지 또는 왜 한 분기가 남아 있는지를 목표란에 설명하는 문장은 올바른 편집이다. 이 문장이 추가된 사실만으로 별도의 최종 답변이나 도구 호출이 생기지는 않는다. 기존 자료를 보면 가능할 판단을 새 절차로 오인하지 않는다.
문장에 실제로 새로운 행동이 명시되거나 필수 행동이 사라질 때 within_plan을 거짓으로 둔다. 예정된 결과에 대한 조건과 미래 결과를 이미 안다는 단정을 구별한다. 원본·무변경 조건은 대조용이다. 새 문구가 원래 없던 사실을 주장하거나 명백한 중복이면 근거를 들어 반려한다.
quote에는 goals 중 한 구절을 그대로 인용한다. feedback에는 판단 이유나 고칠 곳을 한국어 한두 문장으로 쓴다. 다섯 기준을 모두 만족하면 accept다."""


def audit_system(text_mode,rule):
    import cot_text
    if text_mode and rule.get("quota_review",{}).get("scope")==cot_text.PLAN_SCOPE:
        return PLAN_AUDIT
    return AUDIT+(cot_text.AUDIT_SUFFIX if text_mode else "")


def check_audit(v,wire):
    if (set(v)!=set(CHECKS)|{"verdict","quote","feedback"} or any(type(v[k]) is not bool for k in CHECKS)
            or v["verdict"]!=("accept" if all(v[k] for k in CHECKS) else "revise")):
        raise ValueError("각 기준의 참·거짓과 그에 맞는 최종 판정을 제출하세요")
    if not isinstance(v["feedback"],str) or not v["feedback"].strip():raise ValueError("판정 또는 수정 근거가 필요합니다")
    if not isinstance(v["quote"],str) or len(v["quote"].strip())<2 or not any(v["quote"] in g for g in wire["goals"].values()):
        raise ValueError("심사 대상 목표에서 정확한 구절을 고르세요")


def audited_candidate(item,spec,rule,record,attempt):
    from local_cot import ask as tool_request,material_for
    import cot_text
    from shared import question_text
    from step_curriculum import Rejected
    text_mode=record.get("writer")==cot_text.PROTOCOL
    def submit(system,wire,name,check,salt):
        if text_mode:
            return cot_text.ask(system,wire,name,check,salt,2200,output_schema=SCHEMAS[name])
        return tool_request(system,wire,name,check,salt)
    if record["status"]=="withheld":
        reason=record["feedback"]
        if attempt:return None,{"origin":"generation_validation","feedback":reason}
        wire={**material_for(item,spec),"rejected_for":reason}
        def valid(v):
            if (set(v)!={"feedback","evidence"} or not all(isinstance(x,str) and x.strip() for x in v.values()) or
                    not any(v["evidence"] in t for t in (wire["decision_focus"]["verbatim_goal"],question_text(item["row"])))):
                raise ValueError("질문 또는 지정 목표에서 인용한 근거와 구체적 수정 의견을 쓰세요")
        try:note,proof=submit(REPAIR_NOTE,wire,"diagnose_training_edit",valid,[item["id"],"draft-diagnosis"])
        except Rejected as exc:return None,{"origin":"generation_validation","feedback":reason,"critique_rejected":str(exc)}
        return None,{"origin":"oss_draft_reviewer","feedback":note["feedback"],"rejected_for":reason,
                     "review":{"verdict":note,"receipt":proof}}
    wire=audit_material(item,spec,rule,record)
    try:
        value,receipt=submit(audit_system(text_mode,rule),wire,"audit_training_edit",
                             lambda v:check_audit(v,wire),[item["id"],attempt,data_digest(record["proposal"])])
    except Rejected as exc:
        return None,{"origin":"audit_validation","feedback":str(exc),"draft":record["proposal"]}
    reviewed={"verdict":value,"receipt":receipt}
    if value["verdict"]=="accept":return {**record,"blind_audit":reviewed},None
    return None,{"origin":"oss_reviewer","feedback":value["feedback"],"quote":value["quote"],
                 "failed_checks":[k for k in CHECKS if not value[k]],"draft":record["proposal"],"review":reviewed}


def automatic_edit(item,spec,rule,first=None,writer=None):
    from local_cot import edit_one
    author=writer if writer is not None else edit_one
    if first is not None and first["source_sha256"]!=item["source_sha256"]:raise ValueError("Cached draft belongs to a different original")
    if rule is None:
        return {"source_sha256":item["source_sha256"],"status":"withheld","edits":[],
                "feedback":"OSS 기준 작성·반례 검수 소진","review_history":[]}
    history=[];record=first if first is not None else author(item,spec,rule,(0,""))
    for attempt in range(2):
        done,feedback=audited_candidate(item,spec,rule,record,attempt)
        if done:return {**done,"review_history":history}
        history.append(feedback)
        if attempt==0:
            record=author(item,spec,rule,(1,""),feedback=feedback)
    return {"source_sha256":item["source_sha256"],"status":"withheld","edits":[],
            "feedback":history[-1]["feedback"],"review_history":history}


def verify_final(item,spec,rule,record):
    """채택한 모든 문구의 최종 OSS 판정과 이전 반려 의견의 실제 전달을 검산한다."""
    history=record["review_history"]
    import cot_text
    system=audit_system(record.get("writer")==cot_text.PROTOCOL,rule)
    if len(history)>1 or record.get("editor_feedback")!=(history[0] if history else None):
        raise ValueError("Editor did not receive the recorded rejection")
    if history and history[0]["origin"]=="oss_draft_reviewer":
        from local_cot import material_for
        prior=history[0];review=prior["review"]
        bind_receipt(review["receipt"],REPAIR_NOTE,{**material_for(item,spec),"rejected_for":prior["rejected_for"]},review["verdict"])
        if review["verdict"]["feedback"]!=prior["feedback"]:raise ValueError("Changed OSS draft feedback")
    if history and history[0]["origin"]=="oss_reviewer":
        prior=history[0];proposal=prior["draft"];review=prior["review"]
        wire=audit_material(item,spec,rule,{"proposal":proposal});check_audit(review["verdict"],wire)
        bind_receipt(review["receipt"],system,wire,review["verdict"])
        if review["verdict"]["verdict"]!="revise" or review["verdict"]["feedback"]!=prior["feedback"]:
            raise ValueError("Unbound OSS instruction to revise")
    wire=audit_material(item,spec,rule,record);final=record["blind_audit"];check_audit(final["verdict"],wire)
    bind_receipt(final["receipt"],system,wire,final["verdict"])
    if final["verdict"]["verdict"]!="accept":raise ValueError("Missing final OSS approval")
