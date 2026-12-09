"""Review the current edit against public evidence and deliver a verifiable correction to its writer."""
import re
from collections import Counter

from curriculum import obj
from decision_prefix import plan_language
from shared import data_digest

PROTOCOL = "public_evidence_repair_v1"
ISSUES = {"wrong_goal":"scope", "changed_action":"faithful", "ungrounded":"grounded", "missing_rule":"scope"}
REVIEW = """지금 제출된 edited_goal을 원 질문·지정 목표·공개 도구 계약과 대조한다. 판정 대상은 수정 전 원문의 결함이 아니라 지금 문장이다.
supported는 현재 목표와 보완 문장이 요청·호출 의미를 보존하고 리뷰의 판단 차이를 설명한다는 뜻이다. 이때 repair는 빈 문자열이다.
짧은 목표에 생략되어도 원 질문에 명시된 기간과 대상, 공개된 선행 결과의 필드에서 후속 인수로 이어지는 관계를 올바르게 보완했으면 supported다. 선택 인수도 사용자가 지정한 조건이면 보존한다.
keep은 현재 문구가 이미 충분하거나 이 질문에서 해당 개선을 뒷받침할 근거가 없으면 supported다. 구체적 근거가 있고 판단이 빠졌으면 missing_rule이다.
원 질문 전체는 범위 확인용이다. 현재 목표는 그중 도구 하나를 수행하는 단계다. 다른 목표의 산출물을 이 목표에 포함할 의무가 없다.
고칠 때에는 현재 목표와 무관한 판단(wrong_goal), 원래 기간·대상·인수·산출물 변경(changed_action), 미래 반환을 단정하거나 출처 없음(ungrounded), 조건 또는 행동의 구별 누락(missing_rule) 중 실제 결함 하나를 고른다. 기간 차이를 주장하면 그 범위를 지정한 사용자 구절을 인용한다.
source는 public_sources의 키, source_quote는 해당 값에서 그대로 복사한 짧은 구절, draft_quote는 edited_goal에서 그대로 복사한 구절이다. 삭제를 승인할 때는 삭제한 의미를 보존하는 남은 구절을 인용한다.
반려의 repair에는 해당 구절에서 어느 조건·출처·행동 관계를 어떻게 고칠지 한국어 한 문장으로 쓴다. 원 질문에 올바른 관계가 명시되면 잘못된 부분을 그 관계에 맞게 고치게 한다. 원문 전체로 되돌리라는 말로 교정을 대신하지 않는다. 심사 해설·영어 설명·완성 답안·실행 결과 값을 쓰지 않는다."""
CHECK_MEANING = {
    "actual":"이 목표가 실행될 조건에서 요청한 대상과 다음 행동을 구별할 근거가 부족했다.",
    "opposite":"조건이 달라진 상황에서도 같은 행동으로 읽혔다. 적용 조건과 중단 또는 다른 행동의 조건을 구별한다.",
    "clause":"추가한 구절만으로 리뷰의 올바른 판단과 잘못된 판단을 구별하지 못했다.",
    "wrong_requirement":"이 구절이 다른 목표의 설명으로 읽혔다. 선택된 목표가 수행할 조회에 직접 연결한다.",
}


def public_names(contracts):
    """Permit field and tool names in the published contracts, never runtime values or example numbers."""
    names=set()
    for spec in (contracts["target"], *contracts["parents"].values()):
        names.update([spec["name"], *spec["inputs"]])
        _, marker, outputs = spec["description"].partition("출력 계약:")
        if marker:
            names.update(re.findall(r"(?<![A-Za-z0-9_])[_a-z][_a-z0-9]*(?![A-Za-z0-9_])",outputs))
    return names - {"null","true","false"}


def writer_request(wire, relation):
    wire["feedback_protocol"]=PROTOCOL
    guidance=wire["edit_focus"]
    if relation in ("ready_stop","empty_independent"):
        guidance["scope"]=("현재 목표의 조회와 직접 선행 조건을 확인한다. 필요한 근거가 있고 아직 이 요구가 남으면 "
             "어느 조회를 계속하며, 어떤 경우에 종료해도 되는지 이 목표에 맞게 판단한다.")
        if relation=="empty_independent":
            guidance["scope"]+=" 한 갈래가 비면 그 결과를 기다리는 요구와 독립적으로 진행할 요구를 구별한다."
    wire["review_application"]=("검증된 오류 유형과 원 질문에서 이 목표의 판단에 빠진 관계가 확인되면 "
        "그 관계를 한 문장으로 보완한다. revision_request가 있으면 인용 구절과 repair를 반영한다. "
        "실제 값과 추가 호출을 만들지 않고, 이미 충분하거나 근거가 없으면 원문을 유지한다.")


def review_input(wire, current, operation, contrast):
    plan=wire["public_plan"]; rid=plan["planned_requirement"]; goal=plan["sources"][rid]
    sources={k:v["text"] for k,v in plan["sources"].items()
             if v["kind"]=="user_request" or k in {rid,*goal["after"]}}
    contracts=wire["mcp_contracts"]
    for label,spec in [("target",contracts["target"]),*contracts["parents"].items()]:
        sources["schema_"+label]=" ".join((spec["name"],*spec["inputs"],spec["description"]))
    # Only symbolic relationships are exposed. The concrete gold, foil and tool returns stay in the execution probe.
    basis=contrast["basis"]; relation=contrast["witness"]["relation"]
    relation_fields={k:basis[k] for k in ("period_scope","source_requirement") if k in basis}
    return {"question":plan["question"], "goal_id":rid, "original_goal":goal["text"], "edited_goal":current,
            "operation":operation, "public_sources":sources, "review":wire["review_based_improvement"],
            "focus":wire["edit_focus"], "relation":relation, "symbolic_binding":relation_fields}


def review_schema(material, diagnoses):
    text={"type":"string"}
    return obj({"finding":{"type":"string","enum":list(diagnoses)},
                "source":{"type":"string","enum":list(material["public_sources"])},
                "source_quote":text, "draft_quote":text, "repair":text})


def validate_review(value, material, diagnoses, contracts):
    if not isinstance(value,dict) or set(value)!={"finding","source","source_quote","draft_quote","repair"} or value["finding"] not in diagnoses:
        raise ValueError("현재 수정문의 판정 및 지정된 다섯 필드를 제출하세요.")
    source=material["public_sources"].get(value["source"],"")
    for quote,document in ((value["source_quote"],source),(value["draft_quote"],material["edited_goal"])):
        if not isinstance(quote,str) or len(quote.strip())<2 or quote not in document:
            raise ValueError("source_quote와 draft_quote는 선택한 공개 근거와 현재 목표에서 각각 그대로 복사하세요.")
    correction=value["repair"]
    if value["finding"]=="supported":
        if correction!="":raise ValueError("현재 구절이 적합하면 repair를 비우세요. 개선할 실제 결함이 있으면 해당 finding을 고르세요.")
        return
    if not isinstance(correction,str) or not 6<=len(correction.strip())<=220 or not re.search("[가-힣]",correction) or re.search(r"[\r\n{}<>]",correction):
        raise ValueError("repair에 해당 구절에서 어떻게 고칠지 간결한 한국어 한 문장(220자 이내)으로 쓰세요.")
    # Validate only the actionable sentence. A quote copied from an allowed original source is already grounded.
    if re.fullmatch(r"(?:현재\s*(?:구절은|문장은)\s*)?(?:수정|보완|변경|교정)(?:할\s*필요(?:가|는)?\s*없(?:다|습니다)|이\s*불필요(?:하다|합니다))[.! ]*",correction.strip()):
        raise ValueError("반려의 repair에는 현재 구절을 고치는 행동을 쓰세요. 수정할 부분이 없으면 supported입니다.")
    public=" ".join([material["question"],material["original_goal"],*material["public_sources"],
                     *(v for k,v in material["public_sources"].items() if not k.startswith("schema_"))])
    identifiers=r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+"
    if set(re.findall(identifiers,correction))-set(re.findall(identifiers,public))-public_names(contracts):
        raise ValueError("repair에는 질문 또는 공개 계약에 있는 필드명만 쓰고 새 식별자·수치·영어 설명은 제외하세요.")
    plan_language(correction)


def assess(step, material, contracts):
    choices=("supported",*ISSUES)
    schema=review_schema(material,choices)
    def validate(out):validate_review(out,material,choices,contracts)
    first=step("current_audit",REVIEW,material,schema,validate)
    if first["finding"]=="supported":return first
    second=step("independent_audit",REVIEW+" 다른 심사의 결론을 추정하지 말고 현재 구절을 독립적으로 읽는다.",material,schema,validate)
    if first["finding"]==second["finding"]:return second
    arbitration={**material,"previous_assessments":[first,second]}
    third=step("audit_tiebreak",REVIEW+" 두 의견이 다르다. 서로 다른 해석을 실제 원문과 대조해 현재 문장을 판정한다.",arbitration,schema,validate)
    votes=Counter(v["finding"] for v in (first,second,third))
    winner,n=votes.most_common(1)[0]
    if n<2:return None
    return next(v for v in (third,second,first) if v["finding"]==winner)


CORRECTOR = """지정된 목표 한 곳의 판단 문구에 대한 교정 의견을 쓴다. 목표의 도구와 선행 조건, 인용 가능한 공개 근거, 실패한 검사항목을 읽는다.
작성자에게 정확히 어떤 조건·출처와 이 목표의 다음 행동을 연결할지 짧은 한국어 한 문장으로 지시한다. 다른 단계의 산출물·새 조회·미래의 실제 값은 추가하지 않는다.
조기 종료는 준비된 현재 요구를 계속할 조건과 종료할 조건, 빈 분기는 독립 요구와 종속 요구, 식별자는 선정한 행의 필드가 있을 때와 없을 때를 구별한다. 해당 오류 유형 하나만 다룬다.
원문에 올바른 범위가 있으면 그 범위를 되살린다. 원문으로 되돌리라는 말만 쓰지 않는다. 출력은 repair 한 필드다."""
REPAIR_CHECK = """심사 대상은 현재 CoT가 아니라 proposed_repair라는 교정 지시다. 이 지시만 적용했을 때 해당 목표의 원래 호출과 오류 유형을 바로잡는지 판정한다.
질문 전체에 있는 내용이어도 다른 단계의 산출물을 이 목표에 추가시키거나, 원래 조회 범위·출처를 바꾸거나, 근거 없는 조건을 추가하거나, 모든 보완을 지워 원문만 남기면 revise다.
현재 목표가 수행할 판단을 공개된 조건·구절에 근거해 올바르게 교정한다면 apply다. verdict와 함께 note에 수정하거나 승인한 이유를 짧게 쓴다."""


def checked_repair(step, material, contracts, failed, review):
    behavior=review["finding"]=="supported"
    finding="behavior_gap" if behavior else review["finding"]
    problem={**material,"failed_checks":{k:CHECK_MEANING.get(k,k) for k in failed},
             "source":review["source"],"source_quote":review["source_quote"],"draft_quote":review["draft_quote"]}
    previous=None
    for attempt in range(2):
        if (not behavior) and attempt==0:
            correction=review
        else:
            prompt={**problem,"previous_correction_review":previous}
            def validate(out):
                if not isinstance(out,dict) or set(out)!={"repair"}:raise ValueError("repair 한 필드에 교정 의견을 쓰세요.")
                validate_review({**review,"finding":finding,"repair":out["repair"]},material,(finding,),contracts)
            answer=step("write_correction_"+str(attempt+1),CORRECTOR,prompt,obj({"repair":{"type":"string"}}),validate)
            correction={**review,"finding":finding,"repair":answer["repair"]}
        inspection={**problem,"proposed_repair":correction["repair"]}
        def validate_check(v):
            if (not isinstance(v,dict) or set(v)!={"verdict","note"} or v["verdict"] not in ("apply","revise") or
                    not isinstance(v["note"],str) or not v["note"].strip()):
                raise ValueError("교정 지시 자체의 적용 여부와 이유를 제출하세요.")
        judgment=step("check_correction_"+str(attempt+1),REPAIR_CHECK,inspection,
                      obj({"verdict":{"type":"string","enum":["apply","revise"]},"note":{"type":"string"}}),validate_check)
        if judgment["verdict"]=="apply":return correction
        # Both reviewers receive only the public plan and symbolic relationship. Their note goes to the corrector, not the writer.
        previous={"rejected_repair":correction["repair"],"why":judgment["note"]}
    return None


def check_choices(step, stage, system, wire, schema, validate, expected):
    first=step(stage,system,wire,schema,validate)
    if first==expected:return first
    second=step(stage+"_reread",system+" 같은 구절을 독립적으로 읽고 주어진 각 조건에서 선택한다.",wire,schema,validate)
    if second==first:return first
    third=step(stage+"_tiebreak",system+" 원문이 가리키는 행동을 각 조건별로 대조해 판단한다.",wire,schema,validate)
    # Count agreed readings per condition. When no two readers agree, the draft cannot pass that condition.
    out={}
    for key in expected:
        choice,n=Counter(v[key] for v in (first,second,third)).most_common(1)[0]
        out[key]=choice if n>=2 else "conflict"
    return out


def writer_feedback(proposal, failed, review):
    return {"previous_proposal":proposal,"failed_checks":failed,"finding":review["finding"],
            "source":review["source"],"source_quote":review["source_quote"],"draft_quote":review["draft_quote"],
            "repair":review["repair"]}


def delivery(attempt, request, wire, writer):
    sha=data_digest(wire)
    if wire.get("revision_request")!=request or writer["receipt"]["material_sha256"]!=sha:
        raise ValueError("The recorded writer did not receive this correction")
    return {"attempt":attempt,"writer_input_sha256":sha,"review":request,"writer_response":writer["receipt"]["response_id"]}
