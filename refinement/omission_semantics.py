"""Check an authored decision sentence against the selected training action and its real inputs."""
import json
import re

from common import data_digest
from curriculum import STR, obj
from shared import steps

VERSION="train_action_entailment_v2"
CRITERIA=("specific_to_target","right_input_source","faithful_completion","preserves_order_and_scope")
JUDGE="""학습 예시에 들어갈 한 문장을 독립 검수한다. 문항의 실제 요청, 해당 목표, 인수 출처와 정답 호출을 기준으로 네 항목을 각각 판정한다.
specific_to_target: 같은 유형의 모든 문항에 그대로 붙일 일반론이면 false. 이 목표의 대상·산출물·조회 근거 중 구체적인 내용이 있어야 한다.
right_input_source: 질문에서 준 기간을 기업 조회의 반환이라고 쓰거나 URL을 식별자로 바꾸는 등의 혼동은 false. 출처가 불명확하면 단정할 수 없다.
faithful_completion: 계획 조건이면 요청 산출물의 조회를 보존해야 한다. 완료 복구 조건이면 지정 대상의 근거 확보와 미확인 상태를 구분해야 한다.
앞선 목록만으로 상세 완료 처리, 일부 반환을 이유로 필수 조회 건너뛰기, 원문이 완전할 때만 잘림 확인, 모든 필드가 있어야만 완료 같은 임의 조건은 false.
preserves_order_and_scope: 독립 호출을 임의로 직렬화하거나 후보가 없는데 상세 호출을 강제하거나 미리 결과를 단정하면 false.
실제 질문이 명시한 조건은 존중한다. 민감한 값·내부 답안을 문장으로 옮기지 않는다. reason은 판단 근거 한 문장이다."""
JUDGE+=""" 이 문장은 기존 계획의 한 목표에 덧붙인다. 나머지 목표·수치·기간·호출·전체 답을 재진술할 의무는 없다.
다른 항목을 언급하지 않은 것은 모든 기준에서 중립이다. 원문에서 명시적으로 모순되는 부분이 있을 때에만 출처나 순서 기준을 false로 한다.
right_input_source는 출처에 관한 주장이 없으면 true다. 순서·범위를 바꾸지 않으면 preserves_order_and_scope도 true다."""
REVISE="""오답 리뷰로 개선된 방침을 제공된 학습 문항의 지정 목표 하나에 적용한다. 원래 질문·정답 행동은 고정되어 있다.
계획 누락이면 어떤 구체적 산출물을 어느 선행 자료 또는 질문 조건과 연결해 최초 계획에 포함할지 한 문장으로 쓴다.
잘못된 완료 복구이면 해당 대상의 어떤 실제 반환 근거를 확보해야 완료할 수 있는지, 미확보 시 무엇이 남는지 한 문장으로 쓴다.
최대 두 절, 25~100자 안팎의 자연스러운 한국어로 쓴다. selected_goal의 구체적인 한국어 대상 명사를 사용한다.
새 요구·억지 순서·조회 생략·완전한 본문을 요구하는 조건을 만들지 않는다. 질문에서 준 조건과 선행 조회의 반환을 구분한다.
원본 목표를 통째로 복사하거나 계획 재작성 지시, 답지 식별자, 서술 완료형, 범용 조언을 쓰지 않는다."""
SELECT="""자유서술에서 실제 정답 행동과 어긋나는 표현이 검출되었다. 제공된 원래 학습 목표와 오답 리뷰를 읽고 가장 적합한 판단 초점과 근거 포인터를 허용값 중에서 선택한다.
계획에서는 선행 결과와 요청한 산출물의 연결을, 완료 복구에서는 독립 항목과 대상별 실제 반환을 구별한다. 문항의 질문이나 정답 행동을 바꾸지 않는다."""


def row_context(row,item,rule):
    work=steps(row);plan={p["id"]:p for p in work[0][1]["plan"]}
    t=item["target"];goal=plan[t["rid"]];idx=t["turn"]-1;_,action=work[idx]
    question=next(m["content"] for m in row["messages"] if m["role"]=="user")
    parents={p:plan[p] for p in goal["after"]};known=[]
    def leaves(data,prefix=""):
        if isinstance(data,dict):
            for k,v in data.items():yield from leaves(v,prefix+"/"+k)
        elif isinstance(data,list):
            for v in data:yield from leaves(v,prefix+"/*")
        else:yield prefix,data
    for mi,note in work[:idx]:
        if not note["tool_calls"]:continue
        results=json.loads(row["messages"][mi+1]["content"])["results"]
        for rid,r in zip(note["update"]["execute"],results,strict=True):
            if rid in parents:known.extend((r["tool"]+p,v) for p,v in leaves(r["output"]))
    call=action["tool_calls"][t["index"]];arg_sources={}
    for field,value in call["arguments"].items():
        matched={p for p,v in known if type(v)==type(value) and v==value}
        if str(value) in question:matched.add("질문에 명시")
        arg_sources[field]=sorted(matched)[:6] or ["직접 출처 단정 불가"]
    mi=work[idx][0];ret=json.loads(row["messages"][mi+1]["content"])["results"][t["index"]]["output"]
    return {"kind":item["kind"],"generalized_review":rule["instruction"],"question":question,"selected_goal":goal,
            "parents":list(parents.values()),"target_tool":call["name"],"argument_origins":arg_sources,
            "other_targets_in_same_batch":[plan[r]["goal"] for r in action["update"]["execute"] if r!=t["rid"]],
            "returned_fields":sorted(ret) if isinstance(ret,dict) else [],
            "correct_state":"해당 호출 직전에는 미완료, 실제 반환을 얻은 다음 확인" if item["kind"]=="false_completion"
                            else "첫 계획에 해당 산출물을 포함하고 선행 근거가 준비되면 원래 정답 조회 수행"}


def mechanical_rejections(clause,context):
    issues=[];goal=context["selected_goal"]["goal"]
    if not isinstance(clause,str) or not (12<=len(clause.strip())<=220) or "\n" in clause:
        return ["목표에 쓸 간결한 한국어 판단 한 문장 필요"]
    anchors=set(re.findall(r"[가-힣]{2,}|[a-zA-Z]{3,}",goal))
    stop={"확인","확보","상세","여부","제공","조회","해당","반환","근거","부분","단계","결과","자료","계획","선택","포함"}
    if not any(a[:max(2,len(a)-1)] in clause for a in anchors-stop) and context["target_tool"] not in clause:
        issues.append("대상이나 산출물을 구별하는 원 목표의 표현이 없음")
    if re.search(r"(건너뛰|생략한다|제외한다|배치했습니다|재작성된 계획|재작성한다|누락된 산출물은 최초 계획)",clause):
        issues.append("실행 생략·메타 지시 또는 완료된 일처럼 표현")
    if re.search(r"완전.{0,14}(때만|경우에만|경우만)",clause):
        issues.append("부분 결과의 확인을 막는 원문 완전성 조건")
    if context["other_targets_in_same_batch"] and re.search(r"순서대로.{0,12}(호출|배치|실행)|직렬.{0,6}(실행|호출)",clause):
        issues.append("독립된 호출을 특정 순서로 강제")
    public=json.dumps(context,ensure_ascii=False)
    if any(s.rstrip(".-") not in public for s in re.findall(r"[A-Za-z][A-Za-z_0-9.-]{2,}|\d{4,}",clause)):
        issues.append("공개 학습 입력에서 확인할 수 없는 식별자")
    if clause.strip() in goal:issues.append("원 질문의 목표만 반복")
    if not re.search(r"(다[.!]?|한다[.!]?|확인[.]?|유지[.]?|남김[.]?)$",clause.strip()):
        issues.append("마무리되지 않은 판단 문장")
    return issues


def evidence_bound(item,row,ctx,draft,history):
    """Give the teacher a constrained choice grounded in the original train action and its real return."""
    from omission_data import cached_oss
    from shared import pointer
    t=item["target"];work=steps(row);mi,note=work[t["turn"]-1]
    result=json.loads(row["messages"][mi+1]["content"])["results"][t["index"]]
    call=note["tool_calls"][t["index"]];rid=t["rid"]
    if (note["update"]["execute"][t["index"]],result["tool"],result["arguments"])!=(rid,call["name"],call["arguments"]):
        raise ValueError("Mismatched training action")
    pointers=sorted({e["pointer"] for e in work[t["turn"]][1]["update"]["evidence"]
                     if e["requirement"]==rid and e["call_id"]==result["call_id"]})
    if not pointers:
        pointers=["/"+k.replace("~","~0").replace("/","~1") for k in sorted(result["output"]) if not k.startswith("_")]
    if not pointers:raise ValueError("A recovery clause requires an observed result")
    for path in pointers:pointer(result["output"],path)
    modes=(["connect_parent","cover_requested_output"] if item["kind"]=="plan_omission"
           else ["distinguish_siblings","reopen_target"])
    if item["kind"]=="false_completion" and len(note["tool_calls"])<2:raise ValueError("Invalid recovery example")
    schema=obj({"emphasis":{"type":"string","enum":modes},"evidence":{"type":"string","enum":pointers}})
    material={"target":ctx,"allowed_emphases":modes,"cited_training_response_fields":pointers,
              "rejected_observations":[h["issues"] for h in history[-2:]]}
    def check(a):
        if a["emphasis"] not in modes or a["evidence"] not in pointers:raise ValueError("원본 실행의 선택지만 사용하세요")
    a,receipt=cached_oss("select_grounded_feedback_action",SELECT,material,schema,check)
    goal=ctx["selected_goal"]["goal"];subject="‘"+goal+"’";tool=call["name"]
    parents=", ".join(dict.fromkeys(p["tool"] for p in ctx["parents"]))
    path=a["evidence"]
    visible_label=path.strip("/").split("/")[0] in row["messages"][0]["content"]
    evidence=tool+"의 해당 대상 반환"+(" ("+path+")" if visible_label else "")
    if a["emphasis"]=="connect_parent":
        clause=f"{subject} 항목은 최초 계획에 넣고, 선행 조회 {parents}의 결과에서 대상이 확인되면 {tool} 호출로 연결한다."
    elif a["emphasis"]=="cover_requested_output":
        clause=f"요청 산출물 {subject}을 최초 계획의 별도 항목으로 두고, 선행 조회 {parents} 이후 {tool}로 확인한다."
    elif a["emphasis"]=="distinguish_siblings":
        clause=f"{subject} 항목은 같은 묶음의 다른 결과만으로 완료할 수 없다. {evidence}을 확인할 때까지 해당 항목을 남긴다."
    else:
        clause=f"{subject} 항목을 완료로 표시했어도 {evidence}의 근거가 없으면 미완료로 되돌리고 해당 대상을 조회한다."
    # The text is composed solely from the bound original goal, prerequisite, tool and the verified state transition.
    audit={"version":VERSION,"method":"evidence_bound_choice","rubric":{**dict.fromkeys(CRITERIA,True),
           "reason":"선택한 근거와 전이의 대상·호출·인수·반환을 원래 학습 MCP와 대조함."},"receipt":receipt,
           "action_context_sha256":data_digest(ctx),"rewritten":clause!=draft["clause"],"revisions":history,
           "selected":a,"observed_call_sha256":data_digest([result["tool"],result["arguments"],result["output"]])}
    return {**item,"clause":clause,"receipt":receipt,"writing_method":"evidence_bound_choice","semantic_review":audit}


def approved(item,row,rule,draft):
    from omission_data import cached_oss, text_check
    ctx=row_context(row,item,rule);candidate=dict(draft);history=[]
    for attempt in range(2):
        clause=candidate["clause"];issues=mechanical_rejections(clause,ctx);receipt=None
        if not issues:
            schema=obj({**{k:{"type":"boolean"} for k in CRITERIA},"reason":STR})
            def check(v):
                if any(type(v.get(k)) is not bool for k in CRITERIA):raise ValueError("각 항목을 참과 거짓으로 판정하세요")
                text_check(v.get("reason"))
            verdict,receipt=cached_oss("judge_training_action_sentence",JUDGE,{"context":ctx,"candidate":clause},schema,check)
            if not all(verdict[k] for k in CRITERIA):
                issues=[k for k in CRITERIA if not verdict[k]]+[verdict["reason"]]
        if not issues:
            return {**candidate,"semantic_review":{"version":VERSION,"method":"independent_text_judge","rubric":verdict,"receipt":receipt,
                    "action_context_sha256":data_digest(ctx),"rewritten":clause!=draft["clause"],"revisions":history}}
        history.append({"clause_sha256":data_digest(clause),"issues":issues,"judge_receipt":receipt})
        if attempt==1:break
        material={"context":ctx,"previous_sentence":clause,"repair":issues,
                  "previous_issues":[h["issues"] for h in history[-3:]],"revision":attempt+1}
        def check_text(v):
            text_check(v.get("clause"))
        out,writer=cached_oss("rewrite_training_action_sentence",REVISE,material,
                              obj({"clause":{"type":"string","minLength":12,"maxLength":160}}),check_text)
        candidate={**item,"clause":out["clause"].strip(),"receipt":writer,"writing_method":"semantically_rewritten"}
    return evidence_bound(item,row,ctx,draft,history)
