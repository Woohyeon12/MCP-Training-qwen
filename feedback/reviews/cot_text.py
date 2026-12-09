"""질문과 정답 실행은 동결하고 기존 plan.goal 안의 판단 설명만 편집한다."""
import copy
from collections import Counter

from curriculum import obj
from qa_regenerate import ask, bind_receipt
from shared import HOME, data_digest, read

PROTOCOL = "frozen_qa_cot_text_v1"
SYSTEM = """학습 문항의 판단 설명을 편집한다. 원 질문, 계획, 호출·인수, 반환값, 업데이트와 종료는 읽기 전용 원본이다.
원 질문과 전체 실행을 읽고 선택된 요구의 판단 지점에서 어떤 기존 근거를 구별할지 결정한다. 답안이나 도구 호출을 다시 쓰지 않는다.
addition에는 부족한 판단을 설명하는 짧은 한국어 구절 하나만 쓴다. 원래 목표·삽입 위치·도구 명령을 복사하지 않는다. 이미 충분하면 null이다.
after_removal에는 원래 목표에서 불필요한 판단 구절 하나를 빼고 남은 문구를 쓴다. 목표·대상·수량·조건을 빼거나 바꾸지 않는다. 뺄 구절이 없으면 null이다.
두 값은 독립적으로 선택한다. 새 조회·최종 답변을 요구하지 않는다. 나중에 알게 될 반환값은 확정된 사실로 쓰지 않는다.
제출은 addition과 after_removal 두 필드의 JSON 텍스트다."""
AUDIT_SUFFIX = """
이번 작성자는 선택된 목표의 판단 설명만 편집한다. 질문, 계획의 의존관계, 업데이트와 실제 정답 호출은 코드가 동결했다.
새 설명 때문에 생긴 변화만 판정한다. 추가나 삭제가 없는 조건은 원문과 같은 대조 조건이다. 목표 문구 밖의 호출이나 답변을 다시 작성하도록 요구하지 않는다.
빈 결과 등 기존 정답에만 있는 한계는 새 문구 때문에 생긴 결함과 구별한다."""
TEXT_SCHEMA=obj({key:{"type":["string","null"]} for key in ("addition","after_removal")})
PLAN_SCOPE = "plan_goal_annotation_v2"
ADD_REPAIR_SCHEMA = obj({"addition":{"type":"string"},"after_removal":{"type":"null"}})
QUOTA_SYSTEM = """당신은 한국어 MCP 학습 문항의 판단 설명을 편집한다. 원 질문·전체 정답 기록은 읽기 전용이다.
지정된 계획 목표에서 실제로 빠진 판단 근거 하나를 addition에 쓰거나, 중복된 설명 한 구절을 덜어낸 결과를 after_removal에 쓴다. 양쪽 모두 필요한 경우 각각 한 번까지 쓸 수 있다. 쓰지 않는 쪽은 null이다.
편집 후에는 이 문항에서 무엇을 무엇과 대조하는지 알 수 있어야 한다. 목표가 이미 상세하면 원 질문과 계획에서 서로 혼동할 수 있는 두 대상·두 수량·두 분기·선행 결과 중 실제로 해당되는 차이를 찾아 짧게 설명한다.
식별자는 값을 미리 단정하지 말고 어느 선행 결과의 어느 대상과 대응하는지만 쓴다. 미완료 분기는 질문에 남은 구체적인 요구와 그 완료 근거를 짝지어 쓴다. 빈 결과는 조건형으로 쓰고 다른 독립 요구의 상태와 구별한다.
원문을 다시 요약하거나 모든 문항에 붙일 수 있는 구호, 새 조회 지시, 계획에 없는 중단 조건을 쓰지 않는다. 목표에 붙여 자연스러운 한국어 판단 문장 하나로 마친다. 기존 목표·수치·도구 이름을 다시 출력할 필요는 없다.
삭제는 원래 조건·대상·수량·순서를 그대로 보존할 수 있을 때만 한다. 삭제만으로 개선점이 없으면 근거를 보완한다. 문항에서 뒷받침할 수 없는 편집을 꾸미지 않는다.
addition, after_removal 두 필드의 JSON만 제출한다."""


def author_system(rule):
    return QUOTA_SYSTEM if "quota_review" in rule else SYSTEM


def edit_schema(rule, feedback):
    """삭제 문자열을 원문과 맞추지 못한 재시도는 삭제 없는 제안도 제출할 수 있게 고정한다."""
    from curriculum import packed
    ctx=rule.get("quota_review",{})
    if ctx.get("scope")==PLAN_SCOPE:
        notes=packed([ctx.get("feedback"),feedback])
        if any(s in notes for s in ("삭제안은","삭제할 설명이 없으면","삭제 대상이 없으면")):
            return ADD_REPAIR_SCHEMA
    return TEXT_SCHEMA


def validate_change(original, ops):
    """공백·기호·원문 반복은 100건의 실제 판단 편집으로 셀 수 없다."""
    import re
    from local_cot import edited_text
    tokens=lambda value: re.findall(r"[가-힣A-Za-z0-9]+",value)
    if not ops or tokens(original)==tokens(edited_text(original,ops)):
        raise ValueError("원 질문에서 실제로 구별해야 할 두 근거나 선후 관계를 짧게 쓰세요")
    for op in ops:
        words=tokens(op["text"])
        if not words or (op["op"]=="add" and ("".join(words) in "".join(tokens(original)) or not re.search(r"[가-힣]",op["text"]))):
            raise ValueError("기호나 원문 반복 대신 해당 문항의 판단 근거를 한국어로 쓰세요")


def schedule():
    f=HOME/"structure-cot-schedule.json"
    return read(f).get("cot_text",{}) if f.is_file() else {}


def active(cycle):
    setting=schedule()
    return setting.get("protocol")==PROTOCOL and cycle in setting.get("cycles",[])


def compile_edits(original,output):
    """OSS는 삽입 위치를 제출하지 않는다. 삭제는 원문에서 연속한 한 구절을 제거한 결과로 역산한다."""
    if not isinstance(output,dict) or set(output)!={"addition","after_removal"}:
        raise ValueError("addition과 after_removal만 제출하세요")
    if any(v is not None and not isinstance(v,str) for v in output.values()):
        raise ValueError("각 값은 설명 문구 또는 null입니다")
    ops=[];addition=(output["addition"] or "").strip();pruned=output["after_removal"]
    if addition:
        separator=" " if original.rstrip().endswith((".","?","!","。")) else ". "
        ops.append({"op":"add","anchor":"$END","text":separator+addition})
    if pruned is not None and pruned!=original:
        gap=len(original)-len(pruned)
        if not pruned.strip() or gap<=0:raise ValueError("원래 요구는 보존하고, 삭제 대상이 없으면 null로 쓰세요")
        starts=[i for i in range(len(pruned)+1) if original[:i]+original[i+gap:]==pruned and original[i:i+gap].strip()]
        if not starts:raise ValueError("삭제안은 원래 문구 한 곳만 뺀 결과여야 합니다. 삭제할 설명이 없으면 null입니다")
        start=starts[-1];ops.append({"op":"delete","start":start,"text":original[start:start+gap]})
    return ops


def effective_rules(cycle,spec,rules):
    """공통 기준을 만들지 못한 유형도 개별 문항의 근거와 반례로 다시 심사한다."""
    from local_cot import rule_input
    effective=dict(rules)
    for topic,value in rules.items():
        if value is None:
            signal=rule_input(cycle,spec,topic)
            effective[topic]={"individual_evidence_review":True,"failure":signal["failure"],
                "verified_observations":signal["matched_review_groups"],"failure_counts_by_structure":signal["observed"]}
    return effective


def author_input(item,spec,rule,feedback):
    from local_cot import goal_of,material_for
    wire={"read_only":material_for(item,spec),"review":rule}
    if feedback is not None:wire["previous_review_to_address"]=feedback
    if rule.get("quota_review",{}).get("scope")==PLAN_SCOPE:
        _,note,pos,_=goal_of(item["row"],spec)
        task=note["plan"][pos]
        wire["판단에_사용할_기존_계획"]={
            "현재_요구":task["goal"],
            "선행_요구":[t["goal"] for t in note["plan"] if t["id"] in task["after"]],
            "형제_요구":[t["goal"] for t in note["plan"] if t["id"]!=task["id"] and t["after"]==task["after"]],
            "작성_위치":"모델 내부 실행 계획의 목표 설명란. 최종 사용자에게 별도 답변을 요구하는 위치가 아니다."}
        if edit_schema(rule,feedback)==ADD_REPAIR_SCHEMA:
            wire["제출_형식"]="이번에는 추가할 한국어 근거 한 문장만 작성하고 after_removal은 JSON null로 제출한다."
    return wire


def frozen_answer(original,updated,spec):
    from local_cot import goal_of
    ix,before,pos,old=goal_of(original,spec);iy,after,newpos,_=goal_of(updated,spec)
    if (ix,pos)!=(iy,newpos):raise ValueError("CoT target moved")
    after["plan"][pos]["goal"]=old
    restored=copy.deepcopy(updated);restored["messages"][ix]=original["messages"][ix]
    if before!=after or restored!=original:raise ValueError("Question, answer, or another training field changed")


def check_variants(item,spec,ops,*,schema_names=()):
    from local_cot import apply,operations_for,protect
    row=item["row"];protect(row,spec,ops,schema_names=schema_names)
    for slot in (31,32,33):
        frozen_answer(row,apply(row,spec,operations_for(ops,slot)),spec)


def write(item,spec,rule,retry,feedback=None):
    from local_cot import goal_of,edited_text
    from review_methods import probe_method
    from step_curriculum import Rejected
    from curriculum import TeacherValidationExhausted
    wire=author_input(item,spec,rule,feedback);original=goal_of(item["row"],spec)[3];probes=[]
    def validate(raw):
        if edit_schema(rule,feedback)==ADD_REPAIR_SCHEMA and (not isinstance(raw,dict) or raw.get("after_removal") is not None):
            raise ValueError("after_removal은 따옴표 없는 JSON null, addition에는 판단 문장 하나를 쓰세요")
        ops=compile_edits(original,raw);check_variants(item,spec,ops)
        if "quota_review" in rule:validate_change(original,ops)
        if ops and rule.get("individual_evidence_review") is True:
            method={"topic":spec["topic"],"original_goal":original,"edited_goal":edited_text(original,ops)}
            result=probe_method(spec["topic"],method,int(data_digest([item["id"],method])[:7],16),
                                native_json="quota_review" in rule)
            if not result["passed"]:raise ValueError("상반된 두 상황 중 한쪽에서 원래 정답 행동을 바꿉니다. 근거 문구를 고치세요")
            probes.append({**result,"method_sha256":data_digest(method)})
    try:
        salt=[item["id"],retry[0]]
        if "quota_review" in rule:salt.append(data_digest(rule["quota_review"]))
        raw,receipt=ask(author_system(rule),wire,"write_cot_text",validate,salt,2200,output_schema=edit_schema(rule,feedback))
    except (Rejected,TeacherValidationExhausted) as exc:
        return {"writer":PROTOCOL,"status":"withheld","edits":[],"source_sha256":item["source_sha256"],"feedback":str(exc)[:4000]}
    ops=compile_edits(original,raw)
    return {"writer":PROTOCOL,"status":"approved" if ops else "keep","edits":ops,"proposal":{"edits":ops},
            "source_sha256":item["source_sha256"],"text_output":raw,"receipt":receipt,"editor_feedback":feedback,
            "boundary_probe":probes[-1] if probes else None}


def verify_write(item,spec,rule,record):
    from local_cot import edited_text,goal_of
    wire=author_input(item,spec,rule,record.get("editor_feedback"))
    raw=record["text_output"];proof=record["receipt"];old=goal_of(item["row"],spec)[3]
    bind_receipt(proof,author_system(rule),wire,raw)
    if (record["writer"]!=PROTOCOL or proof.get("output_schema_sha256")!=data_digest(edit_schema(rule,record.get("editor_feedback")))
            or proof.get("response_format") not in ("json_schema","json_object") or not proof.get("request_sha256")):
        raise ValueError("Unbound text author, response format, or schema")
    ops=compile_edits(old,raw)
    if "quota_review" in rule:validate_change(old,ops)
    if (ops!=record["edits"] or record["proposal"]!={"edits":ops} or
            bool(ops)!=(record["status"]=="approved")):raise ValueError("Training edit differs from OSS text")
    check_variants(item,spec,ops)
    probe=record["boundary_probe"]
    if ops and rule.get("individual_evidence_review") is True:
        method={"topic":spec["topic"],"original_goal":old,"edited_goal":edited_text(old,ops)}
        if (not probe or not probe["passed"] or len(probe["expected"])!=2 or probe["actual"]!=probe["expected"]
                or not probe["receipt"].get("response_id") or probe["method_sha256"]!=data_digest(method)):
            raise ValueError("Individual edit lacks verified counterexamples")
    elif probe is not None:raise ValueError("Unrelated boundary result")


def same_panel(cycle,setting):
    """같은 원본에 새 방식을 적용한 결과만 저장한다. 이미 학습한 조건의 입력이나 점수는 바꾸지 않는다."""
    from curriculum import archive
    from decision_review import revision
    from editor_feedback import automatic_edit,verify_final
    from local_cot import rules_for
    from machine import teacher
    from qa_panel import stream
    from shared import digest,freeze,units_db
    from step_curriculum import fill
    from structure_panel import panel
    log=revision(cycle);dest=log/"cot-text-100";dest.mkdir(exist_ok=True)
    spec=panel(cycle);sources=log/"full-qa-sources.jsonl.gz";items=stream(sources)
    archive_path=dest/"edits.jsonl.gz";choices={s["id"]:s for s in spec["cases"]}
    if (spec["panel_sha256"]!=setting["panel_sha256"] or digest(sources)!=setting["sources_sha256"]
            or [v["id"] for v in items]!=list(choices) or len(items)!=setting["count"]):
        raise ValueError("CoT-only request does not match the original training panel")
    rules=effective_rules(cycle,spec,rules_for(cycle,spec))
    if not archive_path.is_file():
        with teacher(dest,max_model_len=65536),units_db(cycle) as db:
            def run(item,retry):
                choice=choices[item["id"]]
                return automatic_edit(item,choice,rules[choice["topic"]],writer=write)
            results=fill(db,"cot-text-same-panel",items,run)
        archive(archive_path,({"id":k,**v} for k,v in sorted(results.items())))
    rows=stream(archive_path);by_id={v["id"]:v for v in rows}
    if len(rows)!=len(choices) or set(by_id)!=choices.keys():raise ValueError("Incomplete CoT-only records")
    hits=Counter();operations=Counter()
    for item in items:
        k=item["id"];result=by_id[k];choice=choices[k];rule=rules[choice["topic"]]
        if result["source_sha256"]!=item["source_sha256"]:raise ValueError("Source question and answer changed")
        st=result["status"];hits[st]+=1
        if st in ("approved","keep"):
            verify_write(item,choice,rule,result);verify_final(item,choice,rule,result)
            operations.update(x["op"] for x in result["edits"])
        elif st!="withheld" or result["edits"] or not result.get("feedback") or len(result["review_history"])!=2:
            raise ValueError("Unknown publication outcome")
    report={"protocol":PROTOCOL,"panel_sha256":spec["panel_sha256"],"source_sha256":digest(sources),"ledger_sha256":digest(archive_path),
            "total":len(rows),"dispositions":dict(hits),"operations":dict(operations),"unchanged_question_and_answer":len(rows),
            "model":setting["model"],"training_inputs_replaced":0}
    return freeze(dest/"verified.json",report)


def before_author(cycle,slot):
    """현재 GPU 작업이 완료된 뒤 실행되는 자식에서만 배포를 넘겨받는다."""
    import os
    from decision_review import revision
    from shared import CFG,RUN,freeze
    s=schedule();pilot=s.get("same_panel",{})
    if s.get("protocol")!=PROTOCOL or os.environ.get("KTL_RUN_CONTAINER")!=CFG["docker_container"]:return
    owner=read(HOME/"supervisor.json")
    if os.getppid()!=owner["pid"]:return
    pilot_due=(cycle,slot)==(pilot.get("cycle"),pilot.get("at_slot"))
    new_cycle=cycle in s.get("cycles",[]) and slot==30
    if not (pilot_due or new_cycle):return
    if owner==s.get("prior_supervisor"):
        state=read(RUN/"status.json")
        if (state.get("stage"),state.get("round"),state.get("slot"))!=("generating_decision_contrasts",cycle,slot):
            raise ValueError("Controller update requested outside the authoring boundary")
        # 이 지점은 이전 후보의 학습·평가가 끝난 상태다. Docker가 새 코드로 감독자를 한 번 재개한다.
        if not (revision(cycle)/"review-ready.json").is_file():raise ValueError("Incomplete review before controller update")
        freeze(revision(cycle)/"cot-text-controller-update.json",{"previous":owner,"cycle":cycle,"slot":slot,"protocol":PROTOCOL})
        raise SystemExit(75)
    if pilot_due:same_panel(cycle,pilot)
