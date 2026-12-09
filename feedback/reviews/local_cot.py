"""오답 리뷰로 학습 문항의 한 판단 구간을 편집한다. 동일한 승인 편집으로 세 대조 조건을 만든다."""
import copy
import json
import re
from collections import Counter

from shared import data_digest, digest, freeze, question_text, read, steps, units_db
from curriculum import STR, TeacherValidationExhausted, archive, obj, packed, request
from decision_review import revision
from error_structure import ARMS, PROTOCOL, profile
from machine import teacher
from qa_panel import stream
from qa_regenerate import bind_receipt, evidence_contract, whole
from review_methods import CONTRACT, TOPIC, check_method_scope, evidence_only, probe_method, validate_general_text
from structure_panel import opportunities, panel
import editor_feedback
import cot_text

LEARN = """여러 실행의 오류 집계와 실제 행동 대조를 보고 독립 학습 문항의 판단을 편집할 방법을 작성한다.
숫자는 빈도와 구조 비교용이다. 구체적인 평가 사례를 재구성하지 않는다. 해당 오류가 생기는 관측 조건과 부족한 판단을 언제 추가할지,
어떤 기존 판단이 중복·성급한 종료·불필요한 호출을 유도할 때 삭제할지, 보존해야 할 반대 조건을 정한다.
해당 오류 하나만 다룬다. 실행자가 읽을 수 있는 원 질문·계획·이미 받은 결과를 기준으로 한국어 문장을 쓴다.
통계 필드나 참·거짓 수식을 복사하지 않는다. 필수 조회를 생략하거나 자료에 없는 추가 호출을 요구하지 않는다.
실패 행동을 반대 조건으로 권하지 않는다. add_when은 부족한 판단을 찾는 질문, delete_when은 중복되거나 혼동을 주는 판단을 찾는 질문,
preserve는 원래 판단을 유지할 경계 질문이다. 세 필드 모두 무엇과 무엇을 대조할지 묻는 한국어 의문문 하나로 쓰고 물음표로 끝낸다.
조회·종료 행동을 추가하거나 삭제하라는 처방은 쓰지 않는다. 편집 대상은 판단 근거뿐이다."""
RECOVER_RULE = """검토에서 반려된 작성 방식을 버리고 이 오류를 판별할 공개 근거를 다시 고른다.
학습 문구의 편집자는 원 질문, 원래 계획과 이미 반환된 행만 볼 수 있다. 세 필드 각각에 짧은 한국어 질문 한 문장을 작성한다.
add_when은 요청 조건과 기존 근거 사이에서 아직 설명되지 않은 대응을 묻는다. delete_when은 이미 같은 근거를 확인하는 중복 문구를 묻는다.
preserve는 겉보기에 비슷하지만 원래 판단을 유지해야 하는 반대 조건을 묻는다. 질문은 구체적으로 무엇이 일치하는지, 남는지, 구별되는지 묻고 물음표로 끝낸다.
도구를 더하거나 대체하거나 빼는 방법, '언제 편집해야 하는가' 같은 메타 질문, 새 식별자나 숨은 정보원은 다루지 않는다."""
EDIT = """원본 MCP 학습 질문·전체 답안과 실제 반환을 읽고, 지정한 요구의 첫 계획 goal에서만 판단 근거를 편집한다.
학습 목적은 뒤에 결정해야 할 한 행동을 올바르게 구별하는 것이다. 미래의 결과는 조건으로 쓴다.
도구를 늘리거나 질문의 순서·대상·수량·완료 조건을 바꾸지 않는다. 두 조건이 있는 문항은 그 차이가 드러나게 쓴다.
일반 문구를 매번 붙이지 않는다. 부족한 확인은 필요한 위치에 추가하고 오해를 부르는 중복 절차는 삭제한다.
현재 문장이 이미 충분하면 edits를 빈 배열로 제출한다. 필수 정보를 지우지 않는다.
JSON은 edits와 why 두 필드다. 추가는 {"op":"add","anchor":"기존 목표에 한 번 나오는 원문","text":"바로 뒤에 삽입할 문구"},
삭제는 {"op":"delete","text":"기존 목표에서 제거할 정확한 원문"}이다. 각 종류 최대 하나를 사용한다.
추가만 적용하거나 삭제만 적용해도 각각 문법과 요구가 성립하도록 띄어쓰기와 문장부호를 포함한다.
입력 마지막의 decision_focus.verbatim_goal이 편집할 유일한 원문이다. 끝에 넣을 때 anchor는 $END로 적을 수 있다.
삽입할 내용은 계획된 호출의 기존 반환에서 무엇을 구별할지 명시한다. 확인을 위한 별도 검색, 추적, 재조회, 실제 계획에 없는 후속 행동을 만들지 않는다.
전체 답안 속 함수 호출은 읽을 자료다. 편집 결과는 제공한 제출 함수 한 번으로 보낸다."""
JUDGE = """원본 질문·실행 전체와 세 가지 편집 결과를 대조한다. 지정된 오류와 같은 판단 기회가 원본에 있는지,
수정 결과가 첫 계획 시점에 알 수 있는 정보만 쓰는지, 대상·범위·순서·조건·독립 분기가 모두 보존되는지 확인한다.
각 변형을 독립적으로 읽어 문법, 도구에 없는 절차, 반복·조기 종료를 유도하는 문구도 검사한다.
공개된 근거와 다음 정답 행동이 연결될 때만 승인한다. 수정이 없으면 원문으로 충분한 이유가 있어야 한다.
계획에 없는 별도 조회나 재시도가 문장에 암시되어도 revise다. 판정 대상은 원문에서 실제 바뀐 구절뿐이다.
원래 답안의 빈 반환·누락 필드·기존 의존관계를 바꾸라고 요구하지 않는다. evidence 필드의 인용만 원문과 같아야 한다.
생성한 새 판단 문장은 원문과 표현이 달라도, 원 질문과 이미 계획된 조회에서 근거를 확보할 수 있으면 승인할 수 있다.
JSON 필드는 verdict(accept/revise), evidence(질문 또는 편집 대상 목표에서 그대로 인용한 구절), reason(판단 이유),
requirement(이 판단이 뒷받침하는 원래 계획 ID), extra_action(편집 때문에 원래 계획에 없던 행동이 생기는지)이다.
인용은 supplied_quotes에서 고를 수 있다. 원래 계획에 여러 호출이 있는 것은 정상이다. evidence에 미래 식별자를 적을 필요가 없다."""

SCHEMAS={
    **editor_feedback.SCHEMAS,
    "learn_local_edit_rule":obj({k:STR for k in ("add_when","delete_when","preserve")}),
    "edit_original_cot":obj({"edits":{"type":"array","maxItems":2,"items":{
        "type":"object","properties":{"op":{"type":"string","enum":["add","delete"]},"anchor":STR,"text":STR},
        "required":["op","text"],"additionalProperties":False}},"why":STR}),
    "judge_local_edit":obj({"verdict":{"type":"string","enum":["accept","revise"]},"evidence":STR,"reason":STR,
                            "requirement":STR,"extra_action":{"type":"boolean"}})}


def ask(system,material,name,validate,salt,budget=None):
    """같은 OSS 서버에서 검증된 함수 호출 형태로 응답을 받는다. 의미·출처 검사는 기존대로 수행한다."""
    from step_curriculum import Rejected
    schema=SCHEMAS[name]
    try:
        value,proof=request(system,material,name,schema,validate,int(data_digest([name,salt])[:7],16),
                            retry_hint="지정 함수 한 번으로 제출하세요. 검수 의견에 해당하는 내용만 바로잡으세요.",
                            revise_draft=name in ("learn_local_edit_rule","edit_original_cot"))
    except TeacherValidationExhausted as exc:
        raise Rejected(packed(exc.corrections)) from exc
    return value,{**proof,"material_sha256":data_digest(material),"system_sha256":data_digest(system),
                  "response_sha256":data_digest(value),"tool_schema_sha256":data_digest(schema)}


def operations_for(ops,slot):
    if slot not in ARMS:raise ValueError("Unknown edit condition")
    return [o for o in ops if slot==33 or slot==31 and o["op"]=="add" or slot==32 and o["op"]=="delete"]


def goal_of(row,spec):
    ix,note=steps(row)[0];rid=spec["target"]["requirement"]
    pos=next(i for i,t in enumerate(note["plan"]) if t["id"]==rid)
    return ix,note,pos,note["plan"][pos]["goal"]


def edited_text(old,ops):
    if not isinstance(ops,list) or len(ops)>2:raise ValueError("편집은 최대 두 개입니다")
    spans=[];kinds=set()
    for op in ops:
        kind=op.get("op") if isinstance(op,dict) else None
        if kind not in ("add","delete") or kind in kinds:raise ValueError("추가·삭제를 한 번씩만 제출하세요")
        kinds.add(kind)
        if (kind=="add" and set(op)!={"op","anchor","text"} or kind=="delete" and
                (set(op) not in ({"op","text"},{"op","anchor","text"},{"op","start","text"}) or op.get("anchor") not in (None,""))):
            raise ValueError("편집 필드를 확인하세요")
        val=op["text"];at=op["anchor"] if kind=="add" else val
        if kind=="add" and at=="$END":at=old
        if not isinstance(val,str) or not val.strip() or not isinstance(at,str) or not at.strip():
            raise ValueError("기존 목표의 유일한 원문 구절을 사용하세요")
        if "start" in op:
            start=op["start"]
            if type(start) is not int or start<0 or old[start:start+len(at)]!=at:raise ValueError("계산한 삭제 위치가 원문과 다릅니다")
        else:
            if old.count(at)!=1:raise ValueError("기존 목표의 유일한 원문 구절을 사용하세요")
            start=old.index(at)
        end=start+len(at)
        if kind=="add":
            if val.strip() in old:raise ValueError("원문 반복 대신 해당 판단의 구체적인 근거를 쓰세요")
            spans.append((end,end,val))
        else:spans.append((start,end,""))
    spans.sort()
    if any(x[1]>y[0] for x,y in zip(spans,spans[1:])):raise ValueError("추가·삭제 위치가 겹칩니다")
    out=old
    for start,end,text in reversed(spans):out=out[:start]+text+out[end:]
    if not out.strip() or ops and old.strip()==out.strip():raise ValueError("목표가 비거나 유효한 변경이 없습니다")
    required=r"[0-9]+(?:[.:-][0-9]+)*|첫\s*번째|두\s*번째|세\s*번째|최대|최소|미만|이상|이하|제외|내림차순|오름차순"
    if not set(re.findall(required,old))<=set(re.findall(required,out)):raise ValueError("원래 수치·순서·범위 조건을 보존하세요")
    return out


def apply(row,spec,ops):
    if not ops:return row
    ix,note,pos,old=goal_of(row,spec);new=edited_text(old,ops)
    # 다른 필드의 공백·이스케이프까지 그대로 복사한다. 정확히 해당 JSON 문자열 하나만 바꾼다.
    expected=copy.deepcopy(note);expected["plan"][pos]["goal"]=new
    source=row["messages"][ix]["content"];candidates=[]
    for m in re.finditer(r'"(?:\\.|[^"\\])*"',source):
        if json.loads(m[0])!=old:continue
        text=source[:m.start()]+json.dumps(new,ensure_ascii=False)+source[m.end():]
        if json.loads(text)==expected:candidates.append(text)
    if len(candidates)!=1:raise ValueError("판단 문구의 위치를 유일하게 찾을 수 없습니다")
    out=copy.deepcopy(row);out["messages"][ix]["content"]=candidates[0]
    return out


def protect(row,spec,ops,*,schema_names=()):
    from prompt_steps import binding_proof
    ix,note,pos,old=goal_of(row,spec)
    public=question_text(row)+" "+packed(note["plan"])
    added=" ".join(o["text"] for o in ops if o["op"]=="add")
    if added:
        # 원 계획에 쓰인 도구와 같은 도구라도 새 조회를 시키면 지도 정답과 어긋난다.
        new_call=r"(?:별도(?:로|의)?|추가(?:로|적인)?|다시|별개(?:로|의)?|새로운|새로|한\s*번\s*더)[^.,;()\n]{0,28}(?:조회|질의|검색|호출)|재\s*(?:조회|검색|호출|시도)|(?:조회|검색|호출)(?:를|을)?\s*(?:반복|추가)"
        if re.search(new_call,added):
            raise ValueError("추가 조회를 지시하지 말고 원래 반환에서 어떤 근거를 대조하는지만 쓰세요")
    tokens=r"[A-Za-z][A-Za-z0-9_./:-]*|[0-9]+(?:[.:-][0-9]+)*"
    def public_tokens(text):
        return {token.rstrip("./:-") for token in re.findall(tokens,text)}
    if public_tokens(added)-public_tokens(public)-set(schema_names):
        raise ValueError("질문과 원래 계획에 없는 식별자·필드·수치는 쓰지 마세요")
    def leaves(obj):
        if isinstance(obj,dict):
            for v in obj.values():yield from leaves(v)
        elif isinstance(obj,list):
            for v in obj:yield from leaves(v)
        elif isinstance(obj,str) and len(obj.strip())>=4:yield obj.strip()
    for m in row["messages"][ix+1:]:
        if m["role"]=="tool" and any(s in added and s not in public for s in leaves(json.loads(m["content"]))):
            raise ValueError("첫 계획에서 미래 반환값을 미리 쓰지 마세요")
    links,_=evidence_contract(row);rid=spec["target"]["requirement"]
    for s in (31,32,33):
        these=operations_for(ops,s);goal=edited_text(old,these)
        for link in links:
            if link["requirement"]==rid and these:
                task=note["plan"][pos]
                try:binding_proof([{"id":rid,"text":" ".join([*task["after"],task["tool"],old])}],[link])
                except ValueError:continue
                binding_proof([{"id":rid,"text":" ".join([*task["after"],task["tool"],goal])}],[link])


def rule_input(cycle, spec, topic):
    from qa_regenerate import aggregate
    from transition_retry import previous_regressions
    log=revision(cycle);p=profile(cycle)["aggregate"];ready=read(log/"review-ready.json")
    review=aggregate(log,cycle) if ready["verified_counts"] else {"groups":[],"previous_cot":previous_regressions(cycle)}
    counts=[{**x,"panel_n":p["cells"][x["cell"]]["n"]} for x in p["targets"] if x["topic"]==topic]
    parent=spec["parent"];prior=None
    if re.fullmatch(r"c0[12]-decision-3[123]",parent):
        ancestor=rule_file(revision(int(parent[1:3])),topic)
        if ancestor.is_file():prior=read(ancestor)["rule"]
    groups=[g for g in review["groups"] if g["type"]==TOPIC[topic]]
    previous=review.get("previous_cot") or {}
    contrasts=[{k:a[k] for k in ("focus","fixed_vs_winner","regressed_vs_winner")} for a in previous.get("arms",[])]
    return {"failure":TOPIC[topic],"execution_contract":CONTRACT,"previous_winning_rule":prior,
            "structure_fields":["calls","depth","width","forks (2=2+)","join present"],
            "observed":counts,"matched_review_groups":groups,"prior_arms_overall":contrasts,
            "original_training_matches":sum(x["topic"]==topic for x in spec["cases"])}


def validate_rule(topic,value):
    if set(value)!={"add_when","delete_when","preserve"}:raise ValueError("세 가지 근거 질문을 빠짐없이 쓰세요")
    for field,text in value.items():
        try:
            s=evidence_only(validate_general_text(text))
            if not s.endswith("?") or s.count("?")!=1:raise ValueError("한 개의 근거 질문을 물음표로 끝내세요")
            match=re.search(r"(?:호출|조회|검색|재시도)(?:을|를)?\s*(?:추가|삭제|제거|생성)",s)
            if match:raise ValueError(f"‘{match[0]}’ 대신 원 계획과 이미 관측한 결과 사이의 관계를 물으세요")
        except ValueError as exc:raise ValueError(f"{field}: {exc}") from exc
    check_method_scope(topic,value["add_when"],value["preserve"])


def rule_file(log,topic):
    reconsidered=log/f"structure-reconsidered-{topic}.json"
    if reconsidered.is_file():return reconsidered
    recovered=log/f"structure-recovery-{topic}.json"
    return recovered if recovered.is_file() else log/f"structure-rule-{topic}.json"


def rules_for(cycle,spec,create=False):
    log=revision(cycle);result={}
    for topic in sorted({v["topic"] for v in spec["cases"]}):
        path=log/("structure-rule-"+topic+".json");material=rule_input(cycle,spec,topic);first=material
        probes=[]
        def certify(v):
            validate_rule(topic,v)
            result=probe_method(topic,v,int(data_digest([cycle,topic,v])[:7],16))
            if not result["passed"]:raise ValueError("빈 결과·종료·식별자 반례와 충돌합니다. 기존 정답 행동을 보존하세요")
            probes.append(result)
        if not path.exists():
            if not create:raise ValueError("Missing archived OSS rule")
            from step_curriculum import Rejected
            try:
                v,receipt=ask(LEARN,material,"learn_local_edit_rule",certify,[cycle,topic],1900)
            except Rejected as exc:
                freeze(path,{"material":material,"rule":None,"feedback":str(exc),"system_sha256":data_digest(LEARN)})
            else:freeze(path,{"material":material,"rule":v,"receipt":receipt,"probe":probes[-1]})
        saved=read(path)
        if saved["material"]!=material:raise ValueError("Error evidence for this rule changed")
        system=LEARN
        if saved["rule"] is None:
            if not saved.get("feedback") or saved["system_sha256"]!=data_digest(LEARN):raise ValueError("Missing rule disposition")
            recovery=log/f"structure-recovery-{topic}.json"
            if not create and not recovery.is_file():result[topic]=None;continue
            system=RECOVER_RULE
            errors=json.loads(saved["feedback"])
            material={"review":material,"previous_submission_sha256":digest(path),
                      "reviewer_feedback":[s.split("수정할 직전 초안",1)[0][:220] for s in errors[-2:]]}
            if not recovery.exists():
                from step_curriculum import Rejected
                try:
                    v,receipt=ask(system,material,"learn_local_edit_rule",certify,[cycle,topic,"independent-repair"],1900)
                except Rejected as exc:
                    freeze(recovery,{"material":material,"rule":None,"feedback":str(exc),"system_sha256":data_digest(system)})
                else:freeze(recovery,{"material":material,"rule":v,"receipt":receipt,"probe":probes[-1]})
            saved=read(recovery)
            if saved["material"]!=material:raise ValueError("Unbound rule repair")
            if saved["rule"] is None:
                if not saved.get("feedback") or saved["system_sha256"]!=data_digest(system):raise ValueError("Unverified repair outcome")
                final=editor_feedback.reconsider_rule(cycle,topic,log,first,saved,certify,probes,create)
                if final is None:result[topic]=None;continue
                saved,material,system=final
        validate_rule(topic,saved["rule"]);probe=saved["probe"]
        if (not probe["passed"] or len(probe["expected"])!=2 or probe["expected"]!=probe["actual"]
                or not probe.get("receipt",{}).get("response_id")):raise ValueError("Unverified error pattern boundary")
        bind_receipt(saved["receipt"],system,material,saved["rule"]);result[topic]=saved["rule"]
    return cot_text.effective_rules(cycle,spec,result) if cot_text.active(cycle) else result


def material_for(item,choice):
    if data_digest(item["row"])!=choice["source_sha256"] or item["id"]!=choice["id"]:raise ValueError("Wrong original")
    row=item["row"];_,plan,pos,goal=goal_of(row,choice);task=plan["plan"][pos]
    turn=choice["target"]["turn"];decision=steps(row)[turn-1][1]["update"]
    if task["id"] not in decision["execute"]:raise ValueError("Decision focus is absent from the recorded execution")
    return {"original_training_qa":whole(row),"failure":TOPIC[choice["topic"]],"decision_phase":choice["phase"],
            "decision_focus":{"requirement":task["id"],"verbatim_goal":goal,"planned_tool":task["tool"],"after":task["after"],
                              "decision_turn":turn,"done":decision.get("done",[]),"execute":decision["execute"],
                              "remaining":decision["remaining"]}}


def judge_material(row,spec,material,proposal,rule):
    old=goal_of(row,spec)[3];question=question_text(row)
    # 생성기는 원본 전체를 받는다. 심사자는 실행용 시스템 지시를 제외한 원 질문과 모든 정답·반환을 자료로 읽는다.
    trajectory=[{"record":m["role"],"data":json.loads(m["content"])} for m in row["messages"] if m["role"] in ("assistant","tool")]
    excerpts=[x.strip() for x in re.split(r"(?<=[다요.?!])\s+",question) if x.strip()]
    return {"question":question,"recorded_trajectory":trajectory,"rule":rule,"proposal":proposal,
            "target":material["decision_focus"],"supplied_quotes":[old,*excerpts],
            "goals":{ARMS[s]:edited_text(old,operations_for(proposal["edits"],s)) for s in ARMS}}


def validate_judge(v,row,spec):
    if (set(v)!={"verdict","evidence","reason","requirement","extra_action"} or v["verdict"] not in ("accept","revise")
            or v["requirement"]!=spec["target"]["requirement"] or type(v["extra_action"]) is not bool
            or not isinstance(v["reason"],str) or not v["reason"].strip()):
        raise ValueError("근거와 판정 이유를 제출하세요")
    if v["verdict"]=="accept" and v["extra_action"]:raise ValueError("계획에 없는 호출이 필요한 편집은 보류하세요")
    if v["verdict"]=="accept" and (not isinstance(v["evidence"],str) or len(v["evidence"].strip())<2
            or not any(v["evidence"] in s for s in (question_text(row),goal_of(row,spec)[3]))):
        raise ValueError("인용 근거를 질문이나 해당 목표에서 그대로 찾을 수 없습니다")


def edit_one(item,spec,rule,retry,feedback=None):
    from step_curriculum import Rejected
    row=item["row"];material=material_for(item,spec);system=EDIT+"\n이번 오류의 리뷰 방법\n"+packed(rule);judgments=[]
    if feedback is not None:material["previous_review_to_address"]=feedback
    def check(proposal):
        if set(proposal)!={"edits","why"} or not isinstance(proposal["why"],str) or not proposal["why"].strip():
            raise ValueError("edits 배열과 처리 이유를 제출하세요")
        edited_text(goal_of(row,spec)[3],proposal["edits"]);protect(row,spec,proposal["edits"])
        jm=judge_material(row,spec,material,proposal,rule)
        v,receipt=ask(JUDGE,jm,"judge_local_edit",lambda a:validate_judge(a,row,spec),
                      [item["id"],data_digest(proposal)],1500)
        if v["verdict"]!="accept":raise ValueError(v["reason"][:350])
        judgments.append({"verdict":v,"receipt":receipt})
    try:
        proposal,receipt=ask(system,material,"edit_original_cot",check,[item["id"],retry[0]],2000)
    except Rejected as exc:
        return {"status":"withheld","edits":[],"feedback":str(exc)[:4000],"source_sha256":item["source_sha256"]}
    return {"status":"approved" if proposal["edits"] else "keep","edits":proposal["edits"],"proposal":proposal,
            "receipt":receipt,"judgment":judgments[-1],"source_sha256":item["source_sha256"],"editor_feedback":feedback}


def shared_edits(cycle,spec,items):
    from step_curriculum import fill
    import cot_quota
    if cot_quota.active(cycle):
        return cot_quota.generate(cycle,spec,items)
    log=revision(cycle);file=log/"structure-cot-edits.jsonl.gz"
    if not file.exists():
        index={v["id"]:v for v in spec["cases"]}
        text_mode=cot_text.active(cycle)
        with teacher(log,max_model_len=65536), units_db(cycle) as db:
            rules=rules_for(cycle,spec,create=True)
            # 전환 전에 만들어진 초안도 새 심사자가 같은 기준으로 읽는다. 예전 승인 자체로 게시되지 않는다.
            prior={i:json.loads(s) for kind in ("structure-cot-edit","structure-cot-repair")
                   for i,s in db.execute("select id,payload from units where kind=?",(kind,))}
            def work(item,retry):
                v=index[item["id"]]
                return editor_feedback.automatic_edit(item,v,rules[v["topic"]],None if text_mode else prior.get(item["id"]),
                                                       writer=cot_text.write if text_mode else None)
            rows=fill(db,"structure-cot-auto-audit",items,work)
        archive(file,({"id":k,**v} for k,v in sorted(rows.items())))
    return {v["id"]:v for v in stream(file)}


def generate(cycle,parent,version,slot):
    import cot_quota
    import reviewed_cot
    if slot!=30 and reviewed_cot.active(cycle):
        return reviewed_cot.generate(cycle,parent,version,slot)
    log=revision(cycle);spec=panel(cycle);items=stream(log/"full-qa-sources.jsonl.gz")
    if spec["parent"]!=parent:raise ValueError("Wrong original dataset")
    choices={v["id"]:v for v in spec["cases"]};edits=shared_edits(cycle,spec,items) if slot!=30 and items else {}
    rules={t:digest(rule_file(log,t)) for t in sorted({v["topic"] for v in spec["cases"]})} if slot!=30 else {}
    text_mode=cot_text.active(cycle) and slot!=30
    quota=slot!=30 and cot_quota.active(cycle)
    author=cot_text.QUOTA_SYSTEM if quota else cot_text.SYSTEM if text_mode else EDIT
    audit=editor_feedback.AUDIT+(cot_text.AUDIT_SUFFIX if text_mode else "")
    freeze(log/f"prompt-{slot}.json",{"authoring_protocol":PROTOCOL,"slot":slot,"condition":ARMS[slot],
           "panel_sha256":spec["panel_sha256"],"profile_sha256":spec["profile_sha256"],"rules":rules,
           "editor":author if slot!=30 else None,"judge":(audit if text_mode else JUDGE) if slot!=30 else None,"rule_system":LEARN if slot!=30 else None,
           **({"publication_judge":audit,"rule_diagnosis":editor_feedback.DIAGNOSE} if slot!=30 else {}),
           **({"text_writer":cot_text.PROTOCOL,"output_schema":cot_text.TEXT_SCHEMA} if text_mode else {}),
           **({"quota_protocol":cot_quota.PROTOCOL,"target_actual_edits":100,
               "scope_judge":editor_feedback.PLAN_AUDIT,"repair_output_schema":cot_text.ADD_REPAIR_SCHEMA} if quota else {})})
    target=log/(version+"-ledger.jsonl.gz")
    if not target.exists():
        rows=[]
        for item in items:
            k=item["id"];ops=operations_for(edits[k]["edits"],slot) if slot!=30 else []
            rows.append({"id":k,"source_sha256":item["source_sha256"],"ops":ops,
                         "result_digest":data_digest(apply(item["row"],choices[k],ops))})
        archive(target,rows)
    return verify(log,version,slot)


def verify(log,version,slot):
    import cot_quota
    import reviewed_cot
    if read(log/f"prompt-{slot}.json").get("prefix_protocol")==reviewed_cot.PROTOCOL:
        return reviewed_cot.verify(log,version,slot)
    cycle=int(version[1:3]);spec=panel(cycle);sources=log/"full-qa-sources.jsonl.gz";ld=log/(version+"-ledger.jsonl.gz")
    items=stream(sources);out=stream(ld);prompt=read(log/f"prompt-{slot}.json")
    cohort=spec["cases"];keys=[v["id"] for v in cohort]
    if (keys!=[v["id"] for v in items] or keys!=[v["id"] for v in out] or prompt["slot"]!=slot or
            prompt["authoring_protocol"]!=PROTOCOL or prompt["condition"]!=ARMS[slot] or prompt["panel_sha256"]!=spec["panel_sha256"]
            or prompt["profile_sha256"]!=profile(cycle)["aggregate_sha256"] or spec["profile_sha256"]!=prompt["profile_sha256"]
            or digest(sources)!=read(log/"scenarios.json")["archived_sources_sha256"]):
        raise ValueError("Unbound structural targeting or source ledger")
    rules={};edits={}
    text_mode=slot!=30 and prompt.get("text_writer")==cot_text.PROTOCOL
    quota=slot!=30 and prompt.get("quota_protocol")==cot_quota.PROTOCOL
    if quota and (not text_mode or prompt.get("target_actual_edits")!=100 or len(items)!=100):
        raise ValueError("Incomplete verified CoT treatment")
    if quota and (prompt.get("scope_judge")!=editor_feedback.PLAN_AUDIT or prompt.get("repair_output_schema")!=cot_text.ADD_REPAIR_SCHEMA):
        raise ValueError("Unbound review scope or repair schema")
    if slot!=30 and items:
        audit=editor_feedback.AUDIT+(cot_text.AUDIT_SUFFIX if text_mode else "")
        if (prompt["editor"],prompt["judge"],prompt["rule_system"],prompt.get("publication_judge"),prompt.get("rule_diagnosis"))!=(
                cot_text.QUOTA_SYSTEM if quota else cot_text.SYSTEM if text_mode else EDIT,audit if text_mode else JUDGE,LEARN,audit,editor_feedback.DIAGNOSE):
            raise ValueError("Unknown editor")
        if text_mode and (prompt.get("text_writer")!=cot_text.PROTOCOL or prompt.get("output_schema")!=cot_text.TEXT_SCHEMA):
            raise ValueError("Unknown CoT text schema")
        rules=rules_for(cycle,spec)
        if prompt["rules"]!={t:digest(rule_file(log,t)) for t in rules}:raise ValueError("Rule identity changed")
        all_rows=stream(log/(cot_quota.LEDGER if quota else "structure-cot-edits.jsonl.gz"));edits={e["id"]:e for e in all_rows}
        if set(edits)!=set(keys) or len(all_rows)!=len(keys):raise ValueError("Partial teacher coverage")
    by_topic={};outcomes=Counter();changed=0;op_count=Counter()
    for item,expected,arm in zip(items,cohort,out,strict=True):
        k=item["id"];row=item["row"];material=material_for(item,expected);ops=[];status="control"
        if slot!=30:
            edit=edits[k];topic=expected["topic"];rule=rules[topic];status=edit["status"]
            if edit["source_sha256"]!=expected["source_sha256"]:raise ValueError("Unbound teacher edit")
            if quota:
                cot_quota.verify_case(item,expected,cot_quota.case_rule(rule,edit["quota_review"]),edit)
                ops=operations_for(edit["edits"],slot)
            elif status=="withheld":
                if (edit["edits"] or not edit.get("feedback") or len(edit["review_history"])!=(0 if rule is None else 2)):
                    raise ValueError("Unsupported withheld edit")
            elif status in ("approved","keep"):
                if rule is None:raise ValueError("Approved edit without a verified rule")
                editor_feedback.verify_final(item,expected,rule,edit)
                if text_mode:
                    cot_text.verify_write(item,expected,rule,edit)
                else:
                    prop=edit["proposal"];judge=edit["judgment"];validate_judge(judge["verdict"],row,expected)
                    if judge["verdict"]["verdict"]!="accept" or prop["edits"]!=edit["edits"] or bool(edit["edits"])!=(status=="approved"):
                        raise ValueError("Judgment and edit differ")
                    if edit.get("editor_feedback") is not None:material["previous_review_to_address"]=edit["editor_feedback"]
                    bind_receipt(edit["receipt"],EDIT+"\n이번 오류의 리뷰 방법\n"+packed(rule),material,prop)
                    bind_receipt(judge["receipt"],JUDGE,judge_material(row,expected,material,prop,rule),judge["verdict"])
                    protect(row,expected,edit["edits"])
                ops=operations_for(edit["edits"],slot)
            else:raise ValueError("Unknown review result")
        updated=apply(row,expected,ops)
        if arm["ops"]!=ops or arm["source_sha256"]!=data_digest(row) or arm["result_digest"]!=data_digest(updated):
            raise ValueError("Stored training row differs from the approved local edits")
        changed+=bool(ops);op_count.update(o["op"] for o in ops);outcomes[status]+=1
        by_topic.setdefault(expected["topic"],Counter()).update(selected=1,changed=int(bool(ops)),withheld=int(status=="withheld"))
    return dict(authoring_protocol=PROTOCOL,condition=ARMS[slot],selected_originals=len(keys),actual_changed=changed,
                **({"quota_protocol":cot_quota.PROTOCOL,"all_edits_approved":len(keys),
                    "approved_ledger_sha256":digest(log/cot_quota.LEDGER)} if quota else {}),
                operations=dict(op_count),dispositions=dict(outcomes),by_topic=by_topic,verified_unchanged_trajectories=len(keys),
                source_ledger_sha256=digest(sources),panel_sha256=spec["panel_sha256"],profile_sha256=spec["profile_sha256"],
                generator_sha256=digest(log/f"prompt-{slot}.json"),ledger_sha256=digest(ld))
