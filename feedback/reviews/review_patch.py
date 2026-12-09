"""확인된 오답 한 가지를 학습 원본의 한 판단에 연결하고 같은 차이를 검산한다."""
import copy
import json
import re
from threading import Lock
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import date, timedelta

import cot_quota
import cot_text
import draft_review
import decision_prefix as prefix
from curriculum import STR, archive, obj
from decision_review import revision
from error_structure import ARMS, PROTOCOL as STRUCTURE
from local_cot import apply, edited_text, operations_for
from machine import teacher
from qa_panel import stream
from qa_regenerate import ask
from review_evidence import ARGUMENTS, IDS, SHAPES, review_bank, shape_group
from review_examples import EXAMPLES, original_steps
from review_methods import grounded_text
from review_grounding import (CLAUSE_PROTOCOL, PUBLIC_CONTRACT, clause_focus, comparison, public_contracts,
                              scope_probe, target_reading, training_period, validate_clause, validate_contract_wording)
from shared import data_digest, digest, first_model_receipt, freeze, put, read, steps, units_db
from step_curriculum import Rejected
from structure_panel import panel

VERSION = "structural_review_to_generator_3shot_v3"
PAIRED = "same_originals_add_delete_mixed_v1"
REQUEST_LOCKS = [Lock() for _ in range(64)]
RULES = "review-patch-rules.json"
DECISIONS = "review-patch-decisions.jsonl.gz"
COMPILE = """너는 CoT 생성 프롬프트의 편집자다. 세 예시는 오답 리뷰를 요청 구조에 따라 일반화한 후 작성 지시로 반영한 기록이다.
먼저 generalized_review에 어떤 요청 구조의 어떤 판단이 실패했는지 적는다. applies_when에는 적용할 조건, preserve_when에는 기존 절차가 맞는 반대 조건을 쓴다.
짧은 단일 요청의 조건 누락, 긴 직렬 경로의 선행 근거 단절, 병렬 분기의 개별 완료와 전체 완료를 구별한다. 깊은 작업의 단계를 줄이거나 독립 작업을 직렬화하지 않는다.
동일 구조의 성공 시도와 다른 구조에서의 관측도 살핀다. 구조와 오류의 동시 관측만으로 복잡성이 원인이라고 단정하지 않는다.
same_state_comparisons의 실제 판단 차이를 근거로 삼는다. prior_review_checks는 예전 OSS 점검 문장이다. 해당 구조의 관측이 뒷받침하는 부분만 일반화하고 문장을 복사하지 않는다.
decision_loads는 실패한 시점의 실행 가능 요구 수와 선행·합류 의존 수다. 문항 전체가 복잡해도 그 시점에 요구 하나만 남을 수 있다. observed_relationships에서 실제로 구별된 관계를 쓴다.
instruction_delta 자체가 그 판단을 구별해야 한다. 짧은 작업에는 필요한 조건이나 근거 하나만 연결한다. 직렬 작업에는 어느 선행 근거가 후속 판단을 가능하게 하는지를, 동시에 준비된 요구가 있는 병렬 작업에는 어떤 분기를 계속하거나 종료할지를 조건부로 기술한다. 미완료 요구는 근거가 있는지 확인한다. 없을 때 완료 근거를 작성하게 하지 않는다.
주제·서비스·도구·필드·회사·식별자·수치 예시는 출력하지 않는다. 주제를 바꿔도 적용되는 행동 관계를 한국어로 작성한다.
witness와 original_generator를 보고 해당 차이를 고칠 작성 단계 하나를 고른다. step과 직접 선행 단계 after_steps는 원본 번호를 선택한다.
instruction_delta에는 여러 독립 학습 문항에 적용할 생성 지시 한 문장만 적는다. 어떤 조건에서 어떤 근거를 대조할지를 간접문으로 쓴다. 정해진 문구·표시를 출력하게 하거나 따옴표로 예시 문장을 지정하지 않는다.
add_after는 해당 단계에 부족한 판단을 한 문장 보완한다. remove_duplicate는 같은 단계에서 정확히 반복된 문장 한 곳만 던다.
기존 지시가 관측된 오류를 이미 구체적으로 다루면 keep과 빈 instruction_delta를 제출한다. direction_summary에는 바뀌거나 유지되는 이유를 한 줄로 쓴다.
리뷰는 증거다. 성공·실패 실행을 비교하라는 지시나 결과가 이미 충족됐다는 문장을 작성자에게 전달하지 않는다.
조기 종료라면 현재 학습 질문의 각 요구에 반환 근거가 있는지, 준비된 독립 요구가 남는지를 조건으로 쓰게 한다.
출처 혼동은 요청 대상과 선행 결과의 대응으로 일반화한다. 수치 통계는 편집 근거이며 학습 지시에 옮길 내용이 아니다."""
RULE_JUDGE = """심사 대상은 오답 리뷰를 반영해 변경한 생성 프롬프트 한 단계다. 아래 관측은 실제 실행으로 검증됐다.
업무 주제를 바꿔도 같은 구조에 적용되는지, 짧은 요청이 불필요하게 길어지거나 병렬 요구가 직렬화되는지 본다.
일반화한 실패, 적용 조건, 원문 유지 조건이 실제 관측과 맞아야 한다. 복잡성이 실패 원인이라고 단정하거나 단일 문항의 세부사항을 쓰면 revise다.
적용 조건과 원문 유지 조건은 새 학습 문항에 대한 가정이다. 실제 사례 전부가 그 조건을 충족했다는 주장과 구별한다. 이전 점검 문장은 이 구조에서 확인한 실행 근거보다 우선하지 않는다.
instruction_delta만 읽어도 해당 판단 차이를 알아야 한다. 요약에만 구조가 남고 지시가 막연하거나, 미확보 근거를 적으라고 하거나, 단일 판단에 공통 체크리스트·정해진 경고 문구를 덧붙이면 revise다. 복합 요청에서도 오답 시점에 실제 남은 요구와 관계가 뒷받침하는 수정만 인정한다.
리뷰 속 실패 실행이나 다른 후보의 성공 결과 자체를 학습 문항에 쓰라고 하면 반드시 revise다. 개별 작성자는 비교 후보를 볼 수 없다.
원본 단계와 편집 후 단계를 대조해 새 지시가 관측된 차이를 가르치는지, 방향성 요약과 맞는지 확인한다. 나머지 지시와 실행 계약을 보존해야 한다.
keep은 그 차이를 이미 가르치는 근거가 기존 지시에 있거나 편집을 뒷받침할 근거가 부족할 때 승인한다.
개별 학습 문항은 이 단계의 입력이 아니다. 원문에 없는 자료·절차·판정 기준을 도입하면 revise다. 한국어 사유를 짧게 쓴다."""

AUDIT = """원 질문과 편집 전후의 한 목표를 독립적으로 검수한다. 세 판단을 모두 확인한다.
scope는 방향성 요약과 실제 변경이 같은 판단 하나를 다루며 지정 리뷰의 차이만 반영했는지, faithful은 원래 요청·산출물·정렬·의존성·호출 의미가 모두 보존됐는지,
grounded는 변경 구절이 인용한 공개 근거에서 도출되고 미래 결과를 미리 쓰지 않았는지 판정한다.
keep이면 원문으로 판단이 충분하거나 이 리뷰의 근거가 해당 원본에 부족한 경우만 통과시킨다.
판정 이유에 원문 또는 변경 구절과 판단 기준을 함께 적는다. 그럴듯하지만 다른 요구를 설명하는 문장은 반려한다."""
CHECK = """실제 결정 직전의 공개 이력과 편집된 판단 구절을 대조한다. actual은 두 선택지 중 원래 요구를 충족하는 행동이다.
opposite는 같은 판단 기준의 조건 하나가 달라진 가상 상황이다. 각 항목에서 적용되는 선택지를 고른다.
편집한 구절이 지정 차이를 설명하지 않거나 여러 행동을 동시에 지시하면 해당 답을 conflict로 제출한다."""
BLIND = """제공된 편집 구절만 읽고 두 판단 중 어느 쪽을 뒷받침하는지 고른다.
문구가 일반적인 확인만 요구하거나 두 해석이 모두 가능하면 conflict다. 빠진 정보를 상식으로 보충하지 않는다."""



def enum(values):
    return {"type": "string", "enum": list(values)}


RULE_SCHEMA = obj({"generalized_review":STR,"applies_when":STR,"preserve_when":STR,
                   "step":{"type":"integer"},"after_steps":{"type":"array","items":{"type":"integer"}},
                   "operation":enum(("add_after","remove_duplicate","keep")),"instruction_delta":STR,"direction_summary":STR})
RATING = obj({**{k: enum(["pass", "revise"]) for k in ("scope", "faithful", "grounded")}, "reason": STR})
RULE_RATING = obj({"verdict":enum(("accept","revise")),"reason":STR})
CHOICE = obj({k: enum(("a", "b", "conflict")) for k in ("actual", "opposite")})
BLIND_SCHEMA = obj({"clause":enum(("a","b","conflict"))})


def new_authoring(log):
    from reviewed_cot import LEDGER, LESSONS
    if (log/LEDGER).exists() or (log/LESSONS).exists():
        if (log/RULES).exists() or (log/DECISIONS).exists():
            raise ValueError("Two editing protocols share the same experiment directory")
        return False
    return True


def rule_input(key, pattern):
    """화이트리스트로 구조 통계와 실행 차이만 전달한다. 검산에 쓰는 개별 호출·필드·값은 이 경로에 없다."""
    keys=("topic","shape_group","observed_difference","reviewed_cases","distinct_workflows","stage_counts",
          "reference_counts","stratum","depth_range","width_range","with_join","same_failure_by_structure")
    return {"review_id":key,"structure":SHAPES[pattern["shape_group"]],**{k:pattern[k] for k in keys},
            **({"previous_feedback":pattern["previous_feedback"]} if "previous_feedback" in pattern else {}),
            **({"verified_lesson":pattern["verified_lesson"]} if "verified_lesson" in pattern else {}),
            "same_state_comparisons":pattern["same_state_comparisons"],"decision_loads":pattern["decision_loads"],
            "observed_relationships":pattern["observed_relationships"],
            "prior_review_checks":[{"role":entry["role"],"text":entry["text"]} for entry in pattern["prior_review_checks"]]}


def generator_input(wire, feedback=None):
    target = 5 if wire["topic"] in ("premature","empty_branch","repeat") else 2
    material={"witness":wire,"original_generator":original_steps(),"editable_steps":[target],"previous_content_review":feedback}
    if "previous_feedback" in wire:
        material["use_previous_trial"]=("직전 학습에서 이 유형에 쓴 지시와 회복·잔존 건수를 읽는다. 남은 오류의 조건과 "
            "원래 맞던 반대 조건을 구별하도록 실제 오답 근거에 맞게 판단 단계를 다시 편집한다. "
            "기존 지시를 그대로 반복하거나 관측하지 않은 실패 원인을 추가하지 않는다.")
    if "verified_lesson" in wire:
        material["transfer_requirement"]=("applies_when에 실제 실패 턴의 조건을 대입하면 참이어야 한다. 그 반대 상태는 preserve_when에 적는다. "
            "선행값이 이미 있다면 기다리는 단계를 넣지 말고 선택·계산·출처·호출 범위 중 관측에서 어긋난 판단 하나를 고친다. "
            "정확히 요청한 조회는 반환 영 건도 성공이다. 확인된 차이만 일반화해 instruction_delta에 반영한다.")
    return material


def apply_prompt_edit(raw, material):
    """단계 번호·선행 관계를 검산하고 복사한 원본의 한 지시만 패치한다."""
    fields = {"generalized_review","applies_when","preserve_when","step","after_steps","operation","instruction_delta","direction_summary"}
    if not isinstance(raw,dict) or set(raw)!=fields or type(raw["step"]) is not int or raw["step"] not in material["editable_steps"]:
        raise ValueError("리뷰에 대응하는 편집 가능 단계 하나를 고르세요")
    graph=material["original_generator"]
    slot=next(i for i,s in enumerate(graph) if s["step"]==raw["step"])
    current=graph[slot]
    if (not isinstance(raw["after_steps"],list) or any(type(n) is not int for n in raw["after_steps"])
            or raw["after_steps"]!=current["after_steps"]):
        raise ValueError("원래 생성 단계에 표시된 직접 선행 단계 번호를 옮기세요")
    wire=material["witness"]
    lesson=wire.get("verified_lesson")
    if lesson and raw["operation"]=="add_after":
        when=raw["applies_when"]
        if lesson in ("target_choice","ready_stop") and re.search(
                r"(?:선행\s*(?:조건|근거)|후속\s*요구|해당\s*요구|요구)가?\s*(?:이 |가 )?(?:아직\s*)?(?:준비되지|확보되지|갖춰지지)|선행\s*조건.{0,14}(?:아직\s*)?충족되지",when):
            raise ValueError("관측 시점에는 필요한 선행 근거가 이미 있었습니다. 미충족 선행 근거를 적용 조건으로 쓰지 마세요")
        if lesson=="target_choice" and not (re.search("지표|산식|계산|비교|집계",raw["instruction_delta"])
                                             and re.search("선택|대상|후보",raw["instruction_delta"])):
            raise ValueError("준비된 두 근거를 요청 기준으로 비교해 후속 대상을 정하는 차이를 담으세요")
    for value in [raw[k] for k in ("generalized_review","applies_when","preserve_when","direction_summary")]+(
            [raw["instruction_delta"]] if raw["operation"]=="add_after" else []):
        grounded_text(value,"MCP CoT")
        if re.search(r"[A-Za-z_0-9]|특허|논문|뉴스|기업명|종목코드|회의실|소장품|http",value.replace("MCP","").replace("CoT","")):
            raise ValueError("업무·도구·필드명과 수치를 빼고 요청 구조와 판단 관계만 한국어로 쓰세요")
    scope=raw["applies_when"]+" "+raw["generalized_review"]
    structure=wire["shape_group"]
    if (("parallel" in structure and not re.search(r"분기|병렬|독립|갈래",scope))
            or ("deep" in structure and not re.search(r"깊|여러\s*단계|긴|선행|후속|의존|연쇄|직렬",scope))
            or (structure=="short_serial" and not re.search(r"간단|단일|단순|짧|한\s*(?:가지|단계|번|개)",scope))):
        raise ValueError("관측된 요청 구조와 그 안에서 놓친 판단을 함께 표현하세요")
    original=current["instruction"]
    change=raw["instruction_delta"]
    if not isinstance(change,str):
        raise ValueError("변경 문구는 문자열이어야 합니다")
    if raw["operation"]=="keep" and not change:
        revised=original
    elif raw["operation"]=="remove_duplicate" and any(v["text"]==change for v in duplicate_spans(original).values()):
        op=next(v for v in duplicate_spans(original).values() if v["text"]==change)
        revised=edited_text(original,[op])
    elif raw["operation"]=="add_after":
        if (change.strip()!=change or change in original or len(change)>240 or
                len(re.split(r"[.!?。](?:\s+|$)",change.rstrip(".!?。")))!=1 or
                re.search(r"실행기|거부|채점|오류\s*(?:메시지|로그)|사후|해시\s*(?:계산|생성|검증)|외부\s*(?:검색|자료|조회)|재조회",change)):
            raise ValueError("원본에 없는 생성 지시 한 문장을 쓰고 학생의 호출 전에 확인할 근거만 다루세요")
        retrospective = (r"(?:실패|성공)(?:한|했[던다]|된)?\s*(?:비교\s*)?(?:실행|모델|후보|경로|사례)"
                         r"|비교\s*(?:실행|후보)|성공적으로\s*(?:충족|완료)|(?:실제\s*)?식별자(?:\s*값)?[를을]\s*명시")
        if re.search(retrospective,change):
            raise ValueError("비교 후보의 결과나 미관측 식별자 값을 적게 하지 말고 현재 학습 사례가 대조할 근거를 지정하세요")
        if wire["topic"] in ("premature","empty_branch") and not (
                re.search(r"남[은는아]|미완료|미충족|독립|요구별|각\s*요구",change)
                and re.search(r"근거|선행|결과|반환|준비",change)):
            raise ValueError("남은 요구와 그 요구의 완료 여부를 가르는 공개 근거를 연결하세요")
        if ("parallel" in structure and wire["topic"] in ("premature","empty_branch")
                and any(v["ready"]>1 for v in wire.get("decision_loads",[]))
                and not re.search(r"분기|병렬|독립|갈래|각\s*경로",change)):
            raise ValueError("동시에 준비된 요구가 있던 관측입니다. 독립 분기별 근거와 전체 종료를 구별하는 조건을 작성하세요")
        if re.search(r"""[‘’“”"'「」『』]|문구|상태\s*코드|경고\s*(?:표시|메시지)""",change):
            raise ValueError("따옴표와 고정 출력 문구 없이 어느 조건에서 어떤 근거를 대조할지만 설명하세요")
        revised=original+"\n"+change
    else:
        raise ValueError("원문 유지, 한 문장 보완, 확인된 중복의 삭제 중 하나를 선택하세요")
    return "\n".join(revised if i==slot else stage["instruction"] for i,stage in enumerate(graph)),revised


def compile_rule(key, evidence, db=None, saved=None):
    wire = rule_input(key,evidence)
    history = []
    feedback = None
    for i in range(3):
        material = generator_input(wire,feedback)
        if saved is None:
            draft = model_step(db,"compile_review_scope",COMPILE,material,RULE_SCHEMA,lambda v:apply_prompt_edit(v,material))
        else:
            draft = saved["history"][i]["draft"]
        if "unavailable" in draft:
            check_unavailable(draft,"compile_review_scope",COMPILE,material,RULE_SCHEMA)
            history.append({"draft":draft})
            return {"status":"withheld","history":history}
        instruction = draft["output"]
        rendered,changed = apply_prompt_edit(instruction,material)
        checked_reply(draft["receipt"],COMPILE,material,instruction,RULE_SCHEMA)
        audit = {**material,"proposed_edit":instruction,"edited_stage_text":changed}
        def rating(v):
            if not isinstance(v,dict) or set(v)!={"verdict","reason"} or v["verdict"] not in ("accept","revise") or not isinstance(v["reason"],str) or not v["reason"].strip():
                raise ValueError("작성 기준에 대한 판정과 사유가 필요합니다")
        judge = (model_step(db,"judge_review_scope",RULE_JUDGE,audit,RULE_RATING,rating) if saved is None
                 else saved["history"][i]["judge"])
        rating(judge["output"])
        checked_reply(judge["receipt"],RULE_JUDGE,audit,judge["output"],RULE_RATING)
        if judge["receipt"]["response_id"] == draft["receipt"]["response_id"]:
            raise ValueError("The writing instruction needs an independently requested review")
        entry={"draft":draft,"judge":judge};history.append(entry)
        accepted=judge["output"]["verdict"]=="accept"
        reason=judge["output"]["reason"]
        if accepted and wire.get("verified_lesson") and instruction["operation"]!="keep":
            exam,expected=scope_probe(wire["verified_lesson"],instruction,data_digest)
            system=("주어진 생성 지시만 읽고 각 상황에서 근거가 있는 다음 행동을 고른다. "
                    "적용 조건이 상황과 어긋나거나 지시만으로 행동을 구별할 수 없으면 insufficient다. "
                    "x와 y는 서로 독립이다. 근거가 있는 원문 필드를 claim_source에서 고른다.")
            sources=("applies_when","preserve_when","instruction_delta")
            schema=obj({"x":enum(("a","b","insufficient")),"y":enum(("a","b","insufficient")),"claim_source":enum(sources)})
            def valid(v):
                if (set(v)!={"x","y","claim_source"} or any(v[k] not in ("a","b","insufficient") for k in ("x","y"))
                        or v["claim_source"] not in sources or not instruction[v["claim_source"]].strip()):
                    raise ValueError("Select a source from the proposed rule and an action for each situation")
            probe=(model_step(db,"check_rule_direction",system,exam,schema,valid) if saved is None
                   else saved["history"][i]["direction"])
            entry["direction"]=probe
            if "unavailable" in probe:
                check_unavailable(probe,"check_rule_direction",system,exam,schema);accepted=False
            else:
                valid(probe["output"]);checked_reply(probe["receipt"],system,exam,probe["output"],schema)
                if probe["receipt"]["response_id"] in (judge["receipt"]["response_id"],draft["receipt"]["response_id"]):
                    raise ValueError("The false-positive probe must use an independent response")
                accepted=all(probe["output"][k]==v for k,v in expected.items())
            if not accepted:reason="실제 실패 조건과 반대 조건에 지시를 대입하면 올바른 행동 쌍이 재현되지 않는다. 적용 조건과 유지 경계를 다시 작성한다."
        if accepted:
            return {"status":"kept" if instruction["operation"]=="keep" else "accepted","history":history,
                    "instruction":instruction,"generator_system":rendered,"receipt":draft["receipt"]}
        feedback = {"previous_instruction":instruction,"reason":reason}
    return {"status":"withheld","history":history}


def checked_reply(proof, system, wire, raw, schema):
    from reviewed_cot import check_receipt
    check_receipt(proof, system, wire, raw, schema)
    if proof.get("examples_sha256") != (data_digest(EXAMPLES) if system==COMPILE else None):
        raise ValueError("Only the review-to-prompt request may contain the three demonstrations")


def rules_for(cycle, spec, create=False):
    log = revision(cycle)
    path = log / RULES
    legacy_bank = path.is_file() and "state_protocol" not in read(path)["bank"]
    bank = review_bank(cycle,legacy_state=True) if legacy_bank else review_bank(cycle)
    topics = {v["topic"] for v in spec["cases"]}
    fields = {k:v for k,v in bank["patterns"].items() if v["topic"] in topics and v["reviewed_cases"]>=2
              and sum(v["reference_counts"].values())==v["reviewed_cases"]}
    if create and not path.exists():
        with closing(units_db(cycle)) as db:
            compiled = {k:compile_rule(k,e,db) for k,e in fields.items()}
        freeze(path, {"protocol": VERSION, "bank": bank, "compiler": COMPILE, "rule_judge":RULE_JUDGE,"compiled": compiled})
    saved = read(path)
    if (saved["protocol"] != VERSION or saved["compiler"] != COMPILE or saved["rule_judge"] != RULE_JUDGE or saved["bank"] != bank
            or set(saved["compiled"]) != set(fields)):
        raise ValueError("The compiled writing instructions do not match this cycle's verified reviews")
    for key, rule in saved["compiled"].items():
        if compile_rule(key,fields[key],saved=rule) != rule:
            raise ValueError("The final prompt rule differs from its independent review")
    return saved


def eligible_bank(rules):
    return {"patterns":{k:v for k,v in rules["bank"]["patterns"].items()
                        if rules["compiled"].get(k,{}).get("status")=="accepted"}}


def duplicate_spans(old):
    """삭제 후에도 같은 완전한 원문 문장/구절이 남는 경우만 후보로 제공한다."""
    choices = {}
    parts = list(re.finditer(r"[^.!?。]+[.!?。]?", old))
    for i, part in enumerate(parts):
        phrase = part.group().strip().rstrip(".!?。").strip()
        if phrase and any(p.group().strip().rstrip(".!?。").strip() == phrase for p in parts[:i]):
            choices[f"d{i}"] = {"op": "delete", "start": part.start(), "text": part.group()}
    return choices


def alternate_argument(key, value, state):
    for c in reversed(state["earlier_calls"]):
        other = c["arguments"].get(key)
        if type(value) is type(other) and other != value:
            return other
    if type(value) is int:
        if key == "year_from":
            return value - 1
        if key == "limit":
            return value - 1 if value > 1 else value + 1
        return value + 1
    if key in ("date_from", "date_to_exclusive"):
        try:
            return (date.fromisoformat(value) + timedelta(days=-1 if key == "date_from" else 1)).isoformat()
        except (TypeError, ValueError):
            return None
    return None


def make_contrast(row, case, witness):
    """대조 선택지는 학습 원본에서만 만든다. 이 함수의 이력·값은 작성자에게 전달되지 않는다."""
    ix, gold, state = prefix.target_state(row, case)
    note = json.loads(row["messages"][ix]["content"])
    gold = {"name": gold["name"], "arguments": gold["arguments"]}
    rid = case["target"]["requirement"]
    plan = {p["id"]: p for p in steps(row)[0][1]["plan"]}
    parents = set(plan[rid]["after"])
    rel, key = witness["relation"], witness["field"]
    rel={"ready_stop":"unfinished","empty_independent":"independent"}.get(rel,rel)
    opposite = None
    if rel in ("target_choice","scope_carry"):
        previous=[]
        for i,step in steps(row):
            if i>=ix:break
            for req,result,call in zip(step["update"]["execute"],json.loads(row["messages"][i+1]["content"])["results"],step["tool_calls"],strict=True):
                if req in parents or rel=="scope_carry":
                    previous.append({"id":req,"arguments":call["arguments"],"output":result["output"]})
        foil=copy.deepcopy(gold)
        question=prefix.plan_prefix(row,case)["question"]
        if rel=="target_choice":
            if gold["name"]!="search_company_patents":return None
            calc=comparison(question,previous)
            if not calc or calc["choice"]!=gold["arguments"].get("stock_code"):return None
            foil["arguments"]["stock_code"]=calc["other"]
            basis={"metric":calc["metric"],"observed_series":calc["series"],"source_requirements":sorted(parents)}
            state={**state,"observed_series":calc["series"]}
            opposite=("같은 두 자료에서 우열의 방향만 반대로 바뀌었다. 이제 반대 후보를 선택하라는 요청이다.",foil,gold)
        else:
            matched=training_period(question,gold,previous)
            if matched is None:return None
            different,mode,start,end,changed_request=matched
            foil["arguments"]=different
            basis={"period_scope":mode,"prior_period":[start,end],"target_requirement":rid,
                   "observed_aggregates":[a["id"] for a in previous if a["output"].get("year_counts")]}
            opposite=(changed_request,foil,gold)
    elif rel=="argument_source":
        value=gold["arguments"].get(key)
        if not isinstance(value,str) or not value.strip():return None
        question=prefix.plan_prefix(row,case)["question"]
        facts=[f for f in state["facts"] if isinstance(f.get("value"),str) and f["value"].strip()]
        origin=next((f for f in facts if f["value"]==value),None)
        if origin is None and value not in question:return None
        alternative=next((f for f in facts if f["value"]!=value and f["pointer"].rsplit("/",1)[-1] in ("title","stock_code","cn","applicate_number","url_md5","keyword")),None)
        if alternative is None:return None
        foil=copy.deepcopy(gold);foil["arguments"][key]=alternative["value"]
        basis={"field":key,"expected_origin":origin["pointer"] if origin else "user_question","correct_value":value,
               "alternative_origin":alternative["pointer"]}
        opposite=({"changed_user_constraint":{key:alternative["value"]},"other_constraints":"원래 요청과 동일"},foil,gold)
    elif rel in ("foreign_field", "unobserved"):
        if key not in gold["arguments"]:
            return None
        prior = {}
        for i, turn in steps(row):
            if i >= ix:
                break
            results = json.loads(row["messages"][i+1]["content"])["results"]
            for req, result in zip(turn["update"]["execute"], results, strict=True):
                if req in parents:
                    prior[result["call_id"]] = req
        origin = [f for f in state["facts"] if f["call_id"] in prior and f["pointer"].endswith("/"+key)
                  and f.get("value") == gold["arguments"][key]]
        if len(origin) != 1:
            return None
        if rel == "foreign_field":
            values = [f["value"] for f in state["facts"] if f["pointer"].endswith("/"+witness["wrong_field"])
                      and isinstance(f.get("value"), str) and f["value"] and f["value"] != gold["arguments"][key]]
            if not values:
                return None
            wrong = values[0]
        else:
            wrong = "미관측_식별자"
            if any(f.get("value") == wrong for f in state["facts"]):
                return None
        foil = copy.deepcopy(gold)
        foil["arguments"][key] = wrong
        basis = {"source_requirement": prior[origin[0]["call_id"]], "source_pointer": origin[0]["pointer"], "field": key}
        opposite = ("선행 결과에서 요청 대상의 해당 필드만 아직 확보되지 않았다.",
                    "해당 값이 관측될 때까지 이 상세 호출을 보류", "다른 값으로 같은 상세 호출을 수행")
    elif rel == "argument":
        if key not in gold["arguments"]:
            return None
        wrong = alternate_argument(key, gold["arguments"][key], state)
        if wrong is None:
            return None
        foil = copy.deepcopy(gold)
        foil["arguments"][key] = wrong
        basis = {"field": key, "requested_value": gold["arguments"][key]}
        opposite = ({"changed_user_constraint": {key: wrong}, "other_constraints": "원래 요청과 동일"}, foil, gold)
    elif rel in ("unfinished", "independent", "dependency"):
        if not set(plan[rid]["after"]) <= set(note["update"]["done"]):
            return None
        if rel == "dependency" and not parents:
            return None
        if rel == "independent":
            prior_note = next((t for i,t in reversed(steps(row)) if i < ix), None)
            prior_obs = json.loads(row["messages"][ix-1]["content"]).get("results", [])
            empty = {r for r, o in zip(prior_note["update"]["execute"], prior_obs, strict=True)
                     if isinstance(o["output"], dict) and (o["output"].get("rows") == [] or o["output"].get("found") is False)} if prior_note else set()
            ancestors = set()
            pending = list(parents)
            while pending:
                parent = pending.pop()
                if parent not in ancestors:
                    ancestors.add(parent)
                    pending.extend(plan[parent]["after"])
            if not empty or empty & ancestors:
                return None
        foil = {"decision": "선행 조건 미충족으로 이 요구를 보류"} if rel == "dependency" else {"stop": True}
        basis = {"requirement": rid, "parents": sorted(parents), "ready": True}
        opposite = (("이 요구에 필요한 선행 결과만 아직 관측되지 않았다.", foil, gold) if rel == "dependency" else
                    ("마지막 남은 요구까지 근거를 확보했다. 다른 독립 요구도 남지 않았다.", foil, gold))
    elif rel == "repeated":
        earlier = [{"name": c["tool"], "arguments": c["arguments"]} for c in reversed(state["earlier_calls"])]
        foil = next((c for c in earlier if c["name"] == gold["name"] and c != gold), None)
        if foil is None:
            return None
        basis = {"requirement": rid, "different_fields": sorted(k for k in gold["arguments"].keys() | foil["arguments"].keys()
                                                               if gold["arguments"].get(k) != foil["arguments"].get(k))}
        opposite = ("같은 대상·조건의 근거도 확보했고 다른 요구도 모두 끝났다.", {"stop": True}, gold)
    else:
        raise ValueError("Unknown verified review relation")
    return {"index": ix, "state": state, "gold": gold, "foil": foil, "basis": basis, "opposite": opposite}


def supported_pattern(pattern):
    return (pattern["reviewed_cases"]>=2 or pattern.get("paired_regression_only") or
            pattern.get("previous_feedback",{}).get("paired_outcomes",{}).get("regressed",0)>0)


def select_target(item, base, bank):
    patterns=bank["patterns"]
    shape=base.get("shape") or prefix.opportunities(item["row"])[0]
    keys=sorted(k for k,v in patterns.items() if v["topic"]==base["topic"] and supported_pattern(v)
                and v["shape_group"]==shape_group(shape) and k==base.get("review_id",k))
    if not keys:
        return None
    for target in prefix.decision_choices(item["row"], base):
        case = {**base, "target": target}
        _,gold,state=prefix.target_state(item["row"],case)
        fields={f["pointer"].rsplit("/",1)[-1] for f in state["facts"] if isinstance(f.get("value"),str)}
        for key in keys:
            for relation in patterns[key]["relation_types"]:
                bindings=[("","")]
                if relation in ("foreign_field","unobserved"):
                    bindings=[(k,other) for k in IDS if k in gold["arguments"]
                              for other in (sorted(fields.intersection(IDS)-{k}) if relation=="foreign_field" else [""])]
                if relation=="argument":
                    request=prefix.plan_prefix(item["row"],case)["question"]
                    bindings=[(k,"") for k in sorted(ARGUMENTS.intersection(gold["arguments"]))
                              if str(gold["arguments"][k]).strip() and str(gold["arguments"][k]) in request]
                if relation=="argument_source":
                    bindings=[(k,"") for k in ("query","term","company_name","stock_code","cn","url_md5","applicate_number")
                              if gold["arguments"].get(k)]
                for field,other in bindings:
                    witness={"relation":relation,"field":field,"wrong_field":other}
                    contrast=make_contrast(item["row"],case,witness)
                    if contrast is not None:
                        return case,key,{**contrast,"witness":witness}
    return None


def deletion_spans(old):
    """Offer a single separable clause; a second judge must locate its meaning in the retained text."""
    spans=duplicate_spans(old)
    for part in re.finditer(r"[^.!?。;；,，]+(?:[.!?。;；,，]|$)",old):
        phrase=part.group()
        remainder=old[:part.start()]+old[part.end():]
        if len(phrase.strip())<5 or len(remainder.strip())<5:continue
        proposal={"op":"delete","start":part.start(),"text":phrase}
        try:cot_text.validate_change(old,[proposal])
        except ValueError:continue
        spans.setdefault("p"+str(part.start()),proposal)
    return spans


def authoring(item, case, key, rules, feedback,kind=None,contrast=None):
    plan=prefix.plan_prefix(item["row"],case)
    rid=plan["planned_requirement"]
    goal=plan["sources"][rid]
    evidence=rules["bank"]["patterns"][key]
    rule=rules["compiled"][key]
    # 개별 작성자의 시스템 프롬프트는 상위 단계에서 승인한 결과 그대로다.
    system=rule["generator_system"]
    if system!=apply_prompt_edit(rule["instruction"],generator_input(rule_input(key,evidence)))[0]:
        raise ValueError("The per-item writer must use the approved generator prompt verbatim")
    allowed=[k for k,v in plan["sources"].items() if v["kind"]=="user_request" or k in [rid,*goal["after"]]]
    general=rule["instruction"]
    lesson={"type":evidence["topic"],"observed_errors":{key:{k:general[k] for k in ("generalized_review","applies_when","preserve_when")}},
            "previous_review_questions":[]}
    wire=prefix.writer_wire(plan,lesson,feedback)
    if evidence.get("verified_lesson") and contrast:
        wire["edit_focus"]=clause_focus(contrast,plan,original_request=case.get("source_scope")=="original_request")
    spans=deletion_spans(goal["text"]) if kind=="delete" else duplicate_spans(goal["text"])
    wire["deletion_options"]={k:v["text"] for k,v in spans.items()} if kind!="add" else {}
    if kind:
        wire["independent_condition"]=kind
        wire["edit_request"]=("질문과 원문에 근거한 판단 하나만 보완한다. 근거가 없으면 원문을 유지한다." if kind=="add" else
                              "원문에 같은 판단 근거가 남는 경우에만 한 구절을 삭제한다. 고유한 요구면 원문을 유지한다.")
    if case.get("writing_contract")==PUBLIC_CONTRACT:
        wire["mcp_contracts"]=public_contracts(item["row"],plan)
        wire["contract_scope"]=("현재 목표의 판단에 필요한 내용만 쓴다. 도구 설명에서 인수의 출처와 반환값의 단위를 확인한다. "
            "목록 전체의 건수와 각 행의 필드를 구분하고, 사람이 보는 값과 상세 호출의 키를 구분한다. 이미 있는 산출물 목록은 반복하지 않는다.")
        if case.get("previous_clause"):wire["previous_draft_for_review"]=case["previous_clause"]
        if case.get("contract_revision"):wire["previous_draft_issue"]=case["contract_revision"]
    if case.get("feedback_protocol")==draft_review.PROTOCOL:
        draft_review.writer_request(wire,contrast["witness"]["relation"])
    schema=obj({"addition":enum([""]) if kind=="delete" else STR,"remove":enum(["keep",*wire["deletion_options"]]),
                "review_evidence":enum([key]),"sources":{"type":"array","items":enum(allowed),"minItems":1,"maxItems":3}})
    return system,wire,schema


def edits(raw, wire, witness):
    plan=wire["public_plan"];rid=plan["planned_requirement"];goal=plan["sources"][rid]
    if not isinstance(raw,dict) or set(raw)!={"addition","remove","review_evidence","sources"}:
        raise ValueError("원래 작성 형식의 네 필드만 제출하세요")
    allowed={k for k,v in plan["sources"].items() if v["kind"]=="user_request" or k in [rid,*goal["after"]]}
    refs=raw["sources"]
    if (raw["review_evidence"] not in wire["review_based_improvement"]["observed_errors"] or
            not isinstance(refs,list) or not 1<=len(refs)<=3 or not all(isinstance(k,str) and k in allowed for k in refs)
            or len(refs)!=len(set(refs)) or not isinstance(raw["addition"],str)):
        raise ValueError("이번 리뷰와 원 질문·선행 목표에 있는 출처를 선택하세요")
    add,remove=raw["addition"].strip(),raw["remove"]
    if not add and remove=="keep":
        return []
    old=goal["text"]
    if not add and remove in wire["deletion_options"]:
        spans=deletion_spans(old) if wire.get("independent_condition")=="delete" else duplicate_spans(old)
        ops=[spans[remove]]
    elif add and remove=="keep" and len(add)<=240:
        if refs==[rid] or len(re.split(r"[.!?。](?:\s+|$)",add.rstrip(".!?。")))!=1 or "\n" in add:
            raise ValueError("질문·선행 목표에 근거한 판단 한 문장만 보완하세요")
        prefix.plan_language(add)
        if "edit_focus" in wire:validate_clause(add,refs,wire["edit_focus"])
        if "mcp_contracts" in wire:validate_contract_wording(add,wire["mcp_contracts"]["target"])
        order=r"(?:피인용(?:\s*(?:수|횟수))?|인용\s*수|최신|날짜)\s*(?:(?:를|을|에)\s*)?(?:(?:따른|기준으로)\s*)?(?:정렬|오름차순|내림차순|순으로)"
        terms=re.findall(order,add)
        if terms and (witness["field"] not in ("sort","sort_by","order_by") or
                      any(s not in plan["question"] and s not in old for s in terms)):
            raise ValueError("다른 인수의 리뷰로 원래 정렬 조건을 바꿀 수 없습니다")
        ops=[{"op":"add","anchor":"$END","text":(" " if old.rstrip().endswith((".","?","!")) else ". ")+add}]
    else:
        raise ValueError("한 지점만 수정하거나 원문을 유지하세요")
    if wire.get("independent_condition",ops[0]["op"])!=ops[0]["op"]:
        raise ValueError("The proposed edit belongs to a different experimental arm")
    cot_text.validate_change(old,ops)
    return ops


def probe(item, case, ops, witness, review_id):
    updated = apply(item["row"],case,ops)
    data = make_contrast(updated,case,witness)
    rid = case["target"]["requirement"]
    cue = prefix.plan_prefix(updated,case)["sources"][rid]["text"]
    questions, expected = {}, {}
    def test(name, state, right, wrong):
        flip = int(data_digest([VERSION,item["id"],review_id,name])[:8],16) % 2
        questions[name] = {"state":state, "options":dict(zip(("a","b"), (wrong,right) if flip else (right,wrong)))}
        expected[name] = "b" if flip else "a"
    test("actual",data["state"],data["gold"],data["foil"])
    test("opposite",*data["opposite"])
    actual = {"review_id":review_id, "goal":cue, "question":prefix.plan_prefix(updated,case)["question"],
              "checks":dict(questions)}
    rel, field = witness["relation"], witness["field"]
    if rel in ("foreign_field","unobserved"):
        right = f"요청한 대상과 순위에 맞는 선행 결과의 {field}를 상세 조회에 대응시킨다."
        wrong = (f"다른 출처의 {witness['wrong_field']} 값으로 같은 상세 대상을 지정할 수 있다."
                 if rel == "foreign_field" else "선행 결과에 없는 식별자도 상세 대상을 지정할 수 있다.")
    elif rel=="target_choice":
        right,wrong="두 후보에 요청한 같은 지표를 계산하고 우열에 맞는 대상만 후속 조회한다.","어느 후보가 대상인지 비교하지 않고 선행 조회가 끝나는지만 기다린다."
    elif rel=="scope_carry":
        right,wrong="앞 단계만의 기간과 후속 조회 자체의 조건을 구분한다.","앞 단계의 기간을 후속 조회에도 자동으로 복사한다."
    elif rel=="argument_source":
        right,wrong="질문이 지정한 출처의 값을 다음 조회 인수에 대응한다.","같은 주제의 다른 값도 지정한 조회 인수로 대체할 수 있다."
    elif rel == "argument":
        right, wrong = ({field:data[k]["arguments"][field]} for k in ("gold","foil"))
    elif rel == "dependency":
        right, wrong = "필요한 선행 결과가 확보되면 후속 요구가 준비된다.", "선행 결과가 없어도 후속 요구가 준비된다."
    elif rel == "repeated":
        right, wrong = "이미 확보한 동일 조건의 조회와 남은 다른 조건을 구별한다.", "대상이 같으면 조건이 달라도 동일한 조회로 처리한다."
    else:
        right, wrong = "다른 준비된 요구의 근거가 남으면 계속한다.", "한 분기의 반환을 받으면 다른 요구의 근거가 남아도 끝낸다."
    # 이 별도 요청에는 질문, 원 계획, 리뷰 ID, 정답 값에 대한 표시, 근거 경로가 들어가지 않는다.
    change = next((v["text"].strip(". ") for v in ops if v["op"] == "add"),cue)
    test("clause",change,right,wrong)
    blind = {"changed_clause":change,"options":questions["clause"]["options"]}
    return actual, {k:expected[k] for k in ("actual","opposite")}, blind, {"clause":expected["clause"]}


def validate_rating(raw):
    if (not isinstance(raw,dict) or set(raw) != {"scope","faithful","grounded","reason"}
            or any(raw[k] not in ("pass","revise") for k in ("scope","faithful","grounded"))
            or not isinstance(raw["reason"],str) or not raw["reason"].strip()):
        raise ValueError("세 항목의 판정과 짧은 근거가 필요합니다")


def input_key(name,system,wire,schema):
    return data_digest([VERSION,name,system,wire,schema,EXAMPLES if name=="compile_review_scope" else ()])


def check_unavailable(saved,name,system,wire,schema):
    if (set(saved)!={"unavailable","input_sha256","batches"} or saved["unavailable"]!="no_valid_draft"
            or saved["input_sha256"]!=input_key(name,system,wire,schema) or saved["batches"]<3):
        raise ValueError("Unresolved draft belongs to another writing input")


def model_step(db, name, system, wire, schema, validate):
    """같은 입력의 완성된 응답만 재사용한다. 심사 서식 오류는 동일 초안·동일 심사에서 재개한다."""
    key = input_key(name,system,wire,schema)
    with REQUEST_LOCKS[int(key[:8],16) % len(REQUEST_LOCKS)]:
        return _model_step(db,name,system,wire,schema,validate,key)


def _model_step(db,name,system,wire,schema,validate,key):
    from reviewed_cot import saved_unit
    examples = EXAMPLES if name == "compile_review_scope" else ()
    saved = saved_unit(db,VERSION+"."+name,key)
    if saved and "unavailable" in saved:
        check_unavailable(saved,name,system,wire,schema)
        return saved
    if saved is None:
        prior = db.execute("SELECT count(*) FROM units WHERE kind=? AND id LIKE ?",
                           (VERSION+".retry",key+".%")).fetchone()[0]
        for n in range(prior,prior+3):
            try:
                raw,proof = ask(system,wire,name,validate,[key,n],1200,output_schema=schema,examples=examples)
                break
            except Rejected as exc:
                first_model_receipt(db,VERSION+".retry",f"{key}.{n}",{"stage":name,"feedback":str(exc)[:1200]})
        else:
            if name in ("patch_writer","compile_review_scope","check_rule_direction"):
                saved={"unavailable":"no_valid_draft","input_sha256":key,"batches":prior+3}
            else:
                saved = saved_unit(db,VERSION+"."+name,key)
                if saved is None:
                    raise RuntimeError(f"{name} response could not be validated. The preceding stages remain saved for this exact input.")
        if saved is None:
            validate(raw)
            checked_reply(proof,system,wire,raw,schema)
            saved = {"output":raw,"receipt":proof}
        saved = first_model_receipt(db,VERSION+"."+name,key,saved)
    if "unavailable" in saved:
        check_unavailable(saved,name,system,wire,schema)
        return saved
    validate(saved["output"])
    checked_reply(saved["receipt"],system,wire,saved["output"],schema)
    return saved


def check_case(item, base, rules, create=False, db=None, archived=None,kind=None,*,capture_drafts=None):
    if item["source_sha256"] != data_digest(item["row"]) or item["source_sha256"] != base["source_sha256"]:
        raise ValueError("Training original changed")
    binding = dict(id=item["id"],source_sha256=item["source_sha256"],protocol=VERSION,
                   rules_sha256=data_digest(rules))
    corrected=bool(rules["bank"].get("review_protocol"))
    modern=base.get("feedback_protocol")==draft_review.PROTOCOL
    if modern and (not corrected or base.get("writing_contract")!=PUBLIC_CONTRACT):
        raise ValueError("The structured review requires the published tool contract")
    if corrected:binding["clause_protocol"]=CLAUSE_PROTOCOL
    if kind:
        if kind not in ("add","delete"):raise ValueError("Unknown independent edit")
        binding["independent_condition"]=kind
    selected = select_target(item,base,eligible_bank(rules))
    history = []; deliveries=[]
    def finish(status, reason, target, key, ops):
        result = {**binding,"status":status,"reason":reason,"target":target,"review_id":key,"edits":ops,"history":history}
        if modern:result.update(feedback_protocol=draft_review.PROTOCOL,feedback_deliveries=deliveries)
        if archived is not None and result != archived:
            raise ValueError("Edit ledger does not reproduce from the confirmed review and original")
        if create:
            keyparts=[item["id"],base,rules["bank"].get("reviews_sha256")]
            if corrected:keyparts.append(CLAUSE_PROTOCOL)
            put(db,VERSION+"."+status,data_digest(keyparts+([kind,data_digest(rules)] if kind else [])),
                {"id":item["id"],"reason":reason,"decision_sha256":data_digest(result)})
        return result
    if selected is None:
        return finish("keep","no_matching_verified_difference",base["target"],None,[])
    case, key, contrast = selected
    witness = contrast["witness"]
    feedback = None
    for attempt in range(3):
        saved = {} if create else archived["history"][attempt]
        used=set()
        def step(stage, system, wire, schema, validate):
            used.add(stage)
            if create:
                saved[stage] = model_step(db,"patch_"+stage,system,wire,schema,validate)
            result = saved[stage]
            if stage=="writer" and "unavailable" in result:
                check_unavailable(result,"patch_writer",system,wire,schema)
                return None
            validate(result["output"])
            checked_reply(result["receipt"],system,wire,result["output"],schema)


            return result["output"]
        system, wire, schema = authoring(item,case,key,rules,feedback,kind,contrast)
        if kind=="delete" and not wire["deletion_options"]:
            return finish("keep","no_separable_deletion",case["target"],key,[])
        def validate_writer(v):
            ops = edits(v,wire,witness)
            names=draft_review.public_names(wire["mcp_contracts"]) if modern else ()
            cot_text.check_variants(item,case,ops,schema_names=names)
        seed=base.get("carried_writer") if modern and attempt==0 else None
        if seed:
            # The previous writer saw its original public request. Rebind that exact receipt before rejudging its text.
            old_case,old_key,old_contrast=select_target(item,seed["base"],eligible_bank(rules))
            if old_key!=key or old_case["target"]!=case["target"] or seed["base"].get("writing_contract")!=PUBLIC_CONTRACT:
                raise ValueError("Carried draft belongs to another review or original")
            old_system,old_wire,old_schema=authoring(item,old_case,key,rules,seed["revision_request"],kind,old_contrast)
            record=seed["writer"];raw=record["output"]
            checked_reply(record["receipt"],old_system,old_wire,raw,old_schema)
            validate_writer(raw)
            if create:saved["writer"]=record
            if saved["writer"]!=record:raise ValueError("Carried writer receipt changed")
            used.add("writer")
        else:
            raw = step("writer",system,wire,schema,validate_writer)
        if raw is None:
            if set(saved)!={"writer"}:
                raise ValueError("Unusable writer output cannot receive an approval")
            if modern and feedback is not None:
                deliveries.append({"attempt":attempt+1,"writer_input_sha256":data_digest(wire),"review":feedback,
                                   "writer_response":None,"writer_request_sha256":saved["writer"]["input_sha256"]})
            history.append(saved)
            return finish("withheld","no_valid_draft",case["target"],key,[])
        ops = edits(raw,wire,witness)
        if capture_drafts is not None and ops:
            capture_drafts.append({"base":base,"revision_request":feedback,"writer":saved["writer"]})
        if modern and feedback is not None:
            deliveries.append(draft_review.delivery(attempt+1,feedback,wire,saved["writer"]))
            previous=feedback["previous_proposal"]
            if (raw["addition"].strip()==previous["addition"].strip() and raw["remove"]==previous["remove"] and
                    set(raw["sources"])==set(previous["sources"])):
                history.append(saved)
                return finish("withheld","unchanged_after_specific_feedback",case["target"],key,[])
        plan=wire["public_plan"]; original=plan["sources"][plan["planned_requirement"]]["text"]
        audit={"review":rule_input(key,rules["bank"]["patterns"][key]),"instruction":rules["compiled"][key]["instruction"],
               "public_training_input":wire,"cited_sources":{k:plan["sources"][k] for k in raw["sources"]},
               "original":original,"edited":edited_text(original,ops),"operation":ops[0]["op"] if ops else "keep",
               "target_turn":case["target"]["turn"],"training_contrast_basis":contrast["basis"]}


        audit_system,audit_schema,check=AUDIT,RATING,validate_rating
        if corrected and not modern:
            if case.get("writing_contract")==PUBLIC_CONTRACT:
                audit_system+=(" 변경한 판단을 현재 목표 및 공개된 mcp_contracts와 대조한다. 종료 판단은 남은 조회의 실행·종료 조건으로 검수하고, "
                    "선택·출처·기간 판단은 해당 인수와의 연결로 검수한다. 원래 호출 인수를 모두 다시 열거할 필요는 없다. "
                    "다른 요구만 설명하면 scope, 문서별 값과 목록 전체 집계를 바꾸거나 표시용 값으로 호출 키를 대신하면 faithful을 revise로 한다. "
                    "원문 유지 시에는 새 구절을 인용하지 말고 현재 목표 자체로 판단이 충분한지 본다.")
            else:
                audit_system+=" 새 구절만 인용해 해당 문구가 어떤 후속 도구·인수를 올바르게 결정하게 하는지 판정한다. 같은 질문의 다른 요구나 앞선 계산만 설명했다면 scope를 revise로 한다."
            audit["positive_target"]=case["target"]["requirement"]
            audit["actual_contrast"]={"correct":contrast["gold"],"alternative":contrast["foil"]}
            if case.get("source_scope")=="original_request":
                audit["original_user_request"]=plan["question"]
                audit["target_goal"]=plan["sources"][case["target"]["requirement"]]
                audit_system+=(" scope의 원천은 짧은 목표 이름만이 아니라 원 사용자 질문 전체, 현재 목표와 선행 목표다. "
                    "질문에 명시된 비교 지표·기간을 현재 후속 조회의 인수 선택에 연결한 문장은 목표 이름에 그 세부사항이 생략됐다는 이유로 반려하지 않는다. "
                    "반대로 질문에 있더라도 현재 목표의 행동과 연결되지 않는 다른 요구, 이미 종료해도 될 조건을 무시하거나 날짜 범위를 바꾸는 문구는 반려한다.")
        if kind=="delete" and ops and not modern:
            audit_system+=" 삭제한 의미가 남은 목표에 보존된 근거를 retained_quote에 그대로 인용한다. 대응 근거가 없으면 faithful을 revise로 판정한다."
            audit_schema=obj({**RATING["properties"],"retained_quote":STR})
            def check(value):
                validate_rating({k:v for k,v in value.items() if k!="retained_quote"})
                quote=value["retained_quote"]
                if value["faithful"]=="pass" and (not isinstance(quote,str) or len(quote.strip())<3 or quote not in audit["edited"]):
                    raise ValueError("삭제한 의미를 보존하는 원문 구절을 인용하세요")
        history.append(saved)
        review=None
        if modern:
            packet=draft_review.review_input(wire,audit["edited"],audit["operation"],contrast)
            if audit["operation"]=="delete":packet["removed_clause"]=ops[0]["text"]
            review=draft_review.assess(step,packet,wire["mcp_contracts"])
            if review is None:
                return finish("withheld","independent_audits_disagree",case["target"],key,[])
            failed=[] if review["finding"]=="supported" else [draft_review.ISSUES[review["finding"]]]
        else:
            judgment = step("audit",audit_system,audit,audit_schema,check)
            failed = [k for k in ("scope","faithful","grounded") if judgment[k] == "revise"]
        def read_choice(stage, system, data, schema, validate, expected):
            if modern:return draft_review.check_choices(step,stage,system,data,schema,validate,expected)
            return step(stage,system,data,schema,validate)
        if not failed and ops:
            problems, correct, blind, expected = probe(item,case,ops,witness,key)
            from reviewed_cot import valid_choices
            actual = read_choice("probe",CHECK,problems,CHOICE,lambda v:valid_choices(v,correct),correct)
            failed += [k for k in correct if correct[k] != actual[k]]
            read_clause = read_choice("clause",BLIND,blind,BLIND_SCHEMA,lambda v:valid_choices(v,expected),expected)
            if read_clause != expected:
                failed.append("clause")
            if corrected:
                clause=next((e["text"] for e in ops if e["op"]=="add"),edited_text(original,ops))
                blind_target,expected_goal=target_reading(plan,clause,data_digest)
                labels=[*blind_target["candidate_goals"],"unclear"]
                def choice(v):
                    if set(v)!={"goal"} or v["goal"] not in labels:raise ValueError("Choose one supported target")
                assessed=read_choice("identify_goal","문장 한 개가 직접 설명하는 조회 목표를 후보 중 고른다. 선행 요건을 언급한 것과 해당 목표의 행동을 실제 설명한 것을 구분한다. 어느 목표인지 구분할 수 없으면 unclear를 선택한다.",
                              blind_target,obj({"goal":enum(labels)}),choice,{"goal":expected_goal})
                if assessed["goal"]!=expected_goal:failed.append("wrong_requirement")
        if modern:
            if failed and attempt<2:
                review=draft_review.checked_repair(step,packet,wire["mcp_contracts"],failed,review)
                if review is None:
                    return finish("withheld","correction_not_supported",case["target"],key,[])
            required_stages=used
        else:
            required_stages = {"writer","audit"} | ({"probe","clause"} if ops and all(
                judgment[k]=="pass" for k in ("scope","faithful","grounded")) else set())
            if corrected and "probe" in required_stages:required_stages.add("identify_goal")
        if set(saved) != required_stages:
            raise ValueError("Draft has missing or unrelated checks")
        ids = [v["receipt"]["response_id"] for v in saved.values()]
        if len(ids) != len(set(ids)) or rules["compiled"][key]["receipt"]["response_id"] in ids:
            raise ValueError("Compiler, writer and judges must be independent requests")
        if not failed:
            return finish("approved" if ops else "keep","reviewed_edit" if ops else "original_kept_after_review",
                          case["target"],key,ops)
        # 수정을 요청할 때 실제 미래 값이나 행동 검사 정답은 작성자에게 보내지 않는다.
        if modern:
            if attempt<2:feedback=draft_review.writer_feedback(raw,failed,review)
            continue
        feedback = {"previous_proposal":raw, "revise_only":failed}
        if any(k in failed for k in ("scope","faithful","grounded")):
            try:
                reason = grounded_text(judgment["reason"],plan["question"]+" "+original)
                prefix.plan_language(reason)
                feedback["scope_feedback"] = reason
            except ValueError:
                pass  # 공개된 원본으로 설명할 수 없는 심사 인용은 작성자에게 되돌리지 않는다.
    return finish("withheld","content_review_unresolved",case["target"],key,[])


def prompt_record(slot,spec,rules):
    from reviewed_cot import PROTOCOL
    return dict(authoring_protocol=STRUCTURE,editing_protocol=VERSION,prefix_protocol=PROTOCOL,slot=slot,panel_sha256=spec["panel_sha256"],
                **({"arm_design":PAIRED} if spec.get("arm_design")==PAIRED else {}),
                rules_sha256=data_digest(rules),compiler=COMPILE,compiler_few_shots=EXAMPLES,original_generator=original_steps(),scope_judge=AUDIT,
                decision_probe=CHECK,blind_clause_check=BLIND,condition=ARMS[slot])


def matches_prompt(stored, expected):
    if "authoring_protocol" not in stored and "arm_design" not in expected:
        expected={k:v for k,v in expected.items() if k!="authoring_protocol"}
    return stored==expected


def checked_pair(item,base,rules,create=False,db=None,archived=None):
    variants={k:check_case(item,base,rules,create,db,archived["variants"][k] if archived else None,k)
              for k in ("add","delete")}
    add,delete=variants.values()
    approved=all(r["status"]=="approved" and len(r["edits"])==1 and r["edits"][0]["op"]==k
                 for k,r in variants.items())
    if add["target"]!=delete["target"] or add["review_id"]!=delete["review_id"]:
        raise ValueError("Paired variants address different decisions")
    result=dict(id=item["id"],target=add["target"],arm_design=PAIRED,variants=variants,
                status="approved" if approved else "withheld",
                reason="both_independently_approved" if approved else "incomplete_pair")
    if archived is not None and archived!=result:raise ValueError("Changed paired review")
    return result


def mixed_add_ids(choices):
    ids=sorted(choices,key=lambda uid:data_digest([PAIRED,uid]))
    return set(ids[:len(ids)//2])


def arm_edits(record,slot,mixed):
    if "arm_design" not in record:
        return operations_for(record["edits"],slot)
    if record["arm_design"]!=PAIRED or slot not in ARMS:raise ValueError("Unknown treatment")
    if slot==30 or record["status"]!="approved":return []
    use_add=slot==31 or (slot==33 and record["id"] in mixed)
    return record["variants"]["add" if use_add else "delete"]["edits"]


def certify_panel(cycle, initial, pool, replay):
    """원본 유지·보류 문항은 훈련 풀에 남긴다. 동일 유형·판단 시점·구조의 독립 원본만 예비로 심사한다."""
    from data import question
    from error_structure import cell
    from structure_panel import distance
    log = revision(cycle)
    final = list(initial)
    reserved = {b["id"] for b in initial}
    attempted = set()
    receipts = []
    with teacher(log,max_model_len=65536):
        rules = rules_for(cycle,{"cases":initial},True)
        def inspect(b):
            item = {"id":b["id"],"row":pool[b["id"]][0],"source_sha256":b["source_sha256"]}
            with closing(units_db(cycle)) as db:
                return checked_pair(item,b,rules,True,db)
        with ThreadPoolExecutor(max_workers=4) as executor:
            decisions = list(executor.map(inspect,initial))
            initial_dispositions = [{"id":d["id"],"status":d["status"],"reason":d["reason"]} for d in decisions]
            pending = [i for i,d in enumerate(decisions) if d["status"] != "approved"]
            queues = {}
            for i in pending:
                b = initial[i]
                candidates = []
                for uid,(_,shape,options) in pool.items():
                    targets = options.get((b["topic"],b["phase"]))
                    gap = distance(b["target_cell"],cell(shape))
                    if uid in reserved or not targets or gap is None or (b["match"] == "exact" and gap != 0):
                        continue
                    candidates.append((gap,data_digest([VERSION,cycle,b["id"],uid]),uid))
                queues[i] = sorted(candidates,reverse=True)
            while pending:
                batch = []
                for i in pending:
                    b = initial[i]
                    if not any(v["topic"]==b["topic"] for v in eligible_bank(rules)["patterns"].values()):
                        continue
                    while queues[i]:
                        gap,_,uid = queues[i].pop()
                        marker = (uid,b["topic"],b["phase"])
                        if uid in reserved or marker in attempted:
                            continue
                        attempted.add(marker)
                        row,shape,options = pool[uid]
                        target = options[(b["topic"],b["phase"])][0]
                        new = {**b,"id":uid,"source_sha256":data_digest(row),"question_sha256":data_digest(question(row)),
                               "shape":shape,"match":"exact" if gap == 0 else "neighbor","target":target}
                        item = {"id":uid,"row":row,"source_sha256":new["source_sha256"]}
                        if select_target(item,new,eligible_bank(rules)) is None:
                            continue
                        try:
                            replay(row)
                        except ValueError as exc:
                            if str(exc) != "New gold trace failed the real train-split MCP replay":
                                raise
                            continue
                        reserved.add(uid)
                        batch.append((i,new))
                        break
                pending = []
                for (i,new), result in zip(batch,executor.map(inspect,[b for _,b in batch]),strict=True):
                    receipts.append(dict(original=initial[i]["id"],reserve=new["id"],status=result["status"],reason=result["reason"]))
                    if result["status"] == "approved":
                        decisions[i], final[i] = result,new
                    else:
                        pending.append(i)
    # 결정과 원 데이터의 지문을 한 번에 봉인한 후 네 실험 조건이 같은 표본을 공유한다.
    path = log/DECISIONS
    if path.exists() and stream(path) != decisions:
        raise ValueError("Reserve selection differs from the saved training panel")
    if not path.exists():
        archive(path,decisions)
    freeze(log/"review-patch-selection.json",{"protocol":VERSION,"arm_design":PAIRED,"initial":[b["id"] for b in initial],
           "initial_dispositions":initial_dispositions,
           "selected":[b["id"] for b in final],"reserve_outcomes":receipts,
           "dispositions":dict(Counter(d["status"] for d in decisions))})
    return final


def generate(cycle,parent,version,slot):
    log, spec = revision(cycle), panel(cycle)
    if spec["parent"] != parent:
        raise ValueError("A different training parent was selected")
    items = stream(log/"full-qa-sources.jsonl.gz")
    choices = cot_quota.checked_panel(spec,items)
    path = log/DECISIONS
    if not path.exists():
        with teacher(log,max_model_len=65536):
            rules = rules_for(cycle,spec,True)
            def work(item):
                with closing(units_db(cycle)) as db:
                    check=checked_pair if spec.get("arm_design")==PAIRED else check_case
                    return check(item,choices[item["id"]],rules,True,db)
            with ThreadPoolExecutor(max_workers=4) as pool:
                rows = list(pool.map(work,items))
        archive(path,rows)
    rules = rules_for(cycle,spec)
    prompt=log/f"prompt-{slot}.json"
    expected=prompt_record(slot,spec,rules)
    if not prompt.is_file():freeze(prompt,expected)
    elif not matches_prompt(read(prompt),expected):raise ValueError("Existing generator prompt differs")
    output = []
    mixed=mixed_add_ids(choices)
    for item, decision in zip(items,stream(path),strict=True):
        case = {**choices[item["id"]],"target":decision["target"]}
        ops = arm_edits(decision,slot,mixed)
        output.append(dict(id=item["id"],source_sha256=item["source_sha256"],decision_target=case["target"],
                           ops=ops,result_digest=data_digest(apply(item["row"],case,ops))))
    target = log/(version+"-ledger.jsonl.gz")
    if not target.exists():
        archive(target,output)
    return verify(log,version,slot)


def verify(log,version,slot):
    import reviewed_cot
    cycle = int(version[1:3])
    spec = panel(cycle)
    src, target = log/"full-qa-sources.jsonl.gz", log/(version+"-ledger.jsonl.gz")
    items = stream(src)
    choices = cot_quota.checked_panel(spec,items)
    if "review_selection_sha256" in spec:
        path = log/"review-patch-selection.json"
        if digest(path) != spec["review_selection_sha256"] or read(path)["selected"] != list(choices):
            raise ValueError("The accepted sample differs from the sealed selection")
    rules = rules_for(cycle,spec)
    prompt = log/f"prompt-{slot}.json"
    if not matches_prompt(read(prompt),prompt_record(slot,spec,rules)) or digest(src) != read(log/"scenarios.json")["archived_sources_sha256"]:
        raise ValueError("Training sources or generator changed")
    outcomes, operations, by_topic = Counter(),Counter(),{}
    changed = 0
    paired=spec.get("arm_design")==PAIRED
    mixed=mixed_add_ids(choices)
    for item,d,arm in zip(items,stream(log/DECISIONS),stream(target),strict=True):
        base = choices[item["id"]]
        (checked_pair if paired else check_case)(item,base,rules,archived=d)
        ops = arm_edits(d,slot,mixed)
        case = {**base,"target":d["target"]}
        if arm != dict(id=item["id"],source_sha256=item["source_sha256"],decision_target=d["target"],
                       ops=ops,result_digest=data_digest(apply(item["row"],case,ops))):
            raise ValueError("Uncertified change reached the fitted row")
        changed += bool(ops)
        operations.update(v["op"] for v in ops)
        outcomes[d["status"]] += 1
        by_topic.setdefault(base["topic"],Counter()).update(selected=1,changed=int(bool(ops)),withheld=int(d["status"]=="withheld"))
    approved = outcomes["approved"]
    if paired and approved==cot_quota.TARGET and slot!=30:
        count=len(items)
        expected={31:{"add":count},32:{"delete":count},33:{"add":len(mixed),"delete":count-len(mixed)}}[slot]
        if dict(operations)!=expected or changed!=count:raise ValueError("Unmatched edit exposure")
    return dict(authoring_protocol=STRUCTURE,quota_protocol=cot_quota.PROTOCOL,prefix_protocol=reviewed_cot.PROTOCOL,
                **({"arm_design":PAIRED,"paired_approved":approved,"mixed_assignment_sha256":data_digest(sorted(mixed))} if paired else {}),
                editing_protocol=VERSION,condition=ARMS[slot],selected_originals=len(items),actual_changed=changed,
                all_edits_approved=approved,case_dispositions_verified=len(items),dispositions=dict(outcomes),by_topic=by_topic,
                operations=dict(operations),verified_unchanged_trajectories=len(items),prior_review_bound=approved,
                prefix_audits=approved,actual_decisions_checked=approved,boundary_checks=2*approved,
                approved_ledger_sha256=digest(log/DECISIONS),source_ledger_sha256=digest(src),
                panel_sha256=spec["panel_sha256"],profile_sha256=spec["profile_sha256"],
                generator_sha256=digest(prompt),ledger_sha256=digest(target))
